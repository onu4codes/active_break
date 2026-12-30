"""
Operational MISO forecast pipeline: for one model forecast run (one
initial condition, "IC"), project the forecast onto the already-trained
GPCP and IMERG MISO bases and produce the same two diagnostic plots
(Hovmoller + phase diagram) already used for the historical record --
once per basis, plus the matching "what actually happened" panels where
the forecast's dates fall inside the historical observational record.
That is 4 Hovmoller + 4 phase diagrams = up to 8 PNGs, saved in a folder
named by the IC date. Nothing here is cached: every run recomputes the
forecast anomaly and PCs from scratch from the raw forecast file plus
the saved climatology/EOF basis, and the actual-observation panels are
reconstructed from the raw observational cache the same way
utils/hovmoller.py already does for a historical year.

This script deliberately does none of its own Hovmoller/phase-diagram
drawing: `plot_hovmoller.plot_hovmoller()` and
`plot_phase_diagram.plot_phase_diagram()` already take plain arrays
rather than a specific file format (that was the whole point of writing
them that way), so a forecast's derived PCs/anomaly field go through the
exact same plotting code the historical record does.

Deterministic forecasts only -- ensemble handling is a separate,
not-yet-designed extension.

CLI usage:
    # --forecast can point at a single forecast file/Zarr store (one IC) ...
    python scripts/run_forecast_pipeline.py --forecast /path/to/forecast.zarr
    python scripts/run_forecast_pipeline.py --forecast /path/to/forecast.nc --var-name tp

    # ... or at a *folder* of several forecast files/Zarr stores -- every one
    # directly inside it gets processed. Either way, each forecast's IC date
    # is always read straight off its own reference-time coordinate (see
    # load_forecast/resolve_time_axis) rather than typed in by hand -- there
    # is no --ic-date flag, so there's nothing to get out of sync with what
    # the file itself actually says:
    python scripts/run_forecast_pipeline.py --forecast /path/to/forecast_dir/
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parents[1].resolve()
sys.path.insert(0, str(REPO_ROOT))

import argparse
import logging
from collections import namedtuple

import numpy as np
import pandas as pd
import xarray as xr

from utils import (
    LAT_CANDIDATES,
    LON_CANDIDATES,
    LEAD_INDEX_CANDIDATES,
    REFERENCE_TIME_CANDIDATES,
    find_coord,
    find_rain_variable,
    resolve_time_axis,
    read_zarr_v3_via_tensorstore,
    validate_min_lead_time,
    validate_domain_covers,
    load_climatology_numpy,
    anomaly_against_climatology,
    crop_box_numpy,
    lon_average,
    build_lag_vector_forward,
    load_eof_basis,
    project_onto_eof,
    load_pc_series,
    pcs_path,
    cache_path,
    forecast_output_dir,
    GRID_FILE,
    SOURCES,
    regrid_remapcon,
    regrid_conservative_aligned,
    common_hovmoller_scale,
)

from utils import hovmoller as hov
from utils import phase_diagram as phase
from utils import skill
from utils.plotting import plot_ensemble_members, plot_ensemble_mean_std

LOG_FILE = REPO_ROOT / "logs" / "forecast_pipeline.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# Names the forecast file's time dimension/coordinate may use, under either
# of the two conventions utils.resolve_time_axis understands: a dimension
# here that already holds a real calendar date per lead day, or (handled via
# LEAD_INDEX_CANDIDATES / REFERENCE_TIME_CANDIDATES below) a plain integer
# lead-index dimension paired with a scalar reference date.
TIME_CANDIDATES = ("time", "valid_time", "lead_time", "forecast_time")

from utils.season import LAG  # shared with create_miso_indices.py: the EOF basis is fit on it
from utils.paths import cache_path as _cache_file, source_var

# Same narrow study-region crop used for every Hovmoller/phase-diagram
# comparison elsewhere in this project (utils/hovmoller.py's LAT_MIN/MAX,
# LON_MIN/MAX); reused directly rather than re-declared here so the two can
# never quietly drift apart.
STUDY_LAT = (hov.LAT_MIN, hov.LAT_MAX)
STUDY_LON = (hov.LON_MIN, hov.LON_MAX)

# A deferred Hovmoller-plotting call: process_source() builds these instead
# of rendering immediately, so run_one_forecast() can first see every
# Hovmoller plot for this IC date (forecast + actual, both sources) and
# hand them all through common_hovmoller_scale() for one shared vmax/pc_xlim
# before any of them actually get drawn -- the same reasoning as
# utils/hovmoller.py's own two-pass main(). Phase diagrams aren't deferred:
# the user only asked for a shared scale on the Hovmoller colorbar/PC panel.
HovmollerJob = namedtuple(
    "HovmollerJob", ["anom", "lat", "dates", "pc_dates", "pc_r", "label", "output_path"]
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Project one deterministic model forecast onto the GPCP and IMERG MISO "
                    "bases and plot the forecast + (if available) actual-observation "
                    "Hovmoller and phase diagrams."
    )
    parser.add_argument("--forecast", type=Path, required=True,
                         help="Path to one forecast file or Zarr store (one IC, daily rainfall "
                              "already in mm/day), or a folder containing several of them to "
                              "all be processed in one run. Either way, each forecast's IC date "
                              "is always read from its own reference-time coordinate -- there is "
                              "no separate flag for it.")
    parser.add_argument("--var-name", default=None,
                         help="Rainfall variable name, if it isn't one of the names utils.ingest "
                              "already knows to look for.")
    parser.add_argument("--output-dir", type=Path, default=None,
                         help="Where to save the 8 plots. Defaults to data/forecasts/<ic-date>/. "
                              "Only valid for a single forecast -- when --forecast resolves to "
                              "several files, each one's output always goes to its own "
                              "data/forecasts/<ic-date>/ so they don't overwrite each other.")
    parser.add_argument("--grid-file", type=Path, default=GRID_FILE,
                         help="CDO target-grid description to regrid the forecast to, if it "
                              "isn't already on that grid.")
    parser.add_argument("--ensemble", choices=["true", "false"], default="false",
                         help="true: the forecast has a member dimension. The ensemble mean goes "
                              "through the deterministic path (bcc_pairs.csv), and every member's "
                              "PCs go to ensemble_pairs.csv with the member phase diagrams. "
                              "false: deterministic forecast, unchanged behaviour.")
    args = parser.parse_args()
    args.ensemble = args.ensemble == "true"
    return args


def _is_zarr_store_dir(path):
    """True if `path` is itself the root of a Zarr store -- recognized by
    its own group-level metadata file, Zarr v3's zarr.json or Zarr v2's
    .zgroup/.zmetadata -- rather than a plain folder that merely contains
    one or more stores as children."""
    return (path / "zarr.json").exists() or (path / ".zgroup").exists() or (path / ".zmetadata").exists()


def discover_forecast_files(path):
    """Return the list of individual forecast files/stores --forecast should
    resolve to. A plain file, or a directory that is itself one Zarr store
    (per _is_zarr_store_dir), is just that one path -- this is what
    distinguishes "this directory IS one forecast" from "this directory
    HOLDS several forecasts" below, rather than guessing from naming
    conventions alone.

    For a directory that isn't itself a store, every immediate child that
    is either a Zarr store (by the same test, or simply named with the
    conventional .zarr suffix) or a NetCDF file (.nc) is treated as one
    forecast to process -- this is what lets --forecast point at a folder
    of several forecast runs and have all of them turned into plots in one
    invocation, each with its own IC date read from its own file (see
    main()'s multi-file loop).
    """
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"--forecast path not found: {path}")
    if _is_zarr_store_dir(path):
        return [path]  # path itself is one Zarr store

    children = sorted(
        child for child in path.iterdir()
        if (child.is_dir() and (_is_zarr_store_dir(child) or child.suffix == ".zarr"))
        or child.suffix == ".nc"
    )
    if not children:
        raise FileNotFoundError(
            f"No forecast files found directly inside {path} (looked for Zarr stores or .nc files)."
        )
    return children


def _open_forecast_dataset(path):
    """Open the forecast file, coping with either NetCDF or Zarr. A Zarr
    store is a directory (or, conventionally, named with a .zarr suffix),
    so that's checked first and opened with engine="zarr" directly; a
    single file is tried with xarray's default engine detection, falling
    back to engine="zarr" if that raises (covers a Zarr store that was
    handed to us without the usual directory/suffix cues).

    If engine="zarr" itself fails, that's assumed to mean the installed
    zarr-python can't parse this store's zarr_format at all (in practice:
    a Zarr format 3 store under a zarr-python whose v3 support isn't
    installed -- see read_zarr_v3_via_tensorstore's docstring for why that
    happens), and utils.read_zarr_v3_via_tensorstore is tried as a fallback
    rather than giving up.
    """
    path = Path(path)
    looks_like_zarr = path.suffix == ".zarr" or path.is_dir()
    if looks_like_zarr:
        logger.info("Opening %s as a Zarr store.", path)
        try:
            return xr.open_dataset(path, engine="zarr")
        except Exception as exc:
            logger.info(
                "zarr-python could not open %s (%s); falling back to the tensorstore-based "
                "Zarr v3 reader.", path, exc,
            )
            return read_zarr_v3_via_tensorstore(path)
    try:
        return xr.open_dataset(path)
    except Exception as exc:
        logger.info("Default engine could not open %s (%s); retrying with engine='zarr'.", path, exc)
        return xr.open_dataset(path, engine="zarr")


def load_forecast(path, var_name=None):
    """Open the forecast file, pick out its rainfall variable by name, and
    return a minimal (time, lat, lon) Dataset with that variable renamed to
    "precip" and its lat/lon coordinates renamed to "lat"/"lon" -- the same
    shape of thing load_year() in create_miso_indices.py hands to
    regrid_remapcon.

    Handles two different time conventions (see utils.resolve_time_axis):
    a dimension that already holds real per-lead-day dates, or an integer
    lead-index dimension paired with a scalar reference/IC date -- the
    latter reconstructed here into real dates before anything downstream
    ever sees it.

    Returns (forecast_dataset, reference_date); reference_date is the
    scalar IC/reference date read off the file under the second
    convention, or None if the file used the first (no separate scalar
    was involved, so run_one_forecast() falls back to the first lead
    day's date as the IC date instead).
    """
    ds = _open_forecast_dataset(path)

    lat_name = find_coord(ds, LAT_CANDIDATES, "latitude")
    lon_name = find_coord(ds, LON_CANDIDATES, "longitude")
    time_dim, dates, reference_date = resolve_time_axis(
        ds, TIME_CANDIDATES, LEAD_INDEX_CANDIDATES, REFERENCE_TIME_CANDIDATES
    )

    rain = find_rain_variable(ds, override=var_name)
    small = rain.to_dataset(name="precip")

    rename = {}
    if lat_name != "lat":
        rename[lat_name] = "lat"
    if lon_name != "lon":
        rename[lon_name] = "lon"
    if rename:
        small = small.rename(rename)

    # Overwrite whatever coordinate currently lives on the lead/time
    # dimension (an integer lead index, or a datetime64 that's already
    # correct either way) with the resolved real dates, then make sure the
    # dimension itself is named "time". When the lead dimension isn't
    # already called "time" (the day-index + scalar-reference convention),
    # the scalar reference coordinate itself is also called "time" (it's
    # already captured above as `reference_date`) and has to be dropped
    # first, or the rename below collides with it.
    drop_names = [n for n in {time_dim, "time"} if n in small.coords]
    if drop_names:
        small = small.drop_vars(drop_names)
    small = small.assign_coords({time_dim: dates})
    if time_dim != "time":
        small = small.rename({time_dim: "time"})

    small = small.sortby("lat").sortby("lon").sortby("time")
    # Eager-load the rainfall variable now: it's read twice downstream (once
    # per source, GPCP then IMERG), and for a dask/Zarr-backed array that
    # would otherwise mean reading from the store twice.
    small["precip"] = small["precip"].load()
    return small, reference_date


def ensure_on_target_grid(ds, grid_lat, grid_lon, grid_file):
    """Return ds regridded onto (grid_lat, grid_lon) via CDO's remapcon --
    unless it's already on that exact grid, in which case regridding would
    be a no-op and is skipped (handy for sandboxed/test runs with no CDO
    available, and for forecasts already delivered pre-regridded).

    If CDO itself isn't installed, falls back to
    utils.regrid_conservative_aligned -- a plain numpy reimplementation of
    conservative remapping that's exact (not an approximation) for the
    specific case this project needs it for: a source grid whose resolution
    is an exact integer multiple of, and exactly edge-aligned with, the
    target grid (true of every forecast source seen so far, e.g. a native
    0.25-degree forecast grid onto this project's 1.5-degree grid). This is
    a workaround for CDO not being installable in this sandboxed
    environment (see read_zarr_v3_via_tensorstore's docstring for the
    analogous Python-version constraint on Zarr v3) -- wherever this
    pipeline runs somewhere with CDO available, the real remapcon path above
    is used and this fallback is never reached.
    """
    same_grid = (
        ds.sizes.get("lat") == len(grid_lat)
        and ds.sizes.get("lon") == len(grid_lon)
        and np.allclose(ds["lat"].values, grid_lat)
        and np.allclose(ds["lon"].values, grid_lon)
    )
    if same_grid:
        logger.info("Forecast is already on the target 1.5-degree grid, skipping regrid.")
        return ds.rename({"lat": "latitude", "lon": "longitude"})

    logger.info("Regridding forecast to the target 1.5-degree grid via CDO remapcon...")
    try:
        regridded = regrid_remapcon(ds, grid_file)
    except FileNotFoundError as exc:
        logger.warning(
            "CDO is not available in this environment (%s). Falling back to "
            "utils.regrid_conservative_aligned -- an exact conservative-average "
            "reimplementation for grids that nest cleanly (confirm this forecast's "
            "source grid actually does before trusting the regridded output).",
            exc,
        )
        regridded = regrid_conservative_aligned(ds, grid_file)
    return regridded.rename({"lat": "latitude", "lon": "longitude"})


def compute_forecast_pcs(precip_lonavg, lag):
    """precip_lonavg : (n_time, n_space) longitude-averaged forecast anomaly.
    Builds every valid forward lag window (lead index i needs i+lag < n_time)
    as one lag matrix and returns (lag_matrix, n_valid); n_valid is also the
    number of lead days that get a PC (and therefore the Hovmoller trim
    length -- the forecast's last `lag` days never get one).
    """
    n_time = precip_lonavg.shape[0]
    n_valid = n_time - lag
    lag_matrix = np.stack(
        [build_lag_vector_forward(precip_lonavg, i, lag) for i in range(n_valid)],
        axis=1,
    )
    return lag_matrix, n_valid


def observed_prefix_anomaly(source, first_date, lag, clim_mmdd, clim_precip):
    """Observed anomaly, shape (lag, lat, lon), for the `lag` calendar days
    immediately before `first_date`. Read from the regridded historical cache,
    which holds full years, then made anomalous with the same climatology."""
    prefix_dates = pd.date_range(end=first_date - pd.Timedelta(days=1), periods=lag)
    var = source_var(source)
    pieces = []
    for year in sorted(set(prefix_dates.year)):
        path = _cache_file(source, year)
        if not path.exists():
            raise FileNotFoundError(
                f"Observed {source} data for {year} is needed for the {lag} days before "
                f"{first_date:%Y-%m-%d} but {path} does not exist."
            )
        with xr.open_dataset(path) as ds:
            in_year = prefix_dates[prefix_dates.year == year]
            pieces.append(ds[var].sel(time=in_year).load())
    obs = xr.concat(pieces, dim="time").sortby("time")
    # Cache dimension order follows the regridder's output, which can differ by source.
    # Reorder to (time, lat, lon) so it matches the climatology.
    lat_dim = next(d for d in obs.dims if "lat" in d.lower())
    lon_dim = next(d for d in obs.dims if "lon" in d.lower())
    obs = obs.transpose("time", lat_dim, lon_dim)
    obs_dates = pd.DatetimeIndex(obs["time"].values)
    return anomaly_against_climatology(obs.values, obs_dates, clim_mmdd, clim_precip)


MEMBER_CANDIDATES = ("member", "members", "ensemble", "number", "realization", "ens", "ensemble_member")


def find_member_dim(ds):
    """Name of the ensemble-member dimension of the rainfall variable, or None."""
    dims = ds["precip"].dims
    for name in MEMBER_CANDIDATES:
        if name in dims:
            return name
    return None


def ensemble_members_and_mean(ds, grid_lat, grid_lon, grid_file):
    """Regrid every member on its own (so the single-field regridding path is used),
    then return (member_precip, mean_ds): member_precip is (n_members, time, lat, lon)
    and mean_ds is a dataset of the member mean with the same coordinates."""
    mdim = find_member_dim(ds)
    if mdim is None:
        raise ValueError(
            f"--ensemble true, but no member dimension was found in the rainfall variable "
            f"(looked for {', '.join(MEMBER_CANDIDATES)}; dims are {ds['precip'].dims})."
        )
    members = []
    for i in range(ds.sizes[mdim]):
        one = ds.isel({mdim: i}, drop=True)
        members.append(ensure_on_target_grid(one, grid_lat, grid_lon, grid_file))
    member_precip = np.stack([m["precip"].values for m in members])
    mean_ds = members[0].copy(deep=True)
    mean_ds["precip"] = (members[0]["precip"].dims, member_precip.mean(axis=0))
    logger.info("Ensemble: %d members, regridded and averaged for the mean run.", member_precip.shape[0])
    return member_precip, mean_ds


def forecast_pcs_for_field(source, precip_full, dates):
    """The same anomaly -> window -> EOF projection process_source uses, for one field.
    Returns (pcs_norm (2, n_valid), pc_dates)."""
    clim_mmdd, clim_precip, clim_lat, clim_lon = load_climatology_numpy(source)
    prefix_anom = observed_prefix_anomaly(source, dates[0], LAG, clim_mmdd, clim_precip)
    anomaly_fc = anomaly_against_climatology(precip_full, dates, clim_mmdd, clim_precip)
    anomaly_full = np.concatenate([prefix_anom, anomaly_fc], axis=0)
    anomaly_crop, _, _ = crop_box_numpy(anomaly_full, clim_lat, clim_lon, STUDY_LAT, STUDY_LON)
    precip_lonavg = lon_average(anomaly_crop)
    eof, column_mean, pc_std = load_eof_basis(source)
    lag_matrix, n_valid = compute_forecast_pcs(precip_lonavg, LAG)
    pcs_norm = project_onto_eof(lag_matrix, eof, column_mean, pc_std)
    return pcs_norm, dates[:n_valid]


def write_ensemble_outputs(source, member_precip, dates, ic_date, out_dir):
    """Project every member, save member pairs against the observed PCs, and draw the
    all-members phase diagram and the mean +-1 std phase diagram. Returns written files."""
    member_pc1, member_pc2 = [], []
    pc_dates = None
    for i in range(member_precip.shape[0]):
        pcs_norm, pc_dates = forecast_pcs_for_field(source, member_precip[i], dates)
        member_pc1.append(pcs_norm[0])
        member_pc2.append(pcs_norm[1])
    member_pc1 = np.array(member_pc1)
    member_pc2 = np.array(member_pc2)

    obs_pc1, obs_pc2, obs_dates = load_pc_series(pcs_path(source))
    rows, n_rows = skill.member_pair_rows(source, ic_date, member_pc1, member_pc2, pc_dates,
                                          obs_pc1, obs_pc2, obs_dates)
    skill.write_member_pairs(source, ic_date, rows)
    logger.info("Member pairs for %s, IC %s: %d rows (%d members).",
                source, ic_date, n_rows, member_pc1.shape[0])

    label = f"{ic_date} IC - {source} ensemble members"
    members_path = out_dir / f"phase_diagram_members_{source.lower()}.png"
    plot_ensemble_members(member_pc1, member_pc2, title=label, output_path=members_path)
    mean_std_path = out_dir / f"phase_diagram_mean_std_{source.lower()}.png"
    plot_ensemble_mean_std(member_pc1.mean(axis=0), member_pc2.mean(axis=0),
                           member_pc1.std(axis=0), member_pc2.std(axis=0),
                           title=f"{ic_date} IC - {source} ensemble", output_path=mean_std_path)
    return [members_path, mean_std_path]


def process_source(source, forecast_ds, ic_date, out_dir):
    """Project one source's EOF basis onto the forecast, write that
    source's forecast phase diagram (and, if the forecast's lead-day dates
    overlap the historical record, the matching actual-observation phase
    diagram) immediately, and return (written, hovmoller_jobs): `written`
    is the list of files written so far, and `hovmoller_jobs` is a list of
    HovmollerJob entries describing this source's 1-2 Hovmoller plots --
    not rendered yet, so the caller can share one colorbar/PC-amplitude
    scale across every source's plots for this IC date before any of them
    are actually drawn.
    """
    written = []
    hovmoller_jobs = []
    try:
        clim_mmdd, clim_precip, clim_lat, clim_lon = load_climatology_numpy(source)
    except FileNotFoundError:
        logger.warning("No saved climatology for %s, skipping this source entirely.", source)
        return written, hovmoller_jobs

    dates = pd.DatetimeIndex(forecast_ds["time"].values)
    precip_full = forecast_ds["precip"].values   # (time, lat, lon), same grid as clim_precip

    # The first windows need the LAG observed days just before lead 1, so prepend them.
    prefix_anom = observed_prefix_anomaly(source, dates[0], LAG, clim_mmdd, clim_precip)
    anomaly_fc = anomaly_against_climatology(precip_full, dates, clim_mmdd, clim_precip)
    anomaly_full = np.concatenate([prefix_anom, anomaly_fc], axis=0)
    anomaly_crop, lat_crop, _ = crop_box_numpy(anomaly_full, clim_lat, clim_lon, STUDY_LAT, STUDY_LON)
    precip_lonavg = lon_average(anomaly_crop)   # (LAG + lead days, lat_crop)

    eof, column_mean, pc_std = load_eof_basis(source)
    lag_matrix, n_valid = compute_forecast_pcs(precip_lonavg, LAG)
    pcs_norm = project_onto_eof(lag_matrix, eof, column_mean, pc_std)   # (2, n_valid)
    pc_dates = dates[:n_valid]
    obs_pc1, obs_pc2, obs_dates = load_pc_series(pcs_path(source))
    pair_list, n_skipped = skill.pair_rows(source, ic_date, pcs_norm[0], pcs_norm[1], pc_dates,
                                           obs_pc1, obs_pc2, obs_dates)
    skill.write_pairs(source, ic_date, pair_list)
    logger.info("Skill pairs for %s, IC %s: %d written, %d skipped (no observed PC on that date).",
                source, ic_date, len(pair_list), n_skipped)

    hov_anom = precip_lonavg[LAG:]   # forecast days only: the same dates as the PCs
    r = np.sqrt(pcs_norm[0] ** 2 + pcs_norm[1] ** 2)

    label_fc = f"{ic_date} IC - forecast vs {source}"
    hov_path = out_dir / f"hovmoller_forecast_{source.lower()}.png"
    hovmoller_jobs.append(HovmollerJob(
        anom=hov_anom, lat=lat_crop, dates=pc_dates, pc_dates=pc_dates, pc_r=r,
        label=label_fc, output_path=hov_path,
    ))

    phase_path = out_dir / f"phase_diagram_forecast_{source.lower()}.png"
    phase.plot_phase_diagram(pcs_norm[0], pcs_norm[1], pc_dates,
                              label=label_fc, output_path=phase_path)
    written.append(phase_path)

    # Actual-observation panels, only if the forecast's lead-day dates are
    # covered by the historical record.
    years = pc_dates.year.unique()
    if len(years) != 1:
        logger.warning("Forecast's PC dates span multiple years (%s) for %s -- "
                        "skipping the actual-observation comparison.", list(years), source)
        return written, hovmoller_jobs
    year = int(years[0])

    if not cache_path(source, year).exists():
        logger.info("No cached observations for %s %d -- forecast is outside the historical "
                    "record, skipping the actual-observation comparison for %s.",
                    source, year, source)
        return written, hovmoller_jobs

    season_start = pc_dates[0].strftime("%m-%d")
    season_end = pc_dates[-1].strftime("%m-%d")
    actual_anom, actual_lat, actual_dates = hov.load_season_anomaly(
        year, source, season_start=season_start, season_end=season_end
    )
    if len(actual_dates) == 0:
        logger.info("No observed data in %s-%s for %s %d -- skipping actual comparison.",
                    season_start, season_end, source, year)
        return written, hovmoller_jobs

    label_obs = f"{year} actual - {source}"
    pc_dates_obs, pc_r_obs = hov.load_pc_amplitude(year, source)
    actual_hov_path = out_dir / f"hovmoller_actual_{source.lower()}.png"
    hovmoller_jobs.append(HovmollerJob(
        anom=actual_anom, lat=actual_lat, dates=actual_dates, pc_dates=pc_dates_obs,
        pc_r=pc_r_obs, label=label_obs, output_path=actual_hov_path,
    ))

    pc1_obs, pc2_obs, dates_obs = load_pc_series(pcs_path(source))
    mask = dates_obs.isin(pc_dates)
    if mask.any():
        actual_phase_path = out_dir / f"phase_diagram_actual_{source.lower()}.png"
        phase.plot_phase_diagram(pc1_obs[mask], pc2_obs[mask], dates_obs[mask],
                                  label=label_obs, output_path=actual_phase_path)
        written.append(actual_phase_path)
    else:
        logger.info("No overlapping PC dates in the saved record for %s %d -- "
                    "skipping the actual phase diagram.", source, year)

    return written, hovmoller_jobs


def run_one_forecast(forecast_path, args, grid_lat, grid_lon):
    """Run the full pipeline for one forecast file/store and return the list
    of files written. The IC date is always read straight off this file's
    own reference date (see load_forecast's return value), falling back to
    its first lead day's date if the file uses the "already real dates"
    time convention and so has no separate scalar reference date to read --
    there's no CLI override for this, so a forecast's own metadata is
    always the single source of truth for its IC date.
    """
    logger.info("Loading forecast from %s", forecast_path)
    forecast_ds, reference_date = load_forecast(forecast_path, var_name=args.var_name)

    if reference_date is not None:
        ic_date = reference_date.strftime("%Y-%m-%d")
    else:
        ic_date = pd.Timestamp(forecast_ds["time"].values[0]).strftime("%Y-%m-%d")
        logger.info(
            "Forecast file has no separate scalar reference-date coordinate; using its first "
            "lead day's date (%s) as the IC date.", ic_date,
        )
    logger.info("IC date %s for %s", ic_date, forecast_path)

    out_dir = args.output_dir or forecast_output_dir(ic_date)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_time = forecast_ds.sizes["time"]
    validate_min_lead_time(n_time)
    logger.info("Forecast has %d day(s); %d lead day(s) each get a MISO PC; %d observed day(s) before lead 1 supply the windows.",
                n_time, n_time, LAG)

    validate_domain_covers(forecast_ds["lat"].values, forecast_ds["lon"].values,
                            STUDY_LAT, STUDY_LON, label="Forecast")

    member_precip = None
    if args.ensemble:
        member_precip, forecast_ds = ensemble_members_and_mean(
            forecast_ds, grid_lat, grid_lon, args.grid_file)
        dates_all = pd.DatetimeIndex(forecast_ds["time"].values)
    else:
        if find_member_dim(forecast_ds) is not None:
            raise ValueError("This forecast has a member dimension; run with --ensemble true.")
        forecast_ds = ensure_on_target_grid(forecast_ds, grid_lat, grid_lon, args.grid_file)

    written = []
    all_hovmoller_jobs = []
    for source in SOURCES:
        logger.info("Processing source %s...", source)
        source_written, source_jobs = process_source(source, forecast_ds, ic_date, out_dir)
        written.extend(source_written)
        all_hovmoller_jobs.extend(source_jobs)
        if member_precip is not None:
            written.extend(write_ensemble_outputs(source, member_precip, dates_all, ic_date, out_dir))

    if not all_hovmoller_jobs:
        logger.warning("No Hovmoller plots to render for IC date %s (no source had a saved "
                        "climatology) -- skipping the shared-scale render step.", ic_date)
        return written

    # One shared vmax/pc_xlim across every Hovmoller plot for this IC date
    # (forecast + actual, both sources), so they're directly comparable
    # instead of each auto-scaling to its own data.
    vmax, pc_xlim = common_hovmoller_scale(
        (job.anom for job in all_hovmoller_jobs),
        pc_rs=(job.pc_r for job in all_hovmoller_jobs),
    )
    logger.info("Shared Hovmoller scale for IC date %s across %d plot(s): vmax=%.3f, pc_xlim=%s",
                ic_date, len(all_hovmoller_jobs), vmax, pc_xlim)

    for job in all_hovmoller_jobs:
        hov.plot_hovmoller(
            job.anom, job.lat, job.dates, pc_dates=job.pc_dates, pc_r=job.pc_r,
            label=job.label, output_path=job.output_path,
            vmax=vmax, pc_xlim=pc_xlim,
        )
        written.append(job.output_path)

    return written


def main():
    args = parse_args()
    forecast_files = discover_forecast_files(args.forecast)

    if len(forecast_files) != 1:
        # discover_forecast_files only returns more than one entry when
        # args.forecast was a plain directory holding several forecasts.
        if args.output_dir is not None:
            raise SystemExit(
                f"--forecast resolved to {len(forecast_files)} forecast files under a shared folder, "
                "but --output-dir was also given. Each file needs its own output folder (named by "
                "its own IC date), so omit --output-dir for a multi-file run."
            )

    logger.info(
        "Found %d forecast file(s) to process: %s",
        len(forecast_files), ", ".join(str(f) for f in forecast_files),
    )

    # Both sources share the same saved climatology grid -- load one just to
    # regrid every forecast onto it, rather than reloading per forecast.
    _, _, grid_lat, grid_lon = load_climatology_numpy("GPCP")

    total_written = []
    for forecast_path in forecast_files:
        try:
            written = run_one_forecast(forecast_path, args, grid_lat, grid_lon)
        except Exception:
            logger.exception("Failed to process %s -- skipping it and continuing with the rest.",
                              forecast_path)
            continue
        total_written.extend(written)

    logger.info("Done. Wrote %d file(s) total:", len(total_written))
    for f in total_written:
        logger.info("  %s", f)


if __name__ == "__main__":
    main()
