"""
Plot a MISO precipitation-anomaly Hovmoller diagram: latitude on the x-axis,
date on the y-axis (increasing downward, the classic synoptic-met
convention), filled contours + black contour lines showing the
longitude-averaged precip anomaly -- i.e. literally the same (time,
latitude) field that create_miso_indices.py feeds into the lag matrix /
EOF step, just plotted directly instead of projected onto PC space. A
narrow side panel optionally tracks the day's PC amplitude
(r = sqrt(pc1^2 + pc2^2)) next to each date row, when PCs for that
source/year are available.

This design ("Option D") was one of 5 mockup styles (A-E) explored and
reviewed with the user in hovmoller_drafts/make_mockups.py, then promoted
here as the production plotting script. The side panel's median-amplitude
red reference line from the mockup was dropped per the user's request --
it's just a gray bar chart now.

The anomaly field is reconstructed from already-cached, already-regridded
per-year files (data/cache/<source>/<year>.nc) plus the saved smoothed
climatology (data/indices/climatology_<source>.nc) -- the same two inputs
create_miso_indices.py itself uses right before forming the lag matrix --
rather than recomputed from raw data.

CLI usage:
    python scripts/plot_hovmoller.py --source gpcp --year 2015
    python scripts/plot_hovmoller.py --source gpcp --year 2010 2015
    python scripts/plot_hovmoller.py --source gpcp                 # every cached year
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parents[1].resolve()
sys.path.insert(0, str(REPO_ROOT))

import argparse
import logging

import netCDF4 as nc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe: save figures without needing a display
import matplotlib.pyplot as plt

from utils import (
    cache_dir as _cache_dir,
    cache_path as _cache_path,
    climatology_path as _climatology_path,
    pcs_path as _pcs_path,
    source_var,
    crop_box_numpy,
    lon_average,
    load_climatology_numpy,
    anomaly_against_climatology,
    load_pc_series,
    date_tick_positions,
    common_hovmoller_scale,
)

LOG_FILE = REPO_ROOT / "logs" / "hovmoller.log"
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

DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "indices" / "hovmoller"

# Final analysis crop used by create_miso_indices.py (1.5-degree cell
# centers): lat_range=[-12.5, 30.5], lon_range=[60.5, 95.5]. Expressed here
# as the slightly-tighter bounds that actually land on this grid's cell
# centers (29 lat points / 24 lon points), matching the real n_space=29
# used in the lag matrix.
LAT_MIN, LAT_MAX = -12.5, 30.5
LON_MIN, LON_MAX = 60.5, 95.5

# Season window matching PC_START/PC_LEN in create_miso_indices.py (1 June
# - 30 Sep, 122 days), so a year's Hovmoller lines up date-for-date with
# that year's phase diagram / PC amplitude panel.
SEASON_START = "06-01"
SEASON_END = "09-30"


def cache_path(source, year):
    return _cache_path(source, year)


def climatology_path(source):
    return _climatology_path(source)


def pcs_path(source):
    return _pcs_path(source)


def available_years(source):
    """Every year for which a cached regridded file exists for this source."""
    cdir = _cache_dir(source)
    if not cdir.exists():
        return []
    return sorted(int(p.stem) for p in cdir.glob("*.nc"))


def load_season_anomaly(year, source, season_start=SEASON_START, season_end=SEASON_END):
    """Reconstruct the (time, latitude) longitude-averaged precip anomaly
    field for one season, the same quantity create_miso_indices.py builds
    right before forming the lag matrix.

    Returns (anomaly[time, lat], lat[lat], dates[time]).
    """
    clim_mmdd, clim_precip, clim_lat, clim_lon = load_climatology_numpy(source)

    yr_ds = nc.Dataset(cache_path(source, year))
    precip_var = yr_ds.variables[source_var(source)]
    precip = np.array(precip_var[:])

    # The per-year cache files (written by create_miso_indices.py's
    # build_regridded_year) are saved straight from CDO's regridded output
    # with no explicit transpose -- unlike the climatology file, which IS
    # explicitly transposed to a fixed (dayofyear, latitude, longitude)
    # order before being saved (see load_all_regridded/get_fft in that
    # script). CDO/xarray don't guarantee which spatial axis comes first
    # coming back from remapcon, so a given cache file's dims can land as
    # (time, latitude, longitude) on one machine and (time, longitude,
    # latitude) on another -- harmless on its own, but it silently breaks
    # the subtraction below if it doesn't match the climatology's fixed
    # order. Reorder using the file's own dimension names (reliably
    # "latitude"/"longitude", since build_regridded_year renames them)
    # rather than assuming a particular axis order.
    dim_names = precip_var.dimensions
    if "latitude" in dim_names and "longitude" in dim_names:
        lat_axis = dim_names.index("latitude")
        lon_axis = dim_names.index("longitude")
        time_axis = [i for i in range(len(dim_names)) if i not in (lat_axis, lon_axis)][0]
        if (time_axis, lat_axis, lon_axis) != (0, 1, 2):
            logger.info(
                "Cache file for %s %d has precip dims %s -- reordering to (time, latitude, "
                "longitude) to match the climatology.", source, year, dim_names,
            )
            precip = np.moveaxis(precip, (time_axis, lat_axis, lon_axis), (0, 1, 2))

    time_var = yr_ds.variables["time"]
    calendar = getattr(time_var, "calendar", "standard")
    raw_dates = nc.num2date(time_var[:], units=time_var.units, calendar=calendar)
    dates = pd.DatetimeIndex(pd.to_datetime([d.isoformat() for d in raw_dates]))
    yr_ds.close()

    # Restrict to the season window BEFORE matching against the 365-entry
    # (no leap day) climatology -- this script's season windows never span
    # Feb 29, so filtering first sidesteps a KeyError on leap years without
    # needing any special-casing of the leap day itself.
    season_mask = (dates >= f"{year}-{season_start}") & (dates <= f"{year}-{season_end}")
    precip = precip[season_mask]
    dates = dates[season_mask]

    anomaly = anomaly_against_climatology(precip, dates, clim_mmdd, clim_precip)

    anomaly_crop, lat_crop, _ = crop_box_numpy(
        anomaly, clim_lat, clim_lon, (LAT_MIN, LAT_MAX), (LON_MIN, LON_MAX)
    )
    lon_avg = lon_average(anomaly_crop)

    return lon_avg, lat_crop, dates


def load_pc_amplitude(year, source):
    """Load the saved PC1/PC2 for this year and return (dates, r), the
    normalized amplitude sqrt(pc1^2+pc2^2) used by the phase diagrams --
    reused here as a side-panel "activity" index, since it's the same
    pipeline's own output. Returns (None, None) if no PC file exists for
    this source (so the side panel is simply skipped, not an error).
    """
    path = pcs_path(source)
    if not path.exists():
        return None, None
    pc1, pc2, dates = load_pc_series(path)
    mask = dates.year == year
    if not mask.any():
        return None, None
    r = np.sqrt(pc1[mask] ** 2 + pc2[mask] ** 2)
    return dates[mask], r


def plot_hovmoller(anom, lat, dates, pc_dates=None, pc_r=None, label="", output_path=None,
                    vmax=None, pc_xlim=None):
    """Render one Hovmoller diagram (filled contours + contour lines, time
    down the y-axis, latitude across the x-axis) and return either the
    saved PNG path (if output_path is given) or the Figure itself.

    anom  : 2-D array (time, lat) of longitude-averaged precip anomaly
    lat   : 1-D array of latitudes matching anom's second axis
    dates : 1-D array/DatetimeIndex matching anom's first axis
    pc_dates, pc_r : optional matching PC-amplitude series (from
                      load_pc_amplitude) to draw as a side panel; pass
                      None to omit the panel entirely
    label : short string used in the title, e.g. "2015 JJAS - GPCP"
    vmax  : colorbar half-range override, e.g. from common_hovmoller_scale(),
            so a whole batch of plots can share one colorbar scale instead
            of each auto-scaling to its own 98th percentile. Defaults to
            this plot's own 98th-percentile |anom| when not given.
    pc_xlim : (xmin, xmax) override for the PC-amplitude side panel's
               x-axis, e.g. from common_hovmoller_scale(), so a whole batch
               shares one amplitude scale. Defaults to matplotlib's own
               auto-scaling when not given (or when there's no side panel).
    """
    anom = np.asarray(anom, dtype=float)
    lat = np.asarray(lat, dtype=float)
    dates = pd.DatetimeIndex(dates)
    n = len(dates)
    if n == 0:
        raise ValueError("plot_hovmoller received no data points")
    if anom.shape != (n, len(lat)):
        raise ValueError("anom must have shape (len(dates), len(lat))")

    if vmax is None:
        vmax = np.nanpercentile(np.abs(anom), 98)
    # Date ticks: every single day if there are few enough to stay readable
    # (e.g. a ~1-month forecast run), otherwise every 5th day (e.g. a full
    # JJAS season).
    tick_idx, tick_labels = date_tick_positions(dates)

    r_aligned = None
    if pc_dates is not None and pc_r is not None:
        r_lookup = dict(zip(pc_dates, pc_r))
        r_aligned = np.array([r_lookup.get(d, np.nan) for d in dates])
        show_panel = not np.all(np.isnan(r_aligned))
    else:
        show_panel = False

    if show_panel:
        fig = plt.figure(figsize=(8.5, 9.5))
        gs = fig.add_gridspec(1, 2, width_ratios=[5, 1.1], wspace=0.08)
        ax = fig.add_subplot(gs[0, 0])
        ax_pc = fig.add_subplot(gs[0, 1], sharey=ax)
    else:
        fig, ax = plt.subplots(figsize=(7, 9.5))
        ax_pc = None

    # Explicit level boundaries, not an integer level *count* + vmin/vmax:
    # when `levels` is an int, matplotlib's contourf auto-locates boundaries
    # from this plot's own data range and vmin/vmax end up with no effect
    # on where those boundaries actually land -- so an integer count would
    # silently defeat the entire point of a shared vmax (every plot would
    # still auto-scale its own colors/colorbar regardless of what vmax we
    # computed). Spelling out the boundaries directly is what actually
    # makes vmax -- shared or this plot's own 98th percentile -- take
    # effect.
    cf = ax.contourf(lat, np.arange(n), anom, levels=np.linspace(-vmax, vmax, 21),
                      cmap="BrBG", extend="both")
    ax.contour(lat, np.arange(n), anom, levels=[-10, -5, 5, 10],
               colors="black", linewidths=0.4, alpha=0.7)
    ax.invert_yaxis()
    ax.set_yticks(tick_idx)
    ax.set_yticklabels(tick_labels, fontsize=8)
    ax.set_xlabel("Latitude")
    ax.set_ylabel("Date")
    if label:
        ax.set_title(f"{label} Precip Anomaly Hovmoller", fontsize=11, fontweight="bold")

    if show_panel:
        ax_pc.barh(np.arange(n), r_aligned, height=1.0, color="#555555", linewidth=0)
        ax_pc.set_xlabel("PC amp.", fontsize=8)
        ax_pc.tick_params(labelleft=False, labelsize=8)
        ax_pc.invert_yaxis()
        if pc_xlim is not None:
            ax_pc.set_xlim(*pc_xlim)
        for spine in ["top", "right"]:
            ax_pc.spines[spine].set_visible(False)
        cbar = fig.colorbar(cf, ax=[ax, ax_pc], fraction=0.045, pad=0.02)
    else:
        cbar = fig.colorbar(cf, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Precip anomaly (mm/day)")

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved Hovmoller diagram to %s", output_path)
        return output_path

    return fig


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot MISO precip-anomaly Hovmoller diagrams (latitude x date, with optional PC-amplitude side panel)."
    )
    parser.add_argument(
        "--source", default="gpcp",
        help="Data source name, matching data/cache/<source>/ and data/indices/climatology_<source>.nc (default: gpcp).",
    )
    parser.add_argument(
        "--year", type=int, nargs="+", default=None,
        help="One or more years to plot. Defaults to every cached year found for this source.",
    )
    parser.add_argument(
        "--season-start", default=SEASON_START,
        help=f"Season start as MM-DD (default: {SEASON_START}).",
    )
    parser.add_argument(
        "--season-end", default=SEASON_END,
        help=f"Season end as MM-DD (default: {SEASON_END}).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="Directory to save the generated PNG(s).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    source = args.source

    years = args.year or available_years(source)
    if not years:
        logger.warning("No cached years found for source %s -- nothing to plot", source)
        return
    logger.info("Plotting %d year(s) for source %s: %s", len(years), source, years)

    # First pass: load every year's data up front (rather than plotting as
    # we go) so common_hovmoller_scale() can see the whole batch and hand
    # back one shared vmax/pc_xlim -- making every year's colorbar and PC
    # amplitude axis directly comparable instead of each auto-scaling to
    # its own data.
    jobs = []
    for year in years:
        cpath = cache_path(source, year)
        if not cpath.exists():
            logger.warning("No cached file for %s %s (%s) -- skipping", source, year, cpath)
            continue

        anom, lat, dates = load_season_anomaly(year, source, args.season_start, args.season_end)
        if len(dates) == 0:
            logger.warning("No data in season window for %s %s -- skipping", source, year)
            continue

        pc_dates, pc_r = load_pc_amplitude(year, source)
        jobs.append((year, anom, lat, dates, pc_dates, pc_r))

    if not jobs:
        logger.warning("No plottable years for source %s -- nothing to plot", source)
        return

    vmax, pc_xlim = common_hovmoller_scale(
        (job[1] for job in jobs),
        pc_rs=(job[5] for job in jobs),
    )
    logger.info("Shared scale across %d year(s) for %s: vmax=%.3f, pc_xlim=%s",
                len(jobs), source, vmax, pc_xlim)

    # Second pass: render every year with that shared scale.
    for year, anom, lat, dates, pc_dates, pc_r in jobs:
        out_path = args.output_dir / f"hovmoller_{source}_{year}.png"
        plot_hovmoller(
            anom, lat, dates, pc_dates=pc_dates, pc_r=pc_r,
            label=f"{year} JJAS - {source.upper()}",
            output_path=out_path,
            vmax=vmax, pc_xlim=pc_xlim,
        )


if __name__ == "__main__":
    main()
