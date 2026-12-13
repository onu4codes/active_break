import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parents[1].resolve()
sys.path.insert(0, str(REPO_ROOT))

import argparse
import gc
import logging
import re
import shutil
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")  # headless-safe: save figures without needing a display
import matplotlib.pyplot as plt

from utils import regrid_remapcon

LOG_FILE = REPO_ROOT / "logs" / "miso_indices.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout),
    ],
)

# Per-source settings.
#   file_pattern : selects only the daily files, so derived files
#                  (e.g. gpcp_combined.nc) sitting next to the year folders are ignored.
#   year_regex   : extracts the year from each file name.
#   eof_signs    : sign applied once to each EOF mode (mode 1, mode 2) so the
#                  patterns match the convention for that source.
SOURCE_CONFIG = {
    "GPCP": {
        "default_dir": REPO_ROOT / "data" / "raw" / "gpcp_raw",
        "var_name": "precip",
        "file_pattern": "gpcp_v01r03_daily_d*.nc",
        "year_regex": r"_d(\d{4})\d{4}_",
        "eof_signs": (1, -1),    # flip the first mode only
    },
    "IMERG": {
        "default_dir": REPO_ROOT / "data" / "raw" / "imerg_raw",
        "var_name": "precipitation",
        "file_pattern": "3B-DAY.MS.MRG.3IMERG.*.nc4",
        "year_regex": r"3IMERG\.(\d{4})\d{4}-",
        "eof_signs": (-1, 1),
    },
}

# Names the coordinates may have in the raw files. The first one found is used.
LAT_CANDIDATES = ("lat", "latitude")
LON_CANDIDATES = ("lon", "longitude")

# Years the analysis uses
START_YEAR = 2001
END_YEAR = 2024

# Season: 1 June to 15 October = 137 days. The PC season is 1 June to 30 September
# (122 days). Each PC date d uses day d and the LAG days *after* it (forward lag), so
# the 1-15 Oct lead-out is the lookahead window for 16-30 Sep's PCs, and every one of the
# 122 June-Sep days gets a PC computed entirely within its own year's season -- no day is
# dropped, and no window reaches into the next year's data.
SEASON_LEN = 137      # 1 June - 15 Oct
LAG = 15
PC_START = 0          # index of 1 June within the 1 June - 15 Oct season
PC_LEN = SEASON_LEN - LAG   # 122 days, 1 June - 30 Sep
NEOF = 2

# Crop applied to each file as it is read: the study box plus 4 degrees on each side.
CROP_LAT = (-16, 34)
CROP_LON = (56, 100)

GRID_FILE = REPO_ROOT / "config" / "cdo_grid_config" / "grid_1p5.txt"


def parse_args():
    parser = argparse.ArgumentParser(description="Create MISO indices miso1 and miso2.")
    parser.add_argument(
        "--from",
        dest="source",
        required=True,
        choices=list(SOURCE_CONFIG.keys()),
        type=str.upper,
        help="Dataset source: GPCP or IMERG.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Path to the raw data for the chosen source. "
             "Defaults to data/raw/gpcp_raw (GPCP) or data/raw/imerg_raw (IMERG).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Ignore and delete the yearly cache, then reprocess every year.",
    )
    parser.add_argument(
        "--plot-years",
        nargs="+",
        type=int,
        default=None,
        help="Years to show in the PC plot, e.g. --plot-years 2005 2010 2015. Default: every year.",
    )
    return parser.parse_args()


def find_coord(ds: xr.Dataset, candidates: tuple, label: str) -> str:
    """Returns the first candidate name that exists as a coordinate or dimension in ds."""
    for name in candidates:
        if name in ds.coords or name in ds.dims:
            return name
    raise KeyError(
        f"No {label} coordinate found. Looked for {list(candidates)}; "
        f"the file has coordinates {list(ds.coords)}."
    )


def find_files_by_year(source: str, input_path: Path) -> dict:
    """Returns {year: [files]} for the analysis period, using the file names."""
    input_path = Path(input_path)
    if not input_path.exists():
        logging.error("Input directory does not exist: %s", input_path)
        raise FileNotFoundError(f"Input directory not found: {input_path}")

    cfg = SOURCE_CONFIG[source]
    files = sorted(p for p in input_path.rglob(cfg["file_pattern"]) if p.is_file())
    if not files:
        logging.error("No files matching '%s' found under: %s", cfg["file_pattern"], input_path)
        raise FileNotFoundError(f"No files matching '{cfg['file_pattern']}' found in {input_path}")

    by_year = {}
    for f in files:
        match = re.search(cfg["year_regex"], f.name)
        if not match:
            logging.warning("Could not read a year from file name, skipping: %s", f.name)
            continue
        year = int(match.group(1))
        if START_YEAR <= year <= END_YEAR:
            by_year.setdefault(year, []).append(f)

    logging.info("Found %d %s daily files across %d years (%d-%d).",
                 sum(len(v) for v in by_year.values()), source, len(by_year),
                 START_YEAR, END_YEAR)
    return dict(sorted(by_year.items()))


def load_year(source: str, files: list) -> xr.Dataset:
    """Opens one year's daily files, crops each to the study region, and loads them into memory."""
    var = SOURCE_CONFIG[source]["var_name"]

    def crop(ds):
        if var not in ds.data_vars:
            raise KeyError(
                f"Variable '{var}' not found in {source} file. "
                f"Available variables: {list(ds.data_vars)}."
            )

        lat_name = find_coord(ds, LAT_CANDIDATES, "latitude")
        lon_name = find_coord(ds, LON_CANDIDATES, "longitude")

        # Keep only the variable, sorted so the crop works whichever way latitude is stored.
        ds = ds[[var]].sortby(lat_name).sortby(lon_name)
        ds = ds.sel({lat_name: slice(*CROP_LAT), lon_name: slice(*CROP_LON)})

        rename = {}
        if lat_name != "lat":
            rename[lat_name] = "lat"
        if lon_name != "lon":
            rename[lon_name] = "lon"
        return ds.rename(rename) if rename else ds

    ds = xr.open_mfdataset(
        files,
        combine="nested",
        concat_dim="time",
        preprocess=crop,
        parallel=True,
        data_vars="minimal",
        coords="minimal",
        compat="override",
    ).sortby("time")

    # Read the year into memory now, so the file reads happen here and nowhere else.
    return ds.load()


def build_regridded_year(source: str, year: int, files: list, cache_dir: Path, index: int, total: int) -> Path:
    """Regrids one year and saves it to the cache. Skips years already cached."""
    cache_file = cache_dir / f"{year}.nc"

    if cache_file.exists():
        logging.info("[%d/%d] Year %d already cached, skipping.", index, total, year)
        return cache_file

    logging.info("[%d/%d] Processing year %d (%d files): loading and cropping...",
                 index, total, year, len(files))
    ds = load_year(source, files)

    logging.info("[%d/%d] Year %d loaded, shape %s. Regridding to 1.5-degree grid...",
                 index, total, year, dict(ds.sizes))
    ds = regrid_remapcon(ds, GRID_FILE)
    ds = ds.rename({"lat": "latitude", "lon": "longitude"})

    # Write under a temporary name first, so an interrupted run never leaves a
    # half-written file that looks finished.
    tmp_file = cache_dir / f"{year}.tmp.nc"
    ds.to_netcdf(tmp_file)
    tmp_file.rename(cache_file)

    logging.info("[%d/%d] Finished year %d, saved to %s", index, total, year, cache_file)
    ds.close()
    del ds
    gc.collect()
    return cache_file


def load_all_regridded(cache_files: list) -> xr.Dataset:
    """Joins the small regridded yearly files along time, with a fixed dimension order."""
    logging.info("Joining %d regridded years along 'time'...", len(cache_files))
    combined = xr.open_mfdataset(
        cache_files,
        combine="nested",
        concat_dim="time",
        data_vars="minimal",
        coords="minimal",
        compat="override",
    ).sortby("time")
    combined = combined.transpose("time", "latitude", "longitude", ...).load()
    logging.info("Combined regridded dataset shape: %s", dict(combined.sizes))
    return combined


def create_climatology(ds, start_year=None, end_year=None):
    """
    Computes the daily climatology (365-day, excluding Feb 29) of a dataset,
    optionally restricted to a base period. Indexed by 'dayofyear' ('MM-DD').
    """
    if start_year is not None or end_year is not None:
        start_str = f"{start_year}-01-01" if start_year is not None else None
        end_str = f"{end_year}-12-31" if end_year is not None else None
        logging.info("Subsetting dataset for climatology period: %s to %s",
                     start_str or "start", end_str or "end")
        ds = ds.sel(time=slice(start_str, end_str))

    if ds.sizes.get("time", 0) == 0:
        raise ValueError(f"No data found in dataset for year range {start_year} to {end_year}.")

    # Drop Feb 29 to keep a consistent 365-day calendar
    ds = ds.sel(time=~((ds.time.dt.month == 2) & (ds.time.dt.day == 29)))

    climatology = ds.groupby(ds.time.dt.strftime("%m-%d")).mean(dim="time")
    climatology = climatology.rename({"strftime": "dayofyear"})
    return climatology


def get_fft(ds, variable, n_harmonics):
    """Smooth the daily climatology with the first n_harmonics Fourier terms."""
    N = ds["dayofyear"].size
    data = ds[variable].transpose("dayofyear", "latitude", "longitude").values  # (N, lat, lon)
    t = np.arange(1, N + 1)
    k = np.arange(1, n_harmonics + 1)

    angle = 2 * np.pi * np.outer(t, k) / N         # (N, n_harmonics)
    cos_tk = np.cos(angle)
    sin_tk = np.sin(angle)

    a_0 = data.mean(axis=0)                        # (lat, lon)
    flat = data.reshape(N, -1)                     # (N, lat*lon)
    a_k = (2 / N) * (cos_tk.T @ flat)
    b_k = (2 / N) * (sin_tk.T @ flat)

    recon = a_0.reshape(1, -1) + cos_tk @ a_k + sin_tk @ b_k
    recon = recon.reshape(N, data.shape[1], data.shape[2])

    fft_da = xr.DataArray(
        recon,
        dims=["dayofyear", "latitude", "longitude"],
        coords={
            "dayofyear": ds["dayofyear"],
            "latitude": ds["latitude"],
            "longitude": ds["longitude"],
        },
        name=variable,
    )
    return fft_da.to_dataset()


def get_daily_anomalies(ds, climatology):
    """Accepts a dataset and its climatology ('MM-DD' strings) and returns daily anomalies."""
    ds = ds.sel(time=~((ds.time.dt.month == 2) & (ds.time.dt.day == 29)))
    dayofyear = ds.time.dt.strftime("%m-%d").rename("dayofyear")
    return ds.groupby(dayofyear) - climatology


def filter_ds(ds, start_date, end_date, lat_range, lon_range):
    """
    Filter by time range, then lat/lon box, then season.
    start_date, end_date : strings in YYYYMMDD format
    lat_range, lon_range : [min, max]
    Season: 1 June through 15 October of every year.
    """
    start = pd.to_datetime(start_date, format="%Y%m%d")
    end = pd.to_datetime(end_date, format="%Y%m%d")
    ds = ds.sel(time=slice(start, end))

    ds = ds.sel(latitude=slice(lat_range[0], lat_range[1]),
                longitude=slice(lon_range[0], lon_range[1]))

    month_day = ds["time.month"] * 100 + ds["time.day"]
    ds = ds.sel(time=(month_day >= 601) & (month_day <= 1015))
    return ds


def build_lag_matrix_forward(precip, years, lag, pc_start, pc_len, season_len):
    """
    precip : (time, space), whole 1 June - 15 Oct seasons of season_len days, one per year.
    For each day d in 1 June - 30 Sep (pc_len days) of each season, builds a forward lag
    window: block k holds precipitation on day d + k, so block 0 always holds day d itself,
    and block `lag` holds day d + lag. Because season_len already includes the lag-length
    lead-out after 30 Sep (1-15 Oct), every one of the pc_len days gets a full window
    entirely within its own season -- no day is dropped, and no window reaches into a
    neighboring year's data.
    Returns:
        x     : (space * (lag + 1), n_seasons * pc_len)
        dates : DatetimeIndex, one date per column (the PC date d)
    """
    n_time, n_space = precip.shape
    n_seasons = n_time // season_len
    if n_seasons != len(years):
        raise ValueError(f"{n_seasons} seasons in the data but {len(years)} years given.")

    n_dates = n_seasons * pc_len
    x = np.empty((n_space * (lag + 1), n_dates), dtype=precip.dtype)

    col = 0
    for s in range(n_seasons):
        season = precip[s * season_len:(s + 1) * season_len]      # (season_len, space)
        for d in range(pc_start, pc_start + pc_len):                # d: index of 1 June .. 30 Sep
            window = season[d:d + lag + 1]                          # (lag + 1, space), day d first
            x[:, col] = window.reshape(-1)
            col += 1

    dates = pd.DatetimeIndex(
        np.concatenate([pd.date_range(f"{yr}-06-01", periods=pc_len).values for yr in years])
    )
    return x, dates


def compute_covariance_matrix(x, ddof=1):
    x_mean = np.nanmean(x, axis=1, keepdims=True)
    x_centered = x - x_mean
    cov_matrix = (x_centered @ x_centered.T) / (x.shape[1] - ddof)
    return cov_matrix, x_mean


def compute_eof(cov, neof=2):
    egn_values, egn_vecs = np.linalg.eigh(cov)
    order = np.argsort(egn_values)[::-1]
    egn_values = egn_values[order]
    egn_vecs = egn_vecs[:, order]
    eof = egn_vecs[:, :neof].T                     # shape (neof, n)
    pcvar = 100 * egn_values / np.sum(egn_values)
    return eof, pcvar[:neof], egn_values


def reshape_eof_by_lag(eof, nlat, NL):
    """Reshapes (neof, nlat*NL) -> (neof, NL, nlat)."""
    neof = eof.shape[0]
    return eof.reshape(neof, NL, nlat)


def plot_fig2(eof, lat, nlat, NL, lags_to_show=None, mode_signs=(1, 1)):
    """Latitude on x-axis, amplitude on y-axis -- matches paper's Fig. 2 layout."""
    ceof = reshape_eof_by_lag(eof, nlat, NL)  # (2, NL, nlat)

    if lags_to_show is None:
        lags_to_show = np.linspace(0, NL - 1, 8, dtype=int)

    panel_labels = list("abcdefgh")

    fig, axes = plt.subplots(4, 2, figsize=(10, 12), sharex=True, sharey=True)
    axes = axes.flatten()

    for i, lag in enumerate(lags_to_show):
        ax = axes[i]
        eof1 = mode_signs[0] * ceof[0, lag, :]
        eof2 = mode_signs[1] * ceof[1, lag, :]

        ax.plot(lat, eof1, color="red", label="EEOF1", linewidth=1.5)
        ax.plot(lat, eof2, color="blue", label="EEOF2", linewidth=1.5)
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")

        ax.set_title(f"({panel_labels[i]}) lag {lag}", loc="left", fontsize=10)
        ax.set_ylabel("Amplitude (arbitrary)")
        if i >= 6:
            ax.set_xlabel("Latitude")

    axes[0].legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    return fig, axes


def plot_fig3(pc, dates, years=None, title=""):
    """
    Recreates Fig. 3: PC1 (solid blue) and PC2 (dotted red), each normalized
    by its own standard deviation. Only window end dates from 1 Jun to 30 Sep
    are plotted, seasons back to back, with one tick per year.

    pc    : (2, ncol) PCs
    dates : DatetimeIndex of window end dates, length ncol
    years : list of years to plot, e.g. [2005, 2010]. None plots every year.
    """
    pc1 = pc[0] / pc[0].std()
    pc2 = pc[1] / pc[1].std()

    dates = pd.DatetimeIndex(dates)
    yrs = dates.year.values

    md = dates.month * 100 + dates.day                       # 601 = 1 Jun, 930 = 30 Sep
    mask = (md >= 601) & (md <= 930)
    if years is not None:
        mask &= np.isin(yrs, years)
    if not mask.any():
        raise ValueError(f"None of the requested years {years} are in the PC data.")

    pc1_sel = pc1[mask]
    pc2_sel = pc2[mask]
    years_sel = yrs[mask]

    x = np.arange(mask.sum())

    tick_pos, tick_lab = [], []
    for yr in np.unique(years_sel):
        first = np.where(years_sel == yr)[0][0]
        tick_pos.append(x[first])
        tick_lab.append(str(yr))

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(x, pc1_sel, color='blue', linestyle='-', linewidth=1.2, label='PC1 (normalized)')
    ax.plot(x, pc2_sel, color='red', linestyle=':', linewidth=1.5, label='PC2 (normalized)')
    ax.axhline(0, color='gray', linewidth=0.5, linestyle=':')

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lab)
    ax.set_xlim(x[0], x[-1])
    if title:
        ax.set_title(title)
    ax.set_ylabel("Normalized amplitude")
    ax.set_xlabel("Year")
    ax.legend(loc='upper right', fontsize=9)
    plt.tight_layout()
    return fig, ax


def main():
    args = parse_args()
    source = args.source
    cfg = SOURCE_CONFIG[source]
    var = cfg["var_name"]

    input_path = (args.input_dir.resolve() if args.input_dir
                  else cfg["default_dir"])
    cache_dir = REPO_ROOT / "data" / "cache" / source.lower()

    if args.rebuild and cache_dir.exists():
        logging.info("--rebuild given: deleting cache at %s", cache_dir)
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    out_dir = REPO_ROOT / "data" / "indices"
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Selected dataset source: %s", source)
    logging.info("Using input directory: %s", input_path)
    logging.info("Starting MISO1&2 creation process...")

    # If every year is already cached, skip the slow raw-file search on the network disk.
    expected_years = range(START_YEAR, END_YEAR + 1)
    if all((cache_dir / f"{y}.nc").exists() for y in expected_years):
        logging.info("All %d years found in cache, skipping raw file search.", len(expected_years))
        files_by_year = {y: [] for y in expected_years}
    else:
        files_by_year = find_files_by_year(source, input_path)
    total = len(files_by_year)

    cache_files = []
    for index, (year, files) in enumerate(files_by_year.items(), start=1):
        cache_files.append(
            build_regridded_year(source, year, files, cache_dir, index, total)
        )

    logging.info("All %d years are regridded. Building the combined dataset...", total)
    ds = load_all_regridded(cache_files)

    smooth_climatology_ds = get_fft(create_climatology(ds, START_YEAR, END_YEAR), var, 3)
    logging.info("Smooth climatology created for %s, dataset shape: %s. Generating daily anomalies...",
                 source, dict(smooth_climatology_ds.sizes))

    # Save the smoothed climatology so an operational/forecast pipeline can compute
    # anomalies against the exact same reference used here, without re-running the
    # full observational regrid + climatology build.
    smooth_climatology_ds.attrs.update({
        "source": source,
        "variable": var,
        "n_harmonics": 3,
        "base_period": f"{START_YEAR}-{END_YEAR}",
        "description": "Smoothed (3-harmonic) day-of-year climatology used to compute daily "
                       "anomalies for the MISO EOF calculation. 'dayofyear' is an 'MM-DD' "
                       "string; Feb 29 is excluded. Grid matches config/cdo_grid_config/"
                       "grid_1p5.txt.",
    })
    climatology_file = out_dir / f"climatology_{source.lower()}.nc"
    smooth_climatology_ds.to_netcdf(climatology_file)
    logging.info("Smoothed climatology saved for %s at %s, shape %s",
                 source, climatology_file, dict(smooth_climatology_ds.sizes))

    anomalies_ds = get_daily_anomalies(ds, smooth_climatology_ds)
    logging.info("Daily anomalies created for %s, dataset shape: %s. Filtering...",
                 source, dict(anomalies_ds.sizes))

    # 1.5-degree cell centers inside the study box
    anomalies_ds = filter_ds(anomalies_ds, start_date=f"{START_YEAR}0101", end_date=f"{END_YEAR}1231",
                             lat_range=[-12.5, 30.5], lon_range=[60.5, 95.5])
    anomalies_ds = anomalies_ds.fillna(0)
    logging.info("Filtered dataset for %s, dataset shape: %s. Calculating longitudinal mean...",
                 source, dict(anomalies_ds.sizes))

    # Average over longitude (by name), leaving (time, latitude)
    precip_longitudinal_mean = anomalies_ds[var].mean(dim="longitude").values
    n_time = precip_longitudinal_mean.shape[0]
    if n_time % SEASON_LEN != 0:
        raise ValueError(
            f"Filtered time has {n_time} days, which is not a whole number of "
            f"{SEASON_LEN}-day seasons. Check for missing days in the input."
        )
    logging.info("Longitudinal mean for %s, shape: %s. Building lag matrix...",
                 source, precip_longitudinal_mean.shape)

    season_years = list(files_by_year.keys())
    lag_matrix, pc_dates = build_lag_matrix_forward(
        precip_longitudinal_mean, season_years, LAG, PC_START, PC_LEN, SEASON_LEN
    )
    logging.info("Lag matrix built for %s, shape: %s. Creating covariance matrix...",
                 source, lag_matrix.shape)

    covariance_matrix, column_mean = compute_covariance_matrix(lag_matrix)
    logging.info("Covariance matrix created for %s, shape: %s. Computing EOFs...",
                 source, covariance_matrix.shape)

    eof, pvar, egn_values = compute_eof(covariance_matrix, neof=NEOF)
    logging.info("EOFs computed for %s, EOF shape: %s, explained variance: %s",
                 source, eof.shape, np.sum(pvar))

    # Apply the source-specific flip from SOURCE_CONFIG to the eigh output, once.
    signs = np.array(cfg["eof_signs"], dtype=eof.dtype)[:, None]
    eof = eof * signs
    logging.info("EOF signs applied for %s: %s", source, cfg["eof_signs"])

    out_file = out_dir / f"miso_{source.lower()}.npy"
    np.save(out_file, eof)
    logging.info("EOF patterns saved for %s at %s", source, out_file)

    # Save column_mean too (shape (n_space*(lag+1), 1)) -- it's needed to
    # correctly center any future lag vector (e.g. from a forecast run)
    # before projecting it onto `eof`, exactly as done two lines below for
    # the training data itself. Previously this was only ever held in
    # memory here and recomputed from scratch for the training set; nothing
    # let it be reused operationally without rereading this script's
    # internals.
    column_mean_file = out_dir / f"column_mean_{source.lower()}.npy"
    np.save(column_mean_file, column_mean)
    logging.info("Column mean saved for %s at %s", source, column_mean_file)

    # Principal components: project each PC date's window onto the EOFs.
    x_anomaly = lag_matrix - column_mean
    pcs = eof @ x_anomaly                                # (NEOF, n_dates)

    # Normalize each PC by its standard deviation over all years.
    pc_std = pcs.std(axis=1)                              # (NEOF,)
    pcs_norm = pcs / pc_std[:, None]
    logging.info("PC standard deviations for %s: %s", source, pc_std)

    pc_std_file = out_dir / f"pc_std_{source.lower()}.npy"
    np.save(pc_std_file, pc_std)
    logging.info("PC standard deviations saved for %s at %s", source, pc_std_file)

    pc_ds = xr.Dataset(
        {
            "pc1": ("time", pcs_norm[0]),
            "pc2": ("time", pcs_norm[1]),
        },
        coords={"time": pc_dates},
        attrs={
            "source": source,
            "description": "MISO principal components, normalized by their standard deviation "
                           f"over {START_YEAR}-{END_YEAR}. Dates are 1 June to 30 September; "
                           f"each PC uses the date and the {LAG} days after it (forward lags).",
        },
    )
    pc_ds["pc1"].attrs["long_name"] = "first principal component (normalized)"
    pc_ds["pc2"].attrs["long_name"] = "second principal component (normalized)"

    pc_file = out_dir / f"pcs_{source.lower()}.nc"
    pc_ds.to_netcdf(pc_file)
    logging.info("Normalized PCs saved for %s at %s, shape %s", source, pc_file, dict(pc_ds.sizes))

    # PC plot (Fig. 3 style). Use --plot-years to choose the years.
    if args.plot_years:
        pc_ts_file = out_dir / f"pc_timeseries_{source.lower()}_selected.png"
    else:
        pc_ts_file = out_dir / f"pc_timeseries_{source.lower()}.png"
    fig3, ax3 = plot_fig3(pcs_norm, pc_dates, years=args.plot_years,
                          title=f"MISO principal components, {source}")
    fig3.savefig(pc_ts_file, dpi=150)
    plt.close(fig3)
    logging.info("PC time series figure saved for %s at %s", source, pc_ts_file)

    # EEOF pattern figure (always saved).
    lat = anomalies_ds["latitude"].values
    fig2, axes2 = plot_fig2(eof, lat, len(lat), LAG + 1)
    fig_file = out_dir / f"fig2_eeof_{source.lower()}.png"
    fig2.savefig(fig_file, dpi=150)
    plt.close(fig2)
    logging.info("EEOF figure saved for %s at %s", source, fig_file)

    ds.close()
    smooth_climatology_ds.close()
    del ds, smooth_climatology_ds
    gc.collect()


if __name__ == "__main__":
    main()