import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parents[1].resolve()
sys.path.insert(0, str(REPO_ROOT))

import argparse
import gc
import logging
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
#   lat_name / lon_name : coordinate names inside the raw files. Check these if a
#                  run fails with a "not found" error.
SOURCE_CONFIG = {
    "GPCP": {
        "default_dir": REPO_ROOT / "data" / "raw" / "gpcp_raw",
        "var_name": "precip",
        "file_pattern": "gpcp_v01r03_daily_d*.nc",
        "lat_name": "lat",
        "lon_name": "lon",
    },
    "IMERG": {
        "default_dir": REPO_ROOT / "data" / "raw" / "imerg_raw",
        "var_name": "precipitation",
        "file_pattern": "3B-DAY.MS.MRG.3IMERG.*.nc4",
        "lat_name": "lat",
        "lon_name": "lon",
    },
}

# Crop applied to each file as it is read: the study box plus 4 degrees on each side.
# Keeps memory low (IMERG is ~230 GB if loaded whole) and keeps regridding correct at the edges.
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
    return parser.parse_args()


def load_raw_data(source: str, input_path: Path) -> xr.Dataset:
    """
    Finds the daily files for the source, crops each file to the study region as it is
    opened (in parallel), and combines them along 'time'.
    """
    input_path = Path(input_path)
    cfg = SOURCE_CONFIG[source]

    if not input_path.exists():
        logging.error("Input directory does not exist: %s", input_path)
        raise FileNotFoundError(f"Input directory not found: {input_path}")

    pattern = cfg["file_pattern"]
    nc_files = sorted(p for p in input_path.rglob(pattern) if p.is_file())

    if not nc_files:
        logging.error("No files matching '%s' found under: %s", pattern, input_path)
        raise FileNotFoundError(f"No files matching '{pattern}' found in {input_path}")

    logging.info("Found %d %s daily files under %s.", len(nc_files), source, input_path)

    var = cfg["var_name"]
    lat_name, lon_name = cfg["lat_name"], cfg["lon_name"]

    def crop(ds):
        # Keep only the variable, cropped to the study region plus margin.
        ds = ds[[var]].sel({lat_name: slice(*CROP_LAT), lon_name: slice(*CROP_LON)})
        # Standardise coordinate names so the rest of the script works for both sources.
        rename = {}
        if lat_name != "lat":
            rename[lat_name] = "lat"
        if lon_name != "lon":
            rename[lon_name] = "lon"
        return ds.rename(rename) if rename else ds

    logging.info("Opening %s files in parallel, cropped to lat %s, lon %s...",
                 source, CROP_LAT, CROP_LON)
    combined_ds = xr.open_mfdataset(
        nc_files,
        combine="by_coords",
        preprocess=crop,
        parallel=True,
    ).sortby("time")

    logging.info("Successfully loaded %s dataset with shape: %s", source, dict(combined_ds.sizes))
    return combined_ds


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
    data = ds[variable].values                     # (N, lat, lon)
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
    Season: 17 May through 30 September of every year.
    """
    start = pd.to_datetime(start_date, format="%Y%m%d")
    end = pd.to_datetime(end_date, format="%Y%m%d")
    ds = ds.sel(time=slice(start, end))

    ds = ds.sel(latitude=slice(lat_range[0], lat_range[1]),
                longitude=slice(lon_range[0], lon_range[1]))

    month_day = ds["time.month"] * 100 + ds["time.day"]
    ds = ds.sel(time=(month_day >= 517) & (month_day <= 930))
    return ds


def build_lag_matrix_seasonal(precip_longitudinal_mean, lag, season_len=122):
    """
    precip_longitudinal_mean : (time, space), time already whole seasons of season_len days.
    lag : number of lagged days (0..lag are stacked).
    Returns (space * (lag + 1), n_seasons * (season_len - lag)).
    """
    n_time, n_space = precip_longitudinal_mean.shape
    n_seasons = n_time // season_len
    ncol = season_len - lag

    x = np.full((n_space * (lag + 1), n_seasons, ncol), np.nan,
                dtype=precip_longitudinal_mean.dtype)

    for lag_day in range(lag + 1):
        for season in range(n_seasons):
            start = season * season_len + lag_day
            x[lag_day * n_space:(lag_day + 1) * n_space, season, :] = \
                precip_longitudinal_mean[start:start + ncol].T

    return x.reshape(x.shape[0], -1)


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


def compute_principle_components(eof, x_anomaly):
    pc = eof @ x_anomaly
    return pc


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


def main():
    args = parse_args()
    source = args.source
    var = SOURCE_CONFIG[source]["var_name"]

    input_path = (args.input_dir.resolve() if args.input_dir
                  else SOURCE_CONFIG[source]["default_dir"])

    logging.info("Selected dataset source: %s", source)
    logging.info("Using input directory: %s", input_path)
    logging.info("Starting MISO1&2 creation process...")

    ds = load_raw_data(source, input_path)
    logging.info("Raw data loaded for %s, dataset shape: %s. Regridding to 1.5-degree grid...",
                 source, dict(ds.sizes))

    ds = regrid_remapcon(ds, GRID_FILE)
    ds = ds.rename({"lat": "latitude", "lon": "longitude"})
    logging.info("Data regridded for %s, dataset shape: %s. Computing climatology...",
                 source, dict(ds.sizes))

    smooth_climatology_ds = get_fft(create_climatology(ds, 2001, 2024), var, 3)
    logging.info("Smooth climatology created for %s, dataset shape: %s. Generating daily anomalies...",
                 source, dict(smooth_climatology_ds.sizes))

    anomalies_ds = get_daily_anomalies(ds, smooth_climatology_ds)
    logging.info("Daily anomalies created for %s, dataset shape: %s. Filtering...",
                 source, dict(anomalies_ds.sizes))

    # 1.5-degree cell centers inside the study box
    anomalies_ds = filter_ds(anomalies_ds, start_date="20010101", end_date="20241231",
                             lat_range=[-12.5, 30.5], lon_range=[60.5, 95.5])
    anomalies_ds = anomalies_ds.fillna(0)
    logging.info("Filtered dataset for %s, dataset shape: %s. Calculating longitudinal mean...",
                 source, dict(anomalies_ds.sizes))

    precip_longitudinal_mean = np.nanmean(anomalies_ds[var].values, axis=-1)
    logging.info("Longitudinal mean for %s, shape: %s. Building lag matrix...",
                 source, precip_longitudinal_mean.shape)

    lag_matrix = build_lag_matrix_seasonal(precip_longitudinal_mean, 15, season_len=137)
    logging.info("Lag matrix built for %s, shape: %s. Creating covariance matrix...",
                 source, lag_matrix.shape)

    covariance_matrix, column_mean = compute_covariance_matrix(lag_matrix)
    logging.info("Covariance matrix created for %s, shape: %s. Computing EOFs...",
                 source, covariance_matrix.shape)

    eof, pvar, egn_values = compute_eof(covariance_matrix)
    logging.info("EOFs computed for %s, EOF shape: %s, explained variance: %s",
                 source, eof.shape, np.sum(pvar))

    eof[0] = eof[0] * -1
    x_anomaly = lag_matrix - column_mean
    pc = compute_principle_components(eof, x_anomaly)

    out_dir = REPO_ROOT / "data" / "indices"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"miso_{source.lower()}.npy"
    np.save(out_file, eof)
    logging.info("MISO indices computed and saved for %s at %s", source, out_file)

    lat = anomalies_ds["latitude"].values
    fig2, axes2 = plot_fig2(eof, lat, len(lat), 16)
    fig_file = out_dir / f"fig2_eeof_{source.lower()}.png"
    fig2.savefig(fig_file, dpi=150)
    logging.info("Figure saved for %s at %s", source, fig_file)

    ds.close()
    smooth_climatology_ds.close()
    del ds, smooth_climatology_ds
    gc.collect()


if __name__ == "__main__":
    main()