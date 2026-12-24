"""
Central registry of on-disk locations shared by the training script
(create_miso_indices.py), the two diagnostic plotting scripts
(utils/hovmoller.py, utils/phase_diagram.py), and the operational forecast
pipeline. Each of those used to build its own `REPO_ROOT / "data" / ...`
strings for the same handful of files (the climatology, the saved EOF
basis, the PC time series, the per-year regrid cache); collecting them
here means there is exactly one place that knows the on-disk layout, and
a renamed or relocated file only has to change once.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).parents[1].resolve()

DATA_DIR = REPO_ROOT / "data"
INDICES_DIR = DATA_DIR / "indices"
CACHE_DIR = DATA_DIR / "cache"
FORECAST_DIR = DATA_DIR / "forecasts"

GRID_FILE = REPO_ROOT / "config" / "cdo_grid_config" / "grid_1p5.txt"

# The two observational sources the EOF basis is (or will be) trained on.
SOURCES = ("GPCP", "IMERG")

# The rainfall variable name each source's raw/cached/climatology files use
# internally (set by SOURCE_CONFIG["var_name"] in create_miso_indices.py and
# carried through, unchanged, into the cache and climatology files it
# writes). GPCP and IMERG differ here ("precip" vs "precipitation"), so any
# code reading one of those files by variable name needs this, not a
# hardcoded "precip".
SOURCE_VAR = {
    "GPCP": "precip",
    "IMERG": "precipitation",
}


def _slug(source: str) -> str:
    source = source.upper()
    if source not in SOURCES:
        raise ValueError(f"Unknown source '{source}', expected one of {SOURCES}.")
    return source.lower()


def source_var(source: str) -> str:
    """The rainfall variable name used inside source's cache/climatology files."""
    source = source.upper()
    if source not in SOURCE_VAR:
        raise ValueError(f"Unknown source '{source}', expected one of {SOURCES}.")
    return SOURCE_VAR[source]


def cache_dir(source: str) -> Path:
    """data/cache/<source>/ -- one regridded {year}.nc file per training year."""
    return CACHE_DIR / _slug(source)


def cache_path(source: str, year: int) -> Path:
    return cache_dir(source) / f"{year}.nc"


def climatology_path(source: str) -> Path:
    return INDICES_DIR / f"climatology_{_slug(source)}.nc"


def miso_eof_path(source: str) -> Path:
    return INDICES_DIR / f"miso_{_slug(source)}.npy"


def column_mean_path(source: str) -> Path:
    return INDICES_DIR / f"column_mean_{_slug(source)}.npy"


def pc_std_path(source: str) -> Path:
    return INDICES_DIR / f"pc_std_{_slug(source)}.npy"


def pcs_path(source: str) -> Path:
    return INDICES_DIR / f"pcs_{_slug(source)}.nc"


def forecast_output_dir(ic_date) -> Path:
    """data/forecasts/<ic_date>/ -- the 8 plots produced for one initial
    condition. `ic_date` may be a date/Timestamp or a string; either way
    it's folded to 'YYYY-MM-DD' so the folder name is stable regardless of
    how the caller is holding the date."""
    ic_date = ic_date.strftime("%Y-%m-%d") if hasattr(ic_date, "strftime") else str(ic_date)
    return FORECAST_DIR / ic_date
