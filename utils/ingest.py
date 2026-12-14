"""
Forecast-file ingestion helpers for the operational pipeline
(scripts/run_forecast_pipeline.py). Kept separate from the geographic
crop/anomaly/EOF machinery in the rest of utils/ because this is the one
part of the pipeline that has to cope with "whatever a given model
happens to call its rainfall variable", rather than a fixed, already-
known file layout.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Common names models/products use for daily rainfall, roughly in order
# of how often we expect to see them. Units are assumed to already be
# mm/day by the time a forecast file reaches this pipeline (left to
# whoever prepares the file) -- this list is purely about the variable
# *name*.
RAIN_CANDIDATES = (
    "precip", "precipitation", "precipitationCal",   # GPCP / IMERG style
    "pr",                                             # CMIP5/CMIP6 CF standard name
    "tp", "tprate",                                   # ECMWF / IFS
    "apcp", "APCP",                                   # NCEP GFS GRIB
    "prate", "PRATE",                                 # NCEP precip rate
    "rr",                                             # e.g. AROME and other European regional models
    "PRECT",                                          # CESM/CAM total precip
)
# Pairs that need to be summed to get total precip, tried if none of the
# single-variable candidates above are present.
RAIN_CANDIDATE_SUMS = (
    ("PRECC", "PRECL"),    # CESM/CAM convective + large-scale
    ("RAINC", "RAINNC"),   # WRF convective + non-convective
)


def find_rain_variable(ds: xr.Dataset, override: str | None = None) -> xr.DataArray:
    """Return the rainfall DataArray from `ds`, trying `override` first (if
    given), then each name in RAIN_CANDIDATES, then each summed pair in
    RAIN_CANDIDATE_SUMS. Raises KeyError listing what was tried and what
    variables the file actually has, if nothing matches.
    """
    if override is not None:
        if override in ds.data_vars:
            return ds[override]
        raise KeyError(f"Requested variable '{override}' not found. Available: {list(ds.data_vars)}.")

    for name in RAIN_CANDIDATES:
        if name in ds.data_vars:
            return ds[name]
    for a, b in RAIN_CANDIDATE_SUMS:
        if a in ds.data_vars and b in ds.data_vars:
            return ds[a] + ds[b]

    raise KeyError(
        f"No rainfall variable found. Tried {list(RAIN_CANDIDATES)} and summed pairs "
        f"{list(RAIN_CANDIDATE_SUMS)}; the file has variables {list(ds.data_vars)}. "
        "Pass --var-name to name it explicitly."
    )


# Names used for an integer lead-day-index dimension, for forecast products
# that split their time information into "which lead day is this" (a plain
# 0, 1, 2, ... index) and a separate scalar reference/IC date that lead
# index 0 corresponds to -- rather than one dimension that already holds a
# real calendar date per lead day. Seen e.g. in Zarr-based forecast products
# with a `day` dimension of ints and a scalar `time` coordinate holding the
# forecast's reference date.
LEAD_INDEX_CANDIDATES = ("day", "lead", "lead_time", "step")

# Names used for the scalar reference/IC date that pairs with a
# LEAD_INDEX_CANDIDATES dimension above.
REFERENCE_TIME_CANDIDATES = ("time", "reftime", "init_time", "forecast_reference_time", "reference_time")


def resolve_time_axis(ds: xr.Dataset, time_candidates, lead_index_candidates, reference_time_candidates):
    """Work out the real per-lead-day calendar dates for a forecast dataset,
    under either of two conventions seen in practice:

    1. A dimension in `time_candidates` that already holds real dates
       (datetime64) for each lead day -- used as-is.
    2. A dimension in `lead_index_candidates` holding a plain integer lead
       offset (0, 1, 2, ...), paired with a *scalar* (non-dimensional)
       coordinate in `reference_time_candidates` holding the single
       reference/IC date that lead index 0 corresponds to. Real per-day
       dates are reconstructed as reference_date + lead_index * 1 day --
       this assumes daily-spaced lead steps, which is what this whole
       pipeline is built around; a sub-daily or irregularly-spaced lead
       dimension would need different handling.

    Returns (dim_name, dates, reference_date):
        dim_name       : whichever dimension holds the lead-day axis (to be
                          renamed to "time" and have `dates` assigned to it)
        dates          : DatetimeIndex, one real calendar date per lead day
        reference_date : the scalar reference/IC date found under
                          convention 2, or None under convention 1 (no
                          separate scalar was involved)

    Raises KeyError, listing what was tried and what the file actually has,
    if neither convention matches.
    """
    # Convention 1: an existing dimension already holding real dates.
    for name in time_candidates:
        if name in ds.dims and name in ds.coords:
            values = ds.coords[name].values
            if np.issubdtype(np.asarray(values).dtype, np.datetime64):
                return name, pd.DatetimeIndex(values), None

    # Convention 2: integer lead-index dimension + scalar reference date.
    for lead_name in lead_index_candidates:
        if lead_name not in ds.dims:
            continue
        lead_values = (
            ds.coords[lead_name].values if lead_name in ds.coords
            else np.arange(ds.sizes[lead_name])
        )
        if not np.issubdtype(np.asarray(lead_values).dtype, np.integer):
            continue
        for ref_name in reference_time_candidates:
            if ref_name not in ds.coords or ref_name in ds.dims:
                continue
            ref_val = ds.coords[ref_name].values
            if np.ndim(ref_val) == 0 and np.issubdtype(np.asarray(ref_val).dtype, np.datetime64):
                reference_date = pd.Timestamp(ref_val)
                dates = pd.DatetimeIndex(
                    [reference_date + pd.Timedelta(days=int(d)) for d in lead_values]
                )
                return lead_name, dates, reference_date

    raise KeyError(
        "Could not determine real calendar dates for the forecast's lead days. Looked for a "
        f"dimension in {list(time_candidates)} already holding dates, or an integer lead-index "
        f"dimension in {list(lead_index_candidates)} paired with a scalar reference date in "
        f"{list(reference_time_candidates)}. The file has dimensions {list(ds.dims)} and "
        f"coordinates {list(ds.coords)}."
    )


_CF_TIME_UNIT_TO_PANDAS = {
    "days": "D", "day": "D",
    "hours": "h", "hour": "h",
    "minutes": "m", "minute": "m",
    "seconds": "s", "second": "s",
}


def _decode_cf_time(values, units_attr: str):
    """Decode a CF-style '<unit> since <epoch>' integer time encoding into
    real dates -- the one piece of CF decoding read_zarr_v3_via_tensorstore
    has to do by hand, since tensorstore (unlike xarray) reads raw array
    values without interpreting attributes. Returns a numpy datetime64
    array with the same shape as `values` (0-d in, 0-d out; 1-D in, 1-D
    out), so the caller doesn't need to special-case scalar vs. array."""
    match = re.match(r"^(\w+)\s+since\s+(.+)$", units_attr.strip())
    if not match:
        raise ValueError(f"Could not parse CF time units string: {units_attr!r}")
    unit_word, epoch_str = match.groups()
    freq = _CF_TIME_UNIT_TO_PANDAS.get(unit_word.lower())
    if freq is None:
        raise ValueError(f"Unsupported CF time unit {unit_word!r} in {units_attr!r}")
    epoch = pd.Timestamp(epoch_str)
    flat = np.atleast_1d(values)
    dates = (epoch + pd.to_timedelta(flat, unit=freq)).to_numpy()
    return dates.reshape(np.shape(values))


def read_zarr_v3_via_tensorstore(path) -> xr.Dataset:
    """Fallback reader for Zarr format 3 stores, for environments where the
    installed zarr-python can't parse zarr_format 3 at all. (zarr-python's
    v3 support depends on numcodecs>=0.14, which itself requires Python
    >=3.11 to build -- so under an older Python, `xr.open_dataset(path,
    engine="zarr")` fails outright on a real v3 store, no matter how
    zarr-python itself was installed.) tensorstore ships Zarr v3 support as
    a prebuilt wheel for older Python versions too, so this reads the raw
    arrays through that instead and reconstructs the same minimal (variable
    + coordinates) xarray.Dataset that `_open_forecast_dataset` would
    otherwise have gotten from xr.open_dataset -- including CF time
    decoding, which tensorstore itself doesn't do.

    This is a workaround for this specific Python-version constraint, not a
    general-purpose Zarr v3 reader: it only handles a flat single-group
    store (every array a direct child of `path`, no nested subgroups),
    which is what a prepared forecast file looks like in practice. Wherever
    this pipeline eventually runs with Python >= 3.11 and a current
    zarr-python, the normal `engine="zarr"` path handles Zarr v3 natively
    and this fallback is never reached.
    """
    import tensorstore as ts

    path = Path(path)
    array_names = sorted(
        child.name for child in path.iterdir()
        if (child / "zarr.json").exists()
        and json.loads((child / "zarr.json").read_text()).get("node_type") == "array"
    )
    if not array_names:
        raise ValueError(f"No Zarr v3 arrays found directly under {path} (nested groups aren't supported).")

    data_vars = {}
    coords = {}
    for name in array_names:
        meta = json.loads((path / name / "zarr.json").read_text())
        store = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": str(path / name)}}).result()
        values = np.asarray(store.read().result())
        attrs = dict(meta.get("attributes", {}))
        dim_names = meta.get("dimension_names")

        units = attrs.get("units", "")
        if "since" in units and np.issubdtype(values.dtype, np.integer):
            values = _decode_cf_time(values, units)

        if values.ndim == 0:
            # Keep 0-d values as a bare numpy scalar/array rather than calling
            # .item(): for a datetime64 dtype (the CF-decoded reference/IC
            # date), .item() converts to a plain integer (nanoseconds since
            # the Unix epoch) instead of a datetime, which would silently
            # turn the reference date into an unrelated huge integer.
            coords[name] = ((), values, attrs)
        elif dim_names and list(dim_names) == [name]:
            coords[name] = ((name,), values, attrs)
        else:
            dims = tuple(dim_names) if dim_names else tuple(f"dim_{i}" for i in range(values.ndim))
            data_vars[name] = (dims, values, attrs)

    return xr.Dataset(data_vars=data_vars, coords=coords)


def validate_min_lead_time(n_time: int, lag: int) -> None:
    """Raise ValueError if the forecast is too short to produce even a
    single MISO PC: a forward-lag window needs `lag` days *after* the PC
    date, so the minimum usable forecast length is lag + 1 days."""
    min_len = lag + 1
    if n_time < min_len:
        raise ValueError(
            f"Forecast has only {n_time} day(s), but at least {min_len} are needed "
            f"(computing even one MISO PC needs {lag} days of lookahead after it)."
        )
