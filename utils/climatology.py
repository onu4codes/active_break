"""
Loading a saved smoothed climatology (as written by create_miso_indices.py's
main()) and using it to compute a precip anomaly, in whichever form the
caller already has its data: an xarray Dataset (the training script,
which stays in xarray end to end) or a plain numpy array (the Hovmoller
plot and the operational forecast pipeline, both of which read NetCDF
files directly rather than building a full xarray pipeline for a single
forecast).
"""
from __future__ import annotations

import netCDF4 as nc
import numpy as np
import pandas as pd
import xarray as xr

from .paths import climatology_path, source_var


def get_daily_anomalies(ds: xr.Dataset, climatology: xr.Dataset) -> xr.Dataset:
    """Accepts a dataset and its climatology ('MM-DD' strings) and returns
    daily anomalies. Feb 29 is dropped first since the climatology (built
    from create_climatology) never has one."""
    ds = ds.sel(time=~((ds.time.dt.month == 2) & (ds.time.dt.day == 29)))
    dayofyear = ds.time.dt.strftime("%m-%d").rename("dayofyear")
    return ds.groupby(dayofyear) - climatology


def load_climatology_numpy(source, var=None):
    """Read a saved climatology_<source>.nc straight into numpy arrays, for
    callers (utils/hovmoller.py, the operational pipeline) that work with
    plain arrays rather than xarray. `var` defaults to that source's own
    rainfall variable name (GPCP: "precip", IMERG: "precipitation") --
    pass it explicitly only to override that.

    Returns (mmdd, clim_precip, lat, lon):
        mmdd        : (365,) array of 'MM-DD' strings
        clim_precip : (365, lat, lon) array
        lat, lon    : 1-D coordinate arrays
    """
    if var is None:
        var = source_var(source)
    clim = nc.Dataset(climatology_path(source))
    mmdd = np.array(clim.variables["dayofyear"][:])
    clim_precip = np.array(clim.variables[var][:])
    lat = np.array(clim.variables["latitude"][:])
    lon = np.array(clim.variables["longitude"][:])
    clim.close()
    return mmdd, clim_precip, lat, lon


def anomaly_against_climatology(precip, dates, mmdd, clim_precip):
    """Subtract the matching day-of-year climatology field from each day of
    `precip`, looked up by 'MM-DD' string -- the plain-numpy equivalent of
    `get_daily_anomalies` above. Assumes `dates` has no Feb 29 entries (the
    saved climatology has none); filter those out first if your data can
    include one.

    precip      : (time, lat, lon)
    dates       : length-time DatetimeIndex (or anything pd.DatetimeIndex() accepts)
    mmdd        : (365,) climatology day labels, as returned by load_climatology_numpy
    clim_precip : (365, lat, lon) climatology, as returned by load_climatology_numpy

    Returns anomaly, same shape as precip.
    """
    lookup = {m: i for i, m in enumerate(mmdd)}
    idx = np.array([lookup[d] for d in pd.DatetimeIndex(dates).strftime("%m-%d")])
    return precip - clim_precip[idx]
