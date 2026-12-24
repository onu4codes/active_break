"""
Reading a saved MISO PC netCDF file (pcs_<source>.nc, as produced by
create_miso_indices.py). utils/hovmoller.py's PC-amplitude side panel and
utils/phase_diagram.py's phase trajectory both need the same pc1/pc2/date
triple -- previously each had its own copy of the netCDF4 + num2date
decoding logic.
"""
from __future__ import annotations

import netCDF4 as nc
import pandas as pd


def load_pc_series(path):
    """Load pc1, pc2 and their dates from a MISO PC netCDF file. Dates are
    decoded via the file's own `time:units`/`calendar` attributes (via
    `nc.num2date`) rather than a hardcoded epoch, so this keeps working if
    that convention ever changes.

    Returns (pc1, pc2, dates) as a numpy array, numpy array, DatetimeIndex.
    """
    ds = nc.Dataset(path)
    pc1 = ds.variables["pc1"][:].astype(float)
    pc2 = ds.variables["pc2"][:].astype(float)
    time_var = ds.variables["time"]
    calendar = getattr(time_var, "calendar", "standard")
    raw_dates = nc.num2date(time_var[:], units=time_var.units, calendar=calendar)
    dates = pd.DatetimeIndex(pd.to_datetime([d.isoformat() for d in raw_dates]))
    ds.close()
    return pc1, pc2, dates
