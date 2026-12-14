"""
Coordinate-name lookup and geographic crop/averaging helpers shared by
the training script and the operational forecast pipeline. Both need to
turn a raw (time, lat, lon) precipitation field into the (time, lat)
longitude-averaged field the EOF analysis runs on, and both need to cope
with input files that don't necessarily spell "latitude" the way this
project does -- GPCP uses 'lat'/'lon', IMERG uses 'lat'/'lon' too, but an
arbitrary forecast model handed to the operational pipeline might use
'latitude'/'longitude', or something else again.
"""
from __future__ import annotations

import numpy as np
import xarray as xr

LAT_CANDIDATES = ("lat", "latitude")
LON_CANDIDATES = ("lon", "longitude")


def find_coord(ds: xr.Dataset, candidates: tuple, label: str) -> str:
    """Returns the first candidate name that exists as a coordinate or
    dimension in ds. Raises KeyError (listing what *was* found) if none
    of the candidates match, which is the common failure mode for a new
    model's forecast file using an unanticipated coordinate name."""
    for name in candidates:
        if name in ds.coords or name in ds.dims:
            return name
    raise KeyError(
        f"No {label} coordinate found. Looked for {list(candidates)}; "
        f"the file has coordinates {list(ds.coords)}."
    )


def crop_box_numpy(field, lat, lon, lat_range, lon_range):
    """Crop a (..., lat, lon) numpy array (lat the second-to-last axis,
    lon the last) to a lat/lon box. lat_range/lon_range are [min, max];
    a grid cell is kept iff min <= coord < max, matching the 1.5-degree
    cell-center convention used throughout this project.

    Returns (field_cropped, lat_cropped, lon_cropped).
    """
    lat = np.asarray(lat)
    lon = np.asarray(lon)
    lat_mask = (lat >= lat_range[0]) & (lat < lat_range[1])
    lon_mask = (lon >= lon_range[0]) & (lon < lon_range[1])
    field = field[..., lat_mask, :][..., :, lon_mask]
    return field, lat[lat_mask], lon[lon_mask]


def lon_average(field):
    """Average a (..., lat, lon) array over its last axis (longitude),
    skipping NaNs -- the longitude-averaging step shared by the training
    lag matrix and the Hovmoller field, now done identically wherever
    it's needed instead of once in xarray (`.mean(dim="longitude")`) and
    once by hand with `np.nanmean` on a plain array."""
    return np.nanmean(field, axis=-1)


def validate_domain_covers(lat, lon, lat_range, lon_range, label="forecast"):
    """Raise ValueError if the (lat, lon) domain doesn't fully cover the box
    [lat_range, lon_range]. Guards against a forecast model whose native
    domain is smaller than the MISO study box: without this check,
    crop_box_numpy would silently crop to whatever overlap exists and the
    Hovmoller/phase diagram would quietly run on a narrower-than-intended
    region instead of failing loudly.
    """
    lat = np.asarray(lat)
    lon = np.asarray(lon)
    lat_min, lat_max = min(lat_range), max(lat_range)
    lon_min, lon_max = min(lon_range), max(lon_range)
    if lat.min() > lat_min or lat.max() < lat_max:
        raise ValueError(
            f"{label} latitude domain [{lat.min():.2f}, {lat.max():.2f}] does not fully cover "
            f"the required study box [{lat_min}, {lat_max}]."
        )
    if lon.min() > lon_min or lon.max() < lon_max:
        raise ValueError(
            f"{label} longitude domain [{lon.min():.2f}, {lon.max():.2f}] does not fully cover "
            f"the required study box [{lon_min}, {lon_max}]."
        )
