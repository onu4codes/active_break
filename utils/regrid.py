from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)


def regrid_remapcon(
    ds: xr.Dataset,
    grid_config: str | Path,
    cdo: str = "cdo",
    tmp_dir: str | Path | None = None,
) -> xr.Dataset:
    """
    Conservatively regrid an xarray Dataset with CDO's `remapcon` operator.
    """
    if shutil.which(cdo) is None:
        raise FileNotFoundError(f"CDO executable not found: '{cdo}'. Ensure CDO is loaded in your environment.")

    grid_config = Path(grid_config).resolve()
    if not grid_config.is_file():
        raise FileNotFoundError(f"Grid config not found: {grid_config}")

    with tempfile.TemporaryDirectory(dir=tmp_dir) as work_dir:
        src_path = Path(work_dir) / "src.nc"
        dst_path = Path(work_dir) / "dst.nc"

        # Some sources (e.g. GPCP) store their data variable's `coordinates`
        # encoding as the *original* coordinate-variable names (e.g.
        # "time latitude longitude"), inherited straight from the raw file.
        # If an upstream step renames those dimensions (e.g. to "lat"/"lon")
        # without updating this encoding, it goes stale: the written NetCDF
        # ends up with a `coordinates` attribute pointing at variable names
        # that no longer exist in the file. CDO's cdi library trips on that
        # dangling reference ("Variable not found - >latitude<") and, on at
        # least one CDO build observed in practice, segfaults instead of
        # just warning and continuing. Stripping any stale `coordinates`
        # metadata before writing avoids handing CDO a malformed file.
        ds = ds.copy()
        for v in ds.variables:
            ds[v].encoding.pop("coordinates", None)
            ds[v].attrs.pop("coordinates", None)

        logger.info("Writing temporary NetCDF for CDO regridding...")
        ds.to_netcdf(src_path)

        logger.info("Running CDO remapcon with grid config: %s", grid_config.name)
        result = subprocess.run(
            [cdo, "-O", f"remapcon,{grid_config}", str(src_path), str(dst_path)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            logger.error("CDO remapcon failed: %s", result.stderr.strip())
            raise RuntimeError(f"CDO remapcon failed:\n{result.stderr.strip()}")

        with xr.open_dataset(dst_path) as out:
            return out.load()


def _parse_cdo_lonlat_grid(grid_config: str | Path):
    """Parse a CDO `gridtype = lonlat` ASCII grid-config file (the simple
    `key = value` format CDO itself uses, e.g. config/cdo_grid_config/
    grid_1p5.txt) into (lat_centers, lon_centers) numpy arrays. Only the
    plain regular-lonlat subset of CDO's grid-config syntax is handled --
    enough for this project's own grid file, not a general CDO grid
    parser."""
    text = Path(grid_config).read_text()
    kv = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, val = (part.strip() for part in line.split("=", 1))
        kv[key.lower()] = val

    if kv.get("gridtype") != "lonlat":
        raise ValueError(f"_parse_cdo_lonlat_grid only supports gridtype=lonlat, got {kv.get('gridtype')!r}")

    xsize, ysize = int(kv["xsize"]), int(kv["ysize"])
    xfirst, xinc = float(kv["xfirst"]), float(kv["xinc"])
    yfirst, yinc = float(kv["yfirst"]), float(kv["yinc"])
    lon = xfirst + xinc * np.arange(xsize)
    lat = yfirst + yinc * np.arange(ysize)
    return lat, lon


def regrid_conservative_aligned(ds: xr.Dataset, grid_config: str | Path) -> xr.Dataset:
    """Conservative-average fallback for `regrid_remapcon`, for use only when
    CDO itself isn't installed (see its call site in
    scripts/run_forecast_pipeline.py for when that applies). Unlike
    regrid_remapcon, this doesn't shell out to CDO at all -- it's a plain
    numpy/xarray reimplementation of conservative remapping, but ONLY for the
    specific case this project actually needs it for: a source regular
    lon/lat grid whose resolution is an exact integer multiple of, and
    exactly edge-aligned with, the target regular lon/lat grid (e.g. this
    project's forecasts arrive on a 0.25-degree grid and the climatology/EOF
    grid is 1.5 degrees -- exactly 6x coarser, with matching cell edges).

    In that specific case, each target cell is exactly tiled by an integer
    number of whole source cells with no partial overlap, so the true
    area-weighted conservative-remap value for a target cell is exactly the
    area-weighted mean of the source cells inside it. For a regular lon/lat
    grid, a cell's area is proportional to cos(latitude) (grid spacing in
    degrees is constant, so only the latitudinal shrinking of a degree of
    longitude varies the area) and independent of longitude, so that
    area-weighted mean reduces to: average over longitude (uniform weight),
    then a cos(latitude)-weighted average over the source latitude rows
    inside the target cell. This is mathematically identical to what CDO's
    `remapcon` computes for this aligned/nested case -- it is not an
    approximation -- but it is NOT a general-purpose regridder: it raises
    ValueError rather than silently producing wrong output for any grid
    pair that isn't exactly nested like this (partial-overlap cells,
    non-integer resolution ratios, curvilinear/irregular grids, etc. all
    need CDO's real area-overlap computation instead).
    """
    grid_lat, grid_lon = _parse_cdo_lonlat_grid(grid_config)

    src_lat = np.asarray(ds["lat"].values)
    src_lon = np.asarray(ds["lon"].values)
    if not (np.all(np.diff(src_lat) > 0) and np.all(np.diff(src_lon) > 0)):
        raise ValueError("regrid_conservative_aligned requires ascending, regularly-spaced source lat/lon.")

    src_dlat = src_lat[1] - src_lat[0]
    src_dlon = src_lon[1] - src_lon[0]
    if not (np.allclose(np.diff(src_lat), src_dlat) and np.allclose(np.diff(src_lon), src_dlon)):
        raise ValueError("regrid_conservative_aligned requires a regularly-spaced source grid.")

    tgt_dlat = grid_lat[1] - grid_lat[0]
    tgt_dlon = grid_lon[1] - grid_lon[0]
    n_lat_ratio = tgt_dlat / src_dlat
    n_lon_ratio = tgt_dlon / src_dlon
    if not (np.isclose(n_lat_ratio, round(n_lat_ratio)) and np.isclose(n_lon_ratio, round(n_lon_ratio))):
        raise ValueError(
            f"Target grid spacing ({tgt_dlat}, {tgt_dlon}) is not an integer multiple of the source "
            f"grid spacing ({src_dlat}, {src_dlon}); regrid_conservative_aligned can't handle this "
            "grid pair -- install CDO and use regrid_remapcon instead."
        )
    n_lat_block, n_lon_block = int(round(n_lat_ratio)), int(round(n_lon_ratio))

    def _target_index(src_coord, dsrc, tgt_centers, dtgt, n_block):
        """For every source cell center, return which target cell it falls
        inside (by edge position, as an exact integer count of source-cell
        widths from the target grid's lowest edge, floor-divided down into
        whole target cells), or -1 if it falls outside the target grid's
        extent entirely. Raises ValueError if any source cell isn't exactly
        aligned with the target grid's cell edges."""
        first_edge = tgt_centers[0] - dtgt / 2
        raw = (src_coord - first_edge) / dsrc
        src_units = np.round(raw).astype(int)
        if not np.allclose(raw, src_units, atol=1e-6):
            raise ValueError("Source grid is not exactly edge-aligned with the target grid.")
        tgt_idx = src_units // n_block  # floor division; negative for cells below the target grid
        tgt_idx = np.where((tgt_idx >= 0) & (tgt_idx < len(tgt_centers)), tgt_idx, -1)
        return tgt_idx

    lat_idx = _target_index(src_lat, src_dlat, grid_lat, tgt_dlat, n_lat_block)
    lon_idx = _target_index(src_lon, src_dlon, grid_lon, tgt_dlon, n_lon_block)

    weights = np.cos(np.deg2rad(src_lat))
    precip = ds["precip"].transpose("time", "lat", "lon").values  # (time, lat, lon)
    n_time = precip.shape[0]
    out = np.full((n_time, len(grid_lat), len(grid_lon)), np.nan, dtype=precip.dtype)

    for i in range(len(grid_lat)):
        lat_mask = lat_idx == i
        if not lat_mask.any():
            continue
        if lat_mask.sum() != n_lat_block:
            raise ValueError(
                f"Target latitude cell at {grid_lat[i]} isn't fully covered by whole source cells "
                f"(found {lat_mask.sum()} of the expected {n_lat_block}) -- the source domain must "
                "fully and exactly tile the target grid for this fallback to apply."
            )
        w = weights[lat_mask]
        block_lat = precip[:, lat_mask, :]  # (time, n_lat_block, lon)
        lat_avg = np.tensordot(block_lat, w, axes=([1], [0])) / w.sum()  # (time, lon)
        for j in range(len(grid_lon)):
            lon_mask = lon_idx == j
            if not lon_mask.any():
                continue
            if lon_mask.sum() != n_lon_block:
                raise ValueError(
                    f"Target longitude cell at {grid_lon[j]} isn't fully covered by whole source cells "
                    f"(found {lon_mask.sum()} of the expected {n_lon_block}) -- the source domain must "
                    "fully and exactly tile the target grid for this fallback to apply."
                )
            out[:, i, j] = lat_avg[:, lon_mask].mean(axis=1)

    logger.info(
        "Regridded forecast from %d x %d (0.25-degree-style) source grid down to %d x %d target "
        "grid via exact-nested conservative averaging (CDO not available in this environment).",
        len(src_lat), len(src_lon), len(grid_lat), len(grid_lon),
    )
    return xr.Dataset(
        {"precip": (("time", "lat", "lon"), out)},
        coords={"time": ds["time"].values, "lat": grid_lat, "lon": grid_lon},
    )
