from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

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
