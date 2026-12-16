# Raw data manifest

This file documents what `data/raw/gpcp_raw/` and `data/raw/imerg_raw/` are
expected to contain before running `scripts/create_miso_indices.py`. It's the
spec that `scripts/check_raw_manifest.py` checks the actual files on disk
against -- the two are meant to be kept in sync (the checker script imports
`scripts/create_miso_indices.py`'s own `SOURCE_CONFIG`/`START_YEAR`/
`END_YEAR` directly, so the file-naming pattern and analysis period below are
never hand-duplicated; only the descriptive details here can drift from the
training script).

## Analysis period

Both sources are expected to cover daily files for **2001-2024** inclusive
(`START_YEAR`/`END_YEAR` in `create_miso_indices.py`). Files outside this
range are ignored by the training script, so it's fine for a source
directory to also hold older or newer years (e.g. this repo's own
`gpcp_raw/` currently spans 1996-2026) -- they just won't be picked up by a
training run or flagged as missing by the checker.

## GPCP

- **Location**: `data/raw/gpcp_raw/` (override with `--input-dir`)
- **Layout**: one subfolder per year (e.g. `2001/`), each holding that
  year's daily files. `find_files_by_year()` searches recursively
  (`rglob`), so the year subfolders are a convention for tidiness, not a
  hard requirement -- but the file name is what actually determines which
  year a file is assigned to.
- **File name pattern**: `gpcp_v01r03_daily_d*.nc`, e.g.
  `gpcp_v01r03_daily_d20010101_c20170530.nc`. The year is read from the
  `d` date stamp (`_d(\d{4})\d{4}_`, i.e. the first 4 digits after `_d` --
  the `YYYYMMDD` immediately following `_d`), not the `c` (creation) date
  stamp.
- **Expected file count per year**: 365 (366 in leap years) -- one file per
  calendar day.
- **Rainfall variable**: `precip`, units `mm/day`. Confirmed from a real
  file's metadata:
  - `standard_name`: `lwe_precipitation_rate`
  - `long_name`: `NOAA Climate Data Record (CDR) of Daily GPCP
    Satellite-Gauge Combined Precipitation`
  - `valid_range`: `[0, 100]`
  - native dimensions: `latitude`, `longitude`, `time` (the pipeline's
    `crop()` step renames these to `lat`/`lon` for consistency with IMERG)

## IMERG

- **Location**: `data/raw/imerg_raw/` (override with `--input-dir`)
- **File name pattern**: `3B-DAY.MS.MRG.3IMERG.*.nc4`. The year is read from
  the `3IMERG.YYYYMMDD-` date stamp (`3IMERG\.(\d{4})\d{4}-`).
- **Expected file count per year**: 365 (366 in leap years).
- **Rainfall variable**: `precipitation`. Native dimensions are already
  `lat`/`lon` (no rename needed).

## Known stray files (not an error, but flagged by the checker)

A source directory may accumulate files that don't match its expected
pattern -- old intermediate outputs, OS metadata files, etc. These are
harmless (the training script's glob simply never matches them), but
`scripts/check_raw_manifest.py` lists them anyway so they don't go
unnoticed. For example, `data/raw/gpcp_raw/` in this repo currently also
holds `.DS_Store`, `gpcp_combined.nc`, `gpcp_anomalies.nc`,
`eeof_ind_gpcp_1997_2008_65E90E_lonAvg_15.nc`, and
`PCs_eeof_gpcp_65E90E_lonAvg_15_1997_2008.nc` sitting directly in the
top-level folder -- none of these match `gpcp_v01r03_daily_d*.nc`, so they're
ignored by the training script but worth cleaning up or moving elsewhere.

## What this manifest does NOT cover

This doc describes the files' naming, variable, and date-range
expectations only -- not where to originally download them from, their
exact byte sizes, or checksums. If a source needs to be re-downloaded from
scratch, that's outside the scope of both this file and
`check_raw_manifest.py`.
