# MISO Precipitation Pipeline

Builds the MISO1/MISO2 phase-space indices (lagged EEOF analysis of
intraseasonal precipitation anomalies) from GPCP and IMERG daily rainfall,
and projects a deterministic rainfall forecast onto that same EOF basis to
produce forecast phase diagrams and Hovmoller plots.

There are two independent pipelines, sharing one `utils/` package:

1. **Training** (`scripts/create_miso_indices.py`) -- builds the
   climatology and EOF basis for one source (GPCP or IMERG) from its raw
   daily files, and the matching PC time series.
2. **Operational forecast** (`scripts/run_forecast_pipeline.py`) -- projects
   one model forecast onto both sources' already-trained bases and produces
   phase-diagram and Hovmoller plots, with a matching "what actually
   happened" panel wherever the forecast's dates overlap the historical
   record.

Two standalone plotting scripts (`plot_hovmoller.py`, `plot_phase_diagram.py`)
draw the historical-record versions of those same two diagram types, and are
also imported directly by the forecast pipeline so a forecast's plots are
drawn by the exact same code as the historical ones.

## Repository layout

```
scripts/
  create_miso_indices.py   # training: raw files -> climatology + EOF basis + PCs
  run_forecast_pipeline.py # operational: one forecast -> phase diagram + Hovmoller
  plot_hovmoller.py        # historical-record Hovmoller plots, from the cache
  plot_phase_diagram.py    # historical-record phase diagrams, from the PCs
  check_raw_manifest.py    # verifies data/raw/ against data/raw/MANIFEST.md

utils/                     # shared package, re-exported via utils/__init__.py
  paths.py                 # on-disk layout: data/cache, data/indices, data/forecasts, ...
  geo.py                   # lat/lon coordinate-name resolution, cropping, domain checks
  ingest.py                # rainfall-variable/time-axis resolution, Zarr v3 fallback
  climatology.py           # daily climatology + anomaly computation
  eof.py                   # lagged covariance matrix, EOF/PC computation, projection
  pc_io.py                 # PC time series I/O
  regrid.py                # CDO remapcon wrapper + numpy conservative-regrid fallback
  plotting.py               # shared date-tick helper + common_hovmoller_scale()

config/cdo_grid_config/grid_1p5.txt   # target 1.5-degree grid description for CDO

data/
  raw/<source>_raw/        # raw daily files, one subfolder per source (see MANIFEST.md)
  cache/<source>/{year}.nc # one regridded, cropped file per training year
  indices/                 # saved climatology, EOF basis, PC time series, Hovmoller PNGs
  forecasts/<ic-date>/     # one folder per forecast run, named by its IC date

logs/                      # one log file per script, written alongside stdout
```

## The `utils/` package

Every script imports shared logic from `utils` rather than re-implementing
it, so there is exactly one place that knows e.g. the on-disk file layout
(`paths.py`) or how to find a rainfall variable by name across sources
(`ingest.py`). See `utils/__init__.py` for the full list of what each script
actually imports.

## Building the MISO indices

```bash
python scripts/create_miso_indices.py --from GPCP
python scripts/create_miso_indices.py --from IMERG
```

`--from` is required and takes `GPCP` or `IMERG` (case-insensitive). By
default the raw files are read from `data/raw/gpcp_raw/` or
`data/raw/imerg_raw/`; pass `--input-dir` to point somewhere else. Add
`--rebuild` to delete and fully reprocess a source's cache, or `--plot-years
2005 2010 2015` to restrict the PC plot to specific years (default: every
cached year).

The per-year cache is idempotent: a plain re-run only builds whatever years
are missing from `data/cache/<source>/` and leaves already-cached years
untouched, then always recomputes the climatology/EOF/PC step over the full
set of cached years. Before kicking off a long training run, it's worth
checking `data/raw/` actually has what the script expects -- see the next
section.

## Verifying raw data before a run

`data/raw/MANIFEST.md` documents exactly what each source's raw files
should look like (naming pattern, variable name, expected date range).
`scripts/check_raw_manifest.py` checks the actual files on disk against
that spec and reports what's missing or unexpected, without touching
anything:

```bash
python scripts/check_raw_manifest.py --from GPCP
python scripts/check_raw_manifest.py --from IMERG
python scripts/check_raw_manifest.py --from ALL
```

This is meant to be re-run any time -- e.g. right before submitting a
multi-hour cluster job -- to catch a missing year or an unexpectedly-named
file before the training script is already partway through processing
8,000+ daily files.

## Plotting historical Hovmoller diagrams

```bash
python scripts/plot_hovmoller.py --source gpcp
```

Plots every cached year for the source by default (`--year` restricts to
specific years). All plots in one invocation share one colorbar range and
one PC-amplitude axis range (via `utils.common_hovmoller_scale`), computed
across that batch, so different years are directly visually comparable
rather than each auto-scaling to its own data.

## Running the operational forecast pipeline

```bash
# a single forecast file or Zarr store (one IC) --
python scripts/run_forecast_pipeline.py --forecast /path/to/forecast.zarr

# -- or a folder containing several forecasts, all processed in one run:
python scripts/run_forecast_pipeline.py --forecast /path/to/forecast_dir/
```

Each forecast's IC date is always read directly from its own
reference-time coordinate (there is no `--ic-date` flag to set or get out
of sync with it). Output goes to `data/forecasts/<ic-date>/`, one folder
per forecast, containing up to 8 PNGs: a forecast + actual-observation
Hovmoller and phase diagram for each of GPCP and IMERG (the actual-
observation panel is skipped for whichever source's historical cache
doesn't cover the forecast's dates). `--var-name` overrides rainfall
variable-name detection if needed; `--grid-file` overrides the target grid
(default: `config/cdo_grid_config/grid_1p5.txt`); `--output-dir` overrides
the output folder, but only for a single-forecast run.

As with the historical plots, every Hovmoller plot produced for one IC date
(forecast and actual, both sources) shares one colorbar range and PC-
amplitude axis range.

## Running on a cluster

Both `create_miso_indices.py` and `run_forecast_pipeline.py` load a full
year (or forecast) of gridded daily data into memory and regrid it --
real memory pressure that a shared login/front-end node is usually not
sized for and will often kill, sometimes along with your SSH session. Treat
these as batch jobs, not interactive commands: submit them with your
cluster's scheduler (e.g. SLURM's `sbatch`) so they get a dedicated memory
allocation on a compute node, with output redirected to a file so nothing
is lost if your connection drops. `run_miso.sh` in the repo root is a
working example SLURM submission script for `create_miso_indices.py`
(adjust `--mem`/`--time`/`--cpus-per-task` to your cluster and job size).
If no scheduler is available, at minimum run inside `tmux`/`screen` or with
`nohup` so a dropped connection doesn't kill the process -- though that
only protects against a lost connection, not an actual out-of-memory kill.

Each script writes its own log to `logs/` (`miso_indices.log`,
`forecast_pipeline.log`, `hovmoller.log`, `phase_diagram.log`) in addition
to stdout, so a run's history survives even if the terminal session itself
doesn't.

## Environment-dependent fallbacks

- **Regridding**: `regrid_remapcon()` shells out to CDO's `remapcon`
  operator. If CDO isn't installed, `regrid_conservative_aligned()` is used
  instead -- an exact (not approximate) numpy reimplementation, but only
  valid when the source grid's resolution is an exact integer multiple of,
  and exactly edge-aligned with, the target grid (true of every forecast
  source seen so far). Wherever CDO is available, the real `remapcon` path
  is used.
- **Zarr v3**: if a Zarr store lacks consolidated metadata (`.zmetadata`)
  and the installed `zarr-python` can't open it directly, `utils.ingest`
  falls back to a tensorstore-based reader.
