#!/usr/bin/env bash
# Run the forecast pipeline and its skill metrics for one forecast file or folder.
#
#   bash scripts/run_forecast_metrics.sh --ensemble true  --forecast /path/to/forecast.zarr
#   bash scripts/run_forecast_metrics.sh --ensemble false --forecast /path/to/forecast_dir/
#
# Optional: --var-name NAME, --lead-min N, --lead-max N (passed to the metric scripts).
#
# --ensemble false: deterministic forecast. Runs BCC, RMSE, amplitude error, phase error, PAC.
# --ensemble true : ensemble. The ensemble mean goes through the same five metrics, and the
#                   member pairs go through CRPS and RPS (phase adherence).
set -euo pipefail

usage() { echo "usage: $0 --ensemble true|false --forecast PATH [--var-name NAME] [--lead-min N] [--lead-max N]" >&2; exit 2; }

ENSEMBLE=""; FORECAST=""; VAR_NAME=""; LEAD_MIN=""; LEAD_MAX=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ensemble)  ENSEMBLE="$2"; shift 2 ;;
    --forecast)  FORECAST="$2"; shift 2 ;;
    --var-name)  VAR_NAME="$2"; shift 2 ;;
    --lead-min)  LEAD_MIN="$2"; shift 2 ;;
    --lead-max)  LEAD_MAX="$2"; shift 2 ;;
    -h|--help)   usage ;;
    *) echo "unknown argument: $1" >&2; usage ;;
  esac
done
[[ "$ENSEMBLE" == "true" || "$ENSEMBLE" == "false" ]] || { echo "--ensemble must be true or false" >&2; usage; }
[[ -n "$FORECAST" ]] || { echo "--forecast is required" >&2; usage; }

HERE="$(cd "$(dirname "$0")" && pwd)"
PY=python3

pipe_args=(--forecast "$FORECAST" --ensemble "$ENSEMBLE")
[[ -n "$VAR_NAME" ]] && pipe_args+=(--var-name "$VAR_NAME")
metric_args=()
[[ -n "$LEAD_MIN" ]] && metric_args+=(--lead-min "$LEAD_MIN")
[[ -n "$LEAD_MAX" ]] && metric_args+=(--lead-max "$LEAD_MAX")

echo "== forecast pipeline (ensemble=$ENSEMBLE) =="
$PY -u "$HERE/run_forecast_pipeline.py" "${pipe_args[@]}"

echo "== deterministic metrics (ensemble mean when ensemble=true) =="
for m in compute_bcc compute_rmse compute_amplitude_error compute_phase_error compute_pac; do
  echo "-- $m"
  $PY -u "$HERE/$m.py" ${metric_args[@]+"${metric_args[@]}"}
done

if [[ "$ENSEMBLE" == "true" ]]; then
  echo "== ensemble metrics =="
  for m in compute_crps compute_rps; do
    echo "-- $m"
    $PY -u "$HERE/$m.py" ${metric_args[@]+"${metric_args[@]}"}
  done
fi
echo "Done."
