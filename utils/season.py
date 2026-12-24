"""
Single source of truth for the MISO season, lag and PC dates.
create_miso_indices.py, run_forecast_pipeline.py and utils/hovmoller.py all read
from here. Change the values below, then re-run training with --rebuild.

  SEASON_START .. SEASON_END : calendar span (MM-DD, inclusive) of every year
      used to fit the EEOF basis.
  LAG : each window covers LAG+1 days, from a base day up to the labelled date.
      The PC is labelled by the LAST day of its window, so the labelled PCs run
      from SEASON_START + LAG days to SEASON_END (no lookahead).
  The span must lie within one calendar year and must not include 29 February.
"""
from datetime import date, timedelta

SEASON_START = "05-17"
SEASON_END = "11-19"
LAG = 15

_REF_YEAR = 2001  # a non-leap year, used only for day arithmetic


def _to_date(mmdd):
    m, d = (int(p) for p in mmdd.split("-"))
    return date(_REF_YEAR, m, d)


_start = _to_date(SEASON_START)
_end = _to_date(SEASON_END)
if _end <= _start:
    raise ValueError(f"SEASON_END ({SEASON_END}) must be after SEASON_START ({SEASON_START}).")
if _start.month <= 2 <= _end.month:
    raise ValueError("The season span must not include February (leap day).")

SEASON_LEN = (_end - _start).days + 1      # days of data per year
PC_START = 0                               # index of SEASON_START within the season
PC_LEN = SEASON_LEN - LAG                  # labelled PCs per year
if PC_LEN < 1:
    raise ValueError("The season must be longer than LAG.")

_label_start = _start + timedelta(days=LAG)
PC_LABEL_START = _label_start.strftime("%m-%d")   # first PC date
PC_LABEL_END = _end.strftime("%m-%d")             # last PC date
SEASON_START_MMDD = _start.month * 100 + _start.day
SEASON_END_MMDD = _end.month * 100 + _end.day
PC_LABEL_START_MMDD = _label_start.month * 100 + _label_start.day
