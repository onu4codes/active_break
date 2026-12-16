"""
Shared date-tick-selection logic for the Hovmoller and phase-diagram plots,
so both pick date ticks (on the Hovmoller's y-axis and the phase diagram's
colorbar) the same way: every single day if there are few enough days to
stay readable, otherwise every 5th day. Also the shared-scale helper used to
give a batch of Hovmoller plots one common colorbar and one common PC
amplitude axis, so they're directly comparable instead of each silently
auto-scaling to its own data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Above this many days, daily ticks start overlapping/unreadable -- switch
# to a 5-day interval instead. At or below it (e.g. a ~1-month forecast
# run), every date is shown.
DAILY_TICK_LIMIT = 40
TICK_INTERVAL_DAYS = 5


def date_tick_positions(dates, daily_tick_limit=DAILY_TICK_LIMIT, interval=TICK_INTERVAL_DAYS):
    """Return (positions, labels) for ticking a date axis/colorbar: every
    day's index if there are `daily_tick_limit` or fewer days total,
    otherwise every `interval`-th day (always including the series' own
    last day, so the final date is never left off the axis). Labels include
    the year only if `dates` spans more than one calendar year, since a
    single-year/-season plot doesn't need it repeated on every tick.
    """
    dates = pd.DatetimeIndex(dates)
    n = len(dates)
    if n == 0:
        return [], []

    if n <= daily_tick_limit:
        positions = list(range(n))
    else:
        positions = list(range(0, n, interval))
        if positions[-1] != n - 1:
            positions.append(n - 1)

    fmt = "%b %d, %Y" if dates.year.nunique() > 1 else "%b %d"
    labels = [dates[i].strftime(fmt) for i in positions]
    return positions, labels


def common_hovmoller_scale(anoms, pc_rs=None, percentile=98, pc_headroom=1.05):
    """Given the anomaly fields (and, optionally, the PC-amplitude series)
    for a whole batch of Hovmoller plots that will be shown/compared
    together, compute one shared (vmax, pc_xlim) to pass to every one of
    them -- rather than each plot picking its own 98th-percentile colorbar
    range and its own amplitude-panel x-limits, which makes color/bar
    height meaningless to compare across plots.

    anoms  : iterable of 2-D (time, lat) anomaly arrays, one per planned
             Hovmoller plot (None entries are skipped, so callers can pass
             a list that lines up 1:1 with plots that may or may not end up
             happening).
    pc_rs  : iterable of 1-D PC-amplitude arrays, same length/alignment as
             `anoms`; pass None (the whole argument) to skip computing a
             shared pc_xlim entirely (e.g. when none of the batch's plots
             have a PC amplitude panel at all).

    Returns (vmax, pc_xlim):
        vmax     : float, the shared colorbar half-range (same role as
                   plot_hovmoller's own default vmax -- pass straight
                   through as `vmax=`).
        pc_xlim  : (0.0, max_r * pc_headroom) tuple, or None if `pc_rs`
                   was None or every series in it was empty/all-NaN.
    """
    anom_vals = [np.abs(np.asarray(a, dtype=float)).ravel() for a in anoms if a is not None and np.asarray(a).size]
    if not anom_vals:
        raise ValueError("common_hovmoller_scale got no non-empty anomaly arrays to compute a scale from.")
    vmax = float(np.nanpercentile(np.concatenate(anom_vals), percentile))

    pc_xlim = None
    if pc_rs is not None:
        r_vals = [np.asarray(r, dtype=float).ravel() for r in pc_rs if r is not None and np.asarray(r).size]
        if r_vals:
            all_r = np.concatenate(r_vals)
            all_r = all_r[~np.isnan(all_r)]
            if all_r.size:
                pc_xlim = (0.0, float(all_r.max()) * pc_headroom)

    return vmax, pc_xlim
