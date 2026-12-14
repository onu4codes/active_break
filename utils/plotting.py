"""
Shared date-tick-selection logic for the Hovmoller and phase-diagram plots,
so both pick date ticks (on the Hovmoller's y-axis and the phase diagram's
colorbar) the same way: every single day if there are few enough days to
stay readable, otherwise every 5th day.
"""
from __future__ import annotations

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
