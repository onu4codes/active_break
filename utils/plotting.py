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


def plot_bcc_curves(by_lead, summary, output_path=None):
    """BCC against lead day for each source, with each source's Fisher mean as a dashed line."""
    import matplotlib.pyplot as plt

    colors = {"GPCP": "tab:blue", "IMERG": "tab:orange"}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for src, g in by_lead.groupby("source"):
        g = g.sort_values("lead_day")
        ax.plot(g["lead_day"], g["bcc"], marker="o", ms=3, color=colors.get(src), label=f"{src} BCC")
    for _, row in summary.iterrows():
        ax.axhline(
            row["fisher_mean_bcc"], color=colors.get(row["source"]), ls="--", lw=1,
            label=f"{row['source']} mean (leads {int(row['lead_min'])}-{int(row['lead_max'])}): "
                  f"{row['fisher_mean_bcc']:.3f}",
        )
    ax.set_xlabel("Lead day")
    ax.set_ylabel("Bivariate correlation (BCC)")
    ax.set_ylim(-1, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
    return fig


def plot_rmse_curves(by_lead, summary, output_path=None):
    """RMSE against lead day for each source, with each source's mean RMSE as a dashed line."""
    import matplotlib.pyplot as plt

    colors = {"GPCP": "tab:blue", "IMERG": "tab:orange"}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for src, g in by_lead.groupby("source"):
        g = g.sort_values("lead_day")
        ax.plot(g["lead_day"], g["rmse"], marker="o", ms=3, color=colors.get(src), label=f"{src} RMSE")
    for _, row in summary.iterrows():
        ax.axhline(
            row["mean_rmse"], color=colors.get(row["source"]), ls="--", lw=1,
            label=f"{row['source']} mean (leads {int(row['lead_min'])}-{int(row['lead_max'])}): "
                  f"{row['mean_rmse']:.3f}",
        )
    ax.set_xlabel("Lead day")
    ax.set_ylabel("Bivariate RMSE (normalised PC units)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
    return fig


def plot_amplitude_error_curves(by_lead, summary, output_path=None):
    """Normalised absolute amplitude error against lead day for each source, with each
    source's mean as a dashed line."""
    import matplotlib.pyplot as plt

    colors = {"GPCP": "tab:blue", "IMERG": "tab:orange"}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for src, g in by_lead.groupby("source"):
        g = g.sort_values("lead_day")
        ax.plot(g["lead_day"], g["amp_error"], marker="o", ms=3, color=colors.get(src),
                label=f"{src} amplitude error")
    for _, row in summary.iterrows():
        ax.axhline(
            row["mean_amp_error"], color=colors.get(row["source"]), ls="--", lw=1,
            label=f"{row['source']} mean (leads {int(row['lead_min'])}-{int(row['lead_max'])}): "
                  f"{row['mean_amp_error']:.3f}",
        )
    ax.set_xlabel("Lead day")
    ax.set_ylabel("Normalised absolute amplitude error")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
    return fig


def plot_phase_error_curves(by_lead, summary, output_path=None):
    """Two panels against lead day: absolute phase error (top) and signed phase error
    (bottom), in degrees, with each source's mean across leads as a dashed line."""
    import matplotlib.pyplot as plt

    colors = {"GPCP": "tab:blue", "IMERG": "tab:orange"}
    fig, (ax_abs, ax_sgn) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    for src, g in by_lead.groupby("source"):
        g = g.sort_values("lead_day")
        ax_abs.plot(g["lead_day"], g["phase_err_abs_deg"], marker="o", ms=3,
                    color=colors.get(src), label=f"{src} absolute")
        ax_sgn.plot(g["lead_day"], g["phase_err_signed_deg"], marker="o", ms=3,
                    color=colors.get(src), label=f"{src} signed")
    for _, row in summary.iterrows():
        rng = f"leads {int(row['lead_min'])}-{int(row['lead_max'])}"
        ax_abs.axhline(row["mean_abs_phase_error_deg"], color=colors.get(row["source"]), ls="--", lw=1,
                       label=f"{row['source']} mean ({rng}): {row['mean_abs_phase_error_deg']:.1f} deg")
        ax_sgn.axhline(row["mean_signed_phase_error_deg"], color=colors.get(row["source"]), ls="--", lw=1,
                       label=f"{row['source']} mean ({rng}): {row['mean_signed_phase_error_deg']:.1f} deg")
    ax_sgn.axhline(0, color="grey", lw=0.8)
    ax_abs.set_ylabel("Absolute phase error (deg)")
    ax_abs.set_ylim(bottom=0)
    ax_sgn.set_ylabel("Signed phase error (deg)")
    ax_sgn.set_xlabel("Lead day")
    for ax in (ax_abs, ax_sgn):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
    return fig


def plot_pac_wheel(values, title, output_path=None):
    """PAC for phases 1-8 drawn as a wheel of 45-degree wedges, using the same phase
    layout as utils/phase_diagram.py (phase k centred at (337.5 - 45(k-1)) deg, CCW from East).
    values: 8 PAC values, phase 1 first. Colour is fixed to -1..1 so wheels are comparable."""
    import matplotlib.pyplot as plt
    import matplotlib as mpl

    values = np.asarray(values, dtype=float)
    centres = np.radians((337.5 - 45 * np.arange(8)) % 360)
    cmap = plt.get_cmap("Blues")
    norm = mpl.colors.Normalize(vmin=-1, vmax=1)

    fig = plt.figure(figsize=(5.5, 5))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.bar(centres, np.ones(8), width=np.pi / 4, bottom=0,
           color=[cmap(norm(v)) if np.isfinite(v) else "lightgrey" for v in values],
           edgecolor="white", linewidth=1.5)
    from .phase_diagram import REGION_BAND  # same region names as the phase diagrams
    for k, (th, v) in enumerate(zip(centres, values), start=1):
        label = f"P{k}\n{v:.2f}" if np.isfinite(v) else f"P{k}\n--"
        ax.text(th, 0.55, label, ha="center", va="center", fontsize=9, color="white")
    for deg, name in REGION_BAND.items():
        ax.text(np.radians(deg), 1.14, name, ha="center", va="center", fontsize=8, color="dimgrey")
    ax.set_ylim(0, 1.3)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines["polar"].set_visible(False)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.08, label="PAC")
    ax.set_title(title, fontsize=10, pad=12)
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
    return fig


def plot_pac_phase_lines(phase_summary, output_path=None):
    """Mean PAC for each of the 8 phases across the lead range, one line per source."""
    import matplotlib.pyplot as plt

    colors = {"GPCP": "tab:blue", "IMERG": "tab:orange"}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for src, g in phase_summary.groupby("source"):
        g = g.sort_values("phase")
        rng = f"leads {int(g['lead_min'].iloc[0])}-{int(g['lead_max'].iloc[0])}"
        ax.plot(g["phase"], g["mean_pac"], marker="o", color=colors.get(src), label=f"{src} ({rng})")
    ax.set_xticks(range(1, 9))
    ax.set_xlabel("Observed phase")
    ax.set_ylabel("Mean PAC across leads")
    ax.set_ylim(-1, 1)
    ax.axhline(0, color="grey", lw=0.8)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
    return fig
