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


def plot_pac_wheel(values, title, output_path=None, lim=1.0):
    """PAC for phases 1-8 as a circular phase diagram, laid out like the MISO phase
    diagrams: phase k wedge centred at (337.5 - 45(k-1)) deg CCW from East, curved
    'P<k> value' labels inside each wedge in white, and the region names on an outer band.
    values: 8 PAC values, phase 1 first. Colour is fixed to -1..1 so wheels are comparable."""
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    from .phase_diagram import REGION_BAND, phase_center_deg, draw_curved_text

    values = np.asarray(values, dtype=float)
    cmap = plt.get_cmap("RdBu_r")
    norm = mpl.colors.Normalize(vmin=-1, vmax=1)

    fig = plt.figure(figsize=(8.5, 8.5))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_xticklabels([])
    ax.set_yticks([])
    ax.spines["polar"].set_visible(False)

    for k in range(1, 9):
        v = values[k - 1]
        colour = cmap(norm(v)) if np.isfinite(v) else "lightgrey"
        ax.bar(np.radians(phase_center_deg(k)), lim, width=np.radians(45), bottom=0,
               color=colour, edgecolor="white", linewidth=1.5, zorder=1)
    ax.set_ylim(0, lim * 1.42)

    wedge_r = lim * 0.62
    region_r = lim * 1.3
    for k in range(1, 9):
        v = values[k - 1]
        draw_curved_text(fig, ax, f"P{k}", phase_center_deg(k), wedge_r,
                         fontsize=10, color="white", fontweight="bold")
    for ang, txt in REGION_BAND.items():
        draw_curved_text(fig, ax, txt, ang, region_r, fontsize=10, color="dimgrey")

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.06)
    cbar.set_label("PAC")
    cbar.ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_pac_lead_rings(lead_values, mean_values, title, output_path=None, lim=1.0,
                        cmap_name="RdBu_r", vmin=-1, vmax=1,
                        cbar_label="PAC (lead rings); outer ring = mean across leads"):
    """PAC as concentric rings, one per lead day (inside out, shortest lead first), then a
    colourless ring with the average PAC across leads, then the region names on the outer band.
    Phase k wedge centred at (337.5 - 45(k-1)) deg CCW from East, as in the MISO phase diagrams.
    lead_values: dict {lead_day: 8 PAC values}; mean_values: 8 values, phase 1 first."""
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    from .phase_diagram import REGION_BAND, phase_center_deg, draw_curved_text

    cmap = plt.get_cmap(cmap_name)
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    leads = sorted(lead_values)
    n = len(leads)
    inner, width = 0.22 * lim, 0.11 * lim
    mean_r0 = inner + n * width + 0.02 * lim
    region_r = mean_r0 + width + 0.2 * lim

    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_xticklabels([])
    ax.set_yticks([])
    ax.spines["polar"].set_visible(False)

    def ring(vals, r0, colour_fn, text_colour_fn):
        for k in range(1, 9):
            v = vals[k - 1]
            ang = phase_center_deg(k)
            ax.bar(np.radians(ang), width, width=np.radians(45), bottom=r0,
                   color=colour_fn(v), edgecolor="white", linewidth=1.0, zorder=1)

    for i, lead in enumerate(leads):
        r0 = inner + i * width
        ring(np.asarray(lead_values[lead], dtype=float), r0,
             lambda v: cmap(norm(v)) if np.isfinite(v) else "lightgrey",
             lambda v: "white" if np.isfinite(v) and norm(v) > 0.6 else "#042C53")

    ring(np.asarray(mean_values, dtype=float), mean_r0,
         lambda v: "white",
         lambda v: "black")
    outer_r = region_r + 0.2 * lim
    theta = np.linspace(0, 2 * np.pi, 361)
    ax.plot(theta, np.full_like(theta, outer_r), color="dimgrey", lw=0.8, zorder=2)
    ax.set_ylim(0, outer_r + 0.05 * lim)
    for ang, txt in REGION_BAND.items():
        draw_curved_text(fig, ax, txt, ang, region_r, fontsize=10, color="dimgrey")

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.035, pad=0.06)
    cbar.set_label(cbar_label)
    cbar.ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_pac_phase_by_lead(by_phase_src, source, output_path=None, value_col="pac",
                           ylabel="PAC", ylim=(-1, 1)):
    """Average PAC per observed phase across lead days: 8 lines, one per phase, for one source.
    by_phase_src: rows with columns lead_day, phase, pac (already filtered to one source)."""
    import matplotlib.pyplot as plt
    import matplotlib as mpl

    cmap = plt.get_cmap("hsv")
    fig, ax = plt.subplots(figsize=(8, 5))
    for k in range(1, 9):
        g = by_phase_src[by_phase_src["phase"] == k].sort_values("lead_day")
        ax.plot(g["lead_day"], g[value_col], marker="o", ms=3, lw=1.3,
                color=cmap((k - 1) / 8), label=f"P{k}")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Lead day")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} per phase across lead times, {source}")
    ax.grid(alpha=0.3)
    ax.legend(ncol=4, fontsize=8, title="Observed phase")
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
    return fig


def plot_pac_phase_lines(phase_summary, output_path=None, column="mean_pac",
                         ylabel="Mean PAC across leads", ylim=(-1, 1)):
    """Mean PAC for each of the 8 phases across the lead range, one line per source."""
    import matplotlib.pyplot as plt

    colors = {"GPCP": "tab:blue", "IMERG": "tab:orange"}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for src, g in phase_summary.groupby("source"):
        g = g.sort_values("phase")
        rng = f"leads {int(g['lead_min'].iloc[0])}-{int(g['lead_max'].iloc[0])}"
        ax.plot(g["phase"], g[column], marker="o", color=colors.get(src), label=f"{src} ({rng})")
    ax.set_xticks(range(1, 9))
    ax.set_xlabel("Observed phase")
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.axhline(0, color="grey", lw=0.8)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
    return fig


def _phase_frame(ax, r):
    """Unit-circle phase frame: circle at radius r, spokes on the 45-degree wedge edges,
    and phase labels P1-P8 at their centres (same layout as utils/phase_diagram.py)."""
    from .phase_diagram import phase_center_deg
    theta = np.linspace(0, 2 * np.pi, 361)
    ax.plot(r * np.cos(theta), r * np.sin(theta), color="grey", lw=0.8)
    for b in range(0, 360, 45):
        a = np.radians(b)
        ax.plot([0, r * np.cos(a)], [0, r * np.sin(a)], color="lightgrey", lw=0.6)
    for k in range(1, 9):
        a = np.radians(phase_center_deg(k))
        ax.text(1.12 * r * np.cos(a), 1.12 * r * np.sin(a), f"P{k}", ha="center", va="center",
                fontsize=9, color="dimgrey")
    ax.set_aspect("equal")
    ax.set_xlim(-1.25 * r, 1.25 * r)
    ax.set_ylim(-1.25 * r, 1.25 * r)
    ax.axis("off")


def plot_ensemble_members(member_pc1, member_pc2, title, output_path=None):
    """All ensemble members' forecast PC trajectories on one phase diagram.
    member_pc1 / member_pc2 : (n_members, n_lead) normalised PCs."""
    import matplotlib.pyplot as plt
    p1 = np.asarray(member_pc1, dtype=float)
    p2 = np.asarray(member_pc2, dtype=float)
    r = max(2.0, float(np.nanmax(np.hypot(p1, p2))) * 1.05)
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    _phase_frame(ax, r)
    for i in range(p1.shape[0]):
        ax.plot(p1[i], p2[i], color="tab:blue", alpha=0.35, lw=0.8)
        ax.scatter(p1[i], p2[i], s=6, color="tab:blue", alpha=0.35, zorder=3)
    ax.set_title(f"{title}\n{p1.shape[0]} members")
    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_ensemble_mean_std(mean1, mean2, std1, std2, title, output_path=None):
    """Ensemble-mean PC trajectory with a shaded +-1 standard deviation ellipse at each lead.
    std1 / std2 : standard deviation across members of PC1 and PC2 at each lead (ddof 0)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    m1 = np.asarray(mean1, dtype=float)
    m2 = np.asarray(mean2, dtype=float)
    s1 = np.asarray(std1, dtype=float)
    s2 = np.asarray(std2, dtype=float)
    r = max(2.0, float(np.nanmax(np.hypot(m1, m2) + np.hypot(s1, s2))) * 1.05)
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    _phase_frame(ax, r)
    for x, y, sx, sy in zip(m1, m2, s1, s2):
        if np.isfinite(x) and np.isfinite(y) and np.isfinite(sx) and np.isfinite(sy):
            ax.add_patch(Ellipse((x, y), 2 * sx, 2 * sy, color="tab:blue", alpha=0.15, lw=0, zorder=2))
    ax.plot(m1, m2, color="navy", lw=1.5, zorder=3)
    ax.scatter(m1, m2, s=8, color="navy", zorder=4)
    ax.set_title(f"{title}\nmean PC with +-1 std across members")
    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_crps_by_lead(by_lead, output_path=None):
    """CRPS against lead day, one line per source."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for src, g in by_lead.groupby("source"):
        g = g.sort_values("lead_day")
        ax.plot(g["lead_day"], g["crps"], marker="o", ms=3, lw=1.3, label=src)
    ax.set_xlabel("Lead day")
    ax.set_ylabel("CRPS")
    ax.set_title("CRPS by lead time (ensemble members)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
    return fig
