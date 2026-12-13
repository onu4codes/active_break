"""
Quick design mockups for a MISO operational phase diagram, built off the
real saved GPCP PCs (data/indices/pcs_gpcp.nc), so these aren't synthetic.
Four distinct visual styles, each saved as its own PNG for review.
"""
import netCDF4 as nc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
from pathlib import Path

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent

ds = nc.Dataset(REPO_ROOT / "data" / "indices" / "pcs_gpcp.nc")
pc1_all = ds.variables["pc1"][:].astype(float)
pc2_all = ds.variables["pc2"][:].astype(float)
time_all = ds.variables["time"][:]
dates_all = pd.to_datetime("2001-06-01") + pd.to_timedelta(time_all, unit="D")

YEAR = 2015
mask = dates_all.year == YEAR
pc1 = pc1_all[mask]
pc2 = pc2_all[mask]
dates = dates_all[mask]
n = len(pc1)
print(f"Season {YEAR}: {n} days, {dates[0].date()} to {dates[-1].date()}")

PHASE_NAMES = {
    1: "FootHill & SIO", 2: "Southern tp & IO", 3: "Southern tp & IO",
    4: "Peninsular & Centr.Ind", 5: "Peninsular & Centr.Ind",
    6: "Centr.Ind & North.Ind", 7: "Centr.Ind & North.Ind", 8: "FootHill & SIO",
}

LIM = 4


def add_phase_grid(ax, lim=LIM, color="gray", lw=0.8):
    ax.axhline(0, color=color, linewidth=lw, linestyle="--", zorder=1)
    ax.axvline(0, color=color, linewidth=lw, linestyle="--", zorder=1)
    ax.plot([-lim, lim], [-lim, lim], color=color, linewidth=lw, linestyle="--", zorder=1)
    ax.plot([-lim, lim], [lim, -lim], color=color, linewidth=lw, linestyle="--", zorder=1)


def add_unit_circle(ax, r=1.0, color="black", lw=1.0, fill=None):
    theta = np.linspace(0, 2 * np.pi, 200)
    if fill:
        ax.fill(r * np.cos(theta), r * np.sin(theta), color=fill, zorder=0)
    ax.plot(r * np.cos(theta), r * np.sin(theta), color=color, linewidth=lw, zorder=1)


def add_corner_stamp(ax, text):
    """Run-specific label (year/source/style) boxed inside the lower-right
    corner, so it never competes with the region labels outside the axes."""
    ax.text(0.97, 0.03, text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10, fontweight="bold",
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="#999999"))


def add_region_labels(ax, fig, cbar):
    """Region names on all 4 sides for a Cartesian (PC1/PC2) panel: top,
    bottom and left sit in axes-fraction space outside the plotted box;
    right sits in figure-fraction space just past the colorbar, which
    gets a short title above it instead of a rotated label to leave room."""
    ax.text(0.5, 1.04, "Phase 6 (Centr.Ind & North.Ind) Phase 7",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=11)
    ax.text(0.5, -0.07, "Phase 3 (Southern tp & IO) Phase 2",
            transform=ax.transAxes, ha="center", va="top", fontsize=11)
    ax.text(-0.14, 0.5, "Phase 4 (Peninsular & Centr.Ind.) Phase 5",
            transform=ax.transAxes, ha="center", va="center", rotation=90, fontsize=10)
    cbar.ax.set_title("Day of\nseason", fontsize=8)
    fig.text(1.0, 0.5, "Phase 8 (FootHill & SIO) Phase 1",
             ha="center", va="center", rotation=-90, fontsize=10)


def add_region_labels_polar(ax, lim):
    """Same 4 region names, placed around a polar panel at the compass
    angles that correspond to the Cartesian top/bottom/left/right, in the
    blank ring left outside the phase-wedge radius."""
    ring_r = lim * 1.08
    # ha is per-angle: at 0/180 the text runs horizontally through the anchor
    # point, so "center" alignment pulls half of it back in over the wedge
    # labels; anchoring it to grow outward (away from the plot center) instead
    # keeps it clear. At 90/270 the spread is vertical from the anchor, which
    # stays outside the circle fine either way.
    labels = {
        0: ("Phase 8 (FootHill & SIO) Phase 1", "left"),
        90: ("Phase 6 (Centr.Ind & North.Ind) Phase 7", "center"),
        180: ("Phase 4 (Peninsular & Centr.Ind.) Phase 5", "right"),
        270: ("Phase 3 (Southern tp & IO) Phase 2", "center"),
    }
    for ang, (txt, ha) in labels.items():
        ax.text(np.radians(ang), ring_r, txt, ha=ha, va="center",
                fontsize=9, clip_on=False)


def phase_center_deg(k):
    """Standard CCW-from-East polar angle (matplotlib convention used by our
    `projection="polar"` axes, with theta_zero_location="E" and
    theta_direction=1/CCW) for the center of phase k's 45-degree wedge.

    Derived from the paper's own Figure 8, whose axis labels place phase k's
    wedge center at 22.5 + 45*(k-1) degrees measured CLOCKWISE from East.
    Converting clockwise-from-East to our counter-clockwise-from-East
    convention (theta_ccw = 360 - theta_cw, then taken mod 360) gives this.
    The earlier draft used `22.5 + 45*i` directly for the wedge/label angle,
    which is the clockwise value used as if it were already CCW -- a mirror
    image of the real phase layout across the East-West axis."""
    return (337.5 - 45 * (k - 1)) % 360


def draw_curved_text(fig, ax, text, center_deg, radius, fontsize=10,
                      color="black", fontweight="normal"):
    """Draw `text` one character at a time along the circle of data-radius
    `radius`, centered on angle `center_deg` (degrees, same CCW-from-East
    convention as the axes), so it curves with the circumference like
    engraved dial/badge text instead of sitting flat and horizontal.

    Each character's pixel width is measured with a throwaway invisible text
    artist, then converted to an angular width using the local pixel-per-
    degree scale at this radius (by transforming two nearby (theta, radius)
    points through the axes' data transform). Characters are then walked out
    from the centered string's start angle so the whole label is centered on
    `center_deg`.

    By default each glyph is rotated so its "up" direction points toward the
    plot center (readable from outside the ring). For labels in the upper
    half of the circle that orientation would read upside-down, so those are
    flipped: character order reversed and rotation shifted 180 degrees, which
    instead points "up" outward -- right-side up for a viewer there.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    # Local pixel-per-degree scale at this radius, probed near center_deg.
    pa = ax.transData.transform((np.radians(center_deg - 0.5), radius))
    pb = ax.transData.transform((np.radians(center_deg + 0.5), radius))
    px_per_deg = np.hypot(*(pb - pa)) or 1e-6

    widths_px = []
    for ch in text:
        t = ax.text(0, 0, ch, fontsize=fontsize, fontweight=fontweight, alpha=0)
        widths_px.append(t.get_window_extent(renderer=renderer).width)
        t.remove()
    widths_deg = [w / px_per_deg for w in widths_px]
    total_deg = sum(widths_deg)

    flip = 90 < (center_deg + 90) % 360 < 270  # upper half of the circle

    chars, cdegs = list(text), widths_deg
    if flip:
        chars = chars[::-1]
        cdegs = cdegs[::-1]

    cursor_deg = center_deg - total_deg / 2
    for ch, wdeg in zip(chars, cdegs):
        char_center = cursor_deg + wdeg / 2
        cursor_deg += wdeg
        rot = char_center + 90 + (180 if flip else 0)
        ax.text(np.radians(char_center), radius, ch, ha="center", va="center",
                fontsize=fontsize, color=color, fontweight=fontweight,
                rotation=rot, rotation_mode="anchor", clip_on=False)


# ----------------------------------------------------------------------
# Option A: "RMM classic" -- numbered wedges, weak-amplitude shading,
# arrow showing propagation direction, sparse day labels.
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 7.5))
add_unit_circle(ax, r=1.0, fill="#e8e8e8")
add_phase_grid(ax)

# numbered phase labels placed at 8 compass points just outside the plot
angles_deg = [22.5 + 45 * i for i in range(8)]
label_r = LIM * 0.92
for i, ang in enumerate(angles_deg, start=1):
    rad = np.radians(ang)
    ax.text(label_r * np.cos(rad), label_r * np.sin(rad), f"{i}",
            ha="center", va="center", fontsize=13, fontweight="bold", color="dimgray")

sc = ax.scatter(pc1, pc2, c=np.arange(n), cmap="viridis", s=18, zorder=3)
ax.plot(pc1, pc2, "-", color="gray", linewidth=0.8, alpha=0.6, zorder=2)
for i, d in enumerate(dates):
    if d.day % 5 == 0:
        ax.annotate(str(d.day), (pc1[i], pc2[i]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
ax.plot(pc1[0], pc2[0], "s", color="black", markersize=9, zorder=4, label="Start")
ax.annotate("", xy=(pc1[-1], pc2[-1]), xytext=(pc1[-2], pc2[-2]),
            arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5), zorder=4)
ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect("equal")
# No separate "MISO1"/"MISO2" axis labels -- the phase-region names already
# placed at top/bottom/left/right (add_region_labels) sit at the same spot
# matplotlib would put a default xlabel, so a plain axis label just doubles
# up and collides with it.
ax.legend(loc="lower left", fontsize=9)
add_corner_stamp(ax, f"{YEAR} JJAS - GPCP (A)")

fig.subplots_adjust(left=0.16, top=0.88, bottom=0.14)
cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.06)
add_region_labels(ax, fig, cbar)
fig.savefig(HERE / "A_rmm_classic_style.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------
# Option B: "Climatology context" -- faint cloud of all 24 years behind
# a single bold trajectory, so you can see how extreme/typical it is.
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 7.5))
ax.scatter(pc1_all, pc2_all, s=4, color="lightgray", alpha=0.35, zorder=0,
           label="All seasons 2001-2024")
add_unit_circle(ax, r=1.0)
add_phase_grid(ax)

points = np.array([pc1, pc2]).T.reshape(-1, 1, 2)
segments = np.concatenate([points[:-1], points[1:]], axis=1)
from matplotlib.collections import LineCollection
lc = LineCollection(segments, cmap="plasma", linewidth=2.2, zorder=3)
lc.set_array(np.arange(n))
ax.add_collection(lc)
ax.plot(pc1[0], pc2[0], "o", color="black", markersize=10, zorder=4)
ax.annotate(f"{dates[0].date()}", (pc1[0], pc2[0]), fontsize=9, xytext=(6, 6),
            textcoords="offset points", fontweight="bold")
ax.annotate(f"{dates[-1].date()}", (pc1[-1], pc2[-1]), fontsize=9, xytext=(6, -10),
            textcoords="offset points", fontweight="bold")
ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect("equal")
# No separate "MISO1"/"MISO2" axis labels -- the phase-region names already
# placed at top/bottom/left/right (add_region_labels) sit at the same spot
# matplotlib would put a default xlabel, so a plain axis label just doubles
# up and collides with it.
ax.legend(loc="lower left", fontsize=9)
add_corner_stamp(ax, f"{YEAR} JJAS - GPCP (B)")

fig.subplots_adjust(left=0.16, top=0.88, bottom=0.14)
cbar = fig.colorbar(lc, ax=ax, fraction=0.046, pad=0.06)
add_region_labels(ax, fig, cbar)
fig.savefig(HERE / "B_climatology_context_style.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------
# Option C: "Minimalist dashboard" -- light gridlines, region labels on
# all 4 sides placed in axes-fraction coords (so they never collide with
# the title or get clipped regardless of data limits), colorbar for
# progression, built to look clean in a report/UI.
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 7.5))
add_phase_grid(ax, color="#dddddd", lw=0.7)
add_unit_circle(ax, r=1.0, color="#bbbbbb", lw=0.8)

sc = ax.scatter(pc1, pc2, c=np.arange(n), cmap="cividis", s=14, zorder=3,
                edgecolor="none")
ax.plot(pc1, pc2, "-", color="#888888", linewidth=0.7, alpha=0.5, zorder=2)
ax.plot(pc1[0], pc2[0], "o", color="#1a1a1a", markersize=8, zorder=4)
ax.plot(pc1[-1], pc2[-1], "D", color="#d62728", markersize=8, zorder=4)

# Region labels: axes-fraction coordinates, outside the plotted box, so
# they stay put no matter what LIM is and never fight the title for space.
ax.text(0.5, 1.04, "Phase 6 (Centr.Ind & North.Ind) Phase 7",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=11)
ax.text(0.5, -0.07, "Phase 3 (Southern tp & IO) Phase 2",
        transform=ax.transAxes, ha="center", va="top", fontsize=11)
ax.text(-0.14, 0.5, "Phase 4 (Peninsular & Centr.Ind.) Phase 5",
        transform=ax.transAxes, ha="center", va="center", rotation=90, fontsize=10)

# Run-specific title moved inside the plot, lower corner, boxed -- same
# pattern the repo's own plot_all_years_paper_style() uses for its year
# stamp, so it never competes with the region label above the axes.
ax.text(0.97, 0.03, f"{YEAR} JJAS - GPCP", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=10, fontweight="bold",
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="#999999"))

ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect("equal")
# No separate "MISO1"/"MISO2" axis labels -- the phase-region names already
# placed at top/bottom/left/right (add_region_labels) sit at the same spot
# matplotlib would put a default xlabel, so a plain axis label just doubles
# up and collides with it.
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

# Left margin and top/bottom are set first; right is deliberately left
# alone so the colorbar's own fraction/pad can claim real estate there
# without a later subplots_adjust undoing it.
fig.subplots_adjust(left=0.16, top=0.88, bottom=0.14)
cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.06)
# A short title above the colorbar instead of a rotated y-label, so the
# vertical space beside it is free for the phase/region label below.
cbar.ax.set_title("Day of\nseason", fontsize=8)

# Right-side region label placed past the colorbar, in *figure* fraction
# coordinates (not axes-fraction) so its position doesn't depend on how
# much room the colorbar ended up taking from the axes. bbox_inches="tight"
# on save expands the canvas so this isn't clipped even past x=1.
fig.text(1.0, 0.5, "Phase 8 (FootHill & SIO) Phase 1",
          ha="center", va="center", rotation=-90, fontsize=10)

fig.savefig(HERE / "C_minimalist_dashboard_style.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------
# Option D: "Polar / clock" -- same data, polar axes: angle = phase,
# radius = amplitude. Two curved circumferential bands outside the shaded
# wedges: an inner band with just the phase numbers (P1-P8), and an outer
# band with the 4 region names, each spanning the combined 90-degree arc of
# its 2 phases -- both rendered as dial-style text curving with the circle.
# ----------------------------------------------------------------------
theta = np.arctan2(pc2, pc1)
r = np.sqrt(pc1 ** 2 + pc2 ** 2)

fig = plt.figure(figsize=(8.5, 8.5))
ax = fig.add_subplot(projection="polar")
ax.set_theta_zero_location("E")
ax.set_theta_direction(1)
# Drop the auto degree labels (0°/45°/90°.../315°) -- they sit at the same
# radius as our curved bands below and collide with them, and they're
# redundant once P1-P8 and the region names are both on the plot.
ax.set_xticklabels([])

# Shaded wedges use the *corrected* phase->angle mapping (phase_center_deg),
# not the old `22.5 + 45*i` guess, which mirrored the real phase layout
# across the East-West axis relative to the paper's own Figure 8.
sector_colors = plt.cm.Pastel1(np.linspace(0, 1, 8))
for k in range(1, 9):
    c = phase_center_deg(k)
    ax.bar(np.radians(c), LIM, width=np.radians(45), bottom=0,
           color=sector_colors[k - 1], alpha=0.35, zorder=0)

# "turbo" instead of "viridis" -- much higher local color contrast between
# neighboring days, which matters a lot here since day-to-day movement along
# the trajectory is the whole point of the color encoding.
sc = ax.scatter(theta, r, c=np.arange(n), cmap="turbo", s=18, zorder=3)
ax.plot(theta, r, "-", color="gray", linewidth=0.8, alpha=0.6, zorder=2)
ax.plot(theta[0], r[0], "o", color="black", markersize=9, zorder=4)
# Radial limit extended well past LIM so there's room, outside the shaded
# sectors, for both the phase band and the region band without crowding.
ax.set_ylim(0, LIM * 1.42)

PHASE_BAND_R = LIM * 1.14
REGION_BAND_R = LIM * 1.32

# Thinner phase band: smaller, non-bold glyphs read as a slim ring instead of
# a thick one, while staying legible against the shaded wedges behind them.
for k in range(1, 9):
    draw_curved_text(fig, ax, f"P{k}", phase_center_deg(k), PHASE_BAND_R,
                      fontsize=9, fontweight="normal")

region_band = {
    0: "Foothills & Southern Indian Ocean",      # phases 8 & 1
    90: "Central India & North India",            # phases 6 & 7
    180: "Peninsular India & Central India",      # phases 4 & 5
    270: "Southern Tip & Indian Ocean",           # phases 2 & 3
}
for ang, txt in region_band.items():
    draw_curved_text(fig, ax, txt, ang, REGION_BAND_R, fontsize=10)

# Horizontal colorbar below the plot, ticked by calendar month (1st of each
# month in the season) rather than raw day-of-season index.
month_starts = [i for i in range(n) if dates[i].day == 1]
month_labels = [dates[i].strftime("%B") for i in month_starts]

cbar = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.08)
cbar.set_ticks(month_starts)
cbar.set_ticklabels(month_labels)
cbar.ax.tick_params(labelsize=9)

fig.text(0.83, 0.06, f"{YEAR} JJAS - GPCP (D)", ha="center", fontsize=10,
          fontweight="bold",
          bbox=dict(boxstyle="round", facecolor="white", edgecolor="#999999"))
fig.savefig(HERE / "D_polar_clock_style.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("Saved 4 mockups to", HERE)
