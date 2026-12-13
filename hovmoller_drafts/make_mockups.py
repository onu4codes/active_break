"""
Hovmoller mockup styles for the MISO pipeline -- 4 variants (A/B/C/D), all
built from real GPCP data (no synthetic data), for the user to compare and
pick one, exactly like the earlier phase_diagram_drafts/make_mockups.py
A/B/C/D exercise.

What's being plotted: the SAME longitude-averaged precipitation anomaly
field (time x latitude) that create_miso_indices.py feeds into the lag
matrix / EOF step -- i.e. this is literally the pre-EOF input to the PC
pipeline, reconstructed here from the already-cached, already-regridded
per-year files (data/cache/gpcp/{year}.nc) plus the saved smoothed
climatology (data/indices/climatology_gpcp.nc), rather than recomputed
from raw data. This keeps the mockups both "real data" and cheap to
(re)generate.

Season window: 1 June - 30 Sep (122 days), matching PC_START/PC_LEN in
create_miso_indices.py, so the active/break overlay (styles C & D) lines
up with the same dates as the already-produced pcs_gpcp.nc / phase
diagrams for the same year -- useful for the user to cross-check one
against the other.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parents[1].resolve()
sys.path.insert(0, str(REPO_ROOT))

import netCDF4 as nc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

HERE = Path(__file__).parent
YEAR = 2015
SOURCE = "gpcp"

# Final analysis crop used by create_miso_indices.py (1.5-degree cell
# centers): lat_range=[-12.5, 30.5], lon_range=[60.5, 95.5]. Expressed here
# as the slightly-tighter bounds that actually land on this grid's cell
# centers (29 lat points / 24 lon points), matching the real n_space=29
# used in the lag matrix.
LAT_MIN, LAT_MAX = -12.5, 30.5
LON_MIN, LON_MAX = 60.5, 95.5


def load_season_anomaly(year, source=SOURCE, season_start="06-01", season_end="09-30"):
    """Reconstruct the (time, latitude) longitude-averaged precip anomaly
    field for one JJAS-window season, the same quantity create_miso_indices.py
    builds right before forming the lag matrix.

    Returns (anomaly[time, lat], lat[lat], dates[time]).
    """
    clim = nc.Dataset(REPO_ROOT / "data" / "indices" / f"climatology_{source}.nc")
    clim_mmdd = np.array(clim.variables["dayofyear"][:])
    clim_precip = np.array(clim.variables["precip"][:])
    clim_lat = np.array(clim.variables["latitude"][:])
    clim_lon = np.array(clim.variables["longitude"][:])
    clim.close()

    yr_ds = nc.Dataset(REPO_ROOT / "data" / "cache" / source / f"{year}.nc")
    precip = np.array(yr_ds.variables["precip"][:])
    time_var = yr_ds.variables["time"]
    calendar = getattr(time_var, "calendar", "standard")
    raw_dates = nc.num2date(time_var[:], units=time_var.units, calendar=calendar)
    dates = pd.DatetimeIndex(pd.to_datetime([d.isoformat() for d in raw_dates]))
    yr_ds.close()

    mmdd_lookup = {m: i for i, m in enumerate(clim_mmdd)}
    clim_idx = np.array([mmdd_lookup[d] for d in dates.strftime("%m-%d")])
    anomaly = precip - clim_precip[clim_idx]

    lat_mask = (clim_lat >= LAT_MIN) & (clim_lat < LAT_MAX)
    lon_mask = (clim_lon >= LON_MIN) & (clim_lon < LON_MAX)

    anomaly_crop = anomaly[:, lat_mask, :][:, :, lon_mask]
    lat_crop = clim_lat[lat_mask]
    lon_avg = np.nanmean(anomaly_crop, axis=2)

    season_mask = (dates >= f"{year}-{season_start}") & (dates <= f"{year}-{season_end}")
    return lon_avg[season_mask], lat_crop, dates[season_mask]


def load_pc_amplitude(year, source=SOURCE):
    """Load the saved PC1/PC2 for this year and return (dates, r), the raw
    (normalized) amplitude sqrt(pc1^2+pc2^2) used by the phase diagrams --
    reused here as an "active/break" strength index to overlay on the
    Hovmoller, since it's the same pipeline's own output.
    """
    ds = nc.Dataset(REPO_ROOT / "data" / "indices" / f"pcs_{source}.nc")
    pc1 = ds.variables["pc1"][:].astype(float)
    pc2 = ds.variables["pc2"][:].astype(float)
    time_var = ds.variables["time"]
    calendar = getattr(time_var, "calendar", "standard")
    raw_dates = nc.num2date(time_var[:], units=time_var.units, calendar=calendar)
    dates = pd.DatetimeIndex(pd.to_datetime([d.isoformat() for d in raw_dates]))
    ds.close()
    mask = dates.year == year
    r = np.sqrt(pc1[mask] ** 2 + pc2[mask] ** 2)
    return dates[mask], r


def load_pc1_pc2(year, source=SOURCE):
    """Load the saved, signed PC1 and PC2 series for this year (not the
    combined amplitude r used by load_pc_amplitude), so each can be shown
    in its own side panel.

    Returns (dates, pc1, pc2).
    """
    ds = nc.Dataset(REPO_ROOT / "data" / "indices" / f"pcs_{source}.nc")
    pc1 = ds.variables["pc1"][:].astype(float)
    pc2 = ds.variables["pc2"][:].astype(float)
    time_var = ds.variables["time"]
    calendar = getattr(time_var, "calendar", "standard")
    raw_dates = nc.num2date(time_var[:], units=time_var.units, calendar=calendar)
    all_dates = pd.DatetimeIndex(pd.to_datetime([d.isoformat() for d in raw_dates]))
    ds.close()
    mask = all_dates.year == year
    return all_dates[mask], pc1[mask], pc2[mask]


anom, lat, dates = load_season_anomaly(YEAR)
n = len(dates)
print("anomaly shape", anom.shape, "lat", lat.min(), lat.max(), "dates", dates[0], dates[-1])

VMAX = np.nanpercentile(np.abs(anom), 98)
month_starts_idx = [i for i in range(n) if dates[i].day == 1]

# ==========================================================================
# Option A: "Classic meteorological" Hovmoller -- time increases DOWN the
# y-axis (the traditional synoptic-met convention), latitude along x.
# Diverging colormap + black contour lines on top of the filled shading.
# ==========================================================================
fig, ax = plt.subplots(figsize=(6, 9))
mesh = ax.pcolormesh(lat, np.arange(n), anom, cmap="BrBG", vmin=-VMAX, vmax=VMAX, shading="auto")
ax.contour(lat, np.arange(n), anom, levels=[-10, -5, 5, 10], colors="black", linewidths=0.4, alpha=0.6)
ax.invert_yaxis()
ax.set_yticks(month_starts_idx)
ax.set_yticklabels([dates[i].strftime("%b %d") for i in month_starts_idx])
ax.set_xlabel("Latitude")
ax.set_ylabel("Date")
ax.set_title(f"{YEAR} JJAS GPCP Precip Anomaly Hovmoller (A)", fontsize=11, fontweight="bold")
cbar = fig.colorbar(mesh, ax=ax, fraction=0.05, pad=0.03)
cbar.set_label("Precip anomaly (mm/day)")
fig.savefig(HERE / "A_classic_vertical_time.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ==========================================================================
# Option B: Time along x (left-to-right, like a normal timeline), latitude
# along y (south to north). Smooth filled contours, plus a dashed reference
# line + arrow annotating the characteristic northward propagation speed
# that MISO active phases are known for.
# ==========================================================================
fig, ax = plt.subplots(figsize=(11, 5.5))
X, Y = np.meshgrid(np.arange(n), lat)
cf = ax.contourf(X, Y, anom.T, levels=21, cmap="RdBu_r", vmin=-VMAX, vmax=VMAX, extend="both")
ax.axhline(0, color="black", linewidth=0.6, alpha=0.5)

# Reference propagation line: ~0.75 deg lat/day is a typical MISO northward
# speed; drawn starting near the equator about a third of the way through
# the season as a visual annotation, not a fit to this particular year.
# Kept well clear of the title/top edge (y <= 24) so it never collides.
t0 = n // 3
ax.annotate("", xy=(t0 + 32, -6), xytext=(t0, -11),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.3))
ax.text(t0 + 35, -10, "~0.75 deg/day\nnorthward propagation", fontsize=8, va="center")

ax.set_xticks(month_starts_idx)
ax.set_xticklabels([dates[i].strftime("%b") for i in month_starts_idx])
ax.set_ylabel("Latitude")
ax.set_xlabel("Date")
ax.set_title(f"{YEAR} JJAS GPCP Precip Anomaly Hovmoller (B)", fontsize=11, fontweight="bold")
cbar = fig.colorbar(cf, ax=ax, orientation="horizontal", fraction=0.06, pad=0.14)
cbar.set_label("Precip anomaly (mm/day)")
fig.savefig(HERE / "B_horizontal_time_propagation.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ==========================================================================
# Option C: Minimalist dashboard -- time along x, latitude along y, flat
# pcolormesh (no contour lines), clean/sparse styling, plus a thin
# active/break strip under the main panel built from this pipeline's own
# PC amplitude (r = sqrt(pc1^2+pc2^2)) -- active when r exceeds a threshold.
# ==========================================================================
pc_dates, pc_r = load_pc_amplitude(YEAR)
# Align pc_r onto the same date axis as the Hovmoller panel (pc dates are a
# subset/match of the Jun-Sep window already used here).
r_lookup = dict(zip(pc_dates, pc_r))
r_aligned = np.array([r_lookup.get(d, np.nan) for d in dates])
# A fixed sigma-unit cutoff (e.g. r >= 1.0) turns out to mark ~75% of this
# season "active" -- not a useful split for a mockup. A median split shows
# the real day-to-day variability instead, without claiming to be the
# pipeline's actual active/break definition (that's a modeling choice to
# be settled later, not something this mockup should presume).
ACTIVE_THRESHOLD = np.nanmedian(r_aligned)
active_mask = r_aligned >= ACTIVE_THRESHOLD

fig, (ax, ax_strip) = plt.subplots(
    2, 1, figsize=(11, 6), sharex=True,
    gridspec_kw={"height_ratios": [6, 0.6], "hspace": 0.06},
)
mesh = ax.pcolormesh(np.arange(n), lat, anom.T, cmap="Spectral_r", vmin=-VMAX, vmax=VMAX, shading="auto")
ax.set_ylabel("Latitude")
ax.set_title(f"{YEAR} JJAS GPCP Precip Anomaly Hovmoller (C)", fontsize=11, fontweight="bold")
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

strip = np.where(active_mask, 1.0, 0.0).reshape(1, -1)
ax_strip.imshow(strip, cmap="Greys", vmin=0, vmax=1.6, aspect="auto",
                 extent=[-0.5, n - 0.5, 0, 1])
ax_strip.set_yticks([])
ax_strip.set_ylabel("Above-\nmedian\namp.", fontsize=7, rotation=0, ha="right", va="center")
for spine in ax_strip.spines.values():
    spine.set_visible(False)

ax_strip.set_xticks(month_starts_idx)
ax_strip.set_xticklabels([dates[i].strftime("%b") for i in month_starts_idx])
ax_strip.set_xlabel("Date")

cbar = fig.colorbar(mesh, ax=[ax, ax_strip], fraction=0.04, pad=0.02)
cbar.set_label("Precip anomaly (mm/day)", fontsize=9)
fig.savefig(HERE / "C_minimalist_dashboard_active_strip.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ==========================================================================
# Option D: Published-figure style -- time increases DOWN the y-axis
# (classic convention, matches option A's orientation but with a companion
# side panel), filled contours + black contour lines, plus a narrow side
# panel tracking the same PC amplitude r as a horizontal-bar "activity"
# index next to each date row.
# ==========================================================================
fig = plt.figure(figsize=(8.5, 9.5))
gs = fig.add_gridspec(1, 2, width_ratios=[5, 1.1], wspace=0.08)
ax = fig.add_subplot(gs[0, 0])
ax_pc = fig.add_subplot(gs[0, 1], sharey=ax)

cf = ax.contourf(lat, np.arange(n), anom, levels=21, cmap="BrBG", vmin=-VMAX, vmax=VMAX, extend="both")
ax.contour(lat, np.arange(n), anom, levels=[-10, -5, 5, 10], colors="black", linewidths=0.4, alpha=0.7)
ax.invert_yaxis()
ax.set_yticks(month_starts_idx)
ax.set_yticklabels([dates[i].strftime("%b %d") for i in month_starts_idx])
ax.set_xlabel("Latitude")
ax.set_ylabel("Date")
ax.set_title(f"{YEAR} JJAS GPCP Precip Anomaly Hovmoller (D)", fontsize=11, fontweight="bold")

ax_pc.barh(np.arange(n), r_aligned, height=1.0, color="#555555", linewidth=0)
ax_pc.set_xlabel("PC amp.", fontsize=8)
ax_pc.tick_params(labelleft=False, labelsize=8)
ax_pc.invert_yaxis()
for spine in ["top", "right"]:
    ax_pc.spines[spine].set_visible(False)

cbar = fig.colorbar(cf, ax=[ax, ax_pc], fraction=0.045, pad=0.02)
cbar.set_label("Precip anomaly (mm/day)")
fig.savefig(HERE / "D_published_style_with_pc_panel.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ==========================================================================
# Option E: Same main-panel style as D (time down, latitude on x, filled
# contours + contour lines), but with PC1 and PC2 split into their own
# side panels either side of the main plot -- PC1 on the left, PC2 on the
# right -- instead of D's single combined-amplitude panel. Each is signed
# (can go negative), so bars are colored by sign and a zero line marks the
# baseline. The left panel's axis is mirrored (flipped left-right) so its
# bars grow outward away from the main plot, matching the right panel's
# bars which also grow outward to the right -- a common layout for
# flanking a central map/section with two paired indices.
# ==========================================================================
pc_dates, pc1_vals, pc2_vals = load_pc1_pc2(YEAR)
pc1_lookup = dict(zip(pc_dates, pc1_vals))
pc2_lookup = dict(zip(pc_dates, pc2_vals))
pc1_aligned = np.array([pc1_lookup.get(d, np.nan) for d in dates])
pc2_aligned = np.array([pc2_lookup.get(d, np.nan) for d in dates])

POS_COLOR, NEG_COLOR = "#2b7a78", "#a0622d"  # teal / brown, echoing the BrBG main panel
pc1_colors = np.where(pc1_aligned >= 0, POS_COLOR, NEG_COLOR)
pc2_colors = np.where(pc2_aligned >= 0, POS_COLOR, NEG_COLOR)

fig = plt.figure(figsize=(10.5, 9.5))
gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 5, 1.1], wspace=0.08)
ax_pc1 = fig.add_subplot(gs[0, 0])
ax = fig.add_subplot(gs[0, 1], sharey=ax_pc1)
ax_pc2 = fig.add_subplot(gs[0, 2], sharey=ax)

cf = ax.contourf(lat, np.arange(n), anom, levels=21, cmap="BrBG", vmin=-VMAX, vmax=VMAX, extend="both")
ax.contour(lat, np.arange(n), anom, levels=[-10, -5, 5, 10], colors="black", linewidths=0.4, alpha=0.7)
ax.set_xlabel("Latitude")
ax.set_title(f"{YEAR} JJAS GPCP Precip Anomaly Hovmoller (E)", fontsize=11, fontweight="bold")
ax.tick_params(labelleft=False)

ax_pc1.barh(np.arange(n), pc1_aligned, height=1.0, color=pc1_colors, linewidth=0)
ax_pc1.axvline(0, color="black", linewidth=0.6)
ax_pc1.invert_xaxis()  # mirrored: bars grow away from the main panel, to the left
ax_pc1.set_xlabel("PC1", fontsize=9)
ax_pc1.set_yticks(month_starts_idx)
ax_pc1.set_yticklabels([dates[i].strftime("%b %d") for i in month_starts_idx])
ax_pc1.set_ylabel("Date")
for spine in ["top", "right"]:
    ax_pc1.spines[spine].set_visible(False)

ax_pc2.barh(np.arange(n), pc2_aligned, height=1.0, color=pc2_colors, linewidth=0)
ax_pc2.axvline(0, color="black", linewidth=0.6)
ax_pc2.set_xlabel("PC2", fontsize=9)
ax_pc2.tick_params(labelleft=False, labelsize=8)
for spine in ["top", "right"]:
    ax_pc2.spines[spine].set_visible(False)

# Shared y-axis increases downward across all 3 panels (classic convention,
# matching A/D); inverting once on the shared axis is enough for all of them.
ax.invert_yaxis()

cbar = fig.colorbar(cf, ax=[ax_pc1, ax, ax_pc2], fraction=0.035, pad=0.02)
cbar.set_label("Precip anomaly (mm/day)")
fig.savefig(HERE / "E_dual_pc1_pc2_panels.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("done")
