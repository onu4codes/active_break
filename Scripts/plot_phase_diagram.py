"""
Plot a MISO phase-space diagram (PC1 vs PC2) in the "polar / clock" style:
angle = phase (direction in PC1-PC2 space), radius = amplitude. Two curved
circumferential bands sit outside the shaded phase wedges -- an inner band
naming each 45-degree phase (P1-P8) and an outer band naming the 4 regions
those phases group into (2 adjacent phases per region, 90 degrees each) --
both built from the paper's own Figure 8 phase/geography convention
(Suhas, E. et al. 2012, "An Indian monsoon intraseasonal oscillations
(MISO) clock...", Climate Dynamics).

This design ("Option D") was one of 4 mockup styles explored and reviewed
with the user in phase_diagram_drafts/make_mockups.py, then refined there
(corrected phase->angle mapping, curved dial text, thinner phase band,
turbo colormap, horizontal month-ticked colorbar) before being promoted
here as the production plotting script.

`plot_phase_diagram()` takes plain pc1/pc2/dates arrays rather than a
specific file format, so the same function can later plot a single
forecast's phase diagram once that forecast's PCs are produced by
projecting onto the saved EOF basis -- it doesn't care whether the PCs
came from the historical record or a live run.

CLI usage:
    python scripts/plot_phase_diagram.py --source GPCP --year 2015
    python scripts/plot_phase_diagram.py --input data/indices/pcs_imerg.nc --year 2010 2015
    python scripts/plot_phase_diagram.py --source GPCP                    # every year in the file
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parents[1].resolve()
sys.path.insert(0, str(REPO_ROOT))

import argparse
import logging

import netCDF4 as nc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe: save figures without needing a display
import matplotlib.pyplot as plt

LOG_FILE = REPO_ROOT / "logs" / "phase_diagram.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# Pre-computed PC files, as produced by scripts/create_miso_indices.py.
DEFAULT_INPUT = {
    "GPCP": REPO_ROOT / "data" / "indices" / "pcs_gpcp.nc",
    "IMERG": REPO_ROOT / "data" / "indices" / "pcs_imerg.nc",
}
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "indices" / "phase_diagrams"

LIM = 4  # axis radius; PCs are normalized by their std, so this comfortably
         # covers the typical amplitude range seen across the 4 mockups.

# The paper's Figure 8 groups the 8 phases into 4 regions, each spanning 2
# adjacent phases / 90 degrees of the circle.
REGION_BAND = {
    0: "Foothills & Southern Indian Ocean",   # phases 8 & 1
    90: "Central India & North India",        # phases 6 & 7
    180: "Peninsular India & Central India",  # phases 4 & 5
    270: "Southern Tip & Indian Ocean",       # phases 2 & 3
}


def phase_center_deg(k):
    """Standard CCW-from-East polar angle (matplotlib convention used by our
    `projection="polar"` axes, with theta_zero_location="E" and
    theta_direction=1/CCW) for the center of phase k's 45-degree wedge.

    Derived from the paper's own Figure 8, whose axis labels place phase k's
    wedge center at 22.5 + 45*(k-1) degrees measured CLOCKWISE from East.
    Converting clockwise-from-East to our counter-clockwise-from-East
    convention (theta_ccw = 360 - theta_cw, then taken mod 360) gives this.
    A naive `22.5 + 45*(k-1)` used directly as if it were already CCW is a
    mirror image of the real phase layout across the East-West axis."""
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


def load_pcs(path):
    """Load pc1, pc2 and their dates from a MISO PC netCDF file (as produced
    by scripts/create_miso_indices.py). Dates are decoded via the file's own
    `time:units`/`calendar` attributes (via `nc.num2date`) rather than a
    hardcoded epoch, so this keeps working if that convention ever changes.

    Returns (pc1, pc2, dates) as a numpy array, numpy array, DatetimeIndex.
    """
    ds = nc.Dataset(path)
    pc1 = ds.variables["pc1"][:].astype(float)
    pc2 = ds.variables["pc2"][:].astype(float)
    time_var = ds.variables["time"]
    calendar = getattr(time_var, "calendar", "standard")
    raw_dates = nc.num2date(time_var[:], units=time_var.units, calendar=calendar)
    dates = pd.DatetimeIndex(pd.to_datetime([d.isoformat() for d in raw_dates]))
    ds.close()
    return pc1, pc2, dates


def select_year(pc1, pc2, dates, year):
    """Subset pc1/pc2/dates to a single calendar year (one JJAS season)."""
    mask = dates.year == year
    return pc1[mask], pc2[mask], dates[mask]


def plot_phase_diagram(pc1, pc2, dates, label="", output_path=None, lim=LIM):
    """Render one MISO phase diagram for the given PCs and return either the
    saved PNG path (if output_path is given) or the Figure itself (for
    interactive/notebook use, e.g. previewing a single forecast run).

    pc1, pc2 : 1-D arrays of normalized PC1/PC2 values, same length
    dates    : matching 1-D array/DatetimeIndex of dates -- used to color
               the trajectory day-by-day and to tick the colorbar by month
    label    : short string stamped in the lower-right corner, e.g.
               "2015 JJAS - GPCP"
    """
    pc1 = np.asarray(pc1, dtype=float)
    pc2 = np.asarray(pc2, dtype=float)
    dates = pd.DatetimeIndex(dates)
    n = len(pc1)
    if n == 0:
        raise ValueError("plot_phase_diagram received no data points")
    if len(pc2) != n or len(dates) != n:
        raise ValueError("pc1, pc2 and dates must all be the same length")

    theta = np.arctan2(pc2, pc1)
    r = np.sqrt(pc1 ** 2 + pc2 ** 2)

    fig = plt.figure(figsize=(8.5, 8.5))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    # Drop the auto degree labels (0/45/90/.../315) -- they sit at the same
    # radius as the curved bands below and collide with them, and they're
    # redundant once P1-P8 and the region names are both on the plot.
    ax.set_xticklabels([])

    sector_colors = plt.cm.Pastel1(np.linspace(0, 1, 8))
    for k in range(1, 9):
        c = phase_center_deg(k)
        ax.bar(np.radians(c), lim, width=np.radians(45), bottom=0,
               color=sector_colors[k - 1], alpha=0.35, zorder=0)

    # "turbo" instead of "viridis" -- much higher local color contrast
    # between neighboring days, which matters since day-to-day movement
    # along the trajectory is the whole point of the color encoding.
    sc = ax.scatter(theta, r, c=np.arange(n), cmap="turbo", s=18, zorder=3)
    ax.plot(theta, r, "-", color="gray", linewidth=0.8, alpha=0.6, zorder=2)
    ax.plot(theta[0], r[0], "o", color="black", markersize=9, zorder=4)
    # Radial limit extended well past `lim` so there's room, outside the
    # shaded sectors, for both the phase band and the region band.
    ax.set_ylim(0, lim * 1.42)

    phase_band_r = lim * 1.14
    region_band_r = lim * 1.32

    # Thin phase band: small, non-bold glyphs read as a slim ring rather
    # than a thick one, while staying legible against the shaded wedges.
    for k in range(1, 9):
        draw_curved_text(fig, ax, f"P{k}", phase_center_deg(k), phase_band_r,
                          fontsize=9, fontweight="normal")
    for ang, txt in REGION_BAND.items():
        draw_curved_text(fig, ax, txt, ang, region_band_r, fontsize=10)

    # Horizontal colorbar below the plot, ticked by calendar month (the
    # 1st of each month present) rather than a raw day-of-season index.
    # If multiple years are present (e.g. plotting a multi-year stretch),
    # each tick also carries its year to disambiguate.
    month_starts = [i for i in range(n) if dates[i].day == 1]
    if not month_starts:
        month_starts = [0]
    multi_year = dates.year.nunique() > 1
    fmt = "%B %Y" if multi_year else "%B"
    month_labels = [dates[i].strftime(fmt) for i in month_starts]

    cbar = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.08)
    cbar.set_ticks(month_starts)
    cbar.set_ticklabels(month_labels)
    cbar.ax.tick_params(labelsize=9)

    if label:
        fig.text(0.83, 0.06, label, ha="center", fontsize=10, fontweight="bold",
                  bbox=dict(boxstyle="round", facecolor="white", edgecolor="#999999"))

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved phase diagram to %s", output_path)
        return output_path

    return fig


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot MISO PC1/PC2 phase diagrams (polar, curved dual-band style)."
    )
    parser.add_argument(
        "--source", choices=sorted(DEFAULT_INPUT), default="GPCP",
        help="Which pre-computed PC file to read (data/indices/pcs_<source>.nc). "
             "Ignored if --input is given.",
    )
    parser.add_argument(
        "--input", type=Path, default=None,
        help="Path to a PC netCDF file (pc1/pc2/time variables) to use instead of --source's default.",
    )
    parser.add_argument(
        "--year", type=int, nargs="+", default=None,
        help="One or more JJAS season years to plot. Defaults to every year found in the file.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="Directory to save the generated PNG(s).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = args.input or DEFAULT_INPUT[args.source]
    source_label = args.source if args.input is None else Path(input_path).stem

    logger.info("Loading PCs from %s", input_path)
    pc1, pc2, dates = load_pcs(input_path)

    years = args.year or sorted(set(dates.year))
    logger.info("Plotting %d year(s): %s", len(years), years)

    for year in years:
        y_pc1, y_pc2, y_dates = select_year(pc1, pc2, dates, year)
        if len(y_pc1) == 0:
            logger.warning("No data found for year %s -- skipping", year)
            continue
        out_path = args.output_dir / f"phase_diagram_{source_label}_{year}.png"
        plot_phase_diagram(
            y_pc1, y_pc2, y_dates,
            label=f"{year} JJAS - {source_label}",
            output_path=out_path,
        )


if __name__ == "__main__":
    main()
