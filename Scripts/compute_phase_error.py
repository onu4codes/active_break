"""
Phase error from the saved forecast-vs-observed PC pairs, in degrees.

Per case the signed phase difference is atan2(o1*f2 - o2*f1, o1*f1 + o2*f2). For each
lead day the script reports the mean of the absolute angle (main metric) and the mean
of the signed angle. No threshold is applied. Writes phase_error_by_lead.csv,
phase_error_summary.csv and phase_error_curves.png to data/forecasts/skill/.

    python scripts/compute_phase_error.py
    python scripts/compute_phase_error.py --sources GPCP --lead-min 1 --lead-max 30
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1].resolve()))

from utils import skill  # noqa: E402
from utils.plotting import plot_phase_error_curves  # noqa: E402

logger = logging.getLogger("compute_phase_error")


def parse_args():
    p = argparse.ArgumentParser(description="Phase error by lead day, in degrees.")
    p.add_argument("--sources", nargs="+", default=["GPCP", "IMERG"],
                   help="Sources to include (default: GPCP IMERG).")
    p.add_argument("--lead-min", type=int, default=None,
                   help="First lead day in the averaging range (default: first lead present).")
    p.add_argument("--lead-max", type=int, default=None,
                   help="Last lead day in the averaging range (default: last lead present).")
    return p.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args()
    sources = [s.upper() for s in args.sources]

    pairs = skill.read_pairs()
    pairs = pairs[pairs["source"].isin(sources)]
    if pairs.empty:
        raise SystemExit(f"No forecast pairs for {sources} in {skill.PAIRS_CSV}.")

    by_lead = skill.phase_error_by_lead(pairs)
    summary = skill.summarize_phase_error(by_lead, args.lead_min, args.lead_max)

    skill.SKILL_DIR.mkdir(parents=True, exist_ok=True)
    by_lead_path = skill.SKILL_DIR / "phase_error_by_lead.csv"
    summary_path = skill.SKILL_DIR / "phase_error_summary.csv"
    plot_path = skill.SKILL_DIR / "phase_error_curves.png"
    by_lead.to_csv(by_lead_path, index=False)
    summary.to_csv(summary_path, index=False)
    plot_phase_error_curves(by_lead, summary, output_path=plot_path)

    logger.info("Wrote %s, %s and %s", by_lead_path, summary_path, plot_path)
    for _, row in summary.iterrows():
        logger.info("%s: mean absolute phase error %.1f deg, mean signed %.1f deg over leads %d-%d (%d leads)",
                    row["source"], row["mean_abs_phase_error_deg"], row["mean_signed_phase_error_deg"],
                    row["lead_min"], row["lead_max"], row["n_leads"])


if __name__ == "__main__":
    main()
