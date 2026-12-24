"""
Forecast skill from the saved forecast-vs-observed PC pairs.

Writes bcc_by_lead.csv and bcc_summary.csv, and plots BCC against lead day with
each source's Fisher-z mean. Run it after any forecast batch.

    python scripts/compute_bcc.py
    python scripts/compute_bcc.py --sources GPCP --lead-min 1 --lead-max 30
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1].resolve()))

from utils import skill  # noqa: E402
from utils.plotting import plot_bcc_curves  # noqa: E402

logger = logging.getLogger("compute_bcc")


def parse_args():
    p = argparse.ArgumentParser(description="BCC skill by lead day, with Fisher-z means.")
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

    by_lead = skill.bcc_by_lead(pairs)
    summary = skill.summarize(by_lead, args.lead_min, args.lead_max)

    skill.SKILL_DIR.mkdir(parents=True, exist_ok=True)
    by_lead_path = skill.SKILL_DIR / "bcc_by_lead.csv"
    summary_path = skill.SKILL_DIR / "bcc_summary.csv"
    plot_path = skill.SKILL_DIR / "bcc_curves.png"
    by_lead.to_csv(by_lead_path, index=False)
    summary.to_csv(summary_path, index=False)
    plot_bcc_curves(by_lead, summary, output_path=plot_path)

    logger.info("Wrote %s, %s and %s", by_lead_path, summary_path, plot_path)
    for _, row in summary.iterrows():
        logger.info("%s: Fisher mean BCC %.3f over leads %d-%d (%d leads)",
                    row["source"], row["fisher_mean_bcc"], row["lead_min"], row["lead_max"], row["n_leads"])


if __name__ == "__main__":
    main()
