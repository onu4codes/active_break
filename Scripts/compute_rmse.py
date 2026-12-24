"""
Forecast RMSE from the saved forecast-vs-observed PC pairs.

Combined bivariate RMSE for each lead day, plus the plain mean across leads.
Writes rmse_by_lead.csv, rmse_summary.csv and rmse_curves.png to data/forecasts/skill/.

    python scripts/compute_rmse.py
    python scripts/compute_rmse.py --sources GPCP --lead-min 1 --lead-max 30
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1].resolve()))

from utils import skill  # noqa: E402
from utils.plotting import plot_rmse_curves  # noqa: E402

logger = logging.getLogger("compute_rmse")


def parse_args():
    p = argparse.ArgumentParser(description="Bivariate RMSE by lead day, with the mean across leads.")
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

    by_lead = skill.rmse_by_lead(pairs)
    summary = skill.summarize_rmse(by_lead, args.lead_min, args.lead_max)

    skill.SKILL_DIR.mkdir(parents=True, exist_ok=True)
    by_lead_path = skill.SKILL_DIR / "rmse_by_lead.csv"
    summary_path = skill.SKILL_DIR / "rmse_summary.csv"
    plot_path = skill.SKILL_DIR / "rmse_curves.png"
    by_lead.to_csv(by_lead_path, index=False)
    summary.to_csv(summary_path, index=False)
    plot_rmse_curves(by_lead, summary, output_path=plot_path)

    logger.info("Wrote %s, %s and %s", by_lead_path, summary_path, plot_path)
    for _, row in summary.iterrows():
        logger.info("%s: mean RMSE %.3f over leads %d-%d (%d leads)",
                    row["source"], row["mean_rmse"], row["lead_min"], row["lead_max"], row["n_leads"])


if __name__ == "__main__":
    main()
