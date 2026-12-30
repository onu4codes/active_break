"""
Continuous ranked probability score (CRPS) for the ensemble members, by lead day.

For each case (source, initial date, target date) the members' bivariate PCs are compared
with the observed PCs using Euclidean distances:
    CRPS = mean_i |f_i - o|  -  1/(2 M^2) * sum_i sum_j |f_i - f_j|
Per-lead CRPS is the mean over cases; the summary is the plain mean across leads.
No threshold is applied. Lower is better.

Reads data/forecasts/skill/ensemble_pairs.csv (written by run_forecast_pipeline.py --ensemble true).
Writes to data/forecasts/skill/:
  crps_by_lead.csv, crps_summary.csv, crps_by_lead.png

    python scripts/compute_crps.py
    python scripts/compute_crps.py --sources GPCP --lead-min 1 --lead-max 30
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1].resolve()))

from utils import skill  # noqa: E402
from utils.plotting import plot_crps_by_lead  # noqa: E402

logger = logging.getLogger("compute_crps")


def parse_args():
    p = argparse.ArgumentParser(description="CRPS of the ensemble members by lead day.")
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

    members = skill.read_member_pairs()
    members = members[members["source"].isin(sources)]
    if members.empty:
        raise SystemExit(f"No ensemble member pairs for {sources} in {skill.MEMBER_PAIRS_CSV}.")

    by_lead = skill.crps_by_lead(members)
    summary = skill.summarize_by_lead(by_lead, "crps", "mean_crps", args.lead_min, args.lead_max)

    out = skill.SKILL_DIR
    out.mkdir(parents=True, exist_ok=True)
    by_lead.to_csv(out / "crps_by_lead.csv", index=False)
    summary.to_csv(out / "crps_summary.csv", index=False)
    plot_crps_by_lead(by_lead, output_path=out / "crps_by_lead.png")

    logger.info("Wrote crps_by_lead.csv, crps_summary.csv and crps_by_lead.png to %s", out)
    for _, row in summary.iterrows():
        logger.info("%s: mean CRPS %.4f over leads %d-%d (%d leads)",
                    row["source"], row["mean_crps"], row["lead_min"], row["lead_max"], row["n_leads"])


if __name__ == "__main__":
    main()
