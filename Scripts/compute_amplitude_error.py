"""
Normalised absolute amplitude error from the saved forecast-vs-observed PC pairs.

For each lead day: mean over initial dates of |A_obs - A_fcst| / std(A_obs), where
A = sqrt(PC1^2 + PC2^2) and std(A_obs) is taken over the full training record.
Writes amp_error_by_lead.csv, amp_error_summary.csv and amp_error_curves.png to
data/forecasts/skill/.

    python scripts/compute_amplitude_error.py
    python scripts/compute_amplitude_error.py --sources GPCP --lead-min 1 --lead-max 30
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1].resolve()))

from utils import skill  # noqa: E402
from utils.plotting import plot_amplitude_error_curves  # noqa: E402

logger = logging.getLogger("compute_amplitude_error")


def parse_args():
    p = argparse.ArgumentParser(description="Normalised absolute amplitude error by lead day.")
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

    obs_std = {src: skill.amplitude_std(src) for src in sorted(pairs["source"].unique())}
    by_lead = skill.amplitude_error_by_lead(pairs, obs_std)
    summary = skill.summarize_amplitude_error(by_lead, obs_std, args.lead_min, args.lead_max)

    skill.SKILL_DIR.mkdir(parents=True, exist_ok=True)
    by_lead_path = skill.SKILL_DIR / "amp_error_by_lead.csv"
    summary_path = skill.SKILL_DIR / "amp_error_summary.csv"
    plot_path = skill.SKILL_DIR / "amp_error_curves.png"
    by_lead.to_csv(by_lead_path, index=False)
    summary.to_csv(summary_path, index=False)
    plot_amplitude_error_curves(by_lead, summary, output_path=plot_path)

    logger.info("Wrote %s, %s and %s", by_lead_path, summary_path, plot_path)
    for _, row in summary.iterrows():
        logger.info("%s: mean amplitude error %.3f over leads %d-%d (%d leads), observed amplitude std %.3f",
                    row["source"], row["mean_amp_error"], row["lead_min"], row["lead_max"],
                    row["n_leads"], row["obs_amp_std"])


if __name__ == "__main__":
    main()
