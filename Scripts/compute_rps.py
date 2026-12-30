"""
Ranked probability score (RPS) for phase adherence of the ensemble, by lead day and phase.

For each case, P_j is the fraction of members in phase j (1-8) and O is the observed phase
(one-hot). RPS = 1/(m-1) * sum over the first m-1 cumulative categories of (Pcum - Ocum)^2,
so it runs from 0 (best) to 1 (worst). No threshold is applied.

Writes to data/forecasts/skill/:
  rps_by_lead.csv, rps_by_phase.csv, rps_summary.csv, rps_phase_summary.csv
  rps_rings_<source>.png          lead rings (one per lead) plus outer mean ring
  rps_phase_by_lead_<source>.png  RPS per observed phase across lead days, 8 lines per source
  rps_phase_lines.png             mean RPS per phase, one line per source

    python scripts/compute_rps.py
    python scripts/compute_rps.py --sources GPCP --lead-min 1 --lead-max 30
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1].resolve()))

from utils import skill  # noqa: E402
from utils.plotting import (plot_pac_lead_rings, plot_pac_phase_lines,  # noqa: E402
                            plot_pac_phase_by_lead)

logger = logging.getLogger("compute_rps")

RPS_CMAP = "RdBu"   # red = low RPS (good), blue = high RPS (bad)
RPS_CBAR = "RPS (lead rings); outer ring = mean across leads (0 best, 1 worst)"


def parse_args():
    p = argparse.ArgumentParser(description="RPS of the ensemble for phase adherence.")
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

    by_lead, by_phase = skill.rps_tables(members)
    summary = skill.summarize_by_lead(by_lead, "rps", "mean_rps", args.lead_min, args.lead_max)
    phase_summary = skill.summarize_phase_by_lead(by_phase, "rps", "mean_rps",
                                                  args.lead_min, args.lead_max)

    out = skill.SKILL_DIR
    out.mkdir(parents=True, exist_ok=True)
    by_lead.to_csv(out / "rps_by_lead.csv", index=False)
    by_phase.to_csv(out / "rps_by_phase.csv", index=False)
    summary.to_csv(out / "rps_summary.csv", index=False)
    phase_summary.to_csv(out / "rps_phase_summary.csv", index=False)

    n_rings = 0
    for src, g in by_phase.groupby("source"):
        lead_values = {}
        for lead, gl in g.groupby("lead_day"):
            lead_values[int(lead)] = [gl.loc[gl["phase"] == k, "rps"].mean()
                                      if (gl["phase"] == k).any() else float("nan")
                                      for k in range(1, 9)]
        gs = phase_summary[phase_summary["source"] == src].sort_values("phase")
        rng = f"leads {int(gs['lead_min'].iloc[0])}-{int(gs['lead_max'].iloc[0])}"
        plot_pac_lead_rings(lead_values, gs["mean_rps"].values,
                            f"RPS by phase and lead, {src}, {rng}",
                            output_path=out / f"rps_rings_{src}.png",
                            cmap_name=RPS_CMAP, vmin=0, vmax=1, cbar_label=RPS_CBAR)
        plot_pac_phase_by_lead(g, src, output_path=out / f"rps_phase_by_lead_{src}.png",
                               value_col="rps", ylabel="RPS", ylim=(0, 1))
        n_rings = len(lead_values)

    plot_pac_phase_lines(phase_summary, output_path=out / "rps_phase_lines.png",
                         column="mean_rps", ylabel="Mean RPS across leads", ylim=(0, 1))

    logger.info("Wrote RPS CSVs, %d lead rings per source (last source) and line plots to %s",
                n_rings, out)
    for _, row in summary.iterrows():
        logger.info("%s: mean RPS %.4f over leads %d-%d (%d leads)",
                    row["source"], row["mean_rps"], row["lead_min"], row["lead_max"], row["n_leads"])


if __name__ == "__main__":
    main()
