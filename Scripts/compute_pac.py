"""
Phase adherence coefficient (PAC) from the saved forecast-vs-observed PC pairs.

Each observed and forecast PC is snapped to the centre of the phase it falls in
(phases as drawn in utils/phase_diagram.py), and PAC is the mean dot product of
the two unit vectors over the cases. No amplitude cut-off is applied.

Writes to data/forecasts/skill/:
  pac_by_lead.csv, pac_by_phase.csv, pac_summary.csv, pac_phase_summary.csv
  pac_rings_<source>.png                lead rings (one per lead) plus outer mean ring
  pac_phase_lines.png                   mean PAC per phase, one line per source
  pac_phase_by_lead_<source>.png        PAC per phase across lead days, 8 lines per source

    python scripts/compute_pac.py
    python scripts/compute_pac.py --sources GPCP --lead-min 1 --lead-max 30
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1].resolve()))

from utils import skill  # noqa: E402
from utils.plotting import plot_pac_lead_rings, plot_pac_phase_lines, plot_pac_phase_by_lead  # noqa: E402

logger = logging.getLogger("compute_pac")


def parse_args():
    p = argparse.ArgumentParser(description="Phase adherence coefficient by lead and phase.")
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

    by_lead, by_phase = skill.pac_tables(pairs)
    summary, phase_summary = skill.summarize_pac(by_lead, by_phase, args.lead_min, args.lead_max)

    out = skill.SKILL_DIR
    pac_dir = out
    pac_dir.mkdir(parents=True, exist_ok=True)
    by_lead.to_csv(out / "pac_by_lead.csv", index=False)
    by_phase.to_csv(out / "pac_by_phase.csv", index=False)
    summary.to_csv(out / "pac_summary.csv", index=False)
    phase_summary.to_csv(out / "pac_phase_summary.csv", index=False)

    for src, g in by_phase.groupby("source"):
        lead_values = {}
        for lead, gl in g.groupby("lead_day"):
            lead_values[int(lead)] = [gl.loc[gl["phase"] == k, "pac"].mean()
                                      if (gl["phase"] == k).any() else float("nan")
                                      for k in range(1, 9)]
        gs = phase_summary[phase_summary["source"] == src].sort_values("phase")
        rng = f"leads {int(gs['lead_min'].iloc[0])}-{int(gs['lead_max'].iloc[0])}"
        plot_pac_lead_rings(lead_values, gs["mean_pac"].values,
                            f"PAC by phase and lead, {src}, {rng}",
                            output_path=pac_dir / f"pac_rings_{src}.png")
        n_wheels = len(lead_values)
    plot_pac_phase_lines(phase_summary, output_path=pac_dir / "pac_phase_lines.png")
    for src, g in by_phase.groupby("source"):
        plot_pac_phase_by_lead(g, src, output_path=pac_dir / f"pac_phase_by_lead_{src}.png")

    logger.info("Wrote CSVs, one lead-ring figure per source (last: %d leads) and the line plot to %s",
                n_wheels, pac_dir)
    for _, row in summary.iterrows():
        logger.info("%s: mean PAC %.3f over leads %d-%d (%d leads)",
                    row["source"], row["mean_pac"], row["lead_min"], row["lead_max"], row["n_leads"])


if __name__ == "__main__":
    main()
