"""
Bivariate correlation (BCC) skill for MISO forecasts.

Pairs every forecast PC with the observed PC on the same date (from the saved
pcs_<source>.nc), stores those pairs in a CSV, and aggregates them into BCC per
lead day and a Fisher-z mean across leads.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import DATA_DIR, pcs_path
from .pc_io import load_pc_series

SKILL_DIR = DATA_DIR / "forecasts" / "skill"
PAIRS_CSV = SKILL_DIR / "bcc_pairs.csv"
PAIR_COLUMNS = ["source", "ic_date", "lead_day", "target_date",
                "fcst_pc1", "fcst_pc2", "obs_pc1", "obs_pc2"]


def bcc(fcst_pc1, fcst_pc2, obs_pc1, obs_pc2):
    """Bivariate correlation over all cases: sum(f.o) / sqrt(sum|f|^2 * sum|o|^2)."""
    f1, f2, o1, o2 = (np.asarray(x, dtype=float) for x in (fcst_pc1, fcst_pc2, obs_pc1, obs_pc2))
    num = np.sum(f1 * o1 + f2 * o2)
    den = np.sqrt(np.sum(f1 ** 2 + f2 ** 2) * np.sum(o1 ** 2 + o2 ** 2))
    return float(num / den) if den > 0 else float("nan")


def fisher_mean(values):
    """tanh of the mean of atanh(values). Not clipped: a value of exactly +-1 gives +-1."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.tanh(np.mean(np.arctanh(v))))


def pair_rows(source, ic_date, fcst_pc1, fcst_pc2, fcst_dates, obs_pc1, obs_pc2, obs_dates):
    """One row per forecast day that has an observed PC on the same date.
    Lead day is the number of days from the initial date, so it follows the
    dates in the forecast file. Returns (rows, n_skipped)."""
    ic = pd.Timestamp(ic_date)
    obs = pd.DataFrame(
        {"obs_pc1": np.asarray(obs_pc1, dtype=float), "obs_pc2": np.asarray(obs_pc2, dtype=float)},
        index=pd.DatetimeIndex(obs_dates),
    )
    obs = obs[~obs.index.duplicated()]
    rows, skipped = [], 0
    for f1, f2, d in zip(fcst_pc1, fcst_pc2, pd.DatetimeIndex(fcst_dates)):
        if d not in obs.index:
            skipped += 1
            continue
        rows.append({
            "source": source,
            "ic_date": ic.strftime("%Y-%m-%d"),
            "lead_day": int((d - ic).days),
            "target_date": d.strftime("%Y-%m-%d"),
            "fcst_pc1": float(f1),
            "fcst_pc2": float(f2),
            "obs_pc1": float(obs.at[d, "obs_pc1"]),
            "obs_pc2": float(obs.at[d, "obs_pc2"]),
        })
    return rows, skipped


def write_pairs(source, ic_date, rows):
    """Replace this source's rows for this initial date, so a rerun doesn't duplicate them."""
    new = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    ic_str = pd.Timestamp(ic_date).strftime("%Y-%m-%d")
    if PAIRS_CSV.exists():
        old = pd.read_csv(PAIRS_CSV, dtype={"ic_date": str, "target_date": str})
        old = old[~((old["source"] == source) & (old["ic_date"] == ic_str))]
        out = pd.concat([old, new], ignore_index=True)
    else:
        out = new
    SKILL_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(PAIRS_CSV, index=False)
    return PAIRS_CSV


def read_pairs():
    if not PAIRS_CSV.exists():
        raise FileNotFoundError(f"No forecast pairs yet at {PAIRS_CSV}; run the forecast pipeline first.")
    return pd.read_csv(PAIRS_CSV, dtype={"ic_date": str, "target_date": str})


def bcc_by_lead(pairs):
    """BCC and number of cases for each source and lead day."""
    out = []
    for (src, lead), g in pairs.groupby(["source", "lead_day"]):
        out.append({
            "source": src,
            "lead_day": int(lead),
            "n_cases": int(len(g)),
            "bcc": bcc(g["fcst_pc1"], g["fcst_pc2"], g["obs_pc1"], g["obs_pc2"]),
        })
    return (pd.DataFrame(out, columns=["source", "lead_day", "n_cases", "bcc"])
            .sort_values(["source", "lead_day"]).reset_index(drop=True))


def summarize(by_lead, lead_min=None, lead_max=None):
    """Fisher-z mean of the per-lead BCC for each source over the chosen lead range
    (default: every lead present for that source)."""
    rows = []
    for src, g in by_lead.groupby("source"):
        lo = int(g["lead_day"].min()) if lead_min is None else lead_min
        hi = int(g["lead_day"].max()) if lead_max is None else lead_max
        sel = g[(g["lead_day"] >= lo) & (g["lead_day"] <= hi)]
        rows.append({
            "source": src,
            "lead_min": lo,
            "lead_max": hi,
            "n_leads": int(len(sel)),
            "fisher_mean_bcc": fisher_mean(sel["bcc"]),
        })
    return pd.DataFrame(rows, columns=["source", "lead_min", "lead_max", "n_leads", "fisher_mean_bcc"])


def rmse(fcst_pc1, fcst_pc2, obs_pc1, obs_pc2):
    """Combined bivariate RMSE over all cases at one lead:
    sqrt(mean((f1 - o1)^2 + (f2 - o2)^2)). PCs are already normalised, so no further scaling."""
    f1, f2, o1, o2 = (np.asarray(x, dtype=float) for x in (fcst_pc1, fcst_pc2, obs_pc1, obs_pc2))
    if f1.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((f1 - o1) ** 2 + (f2 - o2) ** 2)))


def rmse_by_lead(pairs):
    """RMSE and number of cases for each source and lead day."""
    out = []
    for (src, lead), g in pairs.groupby(["source", "lead_day"]):
        out.append({
            "source": src,
            "lead_day": int(lead),
            "n_cases": int(len(g)),
            "rmse": rmse(g["fcst_pc1"], g["fcst_pc2"], g["obs_pc1"], g["obs_pc2"]),
        })
    return (pd.DataFrame(out, columns=["source", "lead_day", "n_cases", "rmse"])
            .sort_values(["source", "lead_day"]).reset_index(drop=True))


def summarize_rmse(by_lead, lead_min=None, lead_max=None):
    """Plain mean of the per-lead RMSE for each source over the chosen lead range
    (default: every lead present for that source)."""
    rows = []
    for src, g in by_lead.groupby("source"):
        lo = int(g["lead_day"].min()) if lead_min is None else lead_min
        hi = int(g["lead_day"].max()) if lead_max is None else lead_max
        sel = g[(g["lead_day"] >= lo) & (g["lead_day"] <= hi)]
        rows.append({
            "source": src,
            "lead_min": lo,
            "lead_max": hi,
            "n_leads": int(len(sel)),
            "mean_rmse": float(sel["rmse"].mean()) if len(sel) else float("nan"),
        })
    return pd.DataFrame(rows, columns=["source", "lead_min", "lead_max", "n_leads", "mean_rmse"])


def amplitude_std(source):
    """Standard deviation of the observed amplitude A = sqrt(PC1^2 + PC2^2) over the
    full training record in pcs_<source>.nc. Used to scale the amplitude error."""
    pc1, pc2, _ = load_pc_series(pcs_path(source))
    return float(np.std(np.hypot(pc1, pc2)))


def amplitude_error(fcst_pc1, fcst_pc2, obs_pc1, obs_pc2, obs_std):
    """Normalised absolute amplitude error over all cases at one lead:
    mean(|A_obs - A_fcst|) / obs_std, with A = sqrt(PC1^2 + PC2^2)."""
    f1, f2, o1, o2 = (np.asarray(x, dtype=float) for x in (fcst_pc1, fcst_pc2, obs_pc1, obs_pc2))
    if f1.size == 0:
        return float("nan")
    a_fcst = np.hypot(f1, f2)
    a_obs = np.hypot(o1, o2)
    return float(np.mean(np.abs(a_obs - a_fcst)) / obs_std)


def amplitude_error_by_lead(pairs, obs_std_by_source):
    """Normalised absolute amplitude error and number of cases for each source and lead day.
    obs_std_by_source maps source name to its observed amplitude standard deviation."""
    out = []
    for (src, lead), g in pairs.groupby(["source", "lead_day"]):
        out.append({
            "source": src,
            "lead_day": int(lead),
            "n_cases": int(len(g)),
            "amp_error": amplitude_error(g["fcst_pc1"], g["fcst_pc2"], g["obs_pc1"], g["obs_pc2"],
                                         obs_std_by_source[src]),
        })
    return (pd.DataFrame(out, columns=["source", "lead_day", "n_cases", "amp_error"])
            .sort_values(["source", "lead_day"]).reset_index(drop=True))


def summarize_amplitude_error(by_lead, obs_std_by_source, lead_min=None, lead_max=None):
    """Plain mean of the per-lead amplitude error for each source over the chosen lead range
    (default: every lead present for that source)."""
    rows = []
    for src, g in by_lead.groupby("source"):
        lo = int(g["lead_day"].min()) if lead_min is None else lead_min
        hi = int(g["lead_day"].max()) if lead_max is None else lead_max
        sel = g[(g["lead_day"] >= lo) & (g["lead_day"] <= hi)]
        rows.append({
            "source": src,
            "lead_min": lo,
            "lead_max": hi,
            "n_leads": int(len(sel)),
            "obs_amp_std": obs_std_by_source[src],
            "mean_amp_error": float(sel["amp_error"].mean()) if len(sel) else float("nan"),
        })
    return pd.DataFrame(rows, columns=["source", "lead_min", "lead_max", "n_leads",
                                       "obs_amp_std", "mean_amp_error"])


def phase_angles(fcst_pc1, fcst_pc2, obs_pc1, obs_pc2):
    """Per-case signed phase difference in degrees, in (-180, 180].
    atan2(cross, dot) with cross = o1*f2 - o2*f1 and dot = o1*f1 + o2*f2, so the full
    circle is covered. Returns an array with one value per case."""
    f1, f2, o1, o2 = (np.asarray(x, dtype=float) for x in (fcst_pc1, fcst_pc2, obs_pc1, obs_pc2))
    cross = o1 * f2 - o2 * f1
    dot = o1 * f1 + o2 * f2
    return np.degrees(np.arctan2(cross, dot))


def phase_error_by_lead(pairs):
    """Mean absolute and mean signed phase error (degrees) and number of cases, for each
    source and lead day. No threshold is applied: every case counts."""
    out = []
    for (src, lead), g in pairs.groupby(["source", "lead_day"]):
        ang = phase_angles(g["fcst_pc1"], g["fcst_pc2"], g["obs_pc1"], g["obs_pc2"])
        out.append({
            "source": src,
            "lead_day": int(lead),
            "n_cases": int(len(g)),
            "phase_err_abs_deg": float(np.mean(np.abs(ang))) if ang.size else float("nan"),
            "phase_err_signed_deg": float(np.mean(ang)) if ang.size else float("nan"),
        })
    return (pd.DataFrame(out, columns=["source", "lead_day", "n_cases",
                                       "phase_err_abs_deg", "phase_err_signed_deg"])
            .sort_values(["source", "lead_day"]).reset_index(drop=True))


def summarize_phase_error(by_lead, lead_min=None, lead_max=None):
    """Plain mean across leads of the per-lead absolute and signed phase errors (degrees)
    for each source over the chosen lead range (default: every lead present)."""
    rows = []
    for src, g in by_lead.groupby("source"):
        lo = int(g["lead_day"].min()) if lead_min is None else lead_min
        hi = int(g["lead_day"].max()) if lead_max is None else lead_max
        sel = g[(g["lead_day"] >= lo) & (g["lead_day"] <= hi)]
        rows.append({
            "source": src,
            "lead_min": lo,
            "lead_max": hi,
            "n_leads": int(len(sel)),
            "mean_abs_phase_error_deg": float(sel["phase_err_abs_deg"].mean()) if len(sel) else float("nan"),
            "mean_signed_phase_error_deg": float(sel["phase_err_signed_deg"].mean()) if len(sel) else float("nan"),
        })
    return pd.DataFrame(rows, columns=["source", "lead_min", "lead_max", "n_leads",
                                       "mean_abs_phase_error_deg", "mean_signed_phase_error_deg"])


def _phase_centres_deg(k):
    """Centre of phase k (1-8) in degrees CCW from East, the same convention as
    utils/phase_diagram.py: (337.5 - 45 * (k - 1)) mod 360."""
    return (337.5 - 45 * (np.asarray(k) - 1)) % 360


def phase_index(pc1, pc2):
    """Phase 1-8 of a PC vector, using the wedges drawn by utils/phase_diagram.py.
    Each wedge spans 45 degrees centred on its phase centre."""
    a = np.degrees(np.arctan2(np.asarray(pc2, dtype=float), np.asarray(pc1, dtype=float))) % 360
    u = (337.5 - a) % 360
    return (np.floor((u + 22.5) / 45).astype(int) % 8) + 1


def pac_per_case(fcst_pc1, fcst_pc2, obs_pc1, obs_pc2):
    """Phase adherence per case: the dot product of the two snapped unit vectors.
    Each vector is placed at the centre of the phase it falls in, so the value is
    cos(theta_obs - theta_fcst) between those centres: 1 for the same phase, 0.71 for
    neighbouring phases, 0 two phases apart. The amplitude is not used."""
    ko = phase_index(obs_pc1, obs_pc2)
    kf = phase_index(fcst_pc1, fcst_pc2)
    return np.cos(np.radians(_phase_centres_deg(ko) - _phase_centres_deg(kf)))


def pac_tables(pairs):
    """Per-lead PAC over all cases, and PAC per observed phase, for each source and lead.
    Returns (by_lead, by_phase)."""
    p = pairs.copy()
    p["pac"] = pac_per_case(p["fcst_pc1"], p["fcst_pc2"], p["obs_pc1"], p["obs_pc2"])
    p["phase"] = phase_index(p["obs_pc1"], p["obs_pc2"])

    lead_rows = []
    for (src, lead), g in p.groupby(["source", "lead_day"]):
        lead_rows.append({"source": src, "lead_day": int(lead), "n_cases": int(len(g)),
                          "pac": float(g["pac"].mean())})
    by_lead = (pd.DataFrame(lead_rows, columns=["source", "lead_day", "n_cases", "pac"])
               .sort_values(["source", "lead_day"]).reset_index(drop=True))

    phase_rows = []
    for (src, lead, k), g in p.groupby(["source", "lead_day", "phase"]):
        phase_rows.append({"source": src, "lead_day": int(lead), "phase": int(k),
                           "n_cases": int(len(g)), "pac": float(g["pac"].mean())})
    by_phase = (pd.DataFrame(phase_rows, columns=["source", "lead_day", "phase", "n_cases", "pac"])
                .sort_values(["source", "lead_day", "phase"]).reset_index(drop=True))
    return by_lead, by_phase


def summarize_pac(by_lead, by_phase, lead_min=None, lead_max=None):
    """Plain mean across leads, over the chosen lead range, of the all-phase PAC and of
    the PAC for each phase. Returns (summary, phase_summary)."""
    rows = []
    phase_rows = []
    for src, g in by_lead.groupby("source"):
        lo = int(g["lead_day"].min()) if lead_min is None else lead_min
        hi = int(g["lead_day"].max()) if lead_max is None else lead_max
        sel = g[(g["lead_day"] >= lo) & (g["lead_day"] <= hi)]
        rows.append({"source": src, "lead_min": lo, "lead_max": hi, "n_leads": int(len(sel)),
                     "mean_pac": float(sel["pac"].mean()) if len(sel) else float("nan")})
        gp = by_phase[(by_phase["source"] == src) & (by_phase["lead_day"] >= lo) & (by_phase["lead_day"] <= hi)]
        for k in range(1, 9):
            vals = gp.loc[gp["phase"] == k, "pac"]
            phase_rows.append({"source": src, "lead_min": lo, "lead_max": hi, "phase": k,
                               "mean_pac": float(vals.mean()) if len(vals) else float("nan")})
    summary = pd.DataFrame(rows, columns=["source", "lead_min", "lead_max", "n_leads", "mean_pac"])
    phase_summary = pd.DataFrame(phase_rows, columns=["source", "lead_min", "lead_max", "phase", "mean_pac"])
    return summary, phase_summary
