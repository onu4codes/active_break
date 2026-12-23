"""
The EEOF machinery shared between training (create_miso_indices.py,
which fits the EOF basis from scratch over 24 seasons) and the
operational forecast pipeline (which only ever projects new data onto an
already-fitted basis). Keeping both in one module means the "center,
project, normalize" step that turns the training lag matrix into the
saved PCs is the exact same code a single forecast day's lag vector goes
through -- there is no second implementation of that projection that
could quietly drift from the one the saved basis was actually built
with.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import column_mean_path, miso_eof_path, pc_std_path
from .season import SEASON_START


def build_lag_matrix_forward(precip, years, lag, pc_start, pc_len, season_len):
    """
    precip : (time, space), whole seasons of season_len days (SEASON_START..SEASON_END), one per year.
    For each base day d in the season (pc_len days from pc_start), builds a forward lag
    window: block k holds precipitation on day d + k, so block 0 always holds day d itself,
    and block `lag` holds day d + lag, the labelled date. Every window lies inside its own season.
        Returns:
        x     : (space * (lag + 1), n_seasons * pc_len)
        dates : DatetimeIndex, one date per column (the labelled date d + lag)
    """
    n_time, n_space = precip.shape
    n_seasons = n_time // season_len
    if n_seasons != len(years):
        raise ValueError(f"{n_seasons} seasons in the data but {len(years)} years given.")

    n_dates = n_seasons * pc_len
    x = np.empty((n_space * (lag + 1), n_dates), dtype=precip.dtype)

    col = 0
    for s in range(n_seasons):
        season = precip[s * season_len:(s + 1) * season_len]      # (season_len, space)
        for d in range(pc_start, pc_start + pc_len):                # d: base-day index within the season (SEASON_START + d)
            window = season[d:d + lag + 1]                          # (lag + 1, space), day d first
            x[:, col] = window.reshape(-1)
            col += 1

    # Each window is labelled by its LAST day: base day (SEASON_START + pc_start + k) plus lag.
    label_offsets = pd.to_timedelta(np.arange(pc_start, pc_start + pc_len) + lag, unit="D")
    dates = pd.DatetimeIndex(
        np.concatenate([(pd.Timestamp(f"{yr}-{SEASON_START}") + label_offsets).values for yr in years])
    )
    return x, dates


def build_lag_vector_forward(precip, start_idx, lag):
    """The single-window analogue of build_lag_matrix_forward, for the
    operational pipeline: given one forecast's (time, space)
    longitude-averaged anomaly field and a lead-day index `start_idx`,
    returns the (space*(lag+1),) forward lag vector for that one day --
    block k holds precip at start_idx+k, exactly like one column of
    build_lag_matrix_forward's `x`. Raises if the forecast doesn't reach
    start_idx+lag (there's no lead day far enough out to fill the window);
    the operational pipeline's own minimum-lead-time check should keep
    this from firing in practice, but it's cheap insurance.
    """
    n_time = precip.shape[0]
    if start_idx + lag >= n_time:
        raise ValueError(
            f"Forecast has only {n_time} lead days, not enough for a window starting "
            f"at index {start_idx} with lag {lag} (needs index {start_idx + lag})."
        )
    window = precip[start_idx:start_idx + lag + 1]
    return window.reshape(-1)


def compute_covariance_matrix(x, ddof=1):
    x_mean = np.nanmean(x, axis=1, keepdims=True)
    x_centered = x - x_mean
    cov_matrix = (x_centered @ x_centered.T) / (x.shape[1] - ddof)
    return cov_matrix, x_mean


def compute_eof(cov, neof=2):
    egn_values, egn_vecs = np.linalg.eigh(cov)
    order = np.argsort(egn_values)[::-1]
    egn_values = egn_values[order]
    egn_vecs = egn_vecs[:, order]
    eof = egn_vecs[:, :neof].T                     # shape (neof, n)
    pcvar = 100 * egn_values / np.sum(egn_values)
    return eof, pcvar[:neof], egn_values


def reshape_eof_by_lag(eof, nlat, NL):
    """Reshapes (neof, nlat*NL) -> (neof, NL, nlat)."""
    neof = eof.shape[0]
    return eof.reshape(neof, NL, nlat)


def load_eof_basis(source):
    """Load one source's saved (eof, column_mean, pc_std), as written by
    create_miso_indices.py's main() -- everything the operational pipeline
    needs to project a new lag vector onto that source's trained basis."""
    eof = np.load(miso_eof_path(source))
    column_mean = np.load(column_mean_path(source))
    pc_std = np.load(pc_std_path(source))
    return eof, column_mean, pc_std


def project_onto_eof(lag_vector_or_matrix, eof, column_mean, pc_std):
    """Center by `column_mean`, project onto `eof` (neof, space*(lag+1)),
    and normalize by `pc_std` -- the exact three-step "center, project,
    normalize" used to turn the training lag matrix into the saved PCs in
    create_miso_indices.py's main(). Accepts either a single lag vector,
    shape (space*(lag+1),), or a whole lag matrix, shape
    (space*(lag+1), n_dates); returns shape (neof,) or (neof, n_dates)
    to match.
    """
    x = np.asarray(lag_vector_or_matrix, dtype=float)
    single = x.ndim == 1
    if single:
        x = x[:, None]
    x_anomaly = x - column_mean
    pcs = eof @ x_anomaly
    pcs_norm = pcs / pc_std[:, None]
    return pcs_norm[:, 0] if single else pcs_norm
