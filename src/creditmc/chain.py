"""Phase 2: static (time-homogeneous) Markov chain on delinquency states."""
import numpy as np
import polars as pl

from creditmc.panel import STATES

TRANSIENT = STATES[:4]          # Current, 30DPD, 60DPD, 90+DPD
DEFAULT = STATES.index("Default")
MIN_CELL = 30                   # cells with 0 < n < MIN_CELL are flagged as thin


def transition_counts(panel: pl.LazyFrame, by: str | None = None) -> pl.DataFrame:
    """Observed one-month transitions: [by], prev_state, state, n."""
    keys = ([by] if by else []) + ["prev_state", "state"]
    return (panel.filter(pl.col("prev_state").is_not_null() & pl.col("state").is_not_null())
            .group_by(keys).agg(n=pl.len())
            .with_columns(pl.col("prev_state", "state").cast(pl.String)).collect())


def count_matrix(counts: pl.DataFrame) -> np.ndarray:
    """6x6 count matrix in STATES order from long counts (one segment)."""
    C = np.zeros((len(STATES), len(STATES)))
    for f, t, n in counts.select("prev_state", "state", "n").iter_rows():
        C[STATES.index(f), STATES.index(t)] += n
    return C


def transition_matrix(C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-normalised MLE P and its multinomial standard errors. Absorbing rows are identity."""
    rows = C.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        P = np.where(rows > 0, C / rows, 0.0)
        se = np.where(rows > 0, np.sqrt(P * (1 - P) / rows), np.nan)
    for i, s in enumerate(STATES):
        if s not in TRANSIENT:
            P[i] = np.eye(len(STATES))[i]
            se[i] = 0.0
    if not np.allclose(P[: len(TRANSIENT)].sum(axis=1), 1):
        raise ValueError("a transient state has no observed transitions in this segment")
    return P, se


def absorption(P: np.ndarray) -> dict[str, np.ndarray]:
    """Fundamental matrix N=(I-Q)^-1, expected months to absorption N·1, absorption probabilities B=N·R."""
    k = len(TRANSIENT)
    Q, R = P[:k, :k], P[:k, k:]
    N = np.linalg.inv(np.eye(k) - Q)
    return {"N": N, "months_to_absorption": N.sum(axis=1), "B": N @ R}  # B columns: Prepaid, Default


def horizon_pd(P: np.ndarray, months: int) -> np.ndarray:
    """Cumulative P(Default by month h | start state), shape (months, 6). Default is absorbing, so P^h[:, D] is cumulative."""
    out, Ph = np.empty((months, len(STATES))), np.eye(len(STATES))
    for h in range(months):
        Ph = Ph @ P
        out[h] = Ph[:, DEFAULT]
    return out


def summarise(P: np.ndarray, C: np.ndarray) -> pl.DataFrame:
    """Per transient start state: 12m PD, lifetime PD and prepay probability, expected months, row count."""
    a = absorption(P)
    return pl.DataFrame({
        "start_state": TRANSIENT,
        "n_from_state": C[: len(TRANSIENT)].sum(axis=1).astype(int),
        "pd_12m": horizon_pd(P, 12)[-1, : len(TRANSIENT)],
        "pd_lifetime": a["B"][:, 1],
        "prepay_lifetime": a["B"][:, 0],
        "months_to_absorption": a["months_to_absorption"],
    })
