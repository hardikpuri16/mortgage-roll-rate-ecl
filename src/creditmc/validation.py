"""Phase 5: out-of-time backtest, calibration by segment, discrimination, Markov assumption test, GBM benchmark."""
from datetime import date

import numpy as np
import polars as pl
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve

from creditmc import logit
from creditmc.chain import TRANSIENT
from creditmc.panel import STATES

COVID = (date(2020, 3, 1), date(2021, 12, 1))  # forbearance era, not modelled
LOAN = "loan_identifier"


# ---------- GBM benchmark ----------

class GBMOrigin:
    """Gradient-boosted next-state classifier for one origin; same covariates and predict_row interface as OriginModel,
    so logit.project runs it unchanged. Models every observed destination (no fixed shares)."""

    def __init__(self, origin: str):
        self.origin = origin
        self.features = logit.origin_features(origin)
        self.clf = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=0)

    def fit(self, df: pl.DataFrame):
        y = df["state"].cast(pl.String).replace_strict({s: i for i, s in enumerate(STATES)}, return_dtype=pl.Int64)
        self.clf.fit(logit.design(df, self.features)[:, 1:], y.to_numpy())
        return self

    def predict_row(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros((X.shape[0], len(STATES)))
        out[:, self.clf.classes_] = self.clf.predict_proba(X[:, 1:])
        return out

    def predict_hist(self, Xbase: np.ndarray, extras: dict[str, float]) -> np.ndarray:
        return self.predict_row(logit.with_extras(Xbase, self.features, extras))


def predict(models: dict, df: pl.DataFrame) -> np.ndarray:
    """(n, 6) next-state probabilities for rows of mixed origin (column prev_state)."""
    P = np.zeros((df.height, len(STATES)))
    prev = df["prev_state"].cast(pl.String).to_numpy()
    for o, m in models.items():
        idx = prev == o
        if idx.any():
            P[idx] = m.predict_row(logit.design(df.filter(pl.Series(idx)), m.features))
    return P


# ---------- calibration and discrimination ----------

def wilson(events: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    p = events / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def calibration(df: pl.DataFrame, probs: dict[str, np.ndarray], origin: str, dest: str, by: str) -> pl.DataFrame:
    """Actual vs predicted rate of origin -> dest per level of column `by`. Ratio = actual / predicted, with a 95% Wilson
    interval on the actual rate carried into the ratio."""
    sel = (df["prev_state"] == origin).to_numpy()
    d = df.filter(pl.Series(sel)).select(segment=pl.col(by).cast(pl.String), y=pl.col("state") == dest).with_columns(
        **{f"p_{k}": P[sel, STATES.index(dest)] for k, P in probs.items()})
    g = d.group_by("segment").agg(n=pl.len(), events=pl.col("y").sum(),
                                  **{f"pred_{k}": pl.col(f"p_{k}").mean() for k in probs}).sort("segment")
    lo, hi = wilson(g["events"].to_numpy(), g["n"].to_numpy())
    g = g.with_columns(actual=pl.col("events") / pl.col("n"))
    return g.with_columns(
        **{f"ratio_{k}": pl.col("actual") / pl.col(f"pred_{k}") for k in probs},
        lo=lo / g[f"pred_{next(iter(probs))}"], hi=hi / g[f"pred_{next(iter(probs))}"],
    ).select(pl.lit(by).alias("dimension"), pl.lit(f"{origin} → {dest}").alias("transition"), pl.all())


def deciles(y: np.ndarray, p: np.ndarray, q: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Mean predicted and actual per predicted-probability decile."""
    b = np.minimum((stats.rankdata(p, method="ordinal").astype(np.int64) - 1) * q // len(p), q - 1)
    return np.bincount(b, p) / np.bincount(b), np.bincount(b, y) / np.bincount(b)


def discrimination(y: np.ndarray, p: np.ndarray) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    auc = roc_auc_score(y, p)
    return {"n": len(y), "events": int(y.sum()), "auc": auc, "gini": 2 * auc - 1, "ks": float(np.max(tpr - fpr))}


def snapshot_targets(panel: pl.LazyFrame, snap: date, months: int = 12) -> pl.DataFrame:
    """Loans Current at `snap` and whether they reach 90+ or Default within the next `months` months."""
    end = pl.lit(snap).dt.offset_by(f"{months}mo")
    cur = panel.filter(pl.col("period") == snap, pl.col("state") == "Current").select(LOAN)
    hit = panel.filter(pl.col("period") > snap, pl.col("period") <= end, pl.col("state").is_in(["90+DPD", "Default"])) \
        .select(LOAN).unique().with_columns(y=pl.lit(1))
    return cur.join(hit, on=LOAN, how="left").with_columns(pl.col("y").fill_null(0)).collect()


# ---------- jump-off backtest ----------

def actual_paths(panel: pl.LazyFrame, book: pl.DataFrame, jump: date, months: int) -> np.ndarray:
    """(months, 6) share of `book` loans in each state 1..months after `jump`. A loan keeps its last reported state
    after its final record (absorbed loans stay absorbed)."""
    rows = panel.filter(pl.col(LOAN).is_in(book[LOAN].implode()), pl.col("period") > jump,
                        pl.col("period") <= pl.lit(jump).dt.offset_by(f"{months}mo")) \
        .select(LOAN, "period", st=pl.col("state").cast(pl.String)).drop_nulls().collect()
    end = pl.Series([jump]).dt.offset_by(f"{months}mo")[0]
    grid = book.select(LOAN, "state0").join(
        pl.date_range(jump, end, "1mo", eager=True, closed="right").to_frame("period"), how="cross").sort("period")
    j = grid.join_asof(rows.sort("period"), on="period", by=LOAN, strategy="backward") \
        .with_columns(pl.col("st").fill_null(pl.col("state0")))
    g = j.group_by("period").agg([(pl.col("st") == s).mean().alias(s) for s in STATES]).sort("period")
    return g.select(STATES).to_numpy()


# ---------- Markov test ----------

def duration_rates(df: pl.DataFrame, by: str) -> pl.DataFrame:
    """Next-state shares from each delinquent origin by `by` (dur_bucket or prev_entry)."""
    return (df.filter(pl.col("prev_state").is_in(TRANSIENT[1:]))
            .group_by("prev_state", by).agg(n=pl.len(), **{s: (pl.col("state") == s).mean() for s in STATES})
            .sort("prev_state", by))


def wald_added(m: logit.OriginModel, added: list[str]) -> tuple[float, int, float]:
    """Joint Wald test (loan-clustered covariance) that every coefficient on `added` is zero, in every equation."""
    k = len(m.features) + 1
    rows = [1 + m.features.index(f) for f in added]
    J = m.result.params.shape[1]
    idx = [j * k + i for j in range(J) for i in rows]  # params flattened equation by equation
    b = m.result.params[rows, :].ravel(order="F")
    V = np.asarray(m.result.cov_params())[np.ix_(idx, idx)]
    w = float(b @ np.linalg.solve(V, b))
    return w, len(b), float(stats.chi2.sf(w, len(b)))
