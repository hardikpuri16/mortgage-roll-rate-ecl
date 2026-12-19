"""Phase 3: multinomial logit per origin state -> time-varying transition matrix P_t(macro, loan); forward projection."""
import numpy as np
import polars as pl
import statsmodels.api as sm

from creditmc.chain import TRANSIENT
from creditmc.panel import STATES

MIN_EVENTS = 1000  # destinations with fewer events in the fitting sample get a fixed (static) share
# Covariates capped at the edge of the training data (all vintages, months to Dec 2019): 1st percentile of the refi
# incentive; age at the oldest post-crisis (2012-13) loan in the window. Older ages were seen only in 2005-08 loans that
# survived the crisis without refinancing, and that burnout slope cut 2022+ prepayment 2-3x when applied to 2012-13 loans.
# Projections never extrapolate the logit beyond what it saw. Without caps the Dec-2025 book
# (most loans far below market rates, ages out to 30+ years) got near-zero prepayment and decades of survival.
# run_phase3 recomputes both and fails if they drift.
REFI_FLOOR = -1.5         # percentage points
AGE_CAP_MONTHS = 96       # 8 years
FEATURES = ["fico", "fico_missing", "dti", "dti_missing", "ltv", "ltv_gt80", "ltv_gt100",
            "age", "age_gt12", "age_gt36", "age_gt60", "refi_incentive",
            "ur", "ur_chg12", "hpi_chg12", "cashout", "refi_other", "investor", "second_home", "post_crisis"]
STATIC_COLS = ["loan_identifier", "property_state", "first_payment_date", "classic_fico", "original_debt_to_income_ratio",
               "original_loan_to_value", "original_upb", "original_interest_rate", "original_loan_term",
               "loan_purpose", "occupancy_status", "vintage"]
# Semi-Markov history (Phase 5 rejected first-order Markov): months already in the origin state (base: 1) and whether
# the loan was 90+ before the origin month. Delinquent origins use all five; Current uses prior_90 only.
HISTORY = ["dur_2_3", "dur_4_6", "dur_7_12", "dur_13p", "prior_90"]
DUR_BUCKETS = [[1], [2, 3], [4, 5, 6], list(range(7, 13)), [13]]  # exact months in state; 13 means 13 or more
MAX_DUR = 13
DELINQ = ["30DPD", "60DPD", "90+DPD"]


def origin_features(origin: str) -> list[str]:
    return FEATURES + (["prior_90"] if origin == "Current" else HISTORY)


def hist_values(bucket: int, prior: int) -> dict[str, float]:
    return {**{f: float(bucket == i + 1) for i, f in enumerate(HISTORY[:4])}, "prior_90": float(prior)}


def _m(d: pl.Expr) -> pl.Expr:
    return d.dt.year().cast(pl.Int32) * 12 + d.dt.month().cast(pl.Int32)


def covariates(rows: pl.LazyFrame, macro: pl.LazyFrame) -> pl.LazyFrame:
    """Covariates for the transition INTO `period`, measured at period-1. `rows` need STATIC_COLS + period.
    Deterministic in (loan, month, macro), so fitting and projection use the same function."""
    mac = macro.select("property_state", "period", "ur", "ur_chg12", "hpi_chg12", "hpi", "mortgage30")
    hpi0 = macro.select("property_state", orig_month="period", hpi0="hpi")
    r = rows.with_columns(prev=pl.col("period").dt.offset_by("-1mo"),
                          orig_month=pl.col("first_payment_date").dt.offset_by("-1mo"))
    # maintain_order: polars 2 joins don't keep row order by default; project() relies on row i = loan i.
    r = (r.join(mac, left_on=["property_state", "prev"], right_on=["property_state", "period"], how="left",
                maintain_order="left")
         .join(hpi0, on=["property_state", "orig_month"], how="left", maintain_order="left"))
    age_raw = (_m(pl.col("prev")) - _m(pl.col("first_payment_date")) + 1).clip(0)
    age = age_raw.clip(upper_bound=AGE_CAP_MONTHS)
    rate, n = pl.col("original_interest_rate") / 1200, pl.col("original_loan_term")
    # Scheduled amortising balance share after `age` payments (shortcut: ignores curtailments and missed payments).
    bal = ((1 + rate) ** n - (1 + rate) ** age_raw.clip(upper_bound=n)) / ((1 + rate) ** n - 1)
    ltv = pl.col("original_loan_to_value") / 100 * bal * pl.col("hpi0") / pl.col("hpi")
    ltv = ltv.fill_null(ltv.median())
    return r.with_columns(
        fico=(pl.col("classic_fico").fill_null(pl.col("classic_fico").median()) - 700) / 100,
        fico_missing=pl.col("classic_fico").is_null().cast(pl.Float64),
        dti=(pl.col("original_debt_to_income_ratio").fill_null(pl.col("original_debt_to_income_ratio").median()) - 35) / 100,
        dti_missing=pl.col("original_debt_to_income_ratio").is_null().cast(pl.Float64),
        ltv=ltv, ltv_gt80=(ltv - 0.8).clip(0), ltv_gt100=(ltv - 1.0).clip(0),
        age=age / 12, age_gt12=(age - 12).clip(0) / 12, age_gt36=(age - 36).clip(0) / 12, age_gt60=(age - 60).clip(0) / 12,
        refi_incentive=(pl.col("original_interest_rate") - pl.col("mortgage30")).clip(lower_bound=REFI_FLOOR),
        ur=pl.col("ur") / 10, ur_chg12=pl.col("ur_chg12"), hpi_chg12=pl.col("hpi_chg12") * 10,
        cashout=(pl.col("loan_purpose") == "C").cast(pl.Float64).fill_null(0),
        refi_other=pl.col("loan_purpose").is_in(["N", "R"]).cast(pl.Float64).fill_null(0),
        investor=(pl.col("occupancy_status") == "I").cast(pl.Float64).fill_null(0),
        second_home=(pl.col("occupancy_status") == "S").cast(pl.Float64).fill_null(0),
        post_crisis=(pl.col("vintage") >= 2009).cast(pl.Float64),  # post-2008 underwriting the covariates can't see
    )


def design(df: pl.DataFrame, features: list[str] = FEATURES) -> np.ndarray:
    X = np.column_stack([np.ones(df.height), df.select(features).to_numpy().astype(float)])
    if np.isnan(X).any():
        bad = [f for f, c in zip(["const"] + features, np.isnan(X).any(axis=0)) if c]
        raise ValueError(f"NaN covariates in {bad}: macro data missing for some state-months?")
    return X


SEASONED_YEARS = 5  # the turnover floor applies past this loan age


def turnover_rate(rows: pl.DataFrame) -> float:
    """Monthly prepay rate of seasoned, out-of-the-money Current loans in 2015-19: prepayment that comes from home
    sales rather than refinancing. Measured on training rows only, so the 2022+ holdout stays untouched."""
    d = rows.filter(pl.col("prev_state") == "Current", pl.col("age") > SEASONED_YEARS,
                    pl.col("original_interest_rate") < pl.col("mortgage30"), pl.col("period").dt.year() >= 2015)
    return float((d["state"] == "Prepaid").mean())


class OriginModel:
    """Multinomial logit over the well-populated destinations of one origin state; rare ones get static shares."""
    prepay_floor = 0.0  # Current model only: turnover floor on Current -> Prepaid for seasoned loans (set in phase 3)
    def __init__(self, origin: str, counts: dict[str, int], static_row: np.ndarray, features: list[str] | None = None):
        self.origin = origin
        self.features = features if features is not None else origin_features(origin)
        self.modeled = [s for s in STATES if counts.get(s, 0) >= MIN_EVENTS]
        if origin not in self.modeled:
            raise ValueError(f"{origin}: staying put has < {MIN_EVENTS} events")
        # Reference category = staying put, so coefficients read as log-odds of moving vs staying.
        self.modeled.remove(origin)
        self.modeled.insert(0, origin)
        self.fixed = {s: static_row[STATES.index(s)] for s in STATES if s not in self.modeled}
        self.result = None

    def fit(self, df: pl.DataFrame):
        y = df["state"].cast(pl.String).to_numpy()
        keep = np.isin(y, self.modeled)  # rows going to fixed-share destinations are left out of the logit
        yc = np.array([self.modeled.index(s) for s in y[keep]])
        groups = df["loan_identifier"].to_numpy()[keep]
        groups = np.unique(groups, return_inverse=True)[1]
        model = sm.MNLogit(yc, design(df.filter(pl.Series(keep)), self.features))
        # Plain Newton from zeros overflowed on the 90+ origin (COVID-era ur_chg12 up to +26pp); warm-start from L-BFGS.
        start = model.fit(method="lbfgs", maxiter=2000, disp=False).params.ravel(order="F")
        self.result = model.fit(method="newton", start_params=start, maxiter=100, disp=False,
                                cov_type="cluster", cov_kwds={"groups": groups})
        if not self.result.mle_retvals["converged"] or np.isnan(self.result.params).any():
            raise RuntimeError(f"{self.origin}: MNLogit did not converge")
        return self

    def predict_row(self, X: np.ndarray) -> np.ndarray:
        """(n, 6) next-state probabilities from this origin."""
        out = np.zeros((X.shape[0], len(STATES)))
        pm = self.result.predict(X)  # (n, len(modeled))
        scale = 1 - sum(self.fixed.values())
        for k, s in enumerate(self.modeled):
            out[:, STATES.index(s)] = scale * pm[:, k]
        for s, p in self.fixed.items():
            out[:, STATES.index(s)] = p
        if self.prepay_floor:
            # The logit drives prepayment toward zero when every loan is far out of the money (2022+), but people
            # still move house. Lift seasoned loans to the turnover rate, taking the mass from staying Current.
            pre, cur = STATES.index("Prepaid"), STATES.index("Current")
            seasoned = X[:, 1 + self.features.index("age")] > SEASONED_YEARS
            lift = np.where(seasoned, np.clip(self.prepay_floor - out[:, pre], 0, None), 0)
            out[:, pre] += lift
            out[:, cur] -= lift
        return out

    def predict_hist(self, Xbase: np.ndarray, extras: dict[str, float]) -> np.ndarray:
        return self.predict_row(with_extras(Xbase, self.features, extras))

    def coef_table(self) -> pl.DataFrame:
        names = ["const"] + self.features
        rows = []
        for k, dest in enumerate(self.modeled[1:]):
            for i, f in enumerate(names):
                b, se = self.result.params[i, k], self.result.bse[i, k]
                rows.append((self.origin, dest, f, b, se, b / se, np.exp(b)))
        return pl.DataFrame(rows, schema=["origin", "dest", "feature", "coef", "se", "z", "odds_ratio"], orient="row")


def with_extras(Xbase: np.ndarray, features: list[str], extras: dict[str, float]) -> np.ndarray:
    """Base design (const + FEATURES) plus constant columns for the history features a model uses."""
    extra = [extras[f] for f in features[len(FEATURES):]]
    return np.column_stack([Xbase, np.tile(extra, (Xbase.shape[0], 1))]) if extra else Xbase


def transition_matrices(models: dict[str, OriginModel], X: np.ndarray) -> np.ndarray:
    """(n, 6, 6) transition matrices for n loan-months sharing the design X."""
    P = np.zeros((X.shape[0], len(STATES), len(STATES)))
    for o, m in models.items():
        P[:, STATES.index(o)] = m.predict_row(X)
    for s in STATES:
        if s not in TRANSIENT:
            P[:, STATES.index(s), STATES.index(s)] = 1.0
    return P


# ---------- expanded state space for projection ----------
# Current x prior_90 (2) + each delinquent state x exact months in state 1..13 x prior_90 (78) + Prepaid + Default.
NX = 2 + len(DELINQ) * MAX_DUR * 2 + 2
PREPAID_X, DEFAULT_X = NX - 2, NX - 1


def xidx(state: str, k: int = 1, f: int = 0) -> int:
    if state == "Current":
        return f
    if state == "Prepaid":
        return PREPAID_X
    if state == "Default":
        return DEFAULT_X
    return 2 + DELINQ.index(state) * MAX_DUR * 2 + (min(k, MAX_DUR) - 1) * 2 + f


COLLAPSE = np.zeros((NX, len(STATES)))
for _s in STATES:
    for _k in range(1, MAX_DUR + 1):
        for _f in (0, 1):
            COLLAPSE[xidx(_s, _k, _f), STATES.index(_s)] = 1.0


_PLACE = np.zeros((len(STATES), NX))
for _s in STATES:
    _PLACE[STATES.index(_s), xidx(_s)] = 1.0


def expand_start(states, dur=None, prior=None) -> np.ndarray:
    """(n, NX) one-hot starting distribution from each loan's state, months in state and prior-90+ flag."""
    n = len(states)
    dur = np.ones(n, int) if dur is None else np.asarray(dur, int)
    prior = np.zeros(n, int) if prior is None else np.asarray(prior, int)
    pi = np.zeros((n, NX))
    pi[np.arange(n), [xidx(s, k, f) for s, k, f in zip(states, dur, prior)]] = 1.0
    return pi


def _predict(m, Xbase: np.ndarray, extras: dict[str, float]) -> np.ndarray:
    return m.predict_hist(Xbase, extras) if hasattr(m, "predict_hist") else m.predict_row(Xbase)


def _spread(new: np.ndarray, mass: np.ndarray, P: np.ndarray, s: str, k: int, f: int):
    """Move `mass` (n,) out of expanded state (s, k, f) according to next-state probabilities P (n, 6)."""
    f2 = int(f or s == "90+DPD")  # having been 90+ in the origin month counts as prior 90+ from next month on
    for j, d in enumerate(STATES):
        if d == s and s != "Current":
            to = xidx(s, k + 1, f2)
        elif d == "Current":
            to = xidx("Current", f=f2)
        else:
            to = xidx(d, 1, f2)
        new[:, to] += mass * P[:, j]


def project(models: dict, loans: pl.DataFrame, macro: pl.LazyFrame, months: int,
            start: str = "first_payment_date", pi0: np.ndarray | None = None, absorb: tuple[str, ...] = (),
            on_month=None) -> np.ndarray:
    """Propagate each loan's distribution over the expanded (state, months in state, prior 90+) space from month
    `start` (a date column) for `months` months. pi0: (n, 6) [placed at month 1 in state, no prior 90+] or (n, NX)
    from expand_start; default all Current. absorb: states made absorbing (e.g. 90+DPD for the 90+ default
    definition). on_month(h, covariates_df) is called each month. Returns (months, n, 6), collapsed to the 6 states."""
    n = loans.height
    if pi0 is None:
        pi = expand_start(["Current"] * n)
    elif pi0.shape[1] == len(STATES):
        pi = pi0 @ _PLACE  # month 1 in state, no prior 90+
    else:
        pi = pi0.copy()
    out = np.empty((months, n, len(STATES)))
    base = loans.select(STATIC_COLS + [pl.col(start).alias("_t0")]).lazy()
    for h in range(months):
        rows = base.with_columns(period=pl.col("_t0").dt.offset_by(f"{h + 1}mo"))
        cov = covariates(rows, macro).collect()
        if not cov["loan_identifier"].equals(loans["loan_identifier"]):
            raise RuntimeError("covariate rows out of order with loans")
        if on_month is not None:
            on_month(h, cov)
        Xb = design(cov)
        new = np.zeros_like(pi)
        new[:, [PREPAID_X, DEFAULT_X]] = pi[:, [PREPAID_X, DEFAULT_X]]
        for s in TRANSIENT:
            for f in (0, 1):
                ks = [None] if s == "Current" else range(1, MAX_DUR + 1)
                cols = [xidx(s, k or 1, f) for k in ks]
                if not pi[:, cols].any():
                    continue
                if s in absorb:
                    new[:, cols] += pi[:, cols]
                    continue
                if s == "Current":
                    _spread(new, pi[:, cols[0]], _predict(models[s], Xb, {"prior_90": float(f)}), s, 1, f)
                    continue
                for b, bucket in enumerate(DUR_BUCKETS):
                    if not pi[:, [xidx(s, k, f) for k in bucket]].any():
                        continue
                    P = _predict(models[s], Xb, hist_values(b, f))
                    for k in bucket:
                        _spread(new, pi[:, xidx(s, k, f)], P, s, k, f)
        pi = new
        out[h] = pi @ COLLAPSE
    return out
