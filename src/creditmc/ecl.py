"""Phase 4: LGD from Freddie loss fields, portfolio snapshot, scenario projection, IFRS 9 / CECL ECL."""
from datetime import date

import numpy as np
import polars as pl
import statsmodels.api as sm

from creditmc import logit
from creditmc.chain import TRANSIENT
from creditmc.panel import INTERIM, PROCESSED, STATES, history

SEV_CAP = (0.0, 1.5)  # severity winsorised: a few charge-offs have a tiny removal UPB (ratio > 100)
LGD_FEATURES = ["ltv", "ltv_gt80", "ltv_gt100", "mi"]  # mi = MI coverage share: losses are net of MI recoveries
D, D90 = STATES.index("Default"), STATES.index("90+DPD")


def lgd_data(vintages: list[int], macro: pl.LazyFrame) -> pl.DataFrame:
    """Dispositions with usable loss fields and current LTV at the disposition month."""
    perf = pl.concat([pl.scan_parquet(INTERIM / f"performance_{v}.parquet") for v in vintages])
    orig = pl.concat([pl.scan_parquet(INTERIM / f"origination_{v}.parquet") for v in vintages])
    d = (perf.filter(pl.col("zero_balance_code").cast(pl.Int64).is_in([2, 3, 9, 15]),
                     pl.col("actual_loss").is_not_null(), pl.col("zero_balance_removal_upb") > 0,
                     pl.col("underwriting_defect_and_major_servicing_defect_settlement_date").is_null())
         .select("loan_identifier", "period", "zero_balance_code", "actual_loss", "zero_balance_removal_upb")
         .join(orig.select(*logit.STATIC_COLS, mi=pl.col("mortgage_insurance_percentage").fill_null(0) / 100),
               on="loan_identifier"))
    d = logit.covariates(d, macro).with_columns(
        severity=(pl.col("actual_loss") / pl.col("zero_balance_removal_upb")).clip(*SEV_CAP))
    return d.select("loan_identifier", "period", "zero_balance_code", "severity", *LGD_FEATURES).collect()


def fit_lgd(d: pl.DataFrame):
    X = sm.add_constant(d.select(LGD_FEATURES).to_numpy())
    return sm.OLS(d["severity"].to_numpy(), X).fit(cov_type="HC1")


def predict_lgd(res, cov: pl.DataFrame, mi: np.ndarray) -> np.ndarray:
    X = np.column_stack([cov.select(LGD_FEATURES[:-1]).to_numpy(), mi])
    return np.clip(res.predict(sm.add_constant(X, has_constant="add")), 0, 1)


def portfolio(jump_off: date) -> pl.DataFrame:
    """Loans in a transient state at the jump-off month, with balance, rate, remaining term and the history the
    semi-Markov model needs (months in state, earlier 90+)."""
    panel = pl.scan_parquet(PROCESSED / "panel.parquet")
    p = panel.filter(pl.col("period") == jump_off, pl.col("state").cast(pl.String).is_in(TRANSIENT))
    hist = history(panel.join(p.select("loan_identifier"), on="loan_identifier", how="semi")).filter(
        pl.col("period") == jump_off).select("loan_identifier", dur0=pl.col("months_in_state"), prior0="prior_90_now")
    vint = p.select("vintage").unique().collect()["vintage"].to_list()
    rem = pl.concat([pl.scan_parquet(INTERIM / f"performance_{v}.parquet") for v in vint]).filter(
        pl.col("period") == jump_off).select("loan_identifier", "remaining_months_to_legal_maturity")
    return (p.join(rem, on="loan_identifier", how="left").join(hist, on="loan_identifier", how="left")
            .select(*logit.STATIC_COLS, "dur0", "prior0", "current_actual_upb", "current_interest_rate",
                    "remaining_months_to_legal_maturity", state0=pl.col("state").cast(pl.String),
                    mi=pl.col("mortgage_insurance_percentage").fill_null(0) / 100)
            .with_columns(remaining=pl.col("remaining_months_to_legal_maturity").fill_null(
                pl.col("original_loan_term")).clip(1, 480).cast(pl.Int64))
            .collect())


def ead_share(rate_pct: np.ndarray, remaining: np.ndarray, k: int) -> np.ndarray:
    """Scheduled balance after k more payments as a share of today's, amortising over `remaining` months."""
    r = np.maximum(rate_pct, 1e-6) / 1200
    n = remaining.astype(float)
    share = ((1 + r) ** n - (1 + r) ** np.minimum(k, n)) / ((1 + r) ** n - 1)
    return np.where(k >= n, 0.0, share)


def ecl_from_paths(marg_pd: np.ndarray, lgd: np.ndarray, ead: np.ndarray, rate_pct: np.ndarray,
                   stage: np.ndarray) -> dict[str, np.ndarray]:
    """Arrays are (months, n). IFRS 9: discounted at the loan rate; Stage 1 sums 12 months, Stage 2/3 lifetime.
    CECL: lifetime, undiscounted."""
    t = np.arange(1, marg_pd.shape[0] + 1)[:, None]
    df = (1 + rate_pct / 1200) ** -t
    loss = marg_pd * lgd * ead
    life_disc = (loss * df).sum(axis=0)
    m12_disc = (loss * df)[:12].sum(axis=0)
    return {"ecl_ifrs9": np.where(stage == 1, m12_disc, life_disc), "ecl_12m": m12_disc,
            "ecl_lifetime_disc": life_disc, "ecl_cecl": loss.sum(axis=0)}


def run_scenario(models, port: pl.DataFrame, macro: pl.LazyFrame, lgd_res, horizon: int) -> dict:
    """Project the portfolio from its jump-off states; collect PD paths (both default definitions), LGD and EAD."""
    n = port.height
    pi0 = logit.expand_start(port["state0"].to_list(), port["dur0"].to_numpy(), port["prior0"].to_numpy())
    rate, rem, upb, mi = (port[c].to_numpy().astype(float) for c in ("current_interest_rate", "remaining",
                                                                       "current_actual_upb", "mi"))
    lgd, ead = np.zeros((horizon, n)), np.zeros((horizon, n))

    def collect(h, cov):
        lgd[h] = predict_lgd(lgd_res, cov, mi)
        ead[h] = upb * ead_share(rate, rem, h)  # balance at the start of month h+1

    dist = logit.project(models, port, macro, horizon, start="_jump", pi0=pi0, on_month=collect)
    dist90 = logit.project(models, port, macro, horizon, start="_jump", pi0=pi0, absorb=("90+DPD",))
    # No new defaults after scheduled maturity: cumulative PD is frozen at its last value before maturity.
    alive = np.arange(1, horizon + 1)[:, None] <= rem[None, :]
    cum = np.maximum.accumulate(np.where(alive, dist[:, :, D], 0.0), axis=0)
    marg = np.diff(np.vstack([np.zeros((1, n)), cum]), axis=0)
    cum90 = np.maximum.accumulate(np.where(alive, dist90[:, :, D90] + dist90[:, :, D], 0.0), axis=0)
    return {"cum_pd": cum, "marg_pd": marg, "cum_pd90": cum90, "lgd": lgd, "ead": ead, "dist": dist}
