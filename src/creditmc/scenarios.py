"""Phase 4: Fed supervisory scenarios -> monthly state-level macro paths compatible with logit.covariates()."""
from datetime import date

import numpy as np
import polars as pl
import statsmodels.api as sm

from creditmc.panel import RAW

FED = RAW / "fed"
JUMP_OFF = date(2025, 12, 1)          # portfolio snapshot month; scenarios start 2026 Q1
REVERSION_MONTHS = 24
LONG_RUN_HPI_GROWTH = 0.03            # per year, after reversion
END = date(2060, 12, 1)
FIT_FROM, FIT_TO = date(1990, 1, 1), date(2025, 12, 1)


def load_fed(name: str) -> pl.DataFrame:
    """Quarterly national paths incl. the 2025 Q4 jump-off quarter, dated at each quarter's middle month."""
    cols = {"Date": "q", "Unemployment rate": "ur", "Mortgage rate": "mortgage30", "House Price Index (Level)": "hpi"}
    hist = pl.read_csv(FED / "2026_Final_Historic_Domestic.csv").filter(pl.col("Date") == "2025 Q4")
    scen = pl.read_csv(FED / f"2026_Final_Supervisory_{name}_Domestic.csv")
    df = pl.concat([hist.select(cols.keys()), scen.select(cols.keys())]).rename(cols)
    yr, q = df["q"].str.slice(0, 4).cast(pl.Int32), df["q"].str.slice(-1).cast(pl.Int32)
    df = df.with_columns(period=pl.date(yr, (q - 1) * 3 + 2, 1)).drop("q")
    # The jump-off quarter is pinned to the jump-off month so every scenario starts from the same point.
    return df.with_columns(period=pl.when(pl.int_range(pl.len()) == 0).then(pl.lit(JUMP_OFF)).otherwise(pl.col("period")))


def national_monthly(name: str) -> pl.DataFrame:
    """Monthly national path JUMP_OFF..END: linear interpolation of the quarterly scenario (log for HPI),
    then a REVERSION_MONTHS linear reversion: unemployment to the baseline's last value, HPI growth to the long-run
    rate, mortgage rate held flat."""
    q = load_fed(name)
    ur_end = load_fed("Baseline")["ur"][-1]
    months = pl.date_range(q["period"][0], END, "1mo", eager=True)
    m = pl.DataFrame({"period": months}).join(q.with_columns(pl.col("hpi").log()), on="period", how="left", maintain_order="left")
    m = m.with_columns(pl.col("ur", "hpi", "mortgage30").interpolate())
    last = q["period"][-1]
    ur, lhpi, mort = (m[c].to_numpy().copy() for c in ("ur", "hpi", "mortgage30"))
    i0 = int(np.flatnonzero(m["period"].to_numpy() == np.datetime64(last))[0])
    g_last = lhpi[i0] - lhpi[i0 - 1]
    g_lr = np.log1p(LONG_RUN_HPI_GROWTH) / 12
    for i in range(i0 + 1, len(m)):
        w = min((i - i0) / REVERSION_MONTHS, 1.0)
        ur[i] = ur[i0] + w * (ur_end - ur[i0])
        lhpi[i] = lhpi[i - 1] + g_last + w * (g_lr - g_last)
        mort[i] = mort[i0]
    m = m.with_columns(ur=pl.Series(ur), hpi=pl.Series(np.exp(lhpi)), mortgage30=pl.Series(mort))
    return m.filter(pl.col("period") >= JUMP_OFF)


def state_betas(macro: pl.DataFrame) -> pl.DataFrame:
    """Per state: beta of 12m unemployment change on the national change, gamma of 12m log HPI growth on national."""
    nat = (macro.filter(pl.col("property_state") == "CA").select("period")  # any state gives the month grid
           .join(_national_history(), on="period"))
    rows = []
    hist = macro.filter(pl.col("period").is_between(FIT_FROM, FIT_TO)).with_columns(
        dlhpi12=(pl.col("hpi").log() - pl.col("hpi").log().shift(12)).over("property_state"))
    for s, d in hist.group_by("property_state"):
        d = d.join(nat, on="period").drop_nulls(["ur_chg12", "dlhpi12", "nat_ur_chg12", "nat_dlhpi12"])
        b = sm.OLS(d["ur_chg12"].to_numpy(), sm.add_constant(d["nat_ur_chg12"].to_numpy())).fit().params[1]
        g = sm.OLS(d["dlhpi12"].to_numpy(), sm.add_constant(d["nat_dlhpi12"].to_numpy())).fit().params[1]
        rows.append((s[0], b, g))
    return pl.DataFrame(rows, schema=["property_state", "beta_ur", "gamma_hpi"], orient="row").sort("property_state")


def _national_history() -> pl.DataFrame:
    from creditmc.macro import _monthly_hpi, fetch
    ur = fetch("UNRATE").rename({"date": "period", "value": "nat_ur"})
    hpi = _monthly_hpi(fetch("USSTHPI")).rename({"date": "period", "value": "nat_hpi"})
    return ur.join(hpi, on="period").sort("period").with_columns(
        nat_ur_chg12=pl.col("nat_ur") - pl.col("nat_ur").shift(12),
        nat_dlhpi12=pl.col("nat_hpi").log() - pl.col("nat_hpi").log().shift(12))


def state_paths(macro: pl.DataFrame, nat: pl.DataFrame, betas: pl.DataFrame) -> pl.DataFrame:
    """State macro table: actual history to JUMP_OFF, then
    ur_s(t) = ur_s(J) + beta_s * (ur_nat(t) - ur_nat(J)),
    dlog hpi_s(t) = gamma_s * (dlog hpi_nat(t) - g_lr) + g_lr  (state drift reverts to the national long-run rate)."""
    g_lr = np.log1p(LONG_RUN_HPI_GROWTH) / 12
    n_ur, n_lh = nat["ur"].to_numpy(), np.log(nat["hpi"].to_numpy())
    dn = np.diff(n_lh)
    hist = macro.filter(pl.col("period") <= JUMP_OFF).select("property_state", "period", "ur", "hpi", "mortgage30")
    out = [hist]
    jump = hist.filter(pl.col("period") == JUMP_OFF)
    for s, ur0, hpi0, b, g in jump.join(betas, on="property_state").select(
            "property_state", "ur", "hpi", "beta_ur", "gamma_hpi").iter_rows():
        ur = np.maximum(ur0 + b * (n_ur[1:] - n_ur[0]), 0.5)
        lh = np.log(hpi0) + np.cumsum(g * (dn - g_lr) + g_lr)
        out.append(pl.DataFrame({"property_state": s, "period": nat["period"][1:], "ur": ur, "hpi": np.exp(lh),
                                 "mortgage30": nat["mortgage30"][1:]}))
    m = pl.concat(out).sort("property_state", "period")
    return m.with_columns(
        ur_chg12=(pl.col("ur") - pl.col("ur").shift(12)).over("property_state"),
        hpi_chg12=(pl.col("hpi") / pl.col("hpi").shift(12) - 1).over("property_state"))
