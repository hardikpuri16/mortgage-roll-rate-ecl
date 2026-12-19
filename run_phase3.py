"""Phase 3 entry point: macro panel, multinomial logit per origin state, comparison with the static chain."""
import pickle
import sys
import time

sys.path.insert(0, "src")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from datetime import date  # noqa: E402

from creditmc import chain, logit, macro, validation  # noqa: E402
from creditmc.panel import INTERIM, PROCESSED, ROOT, STATES, history  # noqa: E402
from run_phase1 import HOLDOUT, TRAIN  # noqa: E402
from run_phase2 import INK, INK2, SERIES, actual_default_curves, style  # noqa: E402

OUT = ROOT / "reports" / "phase3"
CURRENT_SAMPLE = 4   # keep 1 in 4 Current-origin training rows (simple random, not outcome-based)
HORIZON = 216
VINTAGES = TRAIN + HOLDOUT
FIT_END = date(2019, 12, 1)  # fit on every vintage up to here; 2022-26 is the out-of-time test (Phase 5)
CENSOR = {2012: 144, 2013: 144}  # months of actual history for these vintages
COLS = logit.STATIC_COLS + ["period", "prev_state", "state", "months_in_prev", "dur_bucket", "prev_entry"] + logit.HISTORY


def usable():
    return pl.col("prev_state").is_not_null() & pl.col("state").is_not_null()


def fit_rows(mac: pl.LazyFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Training and held-out-loan rows of the fitting window, with covariates and history (shared with Phase 5)."""
    rows = history(pl.scan_parquet(PROCESSED / "panel.parquet")).filter(
        pl.col("vintage").is_in(VINTAGES), usable(), pl.col("period") <= FIT_END, keep_current_sample()).select(COLS)
    df = logit.covariates(rows, mac).with_columns(test=is_test()).collect().sort("loan_identifier", "period")
    return df.filter(~pl.col("test")), df.filter(pl.col("test"))


def extend_macro(mac: pl.DataFrame) -> pl.LazyFrame:
    last = mac["period"].max()
    tail = mac.filter(pl.col("period") == last).drop("period")
    ext = pl.date_range(last, date(2045, 12, 1), "1mo", eager=True, closed="right").to_frame("period")
    return pl.concat([mac, tail.join(ext, how="cross").select(mac.columns)]).lazy()  # shortcut: macro held flat after data end


def is_test(id_col="loan_identifier"):
    # Last 7 loan-id digits are randomly assigned by Freddie (guide p7): 20% of loans held out for evaluation.
    return pl.col(id_col).str.slice(5).cast(pl.Int64) % 5 == 0


def keep_current_sample():
    return (pl.col("prev_state") != "Current") | (pl.struct("loan_identifier", "period").hash(42) % CURRENT_SAMPLE == 0)


def log_loss(P: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None))))


def calendar_plot(ev: pl.DataFrame):
    pairs = [("Current", "30DPD"), ("Current", "Prepaid"), ("60DPD", "90+DPD"), ("90+DPD", "Default")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    for ax, (o, d) in zip(axes.flat, pairs):
        g = (ev.filter(pl.col("prev_state") == o)
             .group_by("period").agg(actual=(pl.col("state") == d).mean(), logit=pl.col(f"p_logit_{d}").mean(),
                                     static=pl.col(f"p_static_{d}").mean(), n=pl.len())
             .filter(pl.col("n") >= 200).sort("period"))
        ax.plot(g["period"], g["actual"], color=INK2, linewidth=1, label="Actual")
        ax.plot(g["period"], g["logit"], color=SERIES[0], linewidth=2, label="Macro logit")
        ax.plot(g["period"], g["static"], color=SERIES[1], linewidth=2, linestyle="--", label="Static chain")
        ax.set_title(f"{o} → {d}", color=INK, fontsize=11, loc="left")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
        style(ax)
    axes[0, 0].legend(frameon=False, labelcolor=INK)
    fig.suptitle("Monthly transition rate on held-out loans, fitting window (all vintages to 2019): actual vs predicted",
                 color=INK, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "rates_over_time.png", dpi=150)
    plt.close(fig)


def curve_plot(curves, proj, static_curve):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharey=True)
    for ax, v in zip(axes.flat, VINTAGES):
        H = CENSOR.get(v, HORIZON)
        d = curves.filter(pl.col("vintage") == v, pl.col("h") <= H)
        h = np.arange(1, H + 1)
        ax.plot(d["h"], d["actual"], color=INK2, linewidth=1.5, label="Actual")
        ax.plot(h, proj[v][:H], color=SERIES[0], linewidth=2, label="Macro logit")
        ax.plot(h, static_curve[:H], color=SERIES[1], linewidth=2, linestyle="--", label="Static chain")
        ax.set_title(str(v), color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Months since first payment")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        style(ax)
    axes[0, 0].legend(frameon=False, labelcolor=INK, loc="upper left")
    fig.suptitle("Cumulative default by vintage: actual vs semi-Markov logit (actual macro history, 25% loan sample) "
                 "vs static chain",
                 color=INK, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "vintage_curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    tick = lambda msg: print(f"{msg} ({time.time() - t0:.0f}s)", flush=True)  # noqa: E731
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_cols(12)
    pl.Config.set_tbl_width_chars(170)
    OUT.mkdir(parents=True, exist_ok=True)
    mac = macro.build_macro_panel()
    mac.write_parquet(INTERIM / "macro.parquet")
    mac_ext = extend_macro(mac)
    tick(f"macro panel {mac.shape}, data to {mac['period'].max()}")

    train, test = fit_rows(mac_ext)
    tick(f"design rows: train {train.height:,}, test {test.height:,}")
    # The caps in logit.py are the training window's 1st percentile of refi incentive and the oldest post-crisis age.
    cur = train.filter(pl.col("prev_state") == "Current")
    q_inc = (cur["original_interest_rate"] - cur["mortgage30"]).quantile(0.01)
    m = lambda c: pl.col(c).dt.year() * 12 + pl.col(c).dt.month()  # noqa: E731
    q_age = cur.filter(pl.col("post_crisis") == 1).select(m("period") - m("first_payment_date")).max().item()
    assert abs(q_inc - logit.REFI_FLOOR) < 0.1 and abs(q_age - logit.AGE_CAP_MONTHS) <= 3, (q_inc, q_age)

    # Static benchmark on the same training loans and window (all rows, not subsampled).
    window = pl.scan_parquet(PROCESSED / "panel.parquet").filter(pl.col("vintage").is_in(VINTAGES),
                                                                 pl.col("period") <= FIT_END)
    C = chain.count_matrix(chain.transition_counts(window.filter(~is_test())))
    P_static, _ = chain.transition_matrix(C)

    models, coefs, fit_rows_, markov = {}, [], [], []
    for o in chain.TRANSIENT:
        d = train.filter(pl.col("prev_state") == o)
        counts = dict(d.group_by(pl.col("state").cast(pl.String)).len().iter_rows())
        m = logit.OriginModel(o, counts, P_static[STATES.index(o)]).fit(d)
        added = [f for f in m.features if f in logit.HISTORY]
        markov.append((o, *validation.wald_added(m, added)))
        r2 = m.result.prsquared
        m.result.remove_data()  # keeps the pickle small
        models[o] = m
        if o == "Current":
            m.prepay_floor = logit.turnover_rate(d)
            tick(f"turnover floor on Current -> Prepaid: {m.prepay_floor:.4%} a month")
        coefs.append(m.coef_table())
        dt = test.filter(pl.col("prev_state") == o)
        y = np.array([STATES.index(s) for s in dt["state"].cast(pl.String)])
        P_logit = m.predict_row(logit.design(dt, m.features))
        P_stat = np.tile(P_static[STATES.index(o)], (dt.height, 1))
        fit_rows_.append((o, d.height, dt.height, m.modeled, list(m.fixed), log_loss(P_stat, y), log_loss(P_logit, y),
                          r2))
        tick(f"fitted {o}: {d.height:,} rows")
    with open(PROCESSED / "logit_models.pkl", "wb") as f:
        pickle.dump(models, f)
    coefs = pl.concat(coefs)
    coefs.write_csv(OUT / "coefficients.csv")
    markov = pl.DataFrame(markov, schema=["origin", "wald", "df", "p_value"], orient="row")
    markov.write_csv(OUT / "history_terms_wald.csv")
    fit = pl.DataFrame(fit_rows_, schema=["origin", "train_rows", "test_rows", "modeled", "fixed_share",
                                          "logloss_static", "logloss_logit", "mcfadden_r2"], orient="row") \
        .with_columns(improvement=1 - pl.col("logloss_logit") / pl.col("logloss_static"))
    fit.with_columns(pl.col("modeled", "fixed_share").list.join(",")).write_csv(OUT / "fit_vs_static.csv")

    # Calendar-time check on held-out loans.
    ev = test.select("period", "prev_state", "state")
    probs = validation.predict(models, test)
    stat = P_static[[STATES.index(s) for s in test["prev_state"].cast(pl.String)]]
    ev = ev.with_columns(**{f"p_logit_{s}": probs[:, j] for j, s in enumerate(STATES)},
                         **{f"p_static_{s}": stat[:, j] for j, s in enumerate(STATES)})
    calendar_plot(ev)
    tick("calendar plot done")

    # Vintage curves: project a 25% random sample of each vintage from first payment under the actual macro history.
    loans = pl.scan_parquet(PROCESSED / "panel.parquet").filter(pl.col("vintage").is_in(VINTAGES)) \
        .group_by("loan_identifier").agg(pl.col(logit.STATIC_COLS[1:]).first()).collect() \
        .filter(pl.col("loan_identifier").hash(7) % 4 == 0).sort("loan_identifier")
    proj = {}
    for v in VINTAGES:
        lv = loans.filter(pl.col("vintage") == v)
        proj[v] = logit.project(models, lv, mac_ext, HORIZON)[:, :, STATES.index("Default")].mean(axis=1)
        tick(f"projected {v} ({lv.height:,} loans)")
    curves = actual_default_curves(pl.scan_parquet(PROCESSED / "panel.parquet").filter(pl.col("vintage").is_in(VINTAGES)),
                                   HORIZON)
    static_curve = chain.horizon_pd(P_static, HORIZON)[:, 0]
    curve_plot(curves, proj, static_curve)
    at = [12, 36, 60, 120, 144, HORIZON]
    cmp = pl.DataFrame([{"vintage": v, "h": h, "actual": curves.filter(pl.col("vintage") == v, pl.col("h") == h)["actual"].item(),
                         "logit": float(proj[v][h - 1]), "static": float(static_curve[h - 1])}
                        for v in VINTAGES for h in at if h <= CENSOR.get(v, HORIZON)])
    cmp.write_csv(OUT / "vintage_curves.csv")

    key = coefs.filter(pl.col("feature").is_in(["ltv", "ltv_gt100", "ur", "ur_chg12", "hpi_chg12", "refi_incentive",
                                                "fico", "age", "post_crisis"] + logit.HISTORY))
    report = "\n\n".join(["## Held-out log-loss (fitting window, held-out loans): logit vs static", str(fit.drop("modeled", "fixed_share")),
                          "## Destinations", str(fit.select("origin", "modeled", "fixed_share")),
                          "## History terms: joint Wald test (loan-clustered)", str(markov),
                          "## Key coefficients (scaled units: see ASSUMPTIONS.md)", str(key.sort("origin", "dest", "feature")),
                          "## Cumulative default: actual vs logit vs static", str(cmp)])
    (OUT / "summary.md").write_text("# Phase 3 results\n\n```\n" + report + "\n```\n")
    print(report)
    tick("done")
