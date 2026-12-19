"""Phase 5 entry point: out-of-time validation of the semi-Markov logit fitted on all vintages up to Dec 2019.
Calendar holdout Jan 2022 - Jun 2026; jump-off backtest from Jan 2022; calibration by segment; discrimination;
GBM benchmark; time-in-state check. Measures the Phase 3 model as fitted; changes nothing upstream."""
import pickle
import sys
import time
from datetime import date

sys.path.insert(0, "src")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from creditmc import chain, logit, validation as val  # noqa: E402
from creditmc.panel import INTERIM, PROCESSED, ROOT, STATES, history  # noqa: E402
from run_phase2 import FICO_BANDS, INK, INK2, LTV_BANDS, SERIES, style  # noqa: E402
from run_phase3 import (COLS, FIT_END, VINTAGES, extend_macro, fit_rows, is_test, keep_current_sample,  # noqa: E402
                        log_loss, usable)

OUT = ROOT / "reports" / "phase5"
OOT = (date(2022, 1, 1), date(2026, 6, 1))  # after the fitting window and the COVID forbearance window
JUMP, JUMP_MONTHS = date(2022, 1, 1), 53     # Jan 2022 book projected to Jun 2026
TRANSITIONS = [("Current", "30DPD"), ("Current", "Prepaid"), ("30DPD", "Current"), ("90+DPD", "Default")]
SNAPSHOTS = [date(y, 1, 1) for y in range(2022, 2026)]
DIMS = {"fico_band": ["<620", "620-679", "680-739", "740+"], "ltv_band": ["<=60", "60-80", "80-90", ">90"],
        "refi_band": ["< -2", "-2 to -1", "-1 to 0", "0 to 1", "1 to 2", ">= 2"],
        "age_band": ["0-12", "13-36", "37-60", "61-120", "121+"], "dur_bucket": ["1", "2-3", "4-6", "7-12", "13+"],
        "vintage": [str(v) for v in VINTAGES], "year": None}
LABEL = {"fico_band": "Credit score", "ltv_band": "Original LTV", "refi_band": "Refi incentive (pp)",
         "age_band": "Loan age (months)", "dur_bucket": "Months in state", "vintage": "Vintage", "year": "Calendar year"}
MODELS = {"logit": "Semi-Markov logit", "gbm": "Gradient boosting", "static": "Static chain"}
COLOR = {"logit": SERIES[0], "gbm": SERIES[1], "static": SERIES[2]}


def segments(df: pl.DataFrame) -> pl.DataFrame:
    inc = pl.col("original_interest_rate") - pl.col("mortgage30")  # raw incentive, before the training-range floor
    age = pl.col("age") * 12
    return df.with_columns(
        fico_band=FICO_BANDS, ltv_band=LTV_BANDS, year=pl.col("period").dt.year(),
        refi_band=pl.when(inc < -2).then(pl.lit("< -2")).when(inc < -1).then(pl.lit("-2 to -1"))
        .when(inc < 0).then(pl.lit("-1 to 0")).when(inc < 1).then(pl.lit("0 to 1")).when(inc < 2).then(pl.lit("1 to 2"))
        .otherwise(pl.lit(">= 2")),
        age_band=pl.when(age <= 12).then(pl.lit("0-12")).when(age <= 36).then(pl.lit("13-36"))
        .when(age <= 60).then(pl.lit("37-60")).when(age <= 120).then(pl.lit("61-120")).otherwise(pl.lit("121+")))


def y_index(df: pl.DataFrame) -> np.ndarray:
    return df["state"].cast(pl.String).replace_strict({s: i for i, s in enumerate(STATES)}, return_dtype=pl.Int64).to_numpy()


def loss_table(df: pl.DataFrame, probs: dict, label: str) -> list[tuple]:
    y, prev = y_index(df), df["prev_state"].cast(pl.String).to_numpy()
    return [(label, o, int((prev == o).sum()), *[log_loss(P[prev == o], y[prev == o]) for P in probs.values()])
            for o in chain.TRANSIENT]


def chart_rates(tl: pl.DataFrame, probs: dict):
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5), sharex=True)
    for ax, (o, d) in zip(axes.flat, TRANSITIONS):
        sel = (tl["prev_state"] == o).to_numpy()
        g = (tl.filter(pl.Series(sel)).select("period", y=pl.col("state") == d)
             .with_columns(**{k: P[sel, STATES.index(d)] for k, P in probs.items()})
             .group_by("period").agg(pl.len(), pl.col("y").mean(), *[pl.col(k).mean() for k in probs])
             .filter(pl.col("len") >= 100).sort("period"))
        ax.axvspan(*val.COVID, color="#efefef", zorder=0)
        ax.axvline(FIT_END, color=INK2, linewidth=1, linestyle=":")
        ax.plot(g["period"], g["y"], color=INK2, linewidth=1, label="Actual")
        for k in probs:
            ax.plot(g["period"], g[k], color=COLOR[k], linewidth=2, linestyle="--" if k == "static" else "-", label=MODELS[k])
        ax.set_title(f"{o} → {d}", color=INK, fontsize=11, loc="left")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
        style(ax)
    axes[0, 0].legend(frameon=False, labelcolor=INK)
    fig.suptitle("Monthly transition rates, held-out loans, all vintages. Dotted: end of fitting window; grey: COVID",
                 color=INK, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "rates_over_time.png", dpi=150)
    plt.close(fig)


def chart_calibration(cal: pl.DataFrame):
    years = sorted(cal.filter(pl.col("dimension") == "year")["segment"].unique().to_list())
    labels, groups = [], []
    for dim, order in DIMS.items():
        for s in order or years:
            labels.append((dim, s))
        groups.append(len(labels))
    fig, axes = plt.subplots(1, len(TRANSITIONS), figsize=(17, 12), sharey=True)
    ypos = np.arange(len(labels))[::-1]
    for ax, (o, d) in zip(axes, TRANSITIONS):
        c = cal.filter(pl.col("transition") == f"{o} → {d}")
        look = {(r["dimension"], r["segment"]): r for r in c.iter_rows(named=True)}
        for y, key in zip(ypos, labels):
            r = look.get(key)
            if r is None or r["events"] < 20:
                continue
            ax.plot([max(r["lo"], 0.05), min(r["hi"], 20)], [y, y], color=SERIES[0], linewidth=1.5, alpha=0.6)
            ax.plot(r["ratio_logit"], y, "o", color=SERIES[0], markersize=6)
            ax.plot(r["ratio_gbm"], y, "D", color=SERIES[1], markersize=5)
        for g in groups[:-1]:
            ax.axhline(len(labels) - g - 0.5, color="#e5e5e5", linewidth=1)
        ax.axvline(1, color=INK, linewidth=1)
        ax.set_xscale("log")
        ax.set_xlim(0.2, 5)
        ax.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"{o} → {d}", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Actual / predicted (log scale)")
        style(ax)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, [f"{LABEL[k]}: {s}" if i == 0 or labels[i - 1][0] != k else s
                              for i, (k, s) in enumerate(labels)], fontsize=8)
    axes[-1].plot([], [], "o", color=SERIES[0], label="Semi-Markov logit (95% CI)")
    axes[-1].plot([], [], "D", color=SERIES[1], label="Gradient boosting")
    axes[-1].legend(frameon=False, labelcolor=INK, loc="upper right", fontsize=9)
    fig.suptitle("Calibration by segment, out of time (Jan 2022 - Jun 2026; >1 = model predicts too few; < 20 events hidden)",
                 color=INK, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "calibration_by_segment.png", dpi=150)
    plt.close(fig)


def chart_deciles(hd: pl.DataFrame, probs: dict):
    fig, axes = plt.subplots(1, len(TRANSITIONS), figsize=(16, 4.2))
    for ax, (o, d) in zip(axes, TRANSITIONS):
        sel = (hd["prev_state"] == o).to_numpy()
        y = (hd.filter(pl.Series(sel))["state"] == d).to_numpy().astype(float)
        lo, hi = 1, 0
        for k in ["logit", "gbm"]:
            p, a = val.deciles(y, probs[k][sel, STATES.index(d)])
            ax.plot(p, a, "o-" if k == "logit" else "D-", color=COLOR[k], markersize=5, linewidth=1.5, label=MODELS[k])
            pos = np.concatenate([p, a])
            pos = pos[pos > 0]
            lo, hi = min(lo, pos.min()), max(hi, pos.max())
        ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1, linestyle=":")
        ax.set(xscale="log", yscale="log", xlabel="Predicted (decile mean)")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))  # some panels span < 1 decade
            axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:g}%"))
            axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"{o} → {d}", color=INK, fontsize=11, loc="left")
        style(ax)
    axes[0].set_ylabel("Actual")
    axes[0].legend(frameon=False, labelcolor=INK, fontsize=9)
    fig.suptitle("Calibration by predicted-risk decile, out of time (dotted: perfect calibration)", color=INK, x=0.01,
                 ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "calibration_deciles.png", dpi=150)
    plt.close(fig)


def chart_jump(paths: dict, n: int):
    panels = ["Current", "30DPD", "60DPD", "90+DPD", "Prepaid", "Default"]
    h = np.arange(1, JUMP_MONTHS + 1) / 12
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, s in zip(axes.flat, panels):
        j = STATES.index(s)
        ax.plot(h, paths["actual"][:, j], color=INK2, linewidth=2, label="Actual")
        for k in MODELS:
            ax.plot(h, paths[k][:, j], color=COLOR[k], linewidth=2, linestyle="--" if k == "static" else "-",
                    label=MODELS[k])
        ax.set_title(f"Share in {s}" + (" (cumulative)" if s in ("Prepaid", "Default") else ""), color=INK,
                     fontsize=11, loc="left")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1 if s != "Current" else 0))
        style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Years after Jan 2022")
    axes[0, 0].legend(frameon=False, labelcolor=INK)
    fig.suptitle(f"Jump-off backtest: the Jan 2022 book ({n:,}-loan sample) projected on actual macro to Jun 2026",
                 color=INK, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "jumpoff_backtest.png", dpi=150)
    plt.close(fig)


def chart_markov(dur: pl.DataFrame):
    order = ["1", "2-3", "4-6", "7-12", "13+"]
    worse = {"30DPD": ["60DPD", "90+DPD", "Default"], "60DPD": ["90+DPD", "Default"], "90+DPD": ["Default"]}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, o in zip(axes, worse):
        g = dur.filter(pl.col("prev_state") == o, pl.col("n") >= 200)
        g = g.with_columns(worse=pl.sum_horizontal(worse[o])).join(pl.DataFrame({"dur_bucket": order, "k": range(5)}),
                                                                   on="dur_bucket").sort("k")
        x = g["k"].to_numpy()
        ax.bar(x - 0.2, g["Current"], width=0.38, color=SERIES[2], label="Cure to Current")
        ax.bar(x + 0.2, g["worse"], width=0.38, color=SERIES[1], label="Roll to a worse state")
        ax.set_xticks(x, g["dur_bucket"])
        ax.set_xlabel(f"Months already spent in {o}")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_title(f"From {o}: next-month rates", color=INK, fontsize=11, loc="left")
        style(ax)
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False, labelcolor=INK)
    fig.suptitle("Why the model tracks time in state: a first-order chain says these bars would be flat "
                 "(all vintages, to 2019)", color=INK, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "markov_duration.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    tick = lambda msg: print(f"{msg} ({time.time() - t0:.0f}s)", flush=True)  # noqa: E731
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_cols(14)
    pl.Config.set_tbl_width_chars(190)
    OUT.mkdir(parents=True, exist_ok=True)
    mac = extend_macro(pl.read_parquet(INTERIM / "macro.parquet"))
    with open(PROCESSED / "logit_models.pkl", "rb") as f:
        logit_models = pickle.load(f)
    train, test = fit_rows(mac)
    window = pl.scan_parquet(PROCESSED / "panel.parquet").filter(pl.col("vintage").is_in(VINTAGES),
                                                                 pl.col("period") <= FIT_END)
    P_static, _ = chain.transition_matrix(chain.count_matrix(chain.transition_counts(window.filter(~is_test()))))
    tick(f"training rows {train.height:,}, held-out loans {test.height:,}")

    # ---- GBM benchmark: same covariates, history terms, rows and split as the logit ----
    gbm = {}
    for o in chain.TRANSIENT:
        gbm[o] = val.GBMOrigin(o).fit(train.filter(pl.col("prev_state") == o))
        tick(f"GBM {o}: {gbm[o].clf.n_iter_} trees")
    with open(PROCESSED / "gbm_models.pkl", "wb") as f:
        pickle.dump(gbm, f)

    def all_probs(df):
        return {"logit": val.predict(logit_models, df), "gbm": val.predict(gbm, df),
                "static": P_static[[STATES.index(s) for s in df["prev_state"].cast(pl.String)]]}

    panel = history(pl.scan_parquet(PROCESSED / "panel.parquet"))

    # ---- log-loss: in time (held-out loans, fitting window) and out of time (all loans, 2022-26) ----
    hd = segments(logit.covariates(panel.filter(usable(), pl.col("period").is_between(*OOT), keep_current_sample())
                                   .select(COLS), mac).collect())
    hp = all_probs(hd)
    losses = pl.DataFrame(loss_table(test, all_probs(test), "in time (held-out loans, to 2019)")
                          + loss_table(hd, hp, "out of time (all loans, 2022-26)"),
                          schema=["sample", "origin", "rows", *[f"logloss_{k}" for k in MODELS]], orient="row").with_columns(
        logit_vs_static=1 - pl.col("logloss_logit") / pl.col("logloss_static"),
        gbm_vs_static=1 - pl.col("logloss_gbm") / pl.col("logloss_static"),
        logit_vs_gbm=1 - pl.col("logloss_logit") / pl.col("logloss_gbm"))
    losses.write_csv(OUT / "logloss.csv")
    tick(f"out-of-time rows {hd.height:,} scored")

    tl = logit.covariates(panel.filter(usable(), is_test(), keep_current_sample()).select(COLS), mac).collect()
    chart_rates(tl, all_probs(tl))
    tick("rates over time")

    # ---- calibration by segment and decile, out of time ----
    two = {"logit": hp["logit"], "gbm": hp["gbm"]}
    cal = pl.concat([val.calibration(hd, two, o, d, by) for o, d in TRANSITIONS for by in [*DIMS, "property_state"]],
                    how="vertical_relaxed")
    cal.write_csv(OUT / "calibration_by_segment.csv")
    chart_calibration(cal)
    chart_deciles(hd, hp)
    overall = pl.concat([val.calibration(hd.with_columns(all=pl.lit("all")), two, o, d, "all") for o, d in TRANSITIONS])
    tick("calibration done")

    # ---- discrimination: 12-month first 90+ from Current, Jan 2022-25 ----
    raw = pl.scan_parquet(PROCESSED / "panel.parquet")
    static = raw.group_by("loan_identifier").agg(pl.col(logit.STATIC_COLS[1:]).first()).collect()
    disc, pooled = [], {"y": [], "logit": [], "gbm": []}
    for s in SNAPSHOTS:
        pr = panel.filter(pl.col("period") == s).select("loan_identifier", "prior_90_now").collect()
        t = val.snapshot_targets(raw, s).join(static, on="loan_identifier").join(pr, on="loan_identifier") \
            .with_columns(_snap=pl.lit(s)).sort("loan_identifier")
        y = t["y"].to_numpy()
        pooled["y"].append(y)
        pi0 = logit.expand_start(["Current"] * t.height, prior=t["prior_90_now"].to_numpy())
        for k, m in [("logit", logit_models), ("gbm", gbm)]:
            d = logit.project(m, t, mac, 12, start="_snap", pi0=pi0, absorb=("90+DPD",))[-1]
            p = d[:, STATES.index("90+DPD")] + d[:, STATES.index("Default")]
            pooled[k].append(p)
            disc.append({"snapshot": str(s), "model": k, **val.discrimination(y, p), "pred_rate": p.mean(), "actual_rate": y.mean()})
        tick(f"discrimination {s} ({t.height:,} loans)")
    for k in ["logit", "gbm"]:
        y, p = np.concatenate(pooled["y"]), np.concatenate(pooled[k])
        disc.append({"snapshot": "pooled", "model": k, **val.discrimination(y, p), "pred_rate": p.mean(), "actual_rate": y.mean()})
    disc = pl.DataFrame(disc)
    disc.write_csv(OUT / "discrimination.csv")

    # ---- jump-off backtest: the Jan 2022 book (25% random sample) projected to Jun 2026 ----
    book = panel.filter(pl.col("period") == JUMP, pl.col("state").cast(pl.String).is_in(chain.TRANSIENT)) \
        .select(*logit.STATIC_COLS, state0=pl.col("state").cast(pl.String), dur0="months_in_state",
                prior0="prior_90_now").collect().filter(pl.col("loan_identifier").hash(7) % 4 == 0) \
        .sort("loan_identifier").with_columns(_jump=pl.lit(JUMP))
    pi0 = logit.expand_start(book["state0"].to_list(), book["dur0"].to_numpy(), book["prior0"].to_numpy())
    paths = {"actual": val.actual_paths(raw, book, JUMP, JUMP_MONTHS)}
    for k, m in [("logit", logit_models), ("gbm", gbm)]:
        paths[k] = logit.project(m, book, mac, JUMP_MONTHS, start="_jump", pi0=pi0).mean(axis=1)
        tick(f"jump-off {k}")
    start = np.eye(len(STATES))[[STATES.index(s) for s in book["state0"]]].mean(axis=0)
    paths["static"] = np.array([start @ np.linalg.matrix_power(P_static, h) for h in range(1, JUMP_MONTHS + 1)])
    chart_jump(paths, book.height)
    jt = pl.DataFrame([{"h": h, "state": s, **{k: float(paths[k][h - 1, STATES.index(s)]) for k in ["actual", *MODELS]}}
                       for h in [12, 24, 36, JUMP_MONTHS] for s in STATES])
    jt.write_csv(OUT / "jumpoff_backtest.csv")

    # ---- time in state: why the model is semi-Markov ----
    full = panel.filter(pl.col("vintage").is_in(VINTAGES), usable(), pl.col("period") <= FIT_END,
                        pl.col("prev_state") != "Current").select("prev_state", "state", "dur_bucket", "prev_entry").collect()
    dur, entry = val.duration_rates(full, "dur_bucket"), val.duration_rates(full, "prev_entry")
    dur.write_csv(OUT / "markov_by_duration.csv")
    entry.write_csv(OUT / "markov_by_entry_route.csv")
    chart_markov(dur)
    wald = pl.read_csv(ROOT / "reports" / "phase3" / "history_terms_wald.csv")

    r5 = [pl.col(c).round(4) for c in ["actual", "pred_logit", "pred_gbm", "ratio_logit", "ratio_gbm", "lo", "hi"]]
    by = lambda dim: str(cal.filter(pl.col("dimension") == dim).drop("dimension").with_columns(r5))  # noqa: E731
    report = "\n\n".join([
        "## Log-loss by origin (lower is better)", str(losses),
        "## Overall calibration, out of time (actual / predicted)", str(overall.drop("dimension", "segment").with_columns(r5)),
        "## Calibration by refi incentive", by("refi_band"), "## Calibration by year", by("year"),
        "## Calibration by vintage", by("vintage"), "## Calibration by months in state", by("dur_bucket"),
        "## Discrimination: 12-month first 90+ from Current", str(disc),
        "## Jump-off backtest (Jan 2022 book, state shares)", str(jt.with_columns(pl.col(pl.Float64).round(4))),
        "## History terms: joint Wald test from Phase 3", str(wald),
        "## Next-month rates by months in state (fitting window)", str(dur), "## By entry route", str(entry)])
    (OUT / "summary.md").write_text("# Phase 5 results\n\n```\n" + report + "\n```\n")
    print(report)
    tick("done")
