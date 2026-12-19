"""Phase 4 entry point: Fed 2026 scenarios -> state paths -> portfolio projection -> PD, LGD, EAD, ECL."""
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

from creditmc import ecl, scenarios as sc  # noqa: E402
from creditmc.panel import INTERIM, PROCESSED, ROOT, STATES  # noqa: E402
from run_phase1 import TRAIN  # noqa: E402
from run_phase2 import FICO_BANDS, INK, INK2, SERIES, style  # noqa: E402

OUT = ROOT / "reports" / "phase4"
SCEN = {"Baseline": "Baseline", "Severely_Adverse": "Severely adverse"}
HORIZON = 360
STAGE = {"Current": 1, "30DPD": 2, "60DPD": 2, "90+DPD": 3}


def overlay_ratio() -> float:
    """Phase 3 backtest: actual / model lifetime cumulative default for the crisis vintages 2006-07."""
    c = pl.read_csv(ROOT / "reports" / "phase3" / "vintage_curves.csv").filter(
        pl.col("vintage").is_in([2006, 2007]), pl.col("h") == pl.col("h").max())
    return c["actual"].sum() / c["logit"].sum()


def actual_2026(port: pl.DataFrame) -> pl.DataFrame:
    """Actual state shares of the portfolio for each month after jump-off that the data covers (absorbed loans carried)."""
    rows = pl.scan_parquet(PROCESSED / "panel.parquet").filter(
        pl.col("loan_identifier").is_in(port["loan_identifier"].implode()), pl.col("period") > sc.JUMP_OFF) \
        .select("loan_identifier", "period", st=pl.col("state").cast(pl.String)).drop_nulls().collect().sort("period")
    last = rows["period"].max()
    months = pl.date_range(sc.JUMP_OFF, last, "1mo", eager=True, closed="right").to_frame("period")
    grid = port.select("loan_identifier", "state0").join(months, how="cross").sort("period")
    j = grid.join_asof(rows, on="period", by="loan_identifier", strategy="backward")
    # Before a loan's first 2026 record it keeps its jump-off state; after its last record (absorbed) the last state.
    j = j.with_columns(st=pl.col("st").fill_null(pl.col("state0")))
    return j.group_by("period").agg([(pl.col("st") == s).mean().alias(s) for s in STATES]).sort("period")


def chart_scenarios(nat: dict, st_paths: dict):
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    for k, (name, label) in enumerate(SCEN.items()):
        n = nat[name].filter(pl.col("period") <= pl.date(2032, 12, 1))
        axes[0].plot(n["period"], n["ur"], color=SERIES[k], linewidth=2, label=label)
        axes[1].plot(n["period"], n["hpi"] / n["hpi"][0] * 100, color=SERIES[k], linewidth=2)
        axes[2].plot(n["period"], n["mortgage30"], color=SERIES[k], linewidth=2)
    sa = st_paths["Severely_Adverse"].filter(pl.col("period").is_between(pl.date(2025, 1, 1), pl.date(2032, 12, 1)))
    for k, s in enumerate(["NV", "CA", "TX", "NE"]):
        d = sa.filter(pl.col("property_state") == s)
        axes[3].plot(d["period"], d["ur"], color=SERIES[k], linewidth=2)
        i = d["ur"].arg_max()  # label at the peak, where the states sit well apart
        axes[3].text(d["period"][i], d["ur"][i] + 0.3, s, color=INK, fontsize=9, ha="center", va="bottom")
    for ax, t in zip(axes, ["National unemployment (%)", "National house prices (jump-off = 100)",
                            "30-year mortgage rate (%)", "Severely adverse: state unemployment (%)"]):
        ax.set_title(t, color=INK, fontsize=10, loc="left")
        ax.axvspan(date(2029, 2, 1), date(2031, 2, 1), color="#efefef", zorder=0)
        style(ax)
    axes[0].legend(frameon=False, labelcolor=INK)
    fig.suptitle("Fed 2026 supervisory scenarios (grey band: 24-month reversion to long run)", color=INK, x=0.01,
                 ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "scenarios.png", dpi=150)
    plt.close(fig)


def chart_pd(res: dict, w: np.ndarray, ratio: float):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=False)
    yrs = np.arange(1, HORIZON + 1) / 12
    for k, (name, label) in enumerate(SCEN.items()):
        axes[0].plot(yrs, res[name]["cum_pd"] @ w, color=SERIES[k], linewidth=2, label=label)
        axes[1].plot(yrs, res[name]["cum_pd90"] @ w, color=SERIES[k], linewidth=2, label=label)
    axes[0].plot(yrs, np.minimum(res["Severely_Adverse"]["cum_pd"] @ w * ratio, 1), color=SERIES[1], linewidth=1.5,
                 linestyle="--", label=f"Severely adverse + overlay (x{ratio:.2f})")
    for ax, t in zip(axes, ["Cumulative PD: default = disposition (RA / zero-balance)",
                            "Cumulative PD: default = first 90+ DPD"]):
        ax.set_title(t, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Years after Dec 2025")
        ax.set_xlim(0, 20)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
        style(ax)
    axes[0].legend(frameon=False, labelcolor=INK)
    fig.suptitle("Portfolio cumulative PD by scenario (balance-weighted, 25.5k loans active at Dec 2025)",
                 color=INK, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "cumulative_pd.png", dpi=150)
    plt.close(fig)


def chart_ecl(by_stage: pl.DataFrame):
    labels = ["Baseline", "Severely adverse", "Severely adverse + overlay"]
    stages = [1, 2, 3]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for k, s in enumerate(stages):
        v = np.array([by_stage.filter(pl.col("scenario") == l, pl.col("stage") == s)["ecl_ifrs9_m"].sum() for l in labels])
        ax.bar(x, v, bottom=bottom, color=SERIES[k], width=0.55, label=f"Stage {s}", edgecolor="white", linewidth=2)
        bottom += v
    for xi, b in zip(x, bottom):
        ax.text(xi, b, f"${b:.1f}m", ha="center", va="bottom", color=INK, fontsize=10)
    ax.set_xticks(x, labels)
    ax.set_ylabel("IFRS 9 ECL ($m)")
    ax.set_title("IFRS 9 ECL by stage and scenario ($2.41bn portfolio, Dec 2025)", color=INK, fontsize=11, loc="left")
    style(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / "ecl_by_stage.png", dpi=150)
    plt.close(fig)


def chart_lgd(d: pl.DataFrame, res):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, (mi, label) in enumerate([(False, "No MI"), (True, "With MI")]):
        g = (d.filter((pl.col("mi") > 0) == mi).with_columns(b=(pl.col("ltv") * 10).floor().clip(2, 15) / 10)
             .group_by("b").agg(sev=pl.col("severity").mean(), n=pl.len(), mi=pl.col("mi").mean()).filter(pl.col("n") >= 50).sort("b"))
        ax.plot(g["b"] + 0.05, g["sev"], "o", color=SERIES[k], markersize=7, label=f"{label}: observed (bin mean)")
        xs = np.linspace(0.2, 1.6, 50)
        X = np.column_stack([np.ones(50), xs, np.clip(xs - 0.8, 0, None), np.clip(xs - 1, 0, None), np.full(50, g["mi"].mean())])
        ax.plot(xs, X @ res.params, color=SERIES[k], linewidth=2, label=f"{label}: fitted")
    ax.set(xlabel="Current LTV at disposition", ylabel="Loss severity")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_title("Loss severity vs current LTV, 2005-08 dispositions (net of MI recoveries)", color=INK, fontsize=11, loc="left")
    style(ax)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "lgd_vs_ltv.png", dpi=150)
    plt.close(fig)


def chart_backtest(act: pl.DataFrame, dist: np.ndarray):
    cols = ["30DPD", "60DPD", "90+DPD", "Prepaid"]
    m = act.height
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    for ax, c in zip(axes, cols):
        pred = dist[:m, :, STATES.index(c)].mean(axis=1)
        ax.plot(act["period"], act[c], color=INK2, marker="o", markersize=4, linewidth=1.5, label="Actual")
        ax.plot(act["period"], pred, color=SERIES[0], linewidth=2, label="Baseline projection")
        ax.set_title(f"Share in {c}", color=INK, fontsize=10, loc="left")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=2))
        ax.tick_params(axis="x", labelrotation=45)
        style(ax)
    axes[0].legend(frameon=False, labelcolor=INK, fontsize=9)
    fig.suptitle(f"Baseline projection vs what actually happened, {act['period'][0]:%b}-{act['period'][-1]:%b %Y} "
                 "(loan count share)", color=INK, x=0.01,
                 ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "baseline_vs_actual_2026.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(14)
    pl.Config.set_tbl_width_chars(180)
    OUT.mkdir(parents=True, exist_ok=True)
    mac = pl.read_parquet(INTERIM / "macro.parquet")
    betas = sc.state_betas(mac)
    betas.write_csv(OUT / "state_betas.csv")
    nat = {s: sc.national_monthly(s) for s in SCEN}
    st_paths = {s: sc.state_paths(mac, nat[s], betas) for s in SCEN}
    chart_scenarios(nat, st_paths)

    with open(PROCESSED / "logit_models.pkl", "rb") as f:
        models = pickle.load(f)
    lgd_d = ecl.lgd_data(TRAIN, mac.lazy())
    lgd_res = ecl.fit_lgd(lgd_d)
    chart_lgd(lgd_d, lgd_res)
    port = ecl.portfolio(sc.JUMP_OFF).with_columns(_jump=pl.lit(sc.JUMP_OFF))
    print(f"portfolio {port.height:,} loans, ${port['current_actual_upb'].sum() / 1e9:.2f}bn ({time.time() - t0:.0f}s)")

    res = {}
    for s in SCEN:
        res[s] = ecl.run_scenario(models, port, st_paths[s].lazy(), lgd_res, HORIZON)
        print(f"projected {s} ({time.time() - t0:.0f}s)")
    ratio = overlay_ratio()

    upb = port["current_actual_upb"].to_numpy()
    w = upb / upb.sum()
    rate = port["current_interest_rate"].to_numpy().astype(float)
    stage = np.array([STAGE[s] for s in port["state0"]])
    seg = port.select(fico_band=FICO_BANDS, vintage_group=pl.when(pl.col("vintage") <= 2008).then(pl.lit("2005-08"))
                      .otherwise(pl.lit("2012-13")), stage=pl.Series(stage), upb=pl.Series(upb))
    per_loan = []
    for s, label in SCEN.items():
        r = res[s]
        e = ecl.ecl_from_paths(r["marg_pd"], r["lgd"], r["ead"], rate, stage)
        lgd_w = (r["marg_pd"] * r["lgd"]).sum(0) / np.maximum(r["marg_pd"].sum(0), 1e-12)
        variants = [(label, 1.0)] + ([(f"{label} + overlay", ratio)] if s == "Severely_Adverse" else [])
        for lab, k in variants:
            per_loan.append(seg.with_columns(
                scenario=pl.lit(lab), pd_12m=np.minimum(r["cum_pd"][11] * k, 1), pd_life=np.minimum(r["cum_pd"][-1] * k, 1),
                pd90_12m=r["cum_pd90"][11], pd90_life=r["cum_pd90"][-1], lgd=lgd_w,
                ecl_ifrs9=e["ecl_ifrs9"] * k, ecl_cecl=e["ecl_cecl"] * k))
    per_loan = pl.concat(per_loan)

    def summarise(by):
        return (per_loan.group_by(by, maintain_order=True).agg(
            loans=pl.len(), upb_m=pl.col("upb").sum() / 1e6,
            pd_12m=(pl.col("pd_12m") * pl.col("upb")).sum() / pl.col("upb").sum(),
            pd_life=(pl.col("pd_life") * pl.col("upb")).sum() / pl.col("upb").sum(),
            pd90_12m=(pl.col("pd90_12m") * pl.col("upb")).sum() / pl.col("upb").sum(),
            pd90_life=(pl.col("pd90_life") * pl.col("upb")).sum() / pl.col("upb").sum(),
            lgd=(pl.col("lgd") * pl.col("pd_life") * pl.col("upb")).sum() / (pl.col("pd_life") * pl.col("upb")).sum(),
            ecl_ifrs9_m=pl.col("ecl_ifrs9").sum() / 1e6, ecl_cecl_m=pl.col("ecl_cecl").sum() / 1e6)
            .with_columns(ifrs9_pct=pl.col("ecl_ifrs9_m") / pl.col("upb_m"), cecl_pct=pl.col("ecl_cecl_m") / pl.col("upb_m")))

    total = summarise(["scenario"])
    by_stage = summarise(["scenario", "stage"]).sort("scenario", "stage")
    by_fico = summarise(["scenario", "fico_band"]).sort("scenario", "fico_band")
    by_vint = summarise(["scenario", "vintage_group"]).sort("scenario", "vintage_group")
    for name, t in [("ecl_total", total), ("ecl_by_stage", by_stage), ("ecl_by_fico", by_fico), ("ecl_by_vintage_group", by_vint)]:
        t.write_csv(OUT / f"{name}.csv")
    chart_pd(res, w, ratio)
    chart_ecl(by_stage)
    act = actual_2026(port)
    chart_backtest(act, res["Baseline"]["dist"])
    bt = act.select("period", "30DPD", "90+DPD", "Prepaid", "Default").with_columns(
        pred_30=res["Baseline"]["dist"][:act.height, :, 1].mean(1), pred_90=res["Baseline"]["dist"][:act.height, :, 3].mean(1),
        pred_prepaid=res["Baseline"]["dist"][:act.height, :, 4].mean(1))

    pct = [pl.col(c).round(5) for c in ["pd_12m", "pd_life", "pd90_12m", "pd90_life", "lgd", "ifrs9_pct", "cecl_pct"]]
    report = "\n\n".join([
        f"Portfolio: {port.height:,} loans, ${upb.sum() / 1e9:.3f}bn at {sc.JUMP_OFF}; overlay ratio {ratio:.3f}",
        f"LGD model (severity ~ const, ltv, ltv_gt80, ltv_gt100, mi): params {np.round(lgd_res.params, 3).tolist()}, "
        f"R2 {lgd_res.rsquared:.3f}, n {lgd_d.height:,}",
        "## Totals", str(total.with_columns(pct)), "## By stage", str(by_stage.with_columns(pct)),
        "## By credit score band", str(by_fico.with_columns(pct)), "## By vintage group", str(by_vint.with_columns(pct)),
        "## Baseline vs actual, 2026 (loan-count shares)", str(bt),
        "## State betas (extremes)", str(pl.concat([betas.sort("beta_ur").head(3), betas.sort("beta_ur").tail(3)]))])
    (OUT / "summary.md").write_text("# Phase 4 results\n\n```\n" + report + "\n```\n")
    print(report)
    print(f"done in {time.time() - t0:.0f}s")
