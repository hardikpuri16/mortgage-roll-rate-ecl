"""Phase 2 entry point: pooled and segmented static transition matrices, absorbing-chain PDs, static-chain backtest."""
import sys

sys.path.insert(0, "src")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

from creditmc import chain  # noqa: E402
from creditmc.panel import PROCESSED, ROOT, STATES  # noqa: E402
from run_phase1 import TRAIN  # noqa: E402

OUT = ROOT / "reports" / "phase2"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # dataviz reference categorical slots 1-4
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

FICO_BANDS = (pl.when(pl.col("classic_fico").is_null()).then(pl.lit("Missing"))
              .when(pl.col("classic_fico") < 620).then(pl.lit("<620"))
              .when(pl.col("classic_fico") < 680).then(pl.lit("620-679"))
              .when(pl.col("classic_fico") < 740).then(pl.lit("680-739"))
              .otherwise(pl.lit("740+")))
LTV_BANDS = (pl.when(pl.col("original_loan_to_value").is_null()).then(pl.lit("Missing"))
             .when(pl.col("original_loan_to_value") <= 60).then(pl.lit("<=60"))
             .when(pl.col("original_loan_to_value") <= 80).then(pl.lit("60-80"))
             .when(pl.col("original_loan_to_value") <= 90).then(pl.lit("80-90"))
             .otherwise(pl.lit(">90")))
ORDER = {"fico_band": ["<620", "620-679", "680-739", "740+", "Missing"],
         "ltv_band": ["<=60", "60-80", "80-90", ">90", "Missing"],
         "vintage": [str(v) for v in TRAIN], "pooled": ["all"]}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


MIN_LOANS = 1000  # segment levels smaller than this are too thin for a 6x6 matrix and are skipped


def fit_segments(panel: pl.LazyFrame):
    mats, sums, Ps, skipped = [], [], {}, []
    for seg in ORDER:
        by = None if seg == "pooled" else seg
        counts = chain.transition_counts(panel, by)
        if by is None:
            loans = {"all": None}
        else:
            loans = dict(panel.group_by(pl.col(by).cast(pl.String)).agg(pl.col("loan_identifier").n_unique()).collect().iter_rows())
        for lvl in ORDER[seg]:
            if lvl not in loans:
                continue
            if loans[lvl] is not None and loans[lvl] < MIN_LOANS:
                skipped.append(f"{seg}={lvl} ({loans[lvl]} loans)")
                continue
            c = counts if by is None else counts.filter(pl.col(by).cast(pl.String) == lvl)
            C = chain.count_matrix(c)
            P, se = chain.transition_matrix(C)
            Ps[(seg, lvl)] = P
            sums.append(chain.summarise(P, C).with_columns(segment=pl.lit(seg), level=pl.lit(lvl)))
            for i, f in enumerate(chain.TRANSIENT):
                for j, t in enumerate(STATES):
                    mats.append((seg, lvl, f, t, int(C[i, j]), P[i, j], se[i, j], 0 < C[i, j] < chain.MIN_CELL))
    mats = pl.DataFrame(mats, schema=["segment", "level", "from", "to", "n", "p", "se", "thin_cell"], orient="row")
    sums = pl.concat(sums).select("segment", "level", pl.exclude("segment", "level"))
    return mats, sums, Ps, skipped


def plot_heatmap(P, C):
    k = len(chain.TRANSIENT)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    M = np.where(P[:k] > 0, P[:k], np.nan)
    ax.imshow(M, cmap=LinearSegmentedColormap.from_list("blues", BLUES), norm=LogNorm(1e-5, 1), aspect="auto")
    for i in range(k):
        for j in range(len(STATES)):
            p = P[i, j]
            txt = "0" if p == 0 else (f"{p:.1%}" if p >= 0.001 else f"{p:.3%}")
            ax.text(j, i, txt, ha="center", va="center", fontsize=9, color="white" if p > 0.05 else INK)
    ax.set_xticks(range(len(STATES)), STATES)
    ax.set_yticks(range(k), chain.TRANSIENT)
    ax.set(xlabel="To (next month)", ylabel="From")
    ax.tick_params(length=0, labelcolor=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Pooled monthly transition matrix, vintages {TRAIN[0]}-{TRAIN[-1]}\n"
                 f"{int(C.sum()):,} loan-month transitions; colour is log scale", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "pooled_matrix.png", dpi=150)
    plt.close(fig)


def plot_segment_pd(sums):
    cur = sums.filter(pl.col("start_state") == "Current")
    pooled = cur.filter(pl.col("segment") == "pooled")["pd_lifetime"].item()
    segs = [("fico_band", "Credit score"), ("ltv_band", "Original LTV"), ("vintage", "Vintage")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharex=True)
    for ax, (seg, title) in zip(axes, segs):
        d = cur.filter(pl.col("segment") == seg)
        d = d.with_columns(o=pl.col("level").replace_strict({l: i for i, l in enumerate(ORDER[seg])}, return_dtype=pl.Int32)).sort("o")
        y = np.arange(d.height)[::-1]
        ax.barh(y, d["pd_lifetime"], color=SERIES[0], height=0.6)
        for yi, v in zip(y, d["pd_lifetime"]):
            ax.text(v, yi, f" {v:.1%}", va="center", fontsize=9, color=INK)
        ax.axvline(pooled, color=INK2, linewidth=1, linestyle=":")
        ax.set_yticks(y, d["level"])
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_xlim(0, 0.2)
    fig.suptitle(f"Static-chain lifetime probability of default, starting Current (dotted line: pooled {pooled:.1%})",
                 color=INK, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "lifetime_pd_by_segment.png", dpi=150)
    plt.close(fig)


def actual_default_curves(panel: pl.LazyFrame, horizon: int) -> pl.DataFrame:
    """Share of each vintage's loans defaulted within h months of their first performance record."""
    m = pl.col("period").dt.year().cast(pl.Int32) * 12 + pl.col("period").dt.month().cast(pl.Int32)
    loans = panel.group_by("loan_identifier", "vintage").agg(
        start=m.min(), dflt=m.filter(pl.col("state") == "Default").min()).collect()
    n = loans.group_by("vintage").len()
    hits = loans.filter(pl.col("dflt").is_not_null()).with_columns(h=pl.col("dflt") - pl.col("start"))
    grid = pl.DataFrame({"h": np.arange(1, horizon + 1)}).join(n.select("vintage"), how="cross")
    cum = grid.join(hits.select("vintage", "h"), on="vintage", how="left", suffix="_d") \
        .group_by("vintage", "h").agg(d=(pl.col("h_d") <= pl.col("h")).sum())
    return cum.join(n, on="vintage").with_columns(actual=pl.col("d") / pl.col("len")).sort("vintage", "h")


def plot_static_backtest(curves, Ps, horizon):
    pred = chain.horizon_pd(Ps[("pooled", "all")], horizon)[:, 0]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, v in enumerate(TRAIN):
        d = curves.filter(pl.col("vintage") == v)
        ax.plot(d["h"], d["actual"], color=SERIES[i], linewidth=2, label=f"{v} actual")
        ax.text(horizon + 2, d["actual"][-1], str(v), color=INK, fontsize=9, va="center")
    ax.plot(np.arange(1, horizon + 1), pred, color=INK, linewidth=2, linestyle="--", label="Pooled static chain")
    ax.text(horizon + 2, pred[-1], "static chain", color=INK, fontsize=9, va="center")
    ax.set(xlabel="Months since first performance record", xlim=(0, horizon + 25))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_title("Cumulative default rate: actual by vintage vs pooled static chain (from Current)",
                 color=INK, fontsize=11, loc="left")
    style(ax)
    ax.legend(frameon=False, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "static_chain_vs_actual.png", dpi=150)
    plt.close(fig)
    return pred


if __name__ == "__main__":
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(12)
    pl.Config.set_tbl_width_chars(170)
    OUT.mkdir(parents=True, exist_ok=True)
    panel = (pl.scan_parquet(PROCESSED / "panel.parquet").filter(pl.col("vintage").is_in(TRAIN))
             .with_columns(fico_band=FICO_BANDS, ltv_band=LTV_BANDS, vintage=pl.col("vintage").cast(pl.String)))
    mats, sums, Ps, skipped = fit_segments(panel)
    mats.write_csv(OUT / "transition_matrices.csv")
    sums.write_csv(OUT / "pd_by_segment.csv")
    pooled_C = chain.count_matrix(chain.transition_counts(panel))
    plot_heatmap(Ps[("pooled", "all")], pooled_C)
    plot_segment_pd(sums)
    horizon = 240
    curves = actual_default_curves(panel.with_columns(pl.col("vintage").cast(pl.Int64)), horizon)
    pred = plot_static_backtest(curves, Ps, horizon)
    at = [12, 36, 60, 120, 240]
    bt = curves.filter(pl.col("h").is_in(at)).pivot("vintage", index="h", values="actual") \
        .with_columns(static_chain=pl.Series([pred[h - 1] for h in at]))
    bt.write_csv(OUT / "static_chain_vs_actual.csv")
    thin = mats.filter(pl.col("thin_cell"))
    report = "\n\n".join([
        "## PD and time to absorption by segment", str(sums), f"Skipped (< {MIN_LOANS} loans): {skipped}",
        f"## Thin cells (0 < n < {chain.MIN_CELL}): {thin.height}", str(thin.select("segment", "level", "from", "to", "n")),
        "## Cumulative default: actual by vintage vs pooled static chain", str(bt)])
    (OUT / "summary.md").write_text("# Phase 2 results\n\n```\n" + report + "\n```\n")
    print(report)
