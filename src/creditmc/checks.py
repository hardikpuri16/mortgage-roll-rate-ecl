"""Phase 1 sanity checks: write tables/figures to reports/phase1 and return a text summary."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

from creditmc.panel import INTERIM, ROOT, STATES

OUT = ROOT / "reports" / "phase1"
DPD = ["Current", "30DPD", "60DPD", "90+DPD"]


def run(vintages: list[int], panel_path) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pl.scan_parquet(panel_path)
    perf = pl.concat([pl.scan_parquet(INTERIM / f"performance_{v}.parquet") for v in vintages])
    orig = pl.concat([pl.scan_parquet(INTERIM / f"origination_{v}.parquet") for v in vintages])
    lines = []

    # 1. Loans per vintage, join coverage, loan id vs file vintage.
    o = orig.group_by("vintage").agg(orig_loans=pl.len(),
        id_year_mismatch=(pl.col("loan_identifier").str.slice(1, 2).cast(pl.Int32) + 2000 != pl.col("vintage")).sum())
    p = perf.group_by("vintage").agg(perf_loans=pl.col("loan_identifier").n_unique(), loan_months=pl.len())
    ids_o, ids_p = orig.select("loan_identifier").unique(), perf.select("loan_identifier").unique()
    no_perf = ids_o.join(ids_p, on="loan_identifier", how="anti").select(pl.len()).collect().item()
    no_orig = ids_p.join(ids_o, on="loan_identifier", how="anti").select(pl.len()).collect().item()
    per_vintage = o.join(p, on="vintage").sort("vintage").collect()
    per_vintage.write_csv(OUT / "loans_per_vintage.csv")
    lines += ["## Loans per vintage", str(per_vintage),
              f"Origination loans with no performance rows: {no_perf}; performance loans with no origination row: {no_orig}"]

    # 2. Raw data integrity: duplicate loan-months, records after the zero-balance record.
    dups = perf.group_by("loan_identifier", "period").len().filter(pl.col("len") > 1).select(pl.len()).collect().item()
    zb_period = perf.filter(pl.col("zero_balance_code").is_not_null()).group_by("loan_identifier").agg(zb=pl.col("period").min())
    after_zb = perf.join(zb_period, on="loan_identifier").filter(pl.col("period") > pl.col("zb")).select(pl.len()).collect().item()
    dlq_codes = perf.filter(~pl.col("current_loan_delinquency_status").str.contains(r"^\d+$")) \
        .group_by("current_loan_delinquency_status").len().collect()
    lines += ["## Raw integrity", f"Duplicate loan-months: {dups}", f"Raw rows after a zero-balance record: {after_zb}",
              f"Non-numeric delinquency codes: {dict(dlq_codes.iter_rows())}"]

    # 3. Panel-level counts.
    pc = panel.select(rows=pl.len(), gaps=pl.col("gap_before").sum(), null_state=pl.col("state").is_null().sum(),
                      censored_zb=pl.col("censored_zb").sum()).collect()
    lines += ["## Panel", str(pc)]

    # 4. How each loan ends.
    last = panel.group_by("loan_identifier").agg(pl.all().sort_by("period").last())
    endings = last.with_columns(ending=pl.when(pl.col("state").is_in(["Prepaid", "Default"])).then(pl.col("state").cast(pl.String))
                                .when(pl.col("censored_zb")).then(pl.lit("Censored_ZB") + pl.col("zero_balance_code").cast(pl.Int32).cast(pl.String))
                                .otherwise(pl.lit("Active_at_cutoff")))
    end_tab = endings.group_by("vintage", "ending").len().collect().pivot("ending", index="vintage", values="len").sort("vintage")
    end_tab.write_csv(OUT / "loan_endings_by_vintage.csv")
    lines += ["## Loan endings by vintage", str(end_tab)]
    via = panel.filter(pl.col("state") == "Default").group_by(
        source=pl.when(pl.col("zero_balance_code").is_null()).then(pl.lit("RA status"))
        .otherwise(pl.lit("ZB ") + pl.col("zero_balance_code").cast(pl.Int32).cast(pl.String))).len().sort("source").collect()
    lines += ["Default source:", str(via)]

    # 5. Lag from first 90+ DPD to default (motivates the ever_90 flag).
    first90 = panel.filter(pl.col("state") == "90+DPD").group_by("loan_identifier").agg(first90=pl.col("period").min())
    dflt = panel.filter(pl.col("state") == "Default").select("loan_identifier", default=pl.col("period"))
    lag = dflt.join(first90, on="loan_identifier", how="left").with_columns(
        lag_m=(pl.col("default").dt.year() - pl.col("first90").dt.year()) * 12 + pl.col("default").dt.month() - pl.col("first90").dt.month())
    lag_s = lag.select(defaults=pl.len(), no_prior_90=pl.col("lag_m").is_null().sum(),
                       lag_median=pl.col("lag_m").median(), lag_p25=pl.col("lag_m").quantile(0.25),
                       lag_p75=pl.col("lag_m").quantile(0.75)).collect()
    lines += ["## Months from first 90+ DPD to Default", str(lag_s)]

    # 6. State counts by month + plot.
    by_month = panel.group_by("period", "state").len().collect().pivot("state", index="period", values="len").sort("period").fill_null(0)
    by_month.write_csv(OUT / "state_counts_by_month.csv")
    pdf = by_month.to_pandas().set_index("period")
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    active = pdf[DPD]
    (active[DPD[1:]].div(active.sum(axis=1), axis=0) * 100).plot.area(ax=ax[0], stacked=True)
    ax[0].set(title="Delinquent share of active loans (%)", xlabel="", ylabel="%")
    pdf[[s for s in ["Prepaid", "Default"] if s in pdf]].plot(ax=ax[1])
    ax[1].set(title="Absorptions per month (loans)", xlabel="")
    fig.tight_layout()
    fig.savefig(OUT / "state_counts_by_month.png", dpi=120)
    plt.close(fig)

    # 7. Pooled transition counts and row-normalized rates.
    tr = panel.filter(pl.col("prev_state").is_not_null() & pl.col("state").is_not_null()) \
        .group_by("prev_state", "state").len().collect()
    counts = tr.pivot("state", index="prev_state", values="len").fill_null(0)
    counts = counts.select("prev_state", *[s for s in STATES if s in counts.columns]).sort("prev_state")
    counts.write_csv(OUT / "transition_counts_pooled.csv")
    num = counts.columns[1:]
    rates = counts.with_columns([(pl.col(c) / pl.sum_horizontal(num)).round(5) for c in num])
    rates.write_csv(OUT / "transition_rates_pooled.csv")
    lines += ["## Pooled transition counts (rows = from)", str(counts), "## Pooled monthly transition rates", str(rates)]

    # 8. Odd transitions: forward jumps of more than one delinquency bucket.
    rank = {s: i for i, s in enumerate(DPD)}
    odd = panel.filter(pl.col("prev_state").is_in(DPD) & pl.col("state").is_in(DPD)).filter(
        pl.col("state").cast(pl.String).replace_strict(rank, return_dtype=pl.Int32)
        - pl.col("prev_state").cast(pl.String).replace_strict(rank, return_dtype=pl.Int32) > 1)
    odd_tab = odd.group_by("prev_state", "state").agg(n=pl.len(), example_loans=pl.col("loan_identifier").head(5)).collect().sort("n", descending=True)
    odd_tab.with_columns(pl.col("example_loans").list.join(";")).write_csv(OUT / "odd_transitions.csv")
    total_dpd = tr.filter(pl.col("prev_state").is_in(DPD) & pl.col("state").is_in(DPD))["len"].sum()
    lines += ["## Odd transitions (skip >1 bucket)", str(odd_tab.drop("example_loans")),
              f"Share of DPD->DPD transitions: {odd_tab['n'].sum() / total_dpd:.4%}"]

    summary = "\n\n".join(lines)
    (OUT / "summary.md").write_text("# Phase 1 checks\n\n```\n" + summary + "\n```\n")
    return summary
