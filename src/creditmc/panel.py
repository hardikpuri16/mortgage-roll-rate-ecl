"""Phase 1: schema from Freddie Mac's official layout, typed loading, state mapping, loan-month panel."""
import re
import zipfile
from pathlib import Path

import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
RAW, INTERIM, PROCESSED, SCHEMA = (ROOT / p for p in ("data/raw", "data/interim", "data/processed", "schema"))
LAYOUT_XLSX = RAW / "docs" / "file_layout_july_2026.xlsx"

# "Not Available" sentinels transcribed from the User Guide glossary (page in comment).
NA_SENTINELS = {
    "Classic FICO®": "9999",                              # p4
    "First Time Homebuyer Indicator": "9",                # p4
    "Mortgage Insurance Percentage (MI %)": "999",        # p5
    "Number of Units": "99",                              # p5
    "Occupancy Status": "9",                              # p5
    "Original Combined Loan-to-Value (CLTV)": "999",      # p5
    "Original Debt-to-Income (DTI) Ratio": "999",         # p5
    "Original Loan-to-Value (LTV)": "999",                # p6
    "Channel": "9",                                       # p6
    "Property Type": "99",                                # p7
    "Postal Code": "000",                                 # p7
    "Loan Purpose": "9",                                  # p8
    "Number of Borrowers": "99",                          # p8
    "Property Valuation Method": "7",                     # p9
    "VantageScore® 4.0": "9999",                          # p9
    "Estimated Loan-to-Value (ELTV)": "999",              # p14
    "Mortgage Insurance Cancellation Indicator": "7",     # p15
}
GUIDE_PAGE = {k: p for k, p in zip(NA_SENTINELS, [4, 4, 5, 5, 5, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 14, 15])}

# Zero Balance Code enumeration, User Guide p11. Default = the codes the guide uses for Actual Loss (p13).
ZB_PREPAID = {1}
ZB_DEFAULT = {2, 3, 9, 15}
ZB_CENSORED = {16, 96}
STATES = ["Current", "30DPD", "60DPD", "90+DPD", "Prepaid", "Default"]
ABSORBING = {"Prepaid", "Default"}


def snake(name: str) -> str:
    name = re.sub(r"\(.*?\)|®", "", name)
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def build_schema() -> dict[str, pl.DataFrame]:
    """Read the official layout xlsx and write schema/{origination,performance}.csv."""
    SCHEMA.mkdir(exist_ok=True)
    out = {}
    for sheet, fname in [("Origination Data File", "origination"), ("Monthly Performance Data File", "performance")]:
        df = pl.from_pandas(pd.read_excel(LAYOUT_XLSX, sheet_name=sheet, header=1, dtype=str))
        df = df.rename(dict(zip(df.columns, ["position", "attribute", "type", "max_length"])))
        df = df.with_columns(pl.col("attribute", "type").str.strip_chars())
        df = df.with_columns(
            pl.col("position").cast(pl.Int64),
            name=pl.col("attribute").map_elements(snake, return_dtype=pl.String),
            na_value=pl.col("attribute").replace_strict(NA_SENTINELS, default=None),
            guide_page=pl.col("attribute").replace_strict(GUIDE_PAGE, default=None, return_dtype=pl.Int64),
        )
        assert df["position"].to_list() == list(range(1, df.height + 1)), f"{sheet}: positions not 1..n"
        assert df["name"].n_unique() == df.height, f"{sheet}: duplicate field names"
        df.write_csv(SCHEMA / f"{fname}.csv")
        out[fname] = df
    return out


def read_schema(kind: str) -> pl.DataFrame:
    return pl.read_csv(SCHEMA / f"{kind}.csv", schema_overrides={"na_value": pl.String})


def _dtype(type_str: str):
    if type_str.startswith("Date"):
        return pl.Date
    if type_str.startswith("Numeric"):
        return pl.Float64  # shortcut: all numerics as float; codes are cast where used
    return pl.String


def _raw_path(kind: str, vintage: int) -> Path:
    """Return the extracted txt, extracting from sample_YYYY.zip on first use."""
    fname = f"sample_{'orig' if kind == 'origination' else 'perf'}_{vintage}.txt"
    txt = RAW / fname
    if not txt.exists():
        with zipfile.ZipFile(RAW / f"sample_{vintage}.zip") as z:
            z.extract(fname, RAW)
    return txt


def load(kind: str, vintage: int) -> Path:
    """Raw pipe file -> typed parquet in data/interim, sentinels set to null. Returns the parquet path."""
    schema = read_schema(kind)
    names = schema["name"].to_list()
    lf = pl.scan_csv(_raw_path(kind, vintage), separator="|", has_header=False, infer_schema=False,
                     quote_char=None)
    width = len(lf.collect_schema())
    if width != len(names):
        raise ValueError(f"{kind} {vintage}: file has {width} columns, schema has {len(names)}")
    lf = lf.rename(dict(zip(lf.collect_schema().names(), names)))
    exprs = []
    for row in schema.iter_rows(named=True):
        c = pl.col(row["name"]).str.strip_chars()
        missing = (c == "") if row["na_value"] is None else (c == "") | (c == row["na_value"])
        c = pl.when(missing).then(None).otherwise(c)
        dt = _dtype(row["type"])
        if dt == pl.Date:
            c = (c + "01").str.to_date("%Y%m%d")
        elif dt != pl.String:
            c = c.cast(dt)  # strict: a non-numeric value in a numeric field is an error
        exprs.append(c.alias(row["name"]))
    INTERIM.mkdir(parents=True, exist_ok=True)
    out = INTERIM / f"{kind}_{vintage}.parquet"
    lf.select(exprs).with_columns(vintage=pl.lit(vintage, pl.Int16)).sink_parquet(out)
    return out


def assign_state(perf: pl.LazyFrame) -> pl.LazyFrame:
    """Add `state` from zero balance code (takes priority) and delinquency status. Unknown codes raise."""
    zb = pl.col("zero_balance_code").cast(pl.Int64)
    dlq = pl.col("current_loan_delinquency_status")
    dlq_num = dlq.cast(pl.Int64, strict=False)
    return perf.with_columns(
        state=pl.when(zb.is_in(ZB_DEFAULT)).then(pl.lit("Default"))
        .when(zb.is_in(ZB_PREPAID)).then(pl.lit("Prepaid"))
        .when(zb.is_in(ZB_CENSORED)).then(None)
        .when(zb.is_not_null()).then(pl.lit("UNKNOWN_ZB"))
        .when(dlq == "RA").then(pl.lit("Default"))  # REO acquired: foreclosure completed, cannot cure
        .when(dlq == "XX").then(None)               # not available -> missing, not imputed
        .when(dlq_num == 0).then(pl.lit("Current"))
        .when(dlq_num == 1).then(pl.lit("30DPD"))
        .when(dlq_num == 2).then(pl.lit("60DPD"))
        .when(dlq_num >= 3).then(pl.lit("90+DPD"))
        .otherwise(pl.lit("UNKNOWN_DLQ")),
        censored_zb=zb.is_in(ZB_CENSORED),
    )


def _months(d: pl.Expr) -> pl.Expr:
    return d.dt.year().cast(pl.Int32) * 12 + d.dt.month().cast(pl.Int32)


def build_panel_lazy(perf: pl.LazyFrame) -> pl.LazyFrame:
    """Loan-month panel: state, prev_state, gap flag; rows after the first absorbing state removed."""
    p = assign_state(perf).sort("loan_identifier", "period")
    absorbing = pl.col("state").is_in(ABSORBING).cast(pl.Int32)
    p = p.with_columns(n_absorbed_before=absorbing.cum_sum().shift(1, fill_value=0).over("loan_identifier"))
    p = p.filter(pl.col("n_absorbed_before") == 0).drop("n_absorbed_before")
    gap = (_months(pl.col("period")) - _months(pl.col("period")).shift(1).over("loan_identifier")) != 1
    p = p.with_columns(gap_before=gap.fill_null(False))
    # A one-month transition is only observed when the previous row is exactly one month earlier.
    return p.with_columns(
        prev_state=pl.when(pl.col("gap_before")).then(None).otherwise(pl.col("state").shift(1).over("loan_identifier")),
        ever_90=(pl.col("state") == "90+DPD").cast(pl.Int32).cum_max().over("loan_identifier").cast(pl.Boolean),
    )


PERF_COLS = ["loan_identifier", "period", "current_actual_upb", "current_loan_delinquency_status", "loan_age",
             "modification_flag", "zero_balance_code", "current_interest_rate", "vintage"]
ORIG_COLS = ["loan_identifier", "classic_fico", "original_loan_to_value", "original_combined_loan_to_value",
             "original_debt_to_income_ratio", "original_upb", "original_interest_rate", "original_loan_term",
             "property_state", "loan_purpose", "occupancy_status", "channel", "property_type",
             "number_of_borrowers", "first_time_homebuyer_indicator", "mortgage_insurance_percentage",
             "first_payment_date"]


def build_panel(vintages: list[int]) -> Path:
    perf = pl.concat([pl.scan_parquet(INTERIM / f"performance_{v}.parquet").select(PERF_COLS) for v in vintages])
    orig = pl.concat([pl.scan_parquet(INTERIM / f"origination_{v}.parquet").select(ORIG_COLS) for v in vintages])
    panel = build_panel_lazy(perf).join(orig, on="loan_identifier", how="left")
    panel = panel.with_columns(pl.col("state", "prev_state").cast(pl.Enum(STATES + ["UNKNOWN_ZB", "UNKNOWN_DLQ"])))
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "panel.parquet"
    panel.collect().write_parquet(out)
    bad = pl.scan_parquet(out).filter(pl.col("state").cast(pl.String).str.starts_with("UNKNOWN")).collect()
    if bad.height:
        raise ValueError(f"{bad.height} rows with codes not in the User Guide:\n"
                         f"{bad.select('loan_identifier', 'period', 'zero_balance_code', 'current_loan_delinquency_status').head(10)}")
    return out


def history(panel: pl.LazyFrame) -> pl.LazyFrame:
    """Adds, for the origin month of each row (prev_state): months_in_prev (consecutive months in prev_state, counting
    the origin month as 1), prev_entry (the state the loan came from before entering prev_state), prior_90
    (the loan was 90+ in some month before the origin month) and the duration dummies. Also months_in_state and
    prior_90_now: the same two facts with this row's month as the origin (a jump-off). A gap starts a new run."""
    p = panel.sort("loan_identifier", "period").with_columns(
        before=pl.col("state").shift(1).over("loan_identifier"),
        new_run=(pl.col("state") != pl.col("state").shift(1).over("loan_identifier")).fill_null(True) | pl.col("gap_before"))
    p = p.with_columns(run=pl.col("new_run").cast(pl.Int32).cum_sum().over("loan_identifier"))
    p = p.with_columns(
        dur=pl.int_range(1, pl.len() + 1).over("loan_identifier", "run"),
        entry=pl.when(pl.col("new_run") & ~pl.col("gap_before")).then(pl.col("before")).first().over("loan_identifier", "run"),
        was90=(pl.col("state") == "90+DPD").cast(pl.Int8).cum_max().over("loan_identifier"))
    p = p.with_columns(months_in_prev=pl.col("dur").shift(1).over("loan_identifier"),
                       prev_entry=pl.col("entry").shift(1).over("loan_identifier"),
                       prior_90=pl.col("was90").shift(2).over("loan_identifier").fill_null(0).cast(pl.Float64),
                       prior_90_now=pl.col("was90").shift(1).over("loan_identifier").fill_null(0).cast(pl.Float64))
    d = pl.col("months_in_prev")
    return p.rename({"dur": "months_in_state"}).drop("before", "new_run", "run", "entry", "was90").with_columns(
        dur_2_3=d.is_between(2, 3).cast(pl.Float64), dur_4_6=d.is_between(4, 6).cast(pl.Float64),
        dur_7_12=d.is_between(7, 12).cast(pl.Float64), dur_13p=(d >= 13).cast(pl.Float64),
        dur_bucket=pl.when(d == 1).then(pl.lit("1")).when(d <= 3).then(pl.lit("2-3")).when(d <= 6).then(pl.lit("4-6"))
        .when(d <= 12).then(pl.lit("7-12")).otherwise(pl.lit("13+")))
