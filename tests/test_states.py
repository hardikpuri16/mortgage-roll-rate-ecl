from datetime import date

import polars as pl

from creditmc.panel import assign_state, build_panel_lazy


def perf(rows):
    return pl.LazyFrame(rows, schema=["loan_identifier", "period", "current_loan_delinquency_status", "zero_balance_code"],
                        orient="row")


def test_state_mapping():
    rows = [("A", date(2008, m, 1), d, z) for m, (d, z) in enumerate(
        [("00", None), ("01", None), ("02", None), ("03", None), ("12", None), ("99", None),
         ("RA", None), ("XX", None), ("00", 1.0), ("05", 9.0), ("00", 16.0), ("00", 96.0)], start=1)]
    got = assign_state(perf(rows)).collect()["state"].to_list()
    assert got == ["Current", "30DPD", "60DPD", "90+DPD", "90+DPD", "90+DPD",
                   "Default", None, "Prepaid", "Default", None, None]


def test_unknown_codes_flagged():
    rows = [("A", date(2008, 1, 1), "ZZ", None), ("B", date(2008, 1, 1), "00", 7.0)]
    assert assign_state(perf(rows)).collect()["state"].to_list() == ["UNKNOWN_DLQ", "UNKNOWN_ZB"]


def test_panel_truncation_gap_and_prev_state():
    rows = [
        ("A", date(2008, 1, 1), "00", None),
        ("A", date(2008, 2, 1), "01", None),
        ("A", date(2008, 4, 1), "02", None),   # gap: March missing
        ("A", date(2008, 5, 1), "03", None),
        ("A", date(2008, 6, 1), "RA", None),   # default
        ("A", date(2008, 9, 1), "RA", 9.0),    # after absorption: dropped
        ("B", date(2008, 1, 1), "00", 1.0),
    ]
    p = build_panel_lazy(perf(rows)).collect()
    a = p.filter(pl.col("loan_identifier") == "A")
    assert a["state"].to_list() == ["Current", "30DPD", "60DPD", "90+DPD", "Default"]
    assert a["prev_state"].to_list() == [None, "Current", None, "60DPD", "90+DPD"]
    assert a["gap_before"].to_list() == [False, False, True, False, False]
    assert a["ever_90"].to_list() == [False, False, False, True, True]
    assert p.filter(pl.col("loan_identifier") == "B")["state"].to_list() == ["Prepaid"]
