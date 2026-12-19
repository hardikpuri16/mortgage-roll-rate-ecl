from datetime import date

import numpy as np
import polars as pl
import pytest

from creditmc import validation as v
from creditmc.panel import STATES, history


def test_history_counts_reset_on_change_and_gap():
    states = ["Current", "30DPD", "30DPD", "60DPD", "90+DPD", "30DPD", "30DPD", "Current"]
    gap = [False] * 6 + [True, False]  # a reporting gap before row 6 starts a new run
    p = pl.DataFrame({"loan_identifier": ["A"] * 8,
                      "period": pl.date_range(date(2010, 1, 1), date(2010, 8, 1), "1mo", eager=True),
                      "state": states, "gap_before": gap})
    h = history(p.lazy()).collect()
    # Row i describes the origin month i-1.
    assert h["months_in_prev"].to_list() == [None, 1, 1, 2, 1, 1, 1, 1]
    assert h["prev_entry"].to_list() == [None, None, "Current", "Current", "30DPD", "60DPD", "90+DPD", None]
    assert h["prior_90"].to_list() == [0, 0, 0, 0, 0, 0, 1, 1]  # 90+ in month 4 is "before" origin months 5 and 6
    assert h["months_in_state"].to_list() == [1, 1, 2, 1, 1, 1, 1, 1]  # same facts with each row as the origin
    assert h["prior_90_now"].to_list() == [0, 0, 0, 0, 0, 1, 1, 1]


def test_calibration_ratio_and_interval():
    df = pl.DataFrame({"prev_state": ["Current"] * 4 + ["30DPD"], "state": ["30DPD", "Current", "Current", "Current", "Current"],
                       "seg": ["a", "a", "b", "b", "a"]})
    P = np.zeros((5, 6))
    P[:, STATES.index("30DPD")] = [0.25, 0.25, 0.5, 0.5, 0.9]
    c = v.calibration(df, {"logit": P}, "Current", "30DPD", "seg")
    a = c.filter(pl.col("segment") == "a").row(0, named=True)
    assert (a["n"], a["events"], a["actual"], a["pred_logit"], a["ratio_logit"]) == (2, 1, 0.5, 0.25, 2.0)
    lo, hi = v.wilson(np.array([1]), np.array([2]))
    assert a["lo"] == pytest.approx(lo[0] / 0.25) and a["hi"] == pytest.approx(hi[0] / 0.25)
    assert c.filter(pl.col("segment") == "b")["ratio_logit"].item() == 0.0


def test_gbm_adaptor_rows_sum_to_one(monkeypatch):
    rng = np.random.default_rng(0)
    n = 600
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 3))])
    y = np.where(X[:, 1] > 1, "30DPD", np.where(X[:, 2] > 1.2, "Prepaid", "Current"))
    monkeypatch.setattr(v.logit, "design", lambda df, *a: X[df["i"].to_numpy()])
    monkeypatch.setattr(v.logit, "origin_features", lambda o: ["a", "b", "c"])
    m = v.GBMOrigin("Current")
    m.clf.set_params(min_samples_leaf=5, early_stopping=False, max_iter=20)
    m.fit(pl.DataFrame({"i": np.arange(n), "state": y}))
    P = m.predict_row(X)
    assert P.shape == (n, 6) and np.allclose(P.sum(1), 1)
    assert P[:, [STATES.index(s) for s in ["60DPD", "90+DPD", "Default"]]].sum() == 0
