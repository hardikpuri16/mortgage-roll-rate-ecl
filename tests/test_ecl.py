from datetime import date

import numpy as np
import polars as pl
import pytest

from creditmc import scenarios as sc
from creditmc.ecl import ead_share, ecl_from_paths


def test_ecl_hand_computed():
    marg = np.zeros((24, 2))
    marg[0], marg[12] = 0.1, 0.1  # default mass in month 1 and month 13
    lgd, ead, rate = np.full((24, 2), 0.5), np.full((24, 2), 100.0), np.array([12.0, 12.0])  # 1% a month
    out = ecl_from_paths(marg, lgd, ead, rate, stage=np.array([1, 2]))
    m1, m13 = 5 / 1.01, 5 / 1.01 ** 13
    assert out["ecl_ifrs9"][0] == pytest.approx(m1)          # stage 1: 12-month only
    assert out["ecl_ifrs9"][1] == pytest.approx(m1 + m13)    # stage 2: lifetime
    assert out["ecl_cecl"][0] == pytest.approx(10.0)         # CECL: lifetime, undiscounted


def test_ead_share_endpoints():
    s = ead_share(np.array([6.0]), np.array([120]), 0)
    assert s[0] == pytest.approx(1.0)
    assert ead_share(np.array([6.0]), np.array([120]), 120)[0] == 0.0
    assert ead_share(np.array([1e-9]), np.array([100]), 25)[0] == pytest.approx(0.75, abs=1e-6)  # ~linear at 0%


def test_state_translation_identity():
    months = pl.date_range(date(2024, 1, 1), sc.JUMP_OFF, "1mo", eager=True)
    macro = pl.DataFrame({"property_state": "XX", "period": months, "ur": 5.0, "hpi": 200.0, "mortgage30": 6.0})
    nat = pl.DataFrame({"period": pl.date_range(sc.JUMP_OFF, date(2026, 12, 1), "1mo", eager=True)}).with_columns(
        ur=4.0 + pl.int_range(pl.len()) * 0.1, hpi=100 * 1.01 ** pl.int_range(pl.len()), mortgage30=6.0)
    betas = pl.DataFrame({"property_state": ["XX"], "beta_ur": [1.0], "gamma_hpi": [1.0]})
    s = sc.state_paths(macro, nat, betas).filter(pl.col("period") > sc.JUMP_OFF)
    assert np.allclose(s["ur"].to_numpy(), 5.0 + (nat["ur"].to_numpy()[1:] - 4.0))
    assert np.allclose(np.diff(np.log(s["hpi"].to_numpy())), np.log(1.01))  # same growth as national


def test_reversion_endpoints():
    sa, base = sc.national_monthly("Severely_Adverse"), sc.national_monthly("Baseline")
    after = sa.filter(pl.col("period") >= date(2031, 2, 1))  # last scenario month 2029-02 + 24
    assert after["ur"].to_numpy() == pytest.approx(base["ur"][-1])
    g = np.diff(np.log(after["hpi"].to_numpy()))
    assert g == pytest.approx(np.log1p(sc.LONG_RUN_HPI_GROWTH) / 12)
    assert sa["ur"][0] == base["ur"][0] == 4.5  # common jump-off
