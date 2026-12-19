from datetime import date

import numpy as np
import polars as pl
import pytest

from creditmc.logit import REFI_FLOOR, FEATURES, OriginModel, covariates, design, expand_start, project, transition_matrices
from creditmc.panel import STATES


def macro(hpi_growth=0.0, start=date(2004, 1, 1)):
    months = pl.date_range(start, date(2012, 12, 1), "1mo", eager=True)
    t = np.arange(len(months))
    return pl.LazyFrame({"property_state": "CA", "period": months, "ur": 5.0, "ur_chg12": 0.0, "hpi_chg12": 0.0,
                         "hpi": 100 * (1 + hpi_growth) ** t, "mortgage30": 6.0})


def loan(**kw):
    d = dict(loan_identifier="L1", property_state="CA", first_payment_date=date(2005, 1, 1), classic_fico=700.0,
             original_debt_to_income_ratio=35.0, original_loan_to_value=80.0, original_upb=100000.0,
             original_interest_rate=6.0, original_loan_term=360.0, loan_purpose="P", occupancy_status="P",
             vintage=2005)
    d.update(kw)
    return pl.DataFrame([d])


def test_current_ltv_hand_example():
    # 0% rate, 10-month term: after 5 payments half the balance is left; HPI doubles from origination -> LTV 0.8*0.5/2.
    rows = loan(original_interest_rate=1e-9, original_loan_term=10.0).lazy().with_columns(period=pl.date(2005, 6, 1))
    m = macro().with_columns(hpi=pl.when(pl.col("period") >= date(2005, 5, 1)).then(200.0).otherwise(100.0))
    c = covariates(rows, m).collect()
    assert c["age"].item() == pytest.approx(5 / 12)
    assert c["ltv"].item() == pytest.approx(0.8 * 0.5 / 2, rel=1e-6)
    assert c["refi_incentive"].item() == pytest.approx(REFI_FLOOR)  # 0% loan vs 6% market: floored


class Stub:
    """Fake fitted result: fixed modeled-destination probabilities."""
    def __init__(self, p):
        self.p = np.array(p)

    def predict(self, X):
        return np.tile(self.p, (X.shape[0], 1))


def stub_models():
    static = {o: np.full(len(STATES), 0.01) for o in STATES[:4]}
    models = {}
    for o, counts, p in [("Current", {"Current": 5000, "30DPD": 5000, "Prepaid": 5000}, [0.9, 0.05, 0.05]),
                         ("30DPD", {"Current": 5000, "30DPD": 5000, "60DPD": 5000}, [0.5, 0.3, 0.2]),
                         ("60DPD", {"60DPD": 5000, "90+DPD": 5000}, [0.6, 0.4]),
                         ("90+DPD", {"90+DPD": 5000, "Default": 5000}, [0.9, 0.1])]:
        m = OriginModel(o, counts, static[o])
        m.result = Stub(p)
        models[o] = m
    return models


def test_rows_sum_to_one_with_fixed_shares():
    P = transition_matrices(stub_models(), np.ones((3, len(FEATURES) + 1)))
    assert np.allclose(P.sum(axis=2), 1)
    assert P[0, 0, STATES.index("Default")] == pytest.approx(0.01)  # rare destination gets its static share


def test_turnover_floor_lifts_only_seasoned_loans():
    m = stub_models()["Current"]
    X = np.ones((2, len(m.features) + 1))
    X[:, 1 + m.features.index("age")] = [3, 7]  # years: young, seasoned
    before = m.predict_row(X)
    m.prepay_floor = 0.2  # stub predicts 0.05 * (1 - fixed shares)
    after = m.predict_row(X)
    pre, cur = STATES.index("Prepaid"), STATES.index("Current")
    assert np.allclose(after.sum(axis=1), 1)
    assert np.allclose(after[0], before[0])  # young loan untouched
    assert after[1, pre] == pytest.approx(0.2)
    assert after[1, cur] == pytest.approx(before[1, cur] - (0.2 - before[1, pre]))


def test_projection_matches_matrix_power():
    models = stub_models()
    out = project(models, loan(), macro(), months=24)
    P = transition_matrices(models, np.ones((1, len(FEATURES) + 1)))[0]  # stubs ignore X, so P is constant
    expected = np.linalg.matrix_power(P, 24)[0]
    assert np.allclose(out[-1, 0], expected)
    assert np.allclose(out.sum(axis=2), 1)


def test_design_rejects_missing_macro():
    rows = loan().lazy().with_columns(period=pl.date(2015, 1, 1))  # beyond the macro table
    with pytest.raises(ValueError, match="NaN covariates"):
        design(covariates(rows, macro()).collect())


def test_covariates_capped_at_training_range():
    from creditmc.logit import AGE_CAP_MONTHS, REFI_FLOOR
    # 2% loan vs 6% market -> incentive -4pp, floored; 25 years old -> age capped, but LTV still uses the true balance.
    rows = loan(original_interest_rate=2.0, first_payment_date=date(1980, 1, 1)).lazy().with_columns(period=pl.date(2005, 1, 1))
    m = macro(start=date(1979, 1, 1))
    c = covariates(rows, m).collect()
    assert c["refi_incentive"].item() == pytest.approx(REFI_FLOOR)
    assert c["age"].item() == pytest.approx(AGE_CAP_MONTHS / 12)
    uncapped = covariates(loan(original_interest_rate=2.0, first_payment_date=date(1998, 1, 1)).lazy()
                          .with_columns(period=pl.date(2005, 1, 1)), m).collect()
    assert c["ltv"].item() < uncapped["ltv"].item()  # older loan has amortised further


class HistStub:
    """Fake model whose probabilities depend on the history features it is handed."""
    def __init__(self, fn):
        self.fn = fn

    def predict_hist(self, Xbase, extras):
        return np.tile(self.fn(extras), (Xbase.shape[0], 1))


def onehot(**p):
    v = np.zeros(len(STATES))
    for s, x in p.items():
        v[STATES.index(s.replace("D30", "30DPD").replace("D90", "90+DPD"))] = x
    return v


def test_projection_advances_and_resets_time_in_state():
    # From 30DPD: half cure in the first month in state, nobody cures after that. A first-order chain would cure 75%
    # by month 2; tracking time in state gives exactly 50%.
    models = {"Current": HistStub(lambda e: onehot(Current=1)),
              "30DPD": HistStub(lambda e: onehot(Current=0.5, D30=0.5) if e["dur_2_3"] == 0 and e["dur_4_6"] == 0
                                else onehot(D30=1)),
              "60DPD": HistStub(lambda e: onehot(Current=1)), "90+DPD": HistStub(lambda e: onehot(Current=1))}
    out = project(models, loan(), macro(), months=3, pi0=expand_start(["30DPD"]))
    assert out[:, 0, STATES.index("Current")] == pytest.approx([0.5, 0.5, 0.5])


def test_projection_carries_prior_90_flag():
    # 90+ -> Current for sure; a Current loan that was ever 90+ defaults, a clean one stays Current.
    models = {"Current": HistStub(lambda e: onehot(Default=1) if e["prior_90"] else onehot(Current=1)),
              "30DPD": HistStub(lambda e: onehot(D30=1)), "60DPD": HistStub(lambda e: onehot(Current=1)),
              "90+DPD": HistStub(lambda e: onehot(Current=1))}
    two = pl.concat([loan(), loan(loan_identifier="L2")])
    out = project(models, two, macro(), months=2, pi0=expand_start(["90+DPD", "Current"]))
    assert out[1, 0, STATES.index("Default")] == 1.0 and out[1, 1, STATES.index("Current")] == 1.0


def test_expanded_projection_conserves_mass_and_absorbs():
    rng = np.random.default_rng(1)
    def rand(_):
        p = rng.random(len(STATES))
        return p / p.sum()
    models = {s: HistStub(rand) for s in STATES[:4]}
    out = project(models, loan(), macro(), months=30, pi0=expand_start(["60DPD"], dur=[5], prior=[1]),
                  absorb=("90+DPD",))
    assert np.allclose(out.sum(axis=2), 1)
    first90 = out[:, 0, STATES.index("90+DPD")] + out[:, 0, STATES.index("Default")]
    assert np.all(np.diff(first90) >= -1e-12)  # 90+ absorbing: first-90+ curve never falls
