import numpy as np
import polars as pl

from creditmc.chain import absorption, count_matrix, horizon_pd, transition_matrix

# Toy chain small enough to solve by hand. States order: Current, 30DPD, 60DPD, 90+DPD, Prepaid, Default


def chain(rows):
    return pl.DataFrame(rows, schema=["prev_state", "state", "n"], orient="row")


def toy_counts():
    return chain([
        ("Current", "Current", 80), ("Current", "30DPD", 10), ("Current", "Prepaid", 10),
        ("30DPD", "Current", 50), ("30DPD", "60DPD", 50),
        ("60DPD", "90+DPD", 100),
        ("90+DPD", "Default", 50), ("90+DPD", "90+DPD", 50),
    ])


def test_matrix_rows_sum_to_one():
    P, se = transition_matrix(count_matrix(toy_counts()))
    assert np.allclose(P.sum(axis=1), 1)
    assert np.isclose(P[0, 1], 0.1) and np.isclose(se[0, 1], np.sqrt(0.1 * 0.9 / 100))


def test_absorption_hand_computed():
    P, _ = transition_matrix(count_matrix(toy_counts()))
    a = absorption(P)
    # From 90+: absorbs to Default w.p. 1, expected 1/0.5 = 2 months.
    assert np.isclose(a["B"][3, 1], 1) and np.isclose(a["months_to_absorption"][3], 2)
    # From 60: 1 month to 90+, then 2 more.
    assert np.isclose(a["months_to_absorption"][2], 3)
    # From 30: d30 = 0.5*dC + 0.5*1 ; from Current: dC = 0.8 dC + 0.1 d30  ->  dC = 1/3, d30 = 2/3.
    assert np.isclose(a["B"][0, 1], 1 / 3) and np.isclose(a["B"][1, 1], 2 / 3)
    assert np.allclose(a["B"].sum(axis=1), 1)


def test_horizon_pd_converges_to_lifetime():
    P, _ = transition_matrix(count_matrix(toy_counts()))
    h = horizon_pd(P, 600)
    assert np.all(np.diff(h[:, 0]) >= -1e-12)
    assert np.isclose(h[-1, 0], absorption(P)["B"][0, 1])
    assert np.isclose(h[0, 3], 0.5)  # one month from 90+: P(default) = 0.5
