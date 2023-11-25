"""Sensitivity (Rosenbaum, E-value) and refutation tests."""

import numpy as np

from src.refute import data_subset, placebo_treatment, random_common_cause
from src.sensitivity import e_value, e_value_ci, rosenbaum_bounds

from .dgp import linear_confounded


def test_e_value_above_one_for_real_effect():
    assert e_value(2.0) > 2.0
    # symmetric for protective effects
    assert abs(e_value(0.5) - e_value(2.0)) < 1e-9


def test_e_value_ci_null_crossing():
    assert e_value_ci(0.8, 1.2) == 1.0


def test_rosenbaum_bounds_breakpoint():
    rng = np.random.default_rng(0)
    diffs = rng.normal(loc=0.5, scale=1.0, size=100)
    out = rosenbaum_bounds(diffs, gamma_grid=[1.0, 1.25, 1.5, 2.0, 5.0])
    # at gamma=1 we should be significant; at gamma=5 not
    assert out.bounds[0].upper_p < 0.05
    assert out.bounds[-1].upper_p > 0.05
    assert out.breakpoint is not None


def _scalar_estimator(df, t, y, conf):
    # cheap estimator: difference in means within deciles of the first conf
    # (good enough for refutation smoke tests)
    from src.estimators.regression import regression_ate
    return float(regression_ate(df, t, y, conf, n_boot=0).estimate)


def test_placebo_passes_when_effect_is_real():
    data = linear_confounded(n=1500, ate=2.0, seed=3)
    orig = _scalar_estimator(data.df, "T", "Y", ["x1", "x2"])
    res = placebo_treatment(
        data.df, "T", "Y", ["x1", "x2"], orig, _scalar_estimator,
        n_iter=20, random_state=1,
    )
    # placebo distribution should be centred near 0
    assert abs(res.new_estimate) < 0.5
    assert res.passes


def test_random_common_cause_passes():
    data = linear_confounded(n=1500, ate=2.0, seed=4)
    orig = _scalar_estimator(data.df, "T", "Y", ["x1", "x2"])
    res = random_common_cause(
        data.df, "T", "Y", ["x1", "x2"], orig, _scalar_estimator,
        n_iter=10, random_state=1,
    )
    assert res.passes


def test_data_subset_passes():
    data = linear_confounded(n=2000, ate=2.0, seed=5)
    orig = _scalar_estimator(data.df, "T", "Y", ["x1", "x2"])
    res = data_subset(
        data.df, "T", "Y", ["x1", "x2"], orig, _scalar_estimator,
        n_iter=15, random_state=1,
    )
    assert res.passes
