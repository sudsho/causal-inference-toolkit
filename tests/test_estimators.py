"""Sanity tests for every estimator on a synthetic DGP with known ATE = 2.0.

Tolerances are deliberately loose because finite samples, but tight enough
to catch obvious sign flips or scale bugs.
"""

import numpy as np
import pytest

from src.estimators.dml import dml_ate
from src.estimators.dr import aipw_ate
from src.estimators.ipw import ipw_ate
from src.estimators.psm import psm_ate
from src.estimators.regression import regression_ate

from .dgp import linear_confounded


CONF = ["x1", "x2"]


@pytest.fixture(scope="module")
def data():
    return linear_confounded(n=2000, ate=2.0, seed=42)


@pytest.mark.parametrize(
    "fn",
    [regression_ate, ipw_ate, aipw_ate, psm_ate],
)
def test_estimator_recovers_ate(fn, data):
    res = fn(data.df, "T", "Y", CONF, n_boot=50, random_state=0)
    assert not np.isnan(res.estimate)
    # within +/- 0.4 of the true 2.0
    assert abs(res.estimate - data.true_ate) < 0.4, res.summary()


def test_dml_recovers_ate(data):
    # dml has its own internal cv; smaller sample fine
    res = dml_ate(data.df, "T", "Y", CONF, cv=3, random_state=0)
    assert not np.isnan(res.estimate)
    assert abs(res.estimate - data.true_ate) < 0.5, res.summary()
