"""IV estimator tests on a DGP with unobserved confounding.

The point: OLS is biased for the T -> Y coefficient because U confounds them.
The Wald and 2SLS estimators using Z should land near the true ATE.
"""

import numpy as np

from src.estimators.iv import two_sls_ate, wald_ate

from .dgp import iv_dgp


def test_wald_recovers_under_unobserved_confounding():
    data = iv_dgp(n=4000, ate=1.5, seed=7)
    res = wald_ate(data.df, "T", "Y", "Z", n_boot=100, random_state=0)
    assert not np.isnan(res.estimate)
    assert abs(res.estimate - data.true_ate) < 0.25, res.summary()


def test_two_sls_recovers_under_unobserved_confounding():
    data = iv_dgp(n=4000, ate=1.5, seed=11)
    res = two_sls_ate(data.df, "T", "Y", "Z")
    assert not np.isnan(res.estimate)
    assert abs(res.estimate - data.true_ate) < 0.2, res.summary()


def test_ols_is_biased_in_iv_dgp():
    """Sanity: a naive OLS on this DGP must be off by a lot. Otherwise our
    test isn't actually checking IV."""
    data = iv_dgp(n=4000, ate=1.5, seed=11)
    t = data.df["T"].to_numpy(dtype=float)
    y = data.df["Y"].to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(t)), t])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    bias = abs(beta[1] - data.true_ate)
    assert bias > 0.3, f"expected OLS bias to be visible; got {bias}"
