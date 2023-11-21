"""Outcome regression / G-computation estimator.

Fit E[Y | T, X] with any sklearn-compatible regressor. ATE is the average
contrast between predicted Y at T=1 and T=0 over the empirical distribution
of X.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.linear_model import LinearRegression

from . import EstimateResult


def regression_ate(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: List[str],
    learner: Optional[RegressorMixin] = None,
    n_boot: int = 200,
    random_state: int = 0,
) -> EstimateResult:
    if learner is None:
        learner = LinearRegression()

    rng = np.random.default_rng(random_state)
    X = df[confounders + [treatment]].values
    y = df[outcome].values

    def _ate_on(idx: np.ndarray) -> float:
        Xi = X[idx]
        yi = y[idx]
        m = clone_or_copy(learner)
        m.fit(Xi, yi)
        X1 = Xi.copy()
        X1[:, -1] = 1
        X0 = Xi.copy()
        X0[:, -1] = 0
        return float(np.mean(m.predict(X1) - m.predict(X0)))

    n = len(df)
    point = _ate_on(np.arange(n))

    if n_boot <= 0:
        return EstimateResult(estimate=point, method="regression")

    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[b] = _ate_on(idx)
    boot = boot[~np.isnan(boot)]
    if len(boot) < 2:
        return EstimateResult(estimate=point, method="regression")
    se = float(np.std(boot, ddof=1))
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

    return EstimateResult(
        estimate=point,
        std_err=se,
        ci_low=lo,
        ci_high=hi,
        method="regression",
    )


def clone_or_copy(model):
    """Cheap clone that works for the few estimators we use."""
    from sklearn.base import clone

    try:
        return clone(model)
    except Exception:
        import copy

        return copy.deepcopy(model)
