"""Doubly-robust (AIPW) estimator.

Combines an outcome model and a propensity model. If either is correctly
specified the estimator is consistent. The augmentation term protects against
mis-specification of one (but not both) of the two nuisances.

Reference: Robins, Rotnitzky & Zhao (1994).
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

from . import EstimateResult


def aipw_ate(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: List[str],
    outcome_learner: Optional[RegressorMixin] = None,
    eps: float = 1e-3,
    n_boot: int = 200,
    random_state: int = 0,
) -> EstimateResult:
    rng = np.random.default_rng(random_state)
    if outcome_learner is None:
        outcome_learner = LinearRegression()

    def _ate_on(idx: np.ndarray) -> float:
        sub = df.iloc[idx]
        X = sub[confounders].values
        t = sub[treatment].astype(int).values
        y = sub[outcome].values

        # propensity
        lr = LogisticRegression(max_iter=1000)
        lr.fit(X, t)
        p = np.clip(lr.predict_proba(X)[:, 1], eps, 1 - eps)

        # outcome models, fit separately on treated and controls
        from .regression import clone_or_copy

        m1 = clone_or_copy(outcome_learner)
        m0 = clone_or_copy(outcome_learner)
        if (t == 1).sum() < 2 or (t == 0).sum() < 2:
            return float("nan")
        m1.fit(X[t == 1], y[t == 1])
        m0.fit(X[t == 0], y[t == 0])
        mu1 = m1.predict(X)
        mu0 = m0.predict(X)

        # AIPW influence-function form
        psi1 = mu1 + t * (y - mu1) / p
        psi0 = mu0 + (1 - t) * (y - mu0) / (1 - p)
        return float(np.mean(psi1 - psi0))

    n = len(df)
    point = _ate_on(np.arange(n))

    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[b] = _ate_on(idx)
    boot = boot[~np.isnan(boot)]
    se = float(np.std(boot, ddof=1)) if len(boot) > 1 else float("nan")
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

    return EstimateResult(
        estimate=point,
        std_err=se,
        ci_low=lo,
        ci_high=hi,
        method="aipw",
    )
