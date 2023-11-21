"""Inverse-probability-weighting estimator.

The Hajek (stabilised) form is what we use because it has lower variance and
doesn't blow up when propensities are extreme. We also clip propensities to
[eps, 1-eps] to avoid the worst behaviour.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import EstimateResult


def ipw_ate(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: List[str],
    eps: float = 1e-3,
    n_boot: int = 200,
    random_state: int = 0,
    stabilised: bool = True,
) -> EstimateResult:
    rng = np.random.default_rng(random_state)

    def _ate_on(idx: np.ndarray) -> float:
        sub = df.iloc[idx]
        X = sub[confounders].values
        t = sub[treatment].astype(int).values
        y = sub[outcome].values
        lr = LogisticRegression(max_iter=1000)
        lr.fit(X, t)
        p = lr.predict_proba(X)[:, 1]
        p = np.clip(p, eps, 1 - eps)
        if stabilised:
            p_t = float(np.mean(t))
            w1 = (t == 1) * p_t / p
            w0 = (t == 0) * (1 - p_t) / (1 - p)
            mu1 = np.sum(w1 * y) / np.sum(w1)
            mu0 = np.sum(w0 * y) / np.sum(w0)
        else:
            mu1 = np.mean((t == 1) * y / p)
            mu0 = np.mean((t == 0) * y / (1 - p))
        return float(mu1 - mu0)

    n = len(df)
    point = _ate_on(np.arange(n))

    if n_boot <= 0:
        return EstimateResult(
            estimate=point, method="ipw" + ("-stab" if stabilised else "-raw")
        )

    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[b] = _ate_on(idx)
    boot = boot[~np.isnan(boot)]
    if len(boot) < 2:
        return EstimateResult(
            estimate=point, method="ipw" + ("-stab" if stabilised else "-raw")
        )
    se = float(np.std(boot, ddof=1))
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

    return EstimateResult(
        estimate=point,
        std_err=se,
        ci_low=lo,
        ci_high=hi,
        method="ipw" + ("-stab" if stabilised else "-raw"),
    )
