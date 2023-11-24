"""Double / debiased machine learning.

Thin wrapper around econml.dml.LinearDML so callers can stay in toolkit-land.
We default to gradient-boosted nuisances when none is supplied; for the linear
DGP in tests this matters little, but for non-linear settings it's a much
better default than OLS.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from . import EstimateResult


def dml_ate(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: List[str],
    cv: int = 5,
    random_state: int = 0,
    model_y=None,
    model_t=None,
) -> EstimateResult:
    """Linear DML ATE via econml."""
    from econml.dml import LinearDML
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

    if model_y is None:
        model_y = GradientBoostingRegressor(random_state=random_state)
    if model_t is None:
        model_t = GradientBoostingClassifier(random_state=random_state)

    if not confounders:
        raise ValueError("dml requires at least one confounder/feature column")

    Y = df[outcome].values
    T = df[treatment].astype(int).values
    X = df[confounders].values

    est = LinearDML(
        model_y=model_y,
        model_t=model_t,
        discrete_treatment=True,
        cv=cv,
        random_state=random_state,
    )
    est.fit(Y, T, X=X, W=None)
    point = float(est.ate(X=X))
    inf = est.ate_inference(X=X)
    try:
        ci_low, ci_high = inf.conf_int(alpha=0.05)
        ci_low = float(np.atleast_1d(ci_low)[0])
        ci_high = float(np.atleast_1d(ci_high)[0])
    except Exception:
        ci_low, ci_high = float("nan"), float("nan")
    try:
        se = float(np.atleast_1d(inf.stderr_mean)[0])
    except Exception:
        try:
            se = float(np.atleast_1d(inf.stderr)[0])
        except Exception:
            se = float("nan")

    return EstimateResult(
        estimate=point,
        std_err=se,
        ci_low=ci_low,
        ci_high=ci_high,
        method="dml-linear",
    )
