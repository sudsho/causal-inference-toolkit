"""Instrumental-variable estimators.

Two flavours:

- Wald estimator: Cov(Z, Y) / Cov(Z, T). Works for a single binary or
  continuous instrument and a single treatment.

- 2SLS: standard two-stage least squares with optional exogenous covariates.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import EstimateResult


def wald_ate(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    instrument: str,
    n_boot: int = 200,
    random_state: int = 0,
) -> EstimateResult:
    rng = np.random.default_rng(random_state)

    def _ate_on(idx: np.ndarray) -> float:
        sub = df.iloc[idx]
        z = sub[instrument].astype(float).values
        t = sub[treatment].astype(float).values
        y = sub[outcome].astype(float).values
        cov_zy = np.cov(z, y, ddof=1)[0, 1]
        cov_zt = np.cov(z, t, ddof=1)[0, 1]
        if abs(cov_zt) < 1e-10:
            return float("nan")
        return float(cov_zy / cov_zt)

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
        estimate=point, std_err=se, ci_low=lo, ci_high=hi, method="iv-wald"
    )


def two_sls_ate(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    instrument: str,
    exogenous: Optional[List[str]] = None,
) -> EstimateResult:
    """2SLS via statsmodels OLS twice."""
    exog = exogenous or []
    z = df[[instrument] + exog].values
    z = sm.add_constant(z)
    t = df[treatment].astype(float).values
    y = df[outcome].astype(float).values

    # stage 1: regress T on Z
    s1 = sm.OLS(t, z).fit()
    t_hat = s1.predict(z)

    # stage 2: regress Y on T_hat (+ exog)
    if exog:
        X2 = np.column_stack([t_hat, df[exog].values])
    else:
        X2 = t_hat.reshape(-1, 1)
    X2 = sm.add_constant(X2)
    s2 = sm.OLS(y, X2).fit()
    # the coefficient on T_hat is the IV estimate
    point = float(s2.params[1])
    se = float(s2.bse[1])
    lo, hi = float(s2.conf_int()[1][0]), float(s2.conf_int()[1][1])
    return EstimateResult(
        estimate=point, std_err=se, ci_low=lo, ci_high=hi, method="iv-2sls"
    )
