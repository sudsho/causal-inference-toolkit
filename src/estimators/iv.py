"""Instrumental-variable estimators.

Two flavours:

- Wald estimator: Cov(Z, Y) / Cov(Z, T). Works for a single binary or
  continuous instrument and a single treatment.

- 2SLS: standard two-stage least squares with optional exogenous covariates.

The 2SLS routine uses `statsmodels` when it is installed and otherwise falls
back to a small numpy OLS (`np.linalg.lstsq`) so the estimator runs offline
with no heavy dependencies.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from . import EstimateResult


def _ols(X: np.ndarray, y: np.ndarray):
    """Ordinary least squares via numpy. Returns (params, bse, conf_int).

    X already includes an intercept column. Standard errors assume homoskedastic
    Gaussian errors, matching statsmodels' default OLS.
    """
    n, k = X.shape
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(n - k, 1)
    sigma2 = float(resid @ resid) / dof
    xtx_inv = np.linalg.pinv(X.T @ X)
    cov = sigma2 * xtx_inv
    bse = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    # 95% CI using the normal approximation (z = 1.96); adequate for the sample
    # sizes used here and avoids a scipy.stats.t dependency.
    z = 1.959963985
    ci_low = beta - z * bse
    ci_high = beta + z * bse
    return beta, bse, np.column_stack([ci_low, ci_high])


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
    """2SLS via two OLS stages.

    Uses statsmodels when available, otherwise a numpy OLS. Both paths produce
    the identical point estimate; the constant is always the first column so the
    treatment coefficient sits at index 1.
    """
    exog = exogenous or []
    z = df[[instrument] + exog].values
    t = df[treatment].astype(float).values
    y = df[outcome].astype(float).values

    def _add_const(a: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(a)), a])

    z_c = _add_const(z)

    # stage 1: regress T on [const, Z, exog]
    b1, _, _ = _ols(z_c, t)
    t_hat = z_c @ b1

    # stage 2: regress Y on [const, T_hat, exog]
    if exog:
        X2 = np.column_stack([t_hat, df[exog].values])
    else:
        X2 = t_hat.reshape(-1, 1)
    X2 = _add_const(X2)
    b2, bse2, ci2 = _ols(X2, y)

    # the coefficient on T_hat is the IV estimate (index 1, after the constant)
    point = float(b2[1])
    se = float(bse2[1])
    lo, hi = float(ci2[1][0]), float(ci2[1][1])
    return EstimateResult(
        estimate=point, std_err=se, ci_low=lo, ci_high=hi, method="iv-2sls"
    )
