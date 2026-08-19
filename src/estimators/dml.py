"""Double / debiased machine learning.

Two backends:

- If `econml` is installed we wrap `econml.dml.LinearDML`.
- Otherwise we fall back to a small from-scratch cross-fitted partialling-out
  estimator (Robinson 1988; Chernozhukov et al. 2018) built on numpy + sklearn.
  This keeps DML in the always-works core so the toolkit runs offline with no
  heavy dependencies.

Both default to gradient-boosted nuisances. For the linear DGP in the tests the
choice matters little; for non-linear settings boosting is a better default
than OLS.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from . import EstimateResult


def _has_econml() -> bool:
    try:
        import econml  # noqa: F401

        return True
    except Exception:
        return False


def dml_ate(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: List[str],
    cv: int = 5,
    random_state: int = 0,
    model_y=None,
    model_t=None,
    backend: str = "auto",
) -> EstimateResult:
    """Linear DML ATE.

    `backend` is one of {"auto", "econml", "fallback"}. "auto" uses econml when
    it is importable and the from-scratch cross-fitted estimator otherwise.
    """
    if not confounders:
        raise ValueError("dml requires at least one confounder/feature column")

    use_econml = backend == "econml" or (backend == "auto" and _has_econml())
    if use_econml:
        return _dml_ate_econml(
            df, treatment, outcome, confounders, cv, random_state, model_y, model_t
        )
    return _dml_ate_fallback(
        df, treatment, outcome, confounders, cv, random_state, model_y, model_t
    )


def _dml_ate_econml(
    df, treatment, outcome, confounders, cv, random_state, model_y, model_t
) -> EstimateResult:
    from econml.dml import LinearDML
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

    if model_y is None:
        model_y = GradientBoostingRegressor(random_state=random_state)
    if model_t is None:
        model_t = GradientBoostingClassifier(random_state=random_state)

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


def _dml_ate_fallback(
    df, treatment, outcome, confounders, cv, random_state, model_y, model_t
) -> EstimateResult:
    """Cross-fitted partialling-out DML for a binary treatment.

    Steps (Chernozhukov et al. 2018, "DML1/DML2" partialling-out):
      1. Cross-fit nuisances: l(X) = E[Y|X] and m(X) = E[T|X] on out-of-fold data.
      2. Form residuals Y_res = Y - l(X), T_res = T - m(X).
      3. theta = (T_res . Y_res) / (T_res . T_res)   -- OLS through the origin.
      4. SE from the estimating-equation (sandwich) variance of the residual
         moment.
    """
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

    if model_y is None:
        model_y = GradientBoostingRegressor(random_state=random_state)
    if model_t is None:
        model_t = GradientBoostingClassifier(random_state=random_state)

    Y = df[outcome].to_numpy(dtype=float)
    T = df[treatment].to_numpy(dtype=int)
    X = df[confounders].to_numpy(dtype=float)
    n = len(Y)

    # need at least 2 folds and both classes present for stratification
    n_splits = max(2, min(cv, int(np.bincount(T).min())))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    y_res = np.empty(n, dtype=float)
    t_res = np.empty(n, dtype=float)

    from .regression import clone_or_copy

    for train_idx, test_idx in skf.split(X, T):
        my = clone_or_copy(model_y)
        my.fit(X[train_idx], Y[train_idx])
        y_res[test_idx] = Y[test_idx] - my.predict(X[test_idx])

        mt = clone_or_copy(model_t)
        mt.fit(X[train_idx], T[train_idx])
        # probability of T=1 on the held-out fold
        proba = mt.predict_proba(X[test_idx])
        classes = list(mt.classes_)
        p1 = proba[:, classes.index(1)] if 1 in classes else np.zeros(len(test_idx))
        t_res[test_idx] = T[test_idx] - p1

    denom = float(np.dot(t_res, t_res))
    if abs(denom) < 1e-12:
        return EstimateResult(estimate=float("nan"), method="dml-fallback")
    theta = float(np.dot(t_res, y_res) / denom)

    # sandwich variance for the moment psi = T_res * (Y_res - theta * T_res)
    psi = t_res * (y_res - theta * t_res)
    jac = denom / n  # d/dtheta E[psi] = -E[T_res^2]; sign cancels in the ratio
    var = float(np.mean(psi**2) / (jac**2)) / n
    se = float(np.sqrt(var)) if var > 0 else float("nan")
    ci_low = theta - 1.959963985 * se
    ci_high = theta + 1.959963985 * se

    return EstimateResult(
        estimate=theta,
        std_err=se,
        ci_low=ci_low,
        ci_high=ci_high,
        method="dml-linear-fallback",
    )
