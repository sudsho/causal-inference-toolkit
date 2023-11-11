"""Propensity score matching.

1-NN matching on the logit of the estimated propensity, with optional caliper.
ATT is the default estimand because matching naturally does ATT; ATE comes
from running the same routine in both directions.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from . import EstimateResult


def _propensity(df: pd.DataFrame, treatment: str, confounders: List[str]) -> np.ndarray:
    X = df[confounders].values
    t = df[treatment].astype(int).values
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X, t)
    p = lr.predict_proba(X)[:, 1]
    # logit; clip to avoid +-inf
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def psm_ate(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: List[str],
    caliper: Optional[float] = 0.2,
    n_boot: int = 200,
    random_state: int = 0,
) -> EstimateResult:
    """1-NN propensity score matching ATE."""
    rng = np.random.default_rng(random_state)

    def _ate_on(idx: np.ndarray) -> float:
        sub = df.iloc[idx]
        ps = _propensity(sub, treatment, confounders)
        treated = sub[treatment].astype(int).values == 1
        ps_t = ps[treated].reshape(-1, 1)
        ps_c = ps[~treated].reshape(-1, 1)
        y = sub[outcome].values
        y_t = y[treated]
        y_c = y[~treated]

        # match each treated to nearest control
        if len(ps_c) == 0 or len(ps_t) == 0:
            return float("nan")
        nn_c = NearestNeighbors(n_neighbors=1).fit(ps_c)
        d_tc, i_tc = nn_c.kneighbors(ps_t)
        att_pairs = []
        for k in range(len(ps_t)):
            if caliper is None or d_tc[k, 0] <= caliper:
                att_pairs.append(y_t[k] - y_c[i_tc[k, 0]])

        # match each control to nearest treated for the other half of ATE
        nn_t = NearestNeighbors(n_neighbors=1).fit(ps_t)
        d_ct, i_ct = nn_t.kneighbors(ps_c)
        atc_pairs = []
        for k in range(len(ps_c)):
            if caliper is None or d_ct[k, 0] <= caliper:
                atc_pairs.append(y_t[i_ct[k, 0]] - y_c[k])

        if not att_pairs or not atc_pairs:
            return float("nan")

        n_t = len(ps_t)
        n_c = len(ps_c)
        att = float(np.mean(att_pairs))
        atc = float(np.mean(atc_pairs))
        return (n_t * att + n_c * atc) / (n_t + n_c)

    n = len(df)
    point = _ate_on(np.arange(n))

    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[b] = _ate_on(idx)
    boot = boot[~np.isnan(boot)]
    se = float(np.std(boot, ddof=1)) if len(boot) > 1 else float("nan")
    if len(boot) >= 20:
        lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    else:
        lo, hi = float("nan"), float("nan")

    return EstimateResult(
        estimate=point,
        std_err=se,
        ci_low=lo,
        ci_high=hi,
        method="psm-1NN",
    )
