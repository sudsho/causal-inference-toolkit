"""Synthetic data-generating processes used across tests.

Two DGPs:

  * `linear_confounded` - linear T effect with two confounders. Known ATE.
  * `iv_dgp`            - linear T -> Y but with an unobserved confounder
                          U; one valid instrument Z. OLS biased, IV unbiased.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DGPResult:
    df: pd.DataFrame
    true_ate: float


def linear_confounded(
    n: int = 2000,
    ate: float = 2.0,
    seed: int = 0,
) -> DGPResult:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    # propensity depends on x1, x2
    logit = 0.7 * x1 - 0.5 * x2
    p = 1 / (1 + np.exp(-logit))
    t = (rng.uniform(size=n) < p).astype(int)
    # outcome = ate*T + 1.5*x1 + 0.8*x2 + noise
    y = ate * t + 1.5 * x1 + 0.8 * x2 + rng.normal(scale=1.0, size=n)
    df = pd.DataFrame({"T": t, "Y": y, "x1": x1, "x2": x2})
    return DGPResult(df=df, true_ate=ate)


def iv_dgp(
    n: int = 2000,
    ate: float = 1.5,
    seed: int = 0,
) -> DGPResult:
    """Z -> T -> Y with an unobserved U confounding T and Y.

    OLS of Y on T will be biased. The Wald/2SLS estimator using Z recovers
    the true coefficient on T.
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    u = rng.normal(size=n)  # unobserved
    t = 0.8 * z + 1.0 * u + rng.normal(scale=0.5, size=n)
    y = ate * t + 1.0 * u + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"T": t, "Y": y, "Z": z})
    return DGPResult(df=df, true_ate=ate)
