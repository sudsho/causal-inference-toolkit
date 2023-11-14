"""Refutation tests.

Each refuter takes a fitted estimator function and returns a `RefuteResult`
that says whether the original estimate survives a perturbation. None of these
prove an estimate is correct - they just rule out gross mis-specifications.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np
import pandas as pd


@dataclass
class RefuteResult:
    name: str
    original_estimate: float
    new_estimate: float
    p_value: Optional[float] = None
    passes: bool = False
    note: str = ""

    def summary(self) -> str:
        verdict = "PASS" if self.passes else "FAIL"
        s = (
            f"[{self.name}] {verdict}  "
            f"orig={self.original_estimate:.4f} -> new={self.new_estimate:.4f}"
        )
        if self.p_value is not None:
            s += f"  p={self.p_value:.3f}"
        if self.note:
            s += f"  ({self.note})"
        return s


# A refuter signature: (df, treatment, outcome, confounders, original_estimate,
# estimate_fn, **kwargs) -> RefuteResult
RefuterFn = Callable[..., RefuteResult]


# ---------- placebo treatment ---------------------------------------------


def placebo_treatment(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: List[str],
    original_estimate: float,
    estimate_fn: Callable[[pd.DataFrame, str, str, List[str]], float],
    n_iter: int = 50,
    random_state: int = 0,
    tol_sd: float = 2.0,
) -> RefuteResult:
    """Replace T with a random binary draw and re-estimate.

    Expected new ATE = 0. We pass if the original estimate is far from the
    placebo distribution and the placebo distribution is centred near zero.
    """
    rng = np.random.default_rng(random_state)
    null = []
    for _ in range(n_iter):
        rep = df.copy()
        rep[treatment] = rng.integers(0, 2, size=len(rep))
        try:
            null.append(estimate_fn(rep, treatment, outcome, confounders))
        except Exception:
            continue
    null = np.array(null)
    mean = float(null.mean())
    sd = float(null.std(ddof=1)) if len(null) > 1 else 0.0
    new = mean
    # p-value style: how often does |placebo| meet or beat the original?
    p = float(np.mean(np.abs(null) >= abs(original_estimate))) if len(null) else 1.0
    passes = abs(mean) < tol_sd * (sd if sd > 0 else 1e-6)
    return RefuteResult(
        name="placebo",
        original_estimate=original_estimate,
        new_estimate=new,
        p_value=p,
        passes=passes,
        note=f"placebo mean={mean:.4f} sd={sd:.4f} over {len(null)} draws",
    )


# ---------- random common cause -------------------------------------------


def random_common_cause(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: List[str],
    original_estimate: float,
    estimate_fn: Callable[[pd.DataFrame, str, str, List[str]], float],
    n_iter: int = 30,
    random_state: int = 0,
    rel_tol: float = 0.2,
) -> RefuteResult:
    """Add a noise covariate. Estimate should not move much."""
    rng = np.random.default_rng(random_state)
    moved = []
    for i in range(n_iter):
        rep = df.copy()
        new_col = f"_rcc_{i}"
        rep[new_col] = rng.normal(size=len(rep))
        try:
            moved.append(
                estimate_fn(rep, treatment, outcome, confounders + [new_col])
            )
        except Exception:
            continue
    moved = np.array(moved)
    new = float(moved.mean()) if len(moved) else float("nan")
    if abs(original_estimate) < 1e-9:
        passes = abs(new) < rel_tol
    else:
        passes = abs(new - original_estimate) / abs(original_estimate) < rel_tol
    return RefuteResult(
        name="random_common_cause",
        original_estimate=original_estimate,
        new_estimate=new,
        passes=passes,
        note=f"mean over {len(moved)} added covariates",
    )


# ---------- data subset ---------------------------------------------------


def data_subset(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: List[str],
    original_estimate: float,
    estimate_fn: Callable[[pd.DataFrame, str, str, List[str]], float],
    fraction: float = 0.7,
    n_iter: int = 50,
    random_state: int = 0,
    rel_tol: float = 0.25,
) -> RefuteResult:
    """Re-estimate on bootstrap fraction subsets. Estimate should be stable."""
    rng = np.random.default_rng(random_state)
    n = len(df)
    sample_n = max(1, int(fraction * n))
    estimates = []
    for _ in range(n_iter):
        idx = rng.choice(n, size=sample_n, replace=False)
        try:
            estimates.append(estimate_fn(df.iloc[idx], treatment, outcome, confounders))
        except Exception:
            continue
    estimates = np.array(estimates)
    new = float(estimates.mean()) if len(estimates) else float("nan")
    if abs(original_estimate) < 1e-9:
        passes = abs(new) < rel_tol
    else:
        passes = abs(new - original_estimate) / abs(original_estimate) < rel_tol
    return RefuteResult(
        name="data_subset",
        original_estimate=original_estimate,
        new_estimate=new,
        passes=passes,
        note=f"frac={fraction}, n_iter={len(estimates)}",
    )
