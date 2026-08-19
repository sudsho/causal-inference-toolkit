"""Sensitivity analysis.

Two complementary tools:

1. Rosenbaum bounds. Given a matched pair design and a sweep over Gamma >= 1,
   how strong would unmeasured confounding (an odds ratio Gamma in the
   probability of treatment within a matched pair) need to be to flip a
   significant result. Reference: Rosenbaum (2002), chapter 4.

2. E-value (VanderWeele & Ding, 2017). For a point estimate on the risk-ratio
   scale, the minimum strength of association on the RR scale that an
   unmeasured confounder would need with both T and Y in order to fully
   explain away the observed effect.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from scipy.stats import norm


@dataclass
class RosenbaumBound:
    gamma: float
    upper_p: float
    lower_p: float


@dataclass
class RosenbaumResult:
    bounds: List[RosenbaumBound]
    breakpoint: Optional[float]

    def summary(self) -> str:
        lines = ["[rosenbaum]"]
        for b in self.bounds:
            lines.append(
                f"  gamma={b.gamma:>4.2f}  upper p={b.upper_p:.4f}  lower p={b.lower_p:.4f}"
            )
        if self.breakpoint is not None:
            lines.append(f"  significance lost at gamma >= {self.breakpoint}")
        else:
            lines.append("  significant across the gamma grid")
        return "\n".join(lines)


def rosenbaum_bounds(
    pair_diffs: np.ndarray,
    gamma_grid: List[float],
    alpha: float = 0.05,
) -> RosenbaumResult:
    """Rosenbaum bounds for matched-pair differences using the sign test
    approximation. Pairs where d=0 are dropped per Rosenbaum's convention.

    For a one-sided null of no effect, under sensitivity parameter Gamma the
    treatment-assignment probability per pair lies in
    [1/(1+Gamma), Gamma/(1+Gamma)]. The number of positive differences is
    bounded by Binomial(n, p) with those two p's.
    """
    pair_diffs = np.asarray(pair_diffs)
    pair_diffs = pair_diffs[pair_diffs != 0]
    n = len(pair_diffs)
    n_pos = int(np.sum(pair_diffs > 0))

    bounds: List[RosenbaumBound] = []
    breakpoint: Optional[float] = None
    for g in gamma_grid:
        p_upper = g / (1 + g)
        p_lower = 1 / (1 + g)
        # normal approx to Binomial; adequate for n above ~30.
        # p_upper = Gamma/(1+Gamma) is the least-favourable assignment: it
        # inflates the expected count of positives under the null, so it yields
        # the LARGEST (most conservative) p-value. p_lower does the opposite.
        z_u = (n_pos - n * p_upper) / np.sqrt(n * p_upper * (1 - p_upper) + 1e-12)
        z_l = (n_pos - n * p_lower) / np.sqrt(n * p_lower * (1 - p_lower) + 1e-12)
        upper_p = 1 - norm.cdf(z_u)  # least-favourable assignment (upper bound on p)
        lower_p = 1 - norm.cdf(z_l)  # most-favourable assignment (lower bound on p)
        bounds.append(RosenbaumBound(gamma=g, upper_p=upper_p, lower_p=lower_p))
        if breakpoint is None and upper_p > alpha:
            breakpoint = g
    return RosenbaumResult(bounds=bounds, breakpoint=breakpoint)


# ---------- E-value -------------------------------------------------------


def e_value(rr: float) -> float:
    """E-value for a risk-ratio point estimate (VanderWeele & Ding 2017).

    For RR > 1: E = RR + sqrt(RR * (RR - 1))
    For RR < 1 we map to the reciprocal scale.
    """
    if rr <= 0:
        raise ValueError("risk ratio must be positive")
    if rr < 1:
        rr = 1 / rr
    return rr + (rr * (rr - 1)) ** 0.5


def e_value_ci(rr_lower: float, rr_upper: float) -> float:
    """E-value for the confidence-interval bound closest to the null."""
    if rr_lower > 1:
        bound = rr_lower
    elif rr_upper < 1:
        bound = 1 / rr_upper
    else:
        # CI crosses the null; the E-value for the bound is 1
        return 1.0
    return bound + (bound * (bound - 1)) ** 0.5
