"""Estimators for identified causal estimands.

Each estimator returns an `EstimateResult`:
  - estimate (point)
  - std_err  (analytical or bootstrap)
  - ci_low, ci_high (95 %)
  - method (string label)
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class EstimateResult:
    estimate: float
    std_err: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    method: str = ""

    def summary(self) -> str:
        line1 = f"[{self.method}] ATE = {self.estimate:.4f}"
        if self.std_err is not None:
            line1 += f"  (SE = {self.std_err:.4f})"
        if self.ci_low is not None and self.ci_high is not None:
            line1 += f"  95% CI = [{self.ci_low:.4f}, {self.ci_high:.4f}]"
        return line1
