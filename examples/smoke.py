"""Offline smoke test for causal-inference-toolkit.

Runs the full identify -> estimate -> refute loop on a simulated structural
causal model (SCM) whose true ATE is known by construction, and checks that the
estimators land near it. Pure CPU, no downloads, no keys, no GPU. If econml is
not installed the DML step uses the built-in cross-fitted fallback.

    python examples/smoke.py

Exit code 0 means every estimate landed inside tolerance of the true ATE and
the refuters behaved as expected.
"""

from __future__ import annotations

import os
import sys

# make `src` importable when run straight from a fresh clone (no pip install)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.dag import CausalDAG
from src.estimators.dml import dml_ate
from src.estimators.ipw import ipw_ate
from src.estimators.regression import regression_ate
from src.identify import identify
from src.refute import placebo_treatment, random_common_cause

TRUE_ATE = 2.0
N = 3000
SEED = 20240811


def simulate(n: int = N, ate: float = TRUE_ATE, seed: int = SEED) -> pd.DataFrame:
    """Simulate a confounded SCM with a known constant ATE.

        x1, x2 ~ N(0, 1)                       (observed confounders)
        T      ~ Bernoulli(sigmoid(0.7 x1 - 0.5 x2))
        Y      = ate * T + 1.5 x1 + 0.8 x2 + noise

    Both x1 and x2 drive treatment and outcome, so a naive difference in means
    is biased; adjusting for {x1, x2} (the back-door set) recovers `ate`.
    """
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    logit = 0.7 * x1 - 0.5 * x2
    p = 1.0 / (1.0 + np.exp(-logit))
    t = (rng.uniform(size=n) < p).astype(int)
    y = ate * t + 1.5 * x1 + 0.8 * x2 + rng.normal(scale=1.0, size=n)
    return pd.DataFrame({"T": t, "Y": y, "x1": x1, "x2": x2})


def main() -> int:
    print("=" * 66)
    print("causal-inference-toolkit :: offline smoke")
    print("=" * 66)

    df = simulate()
    naive = float(df.loc[df["T"] == 1, "Y"].mean() - df.loc[df["T"] == 0, "Y"].mean())
    print(f"simulated SCM: n={len(df)}, true ATE = {TRUE_ATE:.4f}")
    print(f"naive diff-in-means (biased, no adjustment) = {naive:.4f}")
    print()

    # ---- 1. identification (back-door) ---------------------------------
    dag = CausalDAG.from_edges(
        directed=[
            ("x1", "T"), ("x2", "T"),
            ("x1", "Y"), ("x2", "Y"),
            ("T", "Y"),
        ]
    )
    estimands = identify(dag, "T", "Y")
    backdoor = next((e for e in estimands if e.kind == "backdoor"), None)
    assert backdoor is not None, "back-door identification failed"
    conf = sorted(backdoor.adjustment_set)
    print("[identify] back-door criterion satisfied")
    print(f"           adjustment set Z = {conf}")
    print(f"           {backdoor.expression}")
    print()
    assert conf == ["x1", "x2"], f"unexpected adjustment set: {conf}"

    # ---- 2. estimation --------------------------------------------------
    print("[estimate] adjusting for Z, target true ATE = %.4f" % TRUE_ATE)
    results = {
        "regression": regression_ate(df, "T", "Y", conf, n_boot=100, random_state=0),
        "ipw": ipw_ate(df, "T", "Y", conf, n_boot=100, random_state=0),
        "dml": dml_ate(df, "T", "Y", conf, cv=5, random_state=0),
    }
    tol = 0.4
    ok = True
    for name, res in results.items():
        err = abs(res.estimate - TRUE_ATE)
        flag = "OK  " if err < tol else "FAIL"
        ok = ok and err < tol
        print(f"  [{flag}] {res.summary()}   |err|={err:.4f}")
    print()

    # ---- 3. refutation --------------------------------------------------
    def _scalar(d, t_, y_, c_):
        return float(regression_ate(d, t_, y_, c_, n_boot=0, random_state=0).estimate)

    orig = _scalar(df, "T", "Y", conf)
    placebo = placebo_treatment(
        df, "T", "Y", conf, orig, _scalar, n_iter=30, random_state=1
    )
    rcc = random_common_cause(
        df, "T", "Y", conf, orig, _scalar, n_iter=20, random_state=1
    )
    print("[refute]   probing the regression estimate")
    print("  " + placebo.summary())
    print("  " + rcc.summary())
    print()

    refute_ok = placebo.passes and rcc.passes
    passed = ok and refute_ok
    print("=" * 66)
    print("RESULT:", "PASS - all estimators near true ATE, refuters happy"
          if passed else "FAIL - see rows above")
    print("=" * 66)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
