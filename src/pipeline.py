"""End-to-end driver: identification -> estimation -> refutation.

Reads a YAML config and a dataframe, runs the requested estimators, runs the
listed refuters against the first estimator, and returns a dict of results.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

from .dag import CausalDAG
from .estimators import EstimateResult
from .estimators.dml import dml_ate
from .estimators.dr import aipw_ate
from .estimators.ipw import ipw_ate
from .estimators.psm import psm_ate
from .estimators.regression import regression_ate
from .identify import identify
from .refute import data_subset, placebo_treatment, random_common_cause


_ESTIMATORS = {
    "regression": regression_ate,
    "psm": psm_ate,
    "ipw": ipw_ate,
    "dr": aipw_ate,
    "dml": dml_ate,
}


_REFUTERS = {
    "placebo": placebo_treatment,
    "random_common_cause": random_common_cause,
    "subset": data_subset,
}


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _load_dag(cfg: Dict[str, Any]) -> CausalDAG | None:
    dag_path = (cfg.get("dag") or {}).get("path")
    if not dag_path:
        return None
    with open(dag_path, "r") as f:
        edges = json.load(f)
    return CausalDAG.from_edges(
        directed=[(e["from"], e["to"]) for e in edges if e.get("kind", "directed") == "directed"],
        bidirected=[(e["from"], e["to"]) for e in edges if e.get("kind") == "bidirected"],
    )


def _resolve_confounders(cfg: Dict[str, Any], dag: CausalDAG | None) -> List[str]:
    explicit = cfg["estimand"].get("confounders") or []
    if explicit:
        return list(explicit)
    if dag is None:
        return []
    estimands = identify(dag, cfg["estimand"]["treatment"], cfg["estimand"]["outcome"])
    if estimands and estimands[0].kind == "backdoor":
        return sorted(estimands[0].adjustment_set)
    return []


def run(cfg: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Any]:
    t = cfg["estimand"]["treatment"]
    y = cfg["estimand"]["outcome"]
    dag = _load_dag(cfg)
    confounders = _resolve_confounders(cfg, dag)

    rs = int(cfg.get("random_state", 0))
    estimates: Dict[str, EstimateResult] = {}

    for name in cfg.get("estimators", []):
        fn = _ESTIMATORS.get(name)
        if fn is None:
            import sys as _sys
            print(f"[pipeline] unknown estimator '{name}', skipping", file=_sys.stderr)
            continue
        kwargs: Dict[str, Any] = {"random_state": rs}
        sub = cfg.get(name, {}) or {}
        # only pass kwargs the estimator knows about
        for k in ("n_boot", "caliper", "eps", "stabilised", "cv"):
            if k in sub:
                kwargs[k] = sub[k]
        try:
            estimates[name] = fn(df, t, y, confounders, **kwargs)
        except Exception as exc:  # noqa: BLE001
            estimates[name] = EstimateResult(
                estimate=float("nan"), method=f"{name}-failed: {exc}"
            )

    # refutation against the first successful estimator
    refutations: List[Any] = []
    if estimates:
        first_name, first_est = next(iter(estimates.items()))
        if not np.isnan(first_est.estimate):
            base_fn = _ESTIMATORS[first_name]

            def _scalar(d: pd.DataFrame, t_: str, y_: str, c_: List[str]) -> float:
                return float(base_fn(d, t_, y_, c_, random_state=rs).estimate)

            for r in cfg.get("refute", []):
                rfn = _REFUTERS.get(r)
                if rfn is None:
                    continue
                try:
                    refutations.append(
                        rfn(
                            df,
                            t,
                            y,
                            confounders,
                            float(first_est.estimate),
                            _scalar,
                            random_state=rs,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    refutations.append({"name": r, "error": str(exc)})

    return {
        "treatment": t,
        "outcome": y,
        "confounders": confounders,
        "estimates": {k: asdict(v) for k, v in estimates.items()},
        "refutations": [
            asdict(r) if hasattr(r, "name") else r for r in refutations
        ],
    }
