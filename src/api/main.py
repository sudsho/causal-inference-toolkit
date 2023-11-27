"""FastAPI app exposing identify / estimate / refute over HTTP.

Request bodies carry the dataframe inline (a list of records). Big datasets
should hit the CLI instead, this endpoint is meant for ad-hoc use from a
notebook or a workflow service.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..dag import CausalDAG
from ..identify import identify as do_identify
from ..pipeline import _ESTIMATORS, _REFUTERS

app = FastAPI(title="causal-inference-toolkit", version="0.1.0")


# ---------- request schemas ------------------------------------------------


class Edge(BaseModel):
    src: str = Field(alias="from")
    dst: str = Field(alias="to")
    kind: str = "directed"  # or "bidirected"

    class Config:
        allow_population_by_field_name = True


class IdentifyRequest(BaseModel):
    treatment: str
    outcome: str
    edges: List[Edge]


class EstimateRequest(BaseModel):
    treatment: str
    outcome: str
    confounders: List[str]
    method: str = "regression"
    rows: List[Dict[str, Any]]
    n_boot: int = 100
    random_state: int = 0


class RefuteRequest(BaseModel):
    treatment: str
    outcome: str
    confounders: List[str]
    method: str = "regression"
    refuter: str = "placebo"
    rows: List[Dict[str, Any]]
    random_state: int = 0


# ---------- routes ---------------------------------------------------------


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/identify")
def identify_endpoint(req: IdentifyRequest) -> Dict[str, Any]:
    dag = CausalDAG.from_edges(
        directed=[(e.src, e.dst) for e in req.edges if e.kind == "directed"],
        bidirected=[(e.src, e.dst) for e in req.edges if e.kind == "bidirected"],
    )
    estimands = do_identify(dag, req.treatment, req.outcome)
    return {
        "estimands": [
            {
                "kind": e.kind,
                "treatment": e.treatment,
                "outcome": e.outcome,
                "adjustment_set": sorted(e.adjustment_set),
                "mediator": e.mediator,
                "instrument": e.instrument,
                "expression": e.expression,
            }
            for e in estimands
        ]
    }


@app.post("/estimate")
def estimate_endpoint(req: EstimateRequest) -> Dict[str, Any]:
    fn = _ESTIMATORS.get(req.method)
    if fn is None:
        raise HTTPException(400, f"unknown method '{req.method}'")
    df = pd.DataFrame.from_records(req.rows)
    kwargs: Dict[str, Any] = {"random_state": req.random_state}
    if req.method != "dml":
        kwargs["n_boot"] = req.n_boot
    res = fn(df, req.treatment, req.outcome, req.confounders, **kwargs)
    return {
        "estimate": res.estimate,
        "std_err": res.std_err,
        "ci_low": res.ci_low,
        "ci_high": res.ci_high,
        "method": res.method,
    }


@app.post("/refute")
def refute_endpoint(req: RefuteRequest) -> Dict[str, Any]:
    base_fn = _ESTIMATORS.get(req.method)
    rfn = _REFUTERS.get(req.refuter)
    if base_fn is None:
        raise HTTPException(400, f"unknown estimator '{req.method}'")
    if rfn is None:
        raise HTTPException(400, f"unknown refuter '{req.refuter}'")

    df = pd.DataFrame.from_records(req.rows)

    def _scalar(d, t_, y_, c_):
        return float(base_fn(d, t_, y_, c_, random_state=req.random_state).estimate)

    orig = _scalar(df, req.treatment, req.outcome, req.confounders)
    res = rfn(
        df, req.treatment, req.outcome, req.confounders,
        orig, _scalar, random_state=req.random_state,
    )
    return {
        "name": res.name,
        "original_estimate": res.original_estimate,
        "new_estimate": res.new_estimate,
        "p_value": res.p_value,
        "passes": res.passes,
        "note": res.note,
    }
