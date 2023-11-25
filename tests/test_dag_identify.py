"""Identification tests on small hand-built DAGs."""

import pytest

from src.dag import CausalDAG
from src.identify import (
    find_backdoor_set,
    identify,
    identify_backdoor,
    identify_frontdoor,
    identify_iv,
)


def test_d_separation_basic():
    # X -> Y -> Z chain
    dag = CausalDAG.from_edges([("X", "Y"), ("Y", "Z")])
    assert dag.d_separated("X", "Z", {"Y"})
    assert not dag.d_separated("X", "Z", set())


def test_backdoor_simple_confounder():
    # T <- C -> Y, T -> Y. {C} is the backdoor set.
    dag = CausalDAG.from_edges([("C", "T"), ("C", "Y"), ("T", "Y")])
    z = find_backdoor_set(dag, "T", "Y")
    assert z == {"C"}
    est = identify_backdoor(dag, "T", "Y")
    assert est is not None
    assert est.kind == "backdoor"
    assert est.adjustment_set == {"C"}


def test_frontdoor_via_mediator():
    # T -> M -> Y; latent confounder U <-> T, U <-> Y (bidirected)
    dag = CausalDAG.from_edges(
        [("T", "M"), ("M", "Y")],
        bidirected=[("T", "Y")],
    )
    est = identify_frontdoor(dag, "T", "Y")
    assert est is not None
    assert est.kind == "frontdoor"
    assert est.mediator == "M"


def test_iv_simple():
    # Z -> T -> Y; bidirected T <-> Y (unobserved confounder)
    dag = CausalDAG.from_edges(
        [("Z", "T"), ("T", "Y")],
        bidirected=[("T", "Y")],
    )
    est = identify_iv(dag, "T", "Y")
    assert est is not None
    assert est.kind == "iv"
    assert est.instrument == "Z"


def test_identify_returns_priority_order():
    dag = CausalDAG.from_edges([("C", "T"), ("C", "Y"), ("T", "Y")])
    estimands = identify(dag, "T", "Y")
    assert estimands
    # backdoor first
    assert estimands[0].kind == "backdoor"


def test_cycle_rejected():
    dag = CausalDAG()
    dag.add_edge("A", "B")
    with pytest.raises(ValueError):
        dag.add_edge("B", "A")
