"""Identification.

Given a `CausalDAG`, a treatment T, and an outcome Y, find a set of variables
that satisfies one of:

  * back-door criterion (Pearl, 1995)
  * front-door criterion (Pearl, 1995)
  * instrumental variable (Bowden & Turkington 1984; Pearl 1995)

If none works we return None and the caller has to either bring more
assumptions or pick a different estimand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import chain, combinations
from typing import List, Optional, Set

from .dag import CausalDAG


@dataclass
class Estimand:
    """Result of identification.

    `kind` is one of {"backdoor", "frontdoor", "iv"}. The relevant adjustment
    set is in `adjustment_set` for back-door, the mediator is in
    `mediator` for front-door, and the instrument is in `instrument` for IV.
    """

    kind: str
    treatment: str
    outcome: str
    adjustment_set: Set[str] = field(default_factory=set)
    mediator: Optional[str] = None
    instrument: Optional[str] = None
    expression: str = ""


# ---------- helpers ---------------------------------------------------------


def _powerset(iterable):
    s = list(iterable)
    return chain.from_iterable(combinations(s, r) for r in range(len(s) + 1))


# ---------- back-door -------------------------------------------------------


def find_backdoor_set(dag: CausalDAG, t: str, y: str) -> Optional[Set[str]]:
    """Search for a minimal set Z that satisfies the back-door criterion:

      (i) no node in Z is a descendant of T
      (ii) Z d-separates T from Y in the graph with all arrows out of T removed
    """
    descendants_of_t = dag.descendants(t)
    candidates = (dag.nodes() - {t, y}) - descendants_of_t

    # mutilated graph: drop all out-edges of T
    mutilated = CausalDAG()
    mutilated.G = dag.G.copy()
    mutilated.bidirected = set(dag.bidirected)
    for child in list(dag.children(t)):
        mutilated.G.remove_edge(t, child)

    # try smaller sets first -> minimality
    for subset in _powerset(candidates):
        z = set(subset)
        if mutilated.d_separated(t, y, z):
            return z
    return None


def identify_backdoor(dag: CausalDAG, t: str, y: str) -> Optional[Estimand]:
    z = find_backdoor_set(dag, t, y)
    if z is None:
        return None
    expr = (
        f"E[Y|do(T)] = sum_z E[Y|T,Z=z] P(Z=z), with Z = {sorted(z)}"
        if z
        else f"E[Y|do(T)] = E[Y|T] (no adjustment needed)"
    )
    return Estimand(
        kind="backdoor",
        treatment=t,
        outcome=y,
        adjustment_set=z,
        expression=expr,
    )


# ---------- front-door ------------------------------------------------------


def identify_frontdoor(dag: CausalDAG, t: str, y: str) -> Optional[Estimand]:
    """Look for a single mediator M satisfying the front-door criterion:
        (i) M intercepts every directed path T -> ... -> Y
        (ii) no unblocked back-door path from T to M
        (iii) every back-door path from M to Y is blocked by T

    For simplicity we only consider single-mediator front-door here; a more
    general implementation would search subsets.
    """
    candidates = dag.nodes() - {t, y}
    for m in candidates:
        # condition (i): every directed path T -> Y goes through m
        # check by removing m and seeing if T can still reach Y in the dag
        H = dag.G.copy()
        H.remove_node(m)
        import networkx as nx

        if nx.has_path(H, t, y):
            continue

        # condition (ii): no unblocked back-door path from T to M
        # i.e. T and M d-sep in graph with arrows out of T removed and Z = empty
        mutilated_t = CausalDAG()
        mutilated_t.G = dag.G.copy()
        mutilated_t.bidirected = set(dag.bidirected)
        for child in list(dag.children(t)):
            mutilated_t.G.remove_edge(t, child)
        if not mutilated_t.d_separated(t, m, set()):
            continue

        # condition (iii): every back-door path from M to Y blocked by T
        mutilated_m = CausalDAG()
        mutilated_m.G = dag.G.copy()
        mutilated_m.bidirected = set(dag.bidirected)
        for child in list(dag.children(m)):
            mutilated_m.G.remove_edge(m, child)
        if not mutilated_m.d_separated(m, y, {t}):
            continue

        expr = (
            "E[Y|do(T=t)] = sum_m P(M=m|T=t) sum_t' E[Y|M=m,T=t'] P(T=t')"
        )
        return Estimand(
            kind="frontdoor",
            treatment=t,
            outcome=y,
            mediator=m,
            expression=expr,
        )
    return None


# ---------- IV --------------------------------------------------------------


def identify_iv(dag: CausalDAG, t: str, y: str) -> Optional[Estimand]:
    """Look for a node Z that is a valid instrument for T on Y:

      (i) Z and T are associated (Z is a parent of T or has a directed path)
      (ii) Z affects Y only through T (exclusion restriction)
      (iii) Z is independent of unobserved confounders of T-Y

    We approximate (iii) by checking that Z has no bidirected edge to any
    node and that Z and Y are d-separated in the graph with the T->Y arrow
    deleted and Z's path to Y must go through T only.
    """
    import networkx as nx

    for z in dag.nodes() - {t, y}:
        # (i) z reaches t
        if not nx.has_path(dag.G, z, t):
            continue
        # (iii) z has no bidirected confounder
        bid_neighbours = {
            other for pair in dag.bidirected for other in pair if z in pair
        } - {z}
        if bid_neighbours:
            continue
        # (ii) every directed path Z -> Y goes through T
        H = dag.G.copy()
        if t in H:
            H.remove_node(t)
        if nx.has_path(H, z, y):
            continue
        expr = "ATE = Cov(Z, Y) / Cov(Z, T)  (Wald estimator)"
        return Estimand(
            kind="iv",
            treatment=t,
            outcome=y,
            instrument=z,
            expression=expr,
        )
    return None


# ---------- driver ----------------------------------------------------------


def identify(dag: CausalDAG, t: str, y: str) -> List[Estimand]:
    """Return all estimands the toolkit could identify, in priority order."""
    out: List[Estimand] = []
    bd = identify_backdoor(dag, t, y)
    if bd is not None:
        out.append(bd)
    fd = identify_frontdoor(dag, t, y)
    if fd is not None:
        out.append(fd)
    iv = identify_iv(dag, t, y)
    if iv is not None:
        out.append(iv)
    return out
