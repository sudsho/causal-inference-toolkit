"""DAG representation built on networkx.

Wraps a `networkx.DiGraph` with the few queries we need: ancestors, descendants,
parents, d-separation. The graph nodes are variable names (strings); edges are
directed causal arrows (cause -> effect). Bidirected (latent confounder) edges
are represented as a separate set of unordered pairs and used only by the
identification module.
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterable, Set, Tuple

import networkx as nx


class CausalDAG:
    """Causal DAG over named variables.

    Nodes are variable names. Directed edges (u, v) mean u causes v. Bidirected
    edges represent unobserved common causes; we store them as a set of frozen
    pairs and they do not participate in the directed acyclicity check.
    """

    def __init__(self) -> None:
        self.G: nx.DiGraph = nx.DiGraph()
        self.bidirected: Set[frozenset] = set()

    # ----- construction -------------------------------------------------

    def add_node(self, name: str) -> None:
        self.G.add_node(name)

    def add_edge(self, u: str, v: str) -> None:
        self.G.add_edge(u, v)
        if not nx.is_directed_acyclic_graph(self.G):
            self.G.remove_edge(u, v)
            raise ValueError(f"adding edge {u} -> {v} creates a cycle")

    def add_bidirected(self, u: str, v: str) -> None:
        self.bidirected.add(frozenset({u, v}))
        # make sure both nodes exist
        self.G.add_node(u)
        self.G.add_node(v)

    @classmethod
    def from_edges(
        cls,
        directed: Iterable[Tuple[str, str]],
        bidirected: Iterable[Tuple[str, str]] = (),
    ) -> "CausalDAG":
        d = cls()
        for u, v in directed:
            d.add_edge(u, v)
        for u, v in bidirected:
            d.add_bidirected(u, v)
        return d

    # ----- queries ------------------------------------------------------

    def parents(self, x: str) -> Set[str]:
        return set(self.G.predecessors(x))

    def children(self, x: str) -> Set[str]:
        return set(self.G.successors(x))

    def ancestors(self, x: str) -> Set[str]:
        return set(nx.ancestors(self.G, x))

    def descendants(self, x: str) -> Set[str]:
        return set(nx.descendants(self.G, x))

    def nodes(self) -> Set[str]:
        return set(self.G.nodes())

    # ----- d-separation -------------------------------------------------

    def d_separated(self, x: str, y: str, z: Set[str]) -> bool:
        """True if x and y are d-separated given Z in this DAG.

        Uses the moralised-ancestral-subgraph trick:
          1. take the subgraph on Z and its ancestors plus {x, y}
          2. moralise it (connect parents of every node, drop arrowheads)
          3. remove Z; check connectivity between x and y
        """
        z = set(z)
        if x in z or y in z:
            return True
        keep = {x, y} | z
        for v in z | {x, y}:
            keep |= self.ancestors(v)
        H: nx.Graph = nx.Graph()
        H.add_nodes_from(keep)
        sub = self.G.subgraph(keep)
        # moralise: for every node, connect its parents pairwise
        for v in sub.nodes():
            preds = list(sub.predecessors(v))
            for u in preds:
                H.add_edge(u, v)
            for a, b in combinations(preds, 2):
                H.add_edge(a, b)
        # bidirected edges become undirected edges in the moral graph too
        for pair in self.bidirected:
            a, b = tuple(pair)
            if a in keep and b in keep:
                H.add_edge(a, b)
        H.remove_nodes_from(z)
        if x not in H or y not in H:
            return True
        return not nx.has_path(H, x, y)

    # ----- pretty -------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"CausalDAG(nodes={len(self.G.nodes)}, "
            f"directed={len(self.G.edges)}, bidirected={len(self.bidirected)})"
        )
