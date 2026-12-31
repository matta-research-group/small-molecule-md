"""Shared periodic percolation primitives used by the network and segregation analyses.

A single implementation of the periodic union-find and the wrapping-vector percolation test, so the
aggregate-network analysis (molecule nodes, :mod:`mdwf.analysis.network`) and the glycol-oxygen analysis
(ether-O nodes, :mod:`mdwf.analysis.segregation`) do not each carry their own copy.

Idea: build connected components from pairwise contacts, but give every contact the integer box-image
offset of one endpoint relative to the other. A contact that closes a loop back to the same node in a
*different* periodic image is a **wrapping vector**; the integer rank of a component's wrapping vectors is
its percolation dimension (0 none, 1 a thread, 2 a sheet, 3 a box-spanning network).
"""
from __future__ import annotations

import numpy as np


class PeriodicUnionFind:
    """Union-find over n nodes tracking each node's integer box-image offset from its tree root, and
    collecting per-component wrapping vectors (image discrepancies of loop-closing edges). ``off[x]`` is
    image(x) - image(parent(x)); ``find`` sums offsets up to the root."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.off = [np.zeros(3, dtype=np.int64) for _ in range(n)]
        self.wrap: dict[int, list] = {}

    def find(self, a: int):
        acc = np.zeros(3, dtype=np.int64)
        while self.parent[a] != a:
            acc = acc + self.off[a]
            a = self.parent[a]
        return a, acc

    def union(self, a: int, b: int, o: np.ndarray):
        """Join a and b with the constraint image(b) = image(a) + o (o = integer image offset of b rel. a)."""
        ra, oa = self.find(a)
        rb, ob = self.find(b)
        if ra == rb:
            disc = (oa + o) - ob                     # 0 if consistent; else a new independent loop (wrapping)
            if np.any(disc != 0):
                self.wrap.setdefault(ra, []).append(disc.astype(np.int64))
        else:
            self.parent[rb] = ra
            self.off[rb] = (oa + o) - ob
            if rb in self.wrap:
                self.wrap.setdefault(ra, []).extend(self.wrap.pop(rb))


def analyse_components(uf: PeriodicUnionFind, n: int) -> dict:
    """Per-component wrapping-vector analysis of a filled union-find over ``n`` nodes.

    Returns: perco_dim (max rank over components, 0-3), largest_dim (rank of the largest component),
    spans (bool[3], whether the largest component wraps along each Cartesian axis), largest_size,
    n_in_spanning (nodes in the biggest component that percolates in >=1D), n_nodes.
    """
    roots = [uf.find(i)[0] for i in range(n)]
    comp: dict[int, list[int]] = {}
    for i, r in enumerate(roots):
        comp.setdefault(r, []).append(i)
    comp_dim, comp_wrap = {}, {}
    for r in comp:
        w = uf.wrap.get(r, [])
        if w:
            W = np.vstack(w)
            comp_dim[r] = int(np.linalg.matrix_rank(W.astype(float)))
            comp_wrap[r] = W
        else:
            comp_dim[r] = 0
            comp_wrap[r] = np.zeros((0, 3), dtype=np.int64)
    perco_dim = max(comp_dim.values()) if comp_dim else 0
    largest_root = max(comp, key=lambda r: len(comp[r])) if comp else None
    Wl = comp_wrap.get(largest_root, np.zeros((0, 3), dtype=np.int64))
    spans = (np.abs(Wl).sum(axis=0) > 0) if len(Wl) else np.zeros(3, dtype=bool)
    perc_comps = [r for r, d in comp_dim.items() if d >= 1]
    n_in_spanning = max((len(comp[r]) for r in perc_comps), default=0)
    return {
        "perco_dim": int(perco_dim),
        "largest_dim": int(comp_dim.get(largest_root, 0)),
        "spans": spans,
        "largest_size": len(comp[largest_root]) if largest_root is not None else 0,
        "n_in_spanning": int(n_in_spanning),
        "n_nodes": int(n),
    }
