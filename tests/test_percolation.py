"""Tests for the shared periodic percolation primitives (mdwf.analysis.percolation)."""
import numpy as np
from mdwf.analysis.percolation import PeriodicUnionFind, analyse_components


def _chain_1d(n=12):
    uf = PeriodicUnionFind(n)
    for k in range(n):                      # ring that wraps once along x -> rank-1 wrapping
        o = np.array([1, 0, 0]) if k == n - 1 else np.array([0, 0, 0])
        uf.union(k, (k + 1) % n, o)
    return uf, n


def test_no_wrap_is_zero_dim():
    uf = PeriodicUnionFind(5)
    for k in range(4):
        uf.union(k, k + 1, np.zeros(3, dtype=np.int64))
    c = analyse_components(uf, 5)
    assert c["perco_dim"] == 0 and c["largest_size"] == 5 and c["n_in_spanning"] == 0


def test_one_dim_wrap():
    uf, n = _chain_1d()
    c = analyse_components(uf, n)
    assert c["perco_dim"] == 1 and bool(c["spans"][0]) and not bool(c["spans"][1])
    assert c["n_in_spanning"] == n


def test_three_dim_wrap():
    uf = PeriodicUnionFind(2)                # a single node pair wrapping in x, y and z -> rank 3
    for axis in range(3):
        o = np.zeros(3, dtype=np.int64); o[axis] = 1
        uf.union(0, 0, o)                    # self-loop wrapping (independent image discrepancy)
    c = analyse_components(uf, 2)
    assert c["perco_dim"] == 3


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    fails = 0
    for fn in fns:
        try: fn(); print("PASS", fn.__name__)
        except Exception: fails += 1; print("FAIL", fn.__name__); traceback.print_exc()
    print(f"{len(fns)-fails}/{len(fns)} passed"); raise SystemExit(1 if fails else 0)
