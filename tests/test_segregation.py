"""Synthetic tests for the side-chain segregation metrics (mdwf.analysis.segregation).

Run with pytest in the analysis env (needs numpy, MDAnalysis, networkx), or standalone:
    PYTHONPATH=src python tests/test_segregation.py
"""
import numpy as np

from mdwf.analysis.segregation import SqAccumulator, segregation_peak, glycol_percolation, giwaxs_peaks

L = 60.0


def test_xray_iq_recovers_lamellar_and_pipi():
    """Electron-weighted powder I(q): a system with a 20 A lamellar modulation (heavy 'core' in slabs)
    and a 3.8 A pi-pi stack (planes of heavy atoms along z) -> GIWAXS peaks at both d-spacings."""
    rng = np.random.default_rng(3)
    d_lam, d_pi = 20.0, 3.8
    # stacked planes every d_pi along z (the pi-pi (010)), concentrated in lamellar slabs along x
    zs = np.arange(0, L, d_pi)
    pts = []
    for k in range(int(L // d_lam)):                        # lamellar slabs along x
        for z in zs:
            n = 60
            p = np.column_stack([rng.uniform(k * d_lam, k * d_lam + d_lam / 2, n),
                                 rng.uniform(0, L, n), np.full(n, z)])
            pts.append(p)
    R = np.vstack(pts); w = np.full(len(R), 6.0)            # carbon-like electron weight
    acc = SqAccumulator(q_max=2.2, dq=0.02)
    for _ in range(6):
        acc.add_weighted(R + rng.normal(0, 0.15, R.shape), w, L)
    r = acc.result(); gi = giwaxs_peaks(r["q_invA"], r["S_cc"])
    assert gi["lamellar_spacing_A"] is not None and abs(gi["lamellar_spacing_A"] - d_lam) < 3.0, gi
    assert gi["pi_pi_spacing_A"] is not None and abs(gi["pi_pi_spacing_A"] - d_pi) < 0.4, gi


def test_sq_recovers_lamellar_spacing():
    """Alternating core/side slabs of period d=20 A -> S_cc(q) peak at q*=2pi/20, d*~20 A."""
    rng = np.random.default_rng(0)
    d = 20.0

    def slab(n, lo, hi):
        p = rng.uniform(0, L, (n, 3)); p[:, 0] = rng.uniform(lo, hi, n); return p

    core = np.vstack([slab(800, k * d, k * d + d / 2) for k in range(int(L // d))])
    side = np.vstack([slab(800, k * d + d / 2, (k + 1) * d) for k in range(int(L // d))])
    acc = SqAccumulator(q_max=1.0, dq=0.02)
    acc.add(core, side, L)
    r = acc.result()
    pk = segregation_peak(r["q_invA"], r["S_cc"])
    assert pk["is_peak"]
    assert abs(pk["d_star_A"] - d) < 3.0, pk


def test_glycol_percolation_1d_chain():
    """O chain spanning x and wrapping the box -> perco_dim 1, spans x only."""
    xs = np.arange(0, L, 4.0)
    A = np.column_stack([xs, np.full(len(xs), 30.0), np.full(len(xs), 30.0)])
    a = glycol_percolation(A, L, cutoff=5.5)
    assert a["gl_perco_dim"] == 1 and a["gl_spans_x"] == 1.0 and a["gl_percolating"] == 1.0
    assert a["gl_spans_y"] == 0.0 and a["gl_spans_z"] == 0.0


def test_glycol_percolation_compact_blob_not_percolating():
    rng = np.random.default_rng(1)
    B = rng.uniform(25, 30, (10, 3))
    b = glycol_percolation(B, L, cutoff=5.5)
    assert b["gl_perco_dim"] == 0 and b["gl_percolating"] == 0.0
    assert b["gl_largest_o_cluster_frac"] == 1.0            # all in one cluster, but it does not span


def test_glycol_percolation_3d_grid():
    g = np.arange(0, L, 5.0)
    X, Y, Z = np.meshgrid(g, g, g)
    C = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    c = glycol_percolation(C, L, cutoff=5.5)
    assert c["gl_perco_dim"] == 3 and c["gl_percolating_3d"] == 1.0


def test_sq_no_segregation_is_flat():
    """A homogeneous mix (no slabs) has no segregation peak once frames are averaged (as in real use)."""
    rng = np.random.default_rng(2)
    acc = SqAccumulator(q_max=1.0, dq=0.03)
    for _ in range(15):                                     # average frames, like the pipeline (max_frames)
        pts = rng.uniform(0, L, (3200, 3))
        acc.add(pts[:1600], pts[1600:], L)
    r = acc.result(); pk = segregation_peak(r["q_invA"], r["S_cc"])
    assert not pk["is_peak"], pk


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    fails = 0
    for fn in fns:
        try:
            fn(); print("PASS", fn.__name__)
        except Exception:
            fails += 1; print("FAIL", fn.__name__); traceback.print_exc()
    print(f"\n{len(fns) - fails}/{len(fns)} passed")
    raise SystemExit(1 if fails else 0)
