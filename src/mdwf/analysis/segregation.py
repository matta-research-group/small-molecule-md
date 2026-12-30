"""Side-chain segregation metrics for OECT screening (offline, over the production trajectory).

Two readouts that complement the partial RDFs (which give only the local, radially-averaged picture):

  * ``SqAccumulator`` / ``segregation_peak`` -- the concentration-concentration structure factor
    S_cc(q) with **core-vs-side-chain contrast**. Its low-q peak position q* gives the dominant
    backbone / side-chain segregation (lamellar) length  d = 2*pi/q*  -- the simulation analogue of the
    GIWAXS lamellar spacing that the SCE dataset records. A flat/monotone S_cc(q) at low q means no
    mesoscale segregation.

  * ``glycol_percolation`` -- does the ether-oxygen (glycol) network span the periodic box? Reuses the
    periodic union-find + wrapping-vector rank from :mod:`mdwf.analysis.network`, applied to O-O contacts
    between glycol oxygens. A spanning (percolating) oxygen network is a connectivity proxy for an
    ion-transport channel, the OECT-relevant half of side-chain design.

Positions are in Angstrom; boxes are cubic (one length L). Weighting of S_cc(q) follows Bhatia-Thornton:
core atoms carry weight +x_side, side atoms -x_core, so the forward-scattering (q=0) term cancels and the
signal is pure composition fluctuation.
"""
from __future__ import annotations

import numpy as np


# Self-contained periodic union-find (mirrors mdwf.analysis.network._PeriodicUnionFind) so the glycol
# percolation has no dependency on network.py / networkx: tracks each node's integer box-image offset from
# its tree root and collects per-component wrapping vectors (image discrepancies of loop-closing edges).
class _PeriodicUnionFind:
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
        ra, oa = self.find(a)
        rb, ob = self.find(b)
        if ra == rb:
            disc = (oa + o) - ob
            if np.any(disc != 0):
                self.wrap.setdefault(ra, []).append(disc.astype(np.int64))
        else:
            self.parent[rb] = ra
            self.off[rb] = (oa + o) - ob
            if rb in self.wrap:
                self.wrap.setdefault(ra, []).extend(self.wrap.pop(rb))


# ----------------------------------------------------------------------------- partial structure factor
def _half_space_nvectors(n_max: int) -> np.ndarray:
    """Integer reciprocal-lattice vectors n up to |component| n_max, excluding 0 and keeping one of each
    +-q pair (|F(q)|^2 is even in q), so cost is halved."""
    r = range(-n_max, n_max + 1)
    out = []
    for h in r:
        for k in r:
            for l in r:
                if h > 0 or (h == 0 and (k > 0 or (k == 0 and l > 0))):
                    out.append((h, k, l))
    return np.asarray(out, dtype=np.float64)


class SqAccumulator:
    """Accumulate S_cc(q) (core-vs-side contrast) over frames into fixed |q| bins.

    q_max, dq in inverse Angstrom. Call ``add`` per sampled frame, then ``result``/``peak``.
    """

    def __init__(self, q_max: float = 1.0, dq: float = 0.03, n_chunk: int = 512):
        self.edges = np.arange(0.0, q_max + dq, dq)
        self.centers = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.sum = np.zeros(len(self.centers))
        self.cnt = np.zeros(len(self.centers))
        self.q_max, self.n_chunk = q_max, n_chunk
        self._n_max = None
        self._nvec = None
        self.n_frames = 0

    def add(self, pos_core: np.ndarray, pos_side: np.ndarray, box_L: float) -> None:
        """Concentration-contrast S_cc(q): core weight +x_side, side weight -x_core (forward term cancels)."""
        Na, Nb = len(pos_core), len(pos_side)
        N = Na + Nb
        if N == 0 or Na == 0 or Nb == 0:
            return
        xa, xb = Na / N, Nb / N
        R = np.concatenate([pos_core, pos_side], axis=0)
        w = np.concatenate([np.full(Na, xb), np.full(Nb, -xa)])
        self.add_weighted(R, w, box_L)

    def add_weighted(self, R: np.ndarray, w: np.ndarray, box_L: float) -> None:
        """General single-frame accumulation of |sum_i w_i exp(i q.r_i)|^2 / N over |q| bins. With
        w = electron count per atom this is the X-ray powder intensity I(q); with the concentration
        contrast it is S_cc(q)."""
        N = len(R)
        if N == 0:
            return
        n_max = max(1, int(np.ceil(self.q_max * box_L / (2.0 * np.pi))))
        if n_max != self._n_max:
            self._nvec = _half_space_nvectors(n_max)
            self._n_max = n_max
        Q = (2.0 * np.pi / box_L) * self._nvec           # Nq x 3  (recomputed per frame: box breathes in NPT)
        qmag = np.sqrt((Q * Q).sum(axis=1))
        keep = qmag <= self.q_max
        Q, qmag = Q[keep], qmag[keep]
        F2 = np.empty(len(Q))
        for s in range(0, len(Q), self.n_chunk):
            Qc = Q[s:s + self.n_chunk]
            ph = R @ Qc.T                                  # Natoms x chunk
            F = (w[:, None] * np.exp(1j * ph)).sum(axis=0)
            F2[s:s + len(Qc)] = F.real ** 2 + F.imag ** 2
        sq = F2 / N
        idx = np.clip(np.digitize(qmag, self.edges) - 1, 0, len(self.centers) - 1)
        np.add.at(self.sum, idx, sq)
        np.add.at(self.cnt, idx, 1.0)
        self.n_frames += 1

    def result(self) -> dict:
        with np.errstate(invalid="ignore", divide="ignore"):
            S = np.where(self.cnt > 0, self.sum / self.cnt, np.nan)
        return {"q_invA": self.centers, "S_cc": S, "n_frames": self.n_frames}


def segregation_peak(q: np.ndarray, S: np.ndarray, q_lo: float = 0.12, q_hi: float = 0.7,
                     q_ref: float = 0.75, prominence: float = 1.5) -> dict:
    """Locate the segregation (lamellar) peak of S_cc(q) in the window [q_lo, q_hi] inverse-Angstrom.

    A genuine segregation peak must be an interior local maximum AND rise above the high-q
    (ideal-mixing) baseline -- the median of S_cc for q >= q_ref -- by at least ``prominence``. This
    rejects the statistical ripple of a homogeneously mixed system, whose S_cc(q) is ~flat at x_A*x_B.
    Returns q*, S(q*), the length d = 2*pi/q* (Angstrom), the baseline, the prominence ratio, and
    ``is_peak`` (True only when both conditions hold -> real mesoscale segregation).
    """
    m = np.isfinite(S) & (q >= q_lo) & (q <= q_hi)
    if m.sum() < 3:
        return {"q_star_invA": None, "S_star": None, "d_star_A": None,
                "baseline": None, "prominence_ratio": None, "is_peak": False}
    qw, Sw = q[m], S[m]
    # 3-point smoothing suppresses single-bin low-q ripple (few reciprocal vectors per bin); a real
    # segregation peak is supported by neighbouring bins, a statistical spike is not.
    k = np.array([1.0, 2.0, 1.0]); Ss = np.convolve(Sw, k / k.sum(), mode="same")
    i = int(np.argmax(Ss))
    ref = np.isfinite(S) & (q >= q_ref)
    base = float(np.nanmedian(S[ref])) if ref.sum() >= 3 else float(np.nanmedian(Sw))
    local_max = 0 < i < len(Ss) - 1 and Ss[i] >= Ss[i - 1] and Ss[i] >= Ss[i + 1]
    prom = float(Ss[i] / base) if base and base > 0 else float("inf")
    qstar = float(qw[i])
    return {"q_star_invA": qstar, "S_star": float(Sw[i]),
            "d_star_A": float(2.0 * np.pi / qstar) if qstar > 0 else None,
            "baseline": base, "prominence_ratio": prom,
            "is_peak": bool(local_max and prom >= prominence)}


# ----------------------------------------------------------------------------- simulated GIWAXS line cut
def _peak_in_window(q, I, lo, hi):
    m = np.isfinite(I) & (q >= lo) & (q <= hi)
    if m.sum() < 3:
        return None
    qw, Iw = q[m], I[m]
    k = np.array([1.0, 2.0, 1.0]); Is = np.convolve(Iw, k / k.sum(), mode="same")
    i = int(np.argmax(Is))
    qstar = float(qw[i])
    return {"q_invA": qstar, "q_nm": qstar * 10.0, "d_A": float(2 * np.pi / qstar) if qstar > 0 else None,
            "d_nm": float(2 * np.pi / qstar / 10.0) if qstar > 0 else None, "I": float(Iw[i])}


def giwaxs_peaks(q: np.ndarray, I: np.ndarray,
                 lamellar_window=(0.12, 0.7), pipi_window=(1.3, 2.0)) -> dict:
    """Assign the two GIWAXS peaks of an isotropically-averaged (powder) X-ray line cut I(q):
    lamellar (100) at low q and pi-pi (010) at high q. q in inverse Angstrom. Returns each peak's
    q (1/A and 1/nm) and d-spacing (A and nm), in the same conventions as the SCE dataset's
    lamellar_spacing / pi_pi_spacing columns. Note: a bulk-melt simulation is ISOTROPIC, so only peak
    positions / d-spacings (not the in-plane vs out-of-plane texture of a 2D GIWAXS pattern) are comparable.
    """
    lam = _peak_in_window(q, I, *lamellar_window)
    pip = _peak_in_window(q, I, *pipi_window)
    return {
        "lamellar": lam, "pi_pi": pip,
        "lamellar_spacing_A": (lam or {}).get("d_A"),      # -> SCE lamellar_spacing
        "pi_pi_spacing_A": (pip or {}).get("d_A"),         # -> SCE pi_pi_spacing
        "note": "isotropic powder average of a bulk melt; compare peak positions/d-spacings, not 2D texture",
    }


# ----------------------------------------------------------------------------- glycol-oxygen percolation
def glycol_percolation(pos_oo: np.ndarray, box_L: float, cutoff: float = 5.5) -> dict:
    """Percolation of the ether-oxygen (glycol) network: atom-level union-find over O-O contacts within
    ``cutoff`` (Angstrom, minimum image), with wrapping-vector detection (see network.percolation).

    Returns, per frame: perco_dim (0-3, rank of the spanning component's wrapping vectors),
    percolating (>=1D), percolating_3d, spans_x/y/z (largest O-cluster), largest_o_cluster_frac,
    and frac_o_in_spanning (fraction of ether O in a component that spans >= 1D).
    """
    zero = {"gl_perco_dim": 0, "gl_percolating": 0.0, "gl_percolating_3d": 0.0,
            "gl_spans_x": 0.0, "gl_spans_y": 0.0, "gl_spans_z": 0.0,
            "gl_largest_o_cluster_frac": 0.0, "gl_frac_o_in_spanning": 0.0}
    n = len(pos_oo)
    if n < 2:
        return zero
    from MDAnalysis.lib.distances import self_capped_distance
    box = np.array([box_L, box_L, box_L, 90.0, 90.0, 90.0], dtype=np.float64)
    pairs, _ = self_capped_distance(pos_oo.astype(np.float32), max_cutoff=float(cutoff), box=box,
                                    return_distances=True)
    uf = _PeriodicUnionFind(n)
    for i, j in pairs:
        i, j = int(i), int(j)
        o = np.round((pos_oo[j] - pos_oo[i]) / box_L).astype(np.int64)
        uf.union(i, j, o)
    roots = [uf.find(k)[0] for k in range(n)]
    comp: dict[int, list[int]] = {}
    for k, r in enumerate(roots):
        comp.setdefault(r, []).append(k)
    comp_dim, comp_wrap = {}, {}
    for r, nodes in comp.items():
        w = uf.wrap.get(r, [])
        if w:
            W = np.vstack(w)
            comp_dim[r] = int(np.linalg.matrix_rank(W.astype(float)))
            comp_wrap[r] = W
        else:
            comp_dim[r] = 0
            comp_wrap[r] = np.zeros((0, 3), dtype=np.int64)
    perco_dim = max(comp_dim.values()) if comp_dim else 0
    largest_root = max(comp, key=lambda r: len(comp[r]))
    Wl = comp_wrap[largest_root]
    spans = (np.abs(Wl).sum(axis=0) > 0) if len(Wl) else np.zeros(3, bool)
    perc_comps = [r for r, d in comp_dim.items() if d >= 1]
    n_in_spanning = max((len(comp[r]) for r in perc_comps), default=0)
    return {
        "gl_perco_dim": int(perco_dim),
        "gl_percolating": 1.0 if perco_dim >= 1 else 0.0,
        "gl_percolating_3d": 1.0 if perco_dim >= 3 else 0.0,
        "gl_spans_x": float(spans[0]), "gl_spans_y": float(spans[1]), "gl_spans_z": float(spans[2]),
        "gl_largest_o_cluster_frac": len(comp[largest_root]) / n,
        "gl_frac_o_in_spanning": n_in_spanning / n,
    }
