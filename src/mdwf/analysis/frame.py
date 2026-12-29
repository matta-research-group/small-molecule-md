"""Per-frame aggregation analysis for a box of n_mol identical molecules (atoms ordered molecule after molecule).

All distances go through MDAnalysis.lib.distances with backend="distopia" (MDAnalysis >= 2.9 with distopia >= 0.4
accelerates distance_array, self_distance_array and calc_bonds; it is opt-in). No silent fallback: the analyzer
refuses to start without distopia unless allow_serial=True is passed explicitly.

Coordinates are expected unwrapped (whole molecules, as the runner writes them); every intermolecular distance
uses the minimum image in the cubic box.

pi-stacking between ring pairs of DIFFERENT molecules (centre distance d, angle theta between ring normals in
[0, 90] deg, lateral offset = mean over both rings of the centre-centre component perpendicular to the normal):
  ours       face-to-face: d <= ff_d (4.4 A), theta <= ff_theta (30), offset <= ff_offset (2.0 A)
             T-shaped:     d <= t_d (5.5 A),  theta >= t_theta (60)
  armadillo  (TristanSJones/armadillo, read from its source): 2 < d < 5 A and alpha = arccos(cos^2 theta);
             parallel (incl. displaced) alpha < 45 (theta < ~32.8 deg), T-shaped alpha > 80 (theta > ~65.4 deg)
Aggregates: molecules linked by >= 1 face-to-face (ours) ring pair. Order: largest eigenvalue S of
Q = <3/2 n n - 1/2 I> of ring normals (per ring group) and of each molecule's core-plane normal (plane fitted to all
core ring atoms); local P2(r) between core-plane normals of molecule pairs vs core-centre distance.
"""

from __future__ import annotations

import math

import numpy as np

AMU_TO_G = 1.66053906660e-24


def _union_find_sizes(n: int, pairs: np.ndarray) -> np.ndarray:
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(n)])
    _, counts = np.unique(roots, return_counts=True)
    return counts


def _order_S(normals: np.ndarray) -> float:
    if len(normals) < 2:
        return float("nan")
    q = 1.5 * np.einsum("ni,nj->ij", normals, normals) / len(normals) - 0.5 * np.eye(3)
    return float(np.linalg.eigvalsh(q)[-1])


def _plane_normals(xyz: np.ndarray) -> np.ndarray:
    """xyz (n, k, 3) -> unit normals (n, 3) of the best-fit planes (smallest singular vector)."""
    c = xyz - xyz.mean(axis=1, keepdims=True)
    _, _, vh = np.linalg.svd(c, full_matrices=False)
    nrm = vh[:, -1, :]
    return nrm / np.linalg.norm(nrm, axis=1, keepdims=True)


class FrameAnalyzer:
    def __init__(self, groups, n_mol: int, cfg: dict | None = None, allow_serial: bool = False):
        from MDAnalysis.lib.distances import HAS_DISTOPIA
        if not HAS_DISTOPIA and not allow_serial:
            raise RuntimeError("distopia is not available: install distopia>=0.4 (MDAnalysis distance backend)")
        self.backend = "distopia" if HAS_DISTOPIA else "serial"
        cfg = cfg or {}
        self.cfg = {"ff_d": 4.4, "ff_theta": 30.0, "ff_offset": 2.0, "t_d": 5.5, "t_theta": 60.0,
                    "arm_dmin": 2.0, "arm_dmax": 5.0, "arm_par_alpha": 45.0, "arm_t_alpha": 80.0,
                    "rdf_rmax": 20.0, "rdf_dr": 0.1, "peak_search_rmax": 10.0, "p2_rmax": 20.0, "p2_dr": 0.5, "e2e_max": 40.0, "e2e_dr": 0.2,
                    **cfg}
        self.g, self.n_mol, n_per = groups, n_mol, groups.n_atoms
        self.n_per = n_per
        off = np.arange(n_mol)[:, None] * n_per

        # rings (global), grouped by ring size for batched plane fits
        self.ring_mol, self.ring_grp, self.ring_atoms = [], [], []
        for k in range(n_mol):
            for r, gi in zip(groups.rings, groups.ring_group):
                self.ring_atoms.append(np.array(r) + k * n_per)
                self.ring_mol.append(k)
                self.ring_grp.append(gi)
        self.ring_mol = np.array(self.ring_mol)
        self.ring_grp = np.array(self.ring_grp)
        self.n_rings = len(self.ring_atoms)
        self.by_size = {}
        for i, a in enumerate(self.ring_atoms):
            self.by_size.setdefault(len(a), []).append(i)
        self.size_idx = {s: (np.array(ix), np.stack([self.ring_atoms[i] for i in ix])) for s, ix in self.by_size.items()}
        self.iu = np.triu_indices(self.n_rings, 1)
        self.labels = groups.group_labels
        ng = len(self.labels)
        self.gpairs = [(a, b) for a in range(ng) for b in range(a, ng)]

        # core plane atoms per molecule (heavy atoms of the core rings)
        core_ring_atoms = sorted({i for r in groups.rings for i in r})
        self.core_idx = np.array(core_ring_atoms)[None, :] + off          # (n_mol, m)

        # RDF selections (global indices + molecule id)
        def sel(local):
            if not local:
                return None
            idx = (np.array(local)[None, :] + off).ravel()
            return idx, np.repeat(np.arange(n_mol), len(local)), len(local)
        self.sel = {"OO": sel(groups.oo_atoms), "CC": sel(groups.cc_atoms),
                    "side": sel(sorted(set(groups.oo_atoms) | set(groups.cc_atoms)))}
        # side-chain end-to-end
        self.chain_kind = np.array([c.kind for _ in range(n_mol) for c in groups.chains])
        self.e2e_first = np.array([c.first + k * n_per for k in range(n_mol) for c in groups.chains])
        self.e2e_last = np.array([c.last + k * n_per for k in range(n_mol) for c in groups.chains])

        self.reset_accumulators()

    # ------------------------------------------------------------------ accumulators
    def reset_accumulators(self):
        c = self.cfg
        self.rdf_edges = np.arange(0.0, c["rdf_rmax"] + c["rdf_dr"] / 2, c["rdf_dr"])
        self.p2_edges = np.arange(0.0, c["p2_rmax"] + c["p2_dr"] / 2, c["p2_dr"])
        self.e2e_edges = np.arange(0.0, c["e2e_max"] + c["e2e_dr"] / 2, c["e2e_dr"])
        self.hist: dict[str, np.ndarray] = {}
        self.norm_pairs: dict[str, float] = {}
        self.n_frames, self.vol_sum = 0, 0.0
        self.p2_sum = np.zeros(len(self.p2_edges) - 1)
        self.p2_cnt = np.zeros(len(self.p2_edges) - 1)
        self.e2e_hist = {k: np.zeros(len(self.e2e_edges) - 1) for k in sorted(set(self.chain_kind))}
        self.series: list[dict] = []

    def _hist(self, name: str, d: np.ndarray, n_pairs: float):
        h, _ = np.histogram(d, bins=self.rdf_edges)
        self.hist[name] = self.hist.get(name, 0) + h
        self.norm_pairs[name] = n_pairs

    # ------------------------------------------------------------------ one frame
    def update(self, pos: np.ndarray, L: float, accumulate: bool = True) -> dict:
        """pos: (N, 3) in Angstrom (unwrapped); L: cubic box edge in Angstrom. Returns scalar metrics."""
        from MDAnalysis.lib.distances import calc_bonds, distance_array, self_distance_array
        c, be = self.cfg, self.backend
        box = np.array([L, L, L, 90.0, 90.0, 90.0], dtype=np.float32)
        pos = np.ascontiguousarray(pos, dtype=np.float64)

        # ring centres and normals
        centres = np.empty((self.n_rings, 3))
        normals = np.empty((self.n_rings, 3))
        for s, (ix, atoms) in self.size_idx.items():
            xyz = pos[atoms]
            centres[ix] = xyz.mean(axis=1)
            normals[ix] = _plane_normals(xyz)
        cen32 = centres.astype(np.float32)

        out: dict = {}
        # pi-stacking
        d = self_distance_array(cen32, box=box, backend=be)
        i, j = self.iu
        cand = (d <= max(c["t_d"], c["arm_dmax"])) & (self.ring_mol[i] != self.ring_mol[j])
        ii, jj, dd = i[cand], j[cand], d[cand]
        vec = centres[jj] - centres[ii]
        vec -= L * np.round(vec / L)
        cos = np.abs(np.einsum("ij,ij->i", normals[ii], normals[jj])).clip(0, 1)
        theta = np.degrees(np.arccos(cos))
        perp_i = np.sqrt(np.maximum(dd ** 2 - np.einsum("ij,ij->i", vec, normals[ii]) ** 2, 0))
        perp_j = np.sqrt(np.maximum(dd ** 2 - np.einsum("ij,ij->i", vec, normals[jj]) ** 2, 0))
        offset = 0.5 * (perp_i + perp_j)
        ff = (dd <= c["ff_d"]) & (theta <= c["ff_theta"]) & (offset <= c["ff_offset"])
        tt = (dd <= c["t_d"]) & (theta >= c["t_theta"])
        alpha = np.degrees(np.arccos((cos ** 2).clip(0, 1)))
        arm_in = (dd > c["arm_dmin"]) & (dd < c["arm_dmax"])
        arm_par = arm_in & (alpha < c["arm_par_alpha"])
        arm_t = arm_in & (alpha > c["arm_t_alpha"])
        out["stack_ff_pairs"] = int(ff.sum())
        out["stack_T_pairs"] = int(tt.sum())
        out["armadillo_parallel_pairs"] = int(arm_par.sum())
        out["armadillo_T_pairs"] = int(arm_t.sum())
        ga, gb = np.minimum(self.ring_grp[ii], self.ring_grp[jj]), np.maximum(self.ring_grp[ii], self.ring_grp[jj])
        for (a, b) in self.gpairs:
            m = (ga == a) & (gb == b)
            out[f"stack_ff/{self.labels[a]}|{self.labels[b]}"] = int((ff & m).sum())
        mol_pairs = np.stack([self.ring_mol[ii][ff], self.ring_mol[jj][ff]], axis=1)
        stacked = np.zeros(self.n_mol, bool)
        if len(mol_pairs):
            stacked[mol_pairs.ravel()] = True
        out["stack_ff_frac_molecules"] = float(stacked.mean())
        sizes = _union_find_sizes(self.n_mol, mol_pairs)
        out["agg_largest"] = int(sizes.max())
        out["agg_n_ge2"] = int((sizes >= 2).sum())
        out["agg_mean_size_per_molecule"] = float((sizes ** 2).sum() / self.n_mol)

        # order parameters
        for gi, lab in enumerate(self.labels):
            out[f"S/{lab}"] = _order_S(normals[self.ring_grp == gi])
        core_xyz = pos[self.core_idx]
        core_n = _plane_normals(core_xyz)
        out["S/core_plane"] = _order_S(core_n)

        # stash the per-frame face-to-face molecule contacts and centres so network.py (networkx
        # percolation / node / cross-frame analysis) consumes the exact same edges as agg_largest.
        # mol_i, mol_j: molecule ids of each ff ring-pair contact; ring centres of the two contacting
        # rings (for the periodic image offset of the edge); core_centres: one reference point per molecule.
        self.last_contacts = {
            "mol_i": self.ring_mol[ii][ff].copy(), "mol_j": self.ring_mol[jj][ff].copy(),
            "ring_cen_i": centres[ii][ff].copy(), "ring_cen_j": centres[jj][ff].copy(),
            "core_centres": core_xyz.mean(axis=1), "L": float(L),
        }

        # side-chain end-to-end
        if len(self.e2e_first):
            e2e = calc_bonds(pos[self.e2e_first].astype(np.float32), pos[self.e2e_last].astype(np.float32),
                             box=box, backend=be)
            for k in self.e2e_hist:
                m = self.chain_kind == k
                out[f"e2e/{k}_mean_A"] = float(e2e[m].mean())
                if accumulate:
                    self.e2e_hist[k] += np.histogram(e2e[m], bins=self.e2e_edges)[0]

        if accumulate:
            self.n_frames += 1
            self.vol_sum += L ** 3
            # local P2(r) of core-plane normals vs core-centre distance
            cc = core_xyz.mean(axis=1).astype(np.float32)
            dm = self_distance_array(cc, box=box, backend=be)
            a, b = np.triu_indices(self.n_mol, 1)
            p2 = 1.5 * np.einsum("ij,ij->i", core_n[a], core_n[b]) ** 2 - 0.5
            k = np.digitize(dm, self.p2_edges) - 1
            ok = (k >= 0) & (k < len(self.p2_sum))
            np.add.at(self.p2_sum, k[ok], p2[ok])
            np.add.at(self.p2_cnt, k[ok], 1)
            # RDFs (intermolecular only)
            for name in ("OO", "CC"):
                s = self.sel[name]
                if s is None:
                    continue
                idx, mol, per = s
                dd2 = self_distance_array(pos[idx].astype(np.float32), box=box, backend=be)
                p, q = np.triu_indices(len(idx), 1)
                inter = mol[p] != mol[q]
                self._hist(name, dd2[inter], len(idx) * (len(idx) - per) / 2.0)
            for gi, lab in enumerate(self.labels):
                m = self.ring_grp == gi
                rc = cen32[m]
                rm = self.ring_mol[m]
                dd3 = self_distance_array(rc, box=box, backend=be)
                p, q = np.triu_indices(len(rc), 1)
                inter = rm[p] != rm[q]
                per = int(m.sum() // self.n_mol)
                self._hist(f"ring/{lab}", dd3[inter], len(rc) * (len(rc) - per) / 2.0)
            s = self.sel["side"]
            if s is not None:
                idx, mol, per = s
                da = distance_array(pos[idx].astype(np.float32), cen32, box=box, backend=be)
                inter = mol[:, None] != self.ring_mol[None, :]
                n_rings_per = self.n_rings // self.n_mol
                self._hist("side|core_rings", da[inter],
                           len(idx) * self.n_rings - self.n_mol * per * n_rings_per)
        return out

    # ------------------------------------------------------------------ results
    def finalize(self) -> dict:
        """RDFs g(r) with first peak / first minimum / coordination number, P2(r), end-to-end distributions."""
        res = {"n_frames": self.n_frames, "rdf": {}, "p2_r": None, "e2e": {}}
        if not self.n_frames:
            return res
        V = self.vol_sum / self.n_frames
        r = 0.5 * (self.rdf_edges[1:] + self.rdf_edges[:-1])
        shell = 4.0 / 3.0 * math.pi * (self.rdf_edges[1:] ** 3 - self.rdf_edges[:-1] ** 3)
        for name, h in self.hist.items():
            npairs = self.norm_pairs[name]
            g = h / self.n_frames / (npairs / V * shell)
            # first peak and first minimum after it (on a lightly smoothed curve)
            # first peak = first local maximum of the smoothed g(r) below peak_search_rmax (the highest one there if
            # none is a clean local maximum); first minimum = lowest point within 6 A after it
            gs = np.convolve(g, np.ones(5) / 5, mode="same")
            lim = int(np.searchsorted(r, self.cfg["peak_search_rmax"]))
            loc = [k for k in range(2, lim - 2) if gs[k] > 0 and gs[k] >= gs[k - 1] and gs[k] > gs[k + 1]
                   and gs[k] >= gs[k - 2] and gs[k] > gs[k + 2]]
            ip = loc[0] if loc else (int(np.argmax(gs[:lim])) if lim > 0 else 0)
            im = ip + int(np.argmin(gs[ip:ip + int(6.0 / self.cfg["rdf_dr"])])) if ip < len(gs) - 1 else ip
            # coordination number: neighbours (on other molecules) per reference particle within the first minimum.
            # Self RDFs (OO, CC, ring/*) count each pair once, so pairs x 2 / N; side|core counts per side atom.
            pairs_within = h[:im + 1].sum() / self.n_frames
            factor = 2.0 if (name in ("OO", "CC") or name.startswith("ring/")) else 1.0
            res["rdf"][name] = {"r_A": r.tolist(), "g": g.tolist(), "first_peak_A": float(r[ip]),
                                "first_peak_g": float(g[ip]), "first_min_A": float(r[im]),
                                "coordination_to_first_min": float(factor * pairs_within / max(1, self._n_ref(name)))}
        pr = 0.5 * (self.p2_edges[1:] + self.p2_edges[:-1])
        with np.errstate(invalid="ignore", divide="ignore"):
            p2 = np.where(self.p2_cnt > 0, self.p2_sum / self.p2_cnt, np.nan)
        res["p2_r"] = {"r_A": pr.tolist(), "P2": [None if np.isnan(x) else float(x) for x in p2]}
        er = 0.5 * (self.e2e_edges[1:] + self.e2e_edges[:-1])
        for k, h in self.e2e_hist.items():
            tot = h.sum()
            mean = float((h * er).sum() / tot) if tot else float("nan")
            res["e2e"][k] = {"r_A": er.tolist(), "p": (h / max(tot, 1) / self.cfg["e2e_dr"]).tolist(), "mean_A": mean}
        return res

    def _n_ref(self, name: str) -> int:
        if name in ("OO", "CC"):
            return len(self.sel[name][0])
        if name.startswith("ring/"):
            lab = name[5:]
            return int((self.ring_grp == self.labels.index(lab)).sum())
        if name == "side|core_rings":
            return len(self.sel["side"][0])
        return 1
