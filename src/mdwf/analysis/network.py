"""Molecular-network analysis of an aggregate, built with networkx from the per-frame face-to-face
contacts stashed by FrameAnalyzer (frame.py, ``self.last_contacts``).

Nodes are molecules (0..n_mol-1); an undirected edge joins two molecules that share >= 1 face-to-face
pi-stacking ring pair (the same criterion as ``agg_largest``), weighted by the number of such ring-pair
contacts. This mirrors kugupu's build-a-graph-per-frame-then-connected-components pattern
(github.com/kugupu/kugupu, networks.find_networks: nx.Graph + nx.connected_components, largest first),
but the edge here is our geometric pi-stacking contact rather than an electronic coupling, and we add the
three things kugupu has no code for:

  * PERCOLATION IN 3D. kugupu works on whole molecules, so a cluster that wraps the periodic box is not
    flagged as spanning. Here each edge carries the integer box-image offset of its contact; a periodic
    union-find propagates a per-molecule image offset and records a WRAPPING VECTOR whenever an edge closes
    a loop with an inconsistent offset. The rank of a component's wrapping vectors is its percolation
    dimension (0 none, 1 a 1D thread, 2 a sheet, 3 a fully 3D-spanning network); a nonzero component along
    a Cartesian axis flags spanning along that axis.
  * NODE ANALYSIS. degree distribution, average clustering coefficient, degree assortativity, betweenness,
    and articulation points (the bridging molecules whose removal breaks a cluster in two).
  * CROSS-FRAME SIMILARITY of the largest aggregate. the set of molecule ids in the largest cluster is kept
    per frame; Jaccard(t, t+dt) gives a similarity-decay (correlation) curve, consecutive-frame overlap a
    stability series, and per-molecule occupancy the persistent core.

Pure numpy + networkx; no MDAnalysis dependency, so it runs both in the pipeline and in a notebook.
"""

from __future__ import annotations

import numpy as np
import networkx as nx


# --------------------------------------------------------------------------- periodic union-find
class _PeriodicUnionFind:
    """Union-find over n nodes that tracks each node's integer box-image offset from its tree root and
    collects, per component, the wrapping vectors (nonzero integer image discrepancies of loop-closing
    edges). off[x] is defined as image(x) - image(parent(x)); find() sums offsets up to the root.
    """

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.off = [np.zeros(3, dtype=np.int64) for _ in range(n)]
        self.wrap: dict[int, list[np.ndarray]] = {}

    def find(self, a: int):
        acc = np.zeros(3, dtype=np.int64)
        while self.parent[a] != a:
            acc = acc + self.off[a]
            a = self.parent[a]
        return a, acc

    def union(self, a: int, b: int, o: np.ndarray):
        """Join a and b with constraint image(b) = image(a) + o (o = integer image offset of b rel. a)."""
        ra, oa = self.find(a)
        rb, ob = self.find(b)
        if ra == rb:
            disc = (oa + o) - ob          # should be 0 if no new independent loop; else a wrapping vector
            if np.any(disc != 0):
                self.wrap.setdefault(ra, []).append(disc.astype(np.int64))
        else:
            self.parent[rb] = ra
            self.off[rb] = (oa + o) - ob
            if rb in self.wrap:
                self.wrap.setdefault(ra, []).extend(self.wrap.pop(rb))


# --------------------------------------------------------------------------- one frame
def build_graph(contacts: dict) -> tuple[nx.Graph, dict]:
    """From FrameAnalyzer.last_contacts build the molecule graph and the per-molecule-pair image offset.

    Returns (G, edge_off) where G is an undirected weighted graph (weight = n_contacts) on all n_mol nodes,
    and edge_off[(a, b)] (a < b) is the integer image offset of b relative to a at the contact, used for
    percolation. If a molecule pair touches in more than one image, the extra images are recorded as
    wrapping vectors by the percolation step (a self-wrapping contact), not collapsed away.
    """
    mi = np.asarray(contacts["mol_i"], dtype=np.int64)
    mj = np.asarray(contacts["mol_j"], dtype=np.int64)
    ci = np.asarray(contacts["ring_cen_i"], dtype=np.float64)
    cj = np.asarray(contacts["ring_cen_j"], dtype=np.float64)
    L = float(contacts["L"])
    n_mol = len(contacts["core_centres"])

    G = nx.Graph()
    G.add_nodes_from(range(n_mol))
    # orient each contact low->high and compute the integer image offset of the high node rel. the low node
    edge_off: dict[tuple[int, int], np.ndarray] = {}
    counts: dict[tuple[int, int], int] = {}
    contact_list: list[tuple[int, int, np.ndarray]] = []
    for a, b, ra, rb in zip(mi, mj, ci, cj):
        lo, hi, rlo, rhi = (int(a), int(b), ra, rb) if a < b else (int(b), int(a), rb, ra)
        o = np.round((rhi - rlo) / L).astype(np.int64)     # image of hi rel. lo at this contact
        contact_list.append((lo, hi, o))
        counts[(lo, hi)] = counts.get((lo, hi), 0) + 1
        edge_off.setdefault((lo, hi), o)
    for (lo, hi), w in counts.items():
        G.add_edge(lo, hi, weight=w)
    return G, {"edge_off": edge_off, "contact_list": contact_list, "L": L, "n_mol": n_mol}


def percolation(info: dict) -> dict:
    """Periodic union-find over the frame's contacts -> per-component wrapping vectors -> spanning.

    perco_dim is the max over components of the integer rank of the component's wrapping vectors (0..3).
    spans_x/y/z refer to the largest component: True if any of its wrapping vectors has a nonzero
    component on that Cartesian axis.
    """
    n_mol = info["n_mol"]
    uf = _PeriodicUnionFind(n_mol)
    for lo, hi, o in info["contact_list"]:
        uf.union(lo, hi, o)

    # component roots and sizes
    roots = [uf.find(i)[0] for i in range(n_mol)]
    comp_nodes: dict[int, list[int]] = {}
    for i, r in enumerate(roots):
        comp_nodes.setdefault(r, []).append(i)

    comp_dim: dict[int, int] = {}
    comp_wrap: dict[int, np.ndarray] = {}
    for r in comp_nodes:
        w = uf.wrap.get(r, [])
        if w:
            W = np.vstack(w)
            comp_dim[r] = int(np.linalg.matrix_rank(W.astype(float)))
            comp_wrap[r] = W
        else:
            comp_dim[r] = 0
            comp_wrap[r] = np.zeros((0, 3), dtype=np.int64)

    perco_dim = max(comp_dim.values()) if comp_dim else 0
    largest_root = max(comp_nodes, key=lambda r: len(comp_nodes[r]))
    Wl = comp_wrap[largest_root]
    spans = (np.abs(Wl).sum(axis=0) > 0) if len(Wl) else np.zeros(3, bool)
    # the dimension that actually percolates: largest component that spans in >=1D, else 0
    perc_comps = [r for r, d in comp_dim.items() if d >= 1]
    size_of_percolating = max((len(comp_nodes[r]) for r in perc_comps), default=0)
    return {
        "perco_dim": int(perco_dim),
        "perco_largest_dim": int(comp_dim[largest_root]),
        "spans_x": bool(spans[0]), "spans_y": bool(spans[1]), "spans_z": bool(spans[2]),
        "percolating": bool(perco_dim >= 1),
        "percolating_3d": bool(perco_dim >= 3),
        "size_of_percolating_cluster": int(size_of_percolating),
    }


def cluster_metrics(G: nx.Graph, n_mol: int) -> tuple[dict, set]:
    """Largest-aggregate and cluster-size-distribution metrics. Returns (metrics, largest_membership_set)."""
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    sizes = np.array([len(c) for c in comps])
    largest = comps[0] if comps else set()
    nontrivial = sizes[sizes >= 2]
    # weight-averaged cluster size (mean cluster a random molecule belongs to) and the same excluding the
    # largest cluster (the percolation "susceptibility" chi, which peaks at the percolation threshold)
    mean_size_per_mol = float((sizes ** 2).sum() / n_mol) if len(sizes) else 0.0
    s_excl = sizes[1:] if len(sizes) > 1 else np.array([], dtype=int)
    chi = float((s_excl ** 2).sum() / s_excl.sum()) if s_excl.sum() else 0.0
    m = {
        "largest_cluster": int(sizes.max()) if len(sizes) else 0,
        "largest_cluster_frac": float(sizes.max() / n_mol) if len(sizes) else 0.0,
        "second_cluster": int(sizes[1]) if len(sizes) > 1 else 0,
        "n_clusters": int(len(sizes)),
        "n_clusters_ge2": int((sizes >= 2).sum()),
        "n_in_clusters_ge2": int(nontrivial.sum()),
        "mean_cluster_size": float(nontrivial.mean()) if len(nontrivial) else 0.0,
        "weight_avg_cluster_size": mean_size_per_mol,
        "susceptibility_chi": chi,
    }
    return m, set(int(x) for x in largest)


def node_metrics(G: nx.Graph, largest: set, betweenness: bool = True) -> dict:
    """Node / degree-level graph descriptors (whole graph) and articulation points of the largest cluster."""
    n = G.number_of_nodes()
    deg = np.array([d for _, d in G.degree()])
    nz = deg[deg > 0]
    out = {
        "n_edges": int(G.number_of_edges()),
        "mean_degree": float(deg.mean()) if n else 0.0,
        "mean_degree_connected": float(nz.mean()) if len(nz) else 0.0,
        "max_degree": int(deg.max()) if n else 0,
        "frac_isolated": float((deg == 0).mean()) if n else 0.0,
        "avg_clustering": float(nx.average_clustering(G)),
    }
    try:
        a = nx.degree_assortativity_coefficient(G)
        out["degree_assortativity"] = float(a) if np.isfinite(a) else float("nan")
    except Exception:
        out["degree_assortativity"] = float("nan")
    # articulation points: molecules whose removal disconnects their cluster (bridges within an aggregate)
    sub = G.subgraph(largest)
    aps = list(nx.articulation_points(sub)) if sub.number_of_nodes() > 2 else []
    out["n_articulation_pts_largest"] = int(len(aps))
    out["articulation_pts_largest"] = sorted(int(x) for x in aps)
    if betweenness and sub.number_of_nodes() > 2:
        bc = nx.betweenness_centrality(sub)
        vals = np.array(list(bc.values()))
        out["max_betweenness_largest"] = float(vals.max())
        out["mean_betweenness_largest"] = float(vals.mean())
    else:
        out["max_betweenness_largest"] = 0.0
        out["mean_betweenness_largest"] = 0.0
    return out


def analyze_frame(contacts: dict, betweenness: bool = True) -> tuple[dict, set]:
    """One-frame network analysis. Returns (flat metrics dict, largest-cluster membership set)."""
    G, info = build_graph(contacts)
    n_mol = info["n_mol"]
    cm, largest = cluster_metrics(G, n_mol)
    nm = node_metrics(G, largest, betweenness=betweenness)
    pc = percolation(info)
    out = {}
    out.update(cm)
    out.update(nm)
    out.update(pc)
    out.pop("articulation_pts_largest", None)   # list -> keep out of the flat scalar row
    return out, largest


# --------------------------------------------------------------------------- across frames
class LargestClusterTracker:
    """Collects the largest-aggregate membership set per frame and derives cross-frame similarity:
    consecutive Jaccard (stability), Jaccard-vs-lag decay (the similarity correlation function), and
    per-molecule occupancy (fraction of frames in the largest cluster = the persistent aggregate core).
    """

    def __init__(self, n_mol: int):
        self.n_mol = n_mol
        self.sets: list[set] = []
        self.times: list[float] = []

    def add(self, membership: set, time_ps: float):
        self.sets.append(set(membership))
        self.times.append(float(time_ps))

    @staticmethod
    def _jaccard(a: set, b: set) -> float:
        if not a and not b:
            return float("nan")
        u = len(a | b)
        return len(a & b) / u if u else float("nan")

    def consecutive(self) -> list[dict]:
        rows = []
        for k in range(1, len(self.sets)):
            rows.append({"time_ps": self.times[k],
                         "jaccard_prev": self._jaccard(self.sets[k - 1], self.sets[k]),
                         "overlap_frac": (len(self.sets[k - 1] & self.sets[k]) / len(self.sets[k])
                                          if self.sets[k] else float("nan"))})
        return rows

    def jaccard_vs_lag(self, max_lag: int | None = None) -> list[dict]:
        n = len(self.sets)
        max_lag = (n - 1) if max_lag is None else min(max_lag, n - 1)
        rows = []
        for lag in range(0, max_lag + 1):
            vals = [self._jaccard(self.sets[t], self.sets[t + lag]) for t in range(n - lag)]
            vals = [v for v in vals if not np.isnan(v)]
            dt = (self.times[lag] - self.times[0]) if lag < n else float("nan")
            rows.append({"lag_frames": lag, "lag_ps": dt,
                         "jaccard_mean": float(np.mean(vals)) if vals else float("nan"),
                         "jaccard_sd": float(np.std(vals)) if vals else float("nan")})
        return rows

    def occupancy(self) -> np.ndarray:
        occ = np.zeros(self.n_mol)
        for s in self.sets:
            for i in s:
                occ[i] += 1
        return occ / max(1, len(self.sets))

    def summary(self) -> dict:
        cons = self.consecutive()
        jl = self.jaccard_vs_lag()
        occ = self.occupancy()
        jp = [r["jaccard_prev"] for r in cons if not np.isnan(r["jaccard_prev"])]
        return {
            "n_frames": len(self.sets),
            "mean_consecutive_jaccard": float(np.mean(jp)) if jp else float("nan"),
            "jaccard_lag1": jl[1]["jaccard_mean"] if len(jl) > 1 else float("nan"),
            "core_frac_occ_ge0.8": float((occ >= 0.8).mean()),
            "n_core_molecules_occ_ge0.8": int((occ >= 0.8).sum()),
            "mean_largest_occupancy": float(occ[occ > 0].mean()) if (occ > 0).any() else 0.0,
        }


class ContactLifetimes:
    """ON-run durations of each pairwise stacking contact over the trajectory (kugupu-style; cf. kugupu
    time.determine_lifetimes). A contact (an unordered molecule pair) is ON in a frame when the pair shares
    >= 1 face-to-face ring pair, i.e. an edge exists. Each maximal run of consecutive ON frames is recorded
    with its length (frames), its wall time, and a right-censored flag (still ON at the last analysed frame).
    Contacts shorter than the sampling interval are invisible and all times are at that resolution.

    The continuous survival function C(tau) = fraction of ON (contact, frame) states that remain continuously
    ON for at least a lag tau, derived from the run-length distribution, is the contact correlation function;
    its area is the mean continuous lifetime.
    """

    def __init__(self):
        self._active: dict[tuple[int, int], list] = {}   # pair -> [t_start, n_frames, t_last]
        self.runs: list[tuple] = []                      # (lo, hi, t_start, t_last, n_frames, censored)
        self._times: list[float] = []

    def update(self, edges, time_ps: float):
        self._times.append(float(time_ps))
        cur = {(a, b) if a < b else (b, a) for a, b in edges}
        for pair in list(self._active):
            if pair not in cur:
                ts, nf, tl = self._active.pop(pair)
                self.runs.append((pair[0], pair[1], ts, tl, nf, 0))
        for pair in cur:
            if pair in self._active:
                self._active[pair][1] += 1
                self._active[pair][2] = float(time_ps)
            else:
                self._active[pair] = [float(time_ps), 1, float(time_ps)]

    def finalize_runs(self) -> list[tuple]:
        rows = list(self.runs)
        for pair, (ts, nf, tl) in self._active.items():
            rows.append((pair[0], pair[1], ts, tl, nf, 1))        # censored: still ON at the end
        return rows

    def _dt(self) -> float:
        return float(np.median(np.diff(self._times))) if len(self._times) > 1 else 0.0

    def survival(self, max_lag: int | None = None) -> list[dict]:
        runs = self.finalize_runs()
        if not runs:
            return []
        lengths = np.array([r[4] for r in runs], dtype=float)
        total_on = lengths.sum()
        Lmax = int(lengths.max())
        max_lag = (Lmax - 1) if max_lag is None else min(max_lag, Lmax - 1)
        dt = self._dt()
        return [{"lag_frames": k, "lag_ps": k * dt,
                 "survival": float(np.maximum(lengths - k, 0).sum() / total_on)}
                for k in range(0, max_lag + 1)]

    def run_rows(self) -> list[dict]:
        dt = self._dt()
        return [{"mol_i": r[0], "mol_j": r[1], "t_start_ps": r[2], "t_end_ps": r[3],
                 "n_frames": r[4], "lifetime_ps": r[4] * dt, "censored": r[5]} for r in self.finalize_runs()]

    def summary(self) -> dict:
        runs = self.finalize_runs()
        if not runs:
            return {"n_runs": 0, "n_distinct_pairs": 0, "sampling_dt_ps": self._dt()}
        nf = np.array([r[4] for r in runs], dtype=float)
        cens = np.array([r[5] for r in runs], dtype=bool)
        comp = ~cens
        dt = self._dt()
        surv = self.survival()
        # mean continuous lifetime = area under the survival curve (trapezoid), in ps
        if len(surv) > 1:
            y = np.array([s["survival"] for s in surv])
            x = np.array([s["lag_ps"] for s in surv])
            mean_cont_ps = float((0.5 * (y[1:] + y[:-1]) * np.diff(x)).sum())
        else:
            mean_cont_ps = 0.0
        return {
            "n_runs": len(runs),
            "n_distinct_pairs": len({(r[0], r[1]) for r in runs}),
            "frac_censored": float(cens.mean()),
            "sampling_dt_ps": dt,
            "mean_lifetime_frames": float(nf.mean()),
            "mean_lifetime_ps": float(nf.mean() * dt),
            "mean_lifetime_frames_completed": float(nf[comp].mean()) if comp.any() else float("nan"),
            "mean_lifetime_ps_completed": float(nf[comp].mean() * dt) if comp.any() else float("nan"),
            "median_lifetime_frames_completed": float(np.median(nf[comp])) if comp.any() else float("nan"),
            "max_lifetime_frames": int(nf.max()),
            "mean_continuous_lifetime_ps": mean_cont_ps,
        }
