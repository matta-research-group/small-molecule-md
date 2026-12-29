"""Protocol check: is the anneal (melt) long enough, what does the cooling rate leave behind, how does the 300 K
equilibration evolve? Reads what exists for every molecule of one or more run folders (finished or in progress).

    python scripts/protocol_check.py --run-root runs/<batch> --out <dir> [--no-traj]

From log.csv (1 ps rows):
  * retrospective density drift test (same definition as the runner: |mean 2nd half - mean 1st half| / mean of the
    trailing window) evaluated every 0.5 ns of the melt / equilibrate / production segments, for windows of 20 (the
    protocol), 10 and 5 ns: first time it passes and the time from which it passes at every later evaluation
  * melt: integrated autocorrelation time of the density (last 40 ns) and effective samples in a 20 ns window
  * cool: specific volume vs T (5 K bins = 1 ns at 5 K/ns), continuous two-line fit (breakpoint scan) on several
    T ranges; density at the end of the cool vs the 300 K equilibrate (block means)
  * equilibrate + production: density vs log10(time at 300 K) (OLS on 1 ns block means), 10 ns block means of
    density and potential energy
From the DCDs (unwrapped, whole molecules):
  * molecule centre-of-mass MSD vs lag (box COM drift removed) and reorientation C2(lag) = <P2(u(t).u(t+lag))> of the
    core long axis and the core-plane normal (melt, equilibrate + production at 300 K)
  * cool: COM MSD and long-axis C2 at a 1 ns lag (the time per 5 K) in sliding 5 ns windows, vs T
  * melt: FrameAnalyzer scalars (stacking, aggregates, order, end-to-end) every 500 ps; first vs last 20 ns block
    means with blocking standard errors
  * reference lengths: heavy-atom radius of gyration, core length (max core heavy-atom distance), mean nearest
    neighbour COM distance
Writes <out>/<ID>.json, summary tables (CSV) and figures (PNG).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WINDOWS_NS = (20.0, 10.0, 5.0)
# Cross-molecule comparison figures group molecules by a shared "core" and overlay the "side-chain" variants.
# Both are discovered from the molecule IDs at plot time (convention: id = "<core>_<sidechain>", e.g. "4T_C6");
# an ID without an underscore is treated as its own core with a single "-" variant. Colours are assigned from
# this categorical palette (dataviz-validated slots), cycling if a core has more variants than colours.
PALETTE = ["#257de0", "#f47230", "#00b894", "#8e44ad", "#e84393", "#0984e3", "#fdcb6e", "#636e72"]


# ---------------------------------------------------------------------------------------------------- log.csv
def read_log(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df.drop_duplicates(subset=["segment", "step"], keep="last").sort_values("step").reset_index(drop=True)
    return df


def seg(df: pd.DataFrame | None, name: str) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame()
    s = df[df["segment"] == name].copy()
    s["t_ns"] = s["time_ps"] / 1000.0
    return s.reset_index(drop=True)


def drift_curve(s: pd.DataFrame, col: str = "density_g_cm3", every_ns: float = 0.5, start_ns: float = 2.0) -> dict:
    """Runner's drift test evaluated retrospectively at t = start, start+every, ... for each window."""
    out = {}
    if s.empty:
        return out
    t, y = s["t_ns"].to_numpy(), s[col].to_numpy()
    evals = np.arange(start_ns, t[-1] + 1e-9, every_ns)
    for W in WINDOWS_NS:
        rows = []
        for te in evals:
            if te < W:          # the runner only tests from min_ns >= window; keep full windows only
                continue
            m = (t > te - W) & (t <= te + 1e-9)
            w = y[m]
            if len(w) < 10:
                continue
            h = len(w) // 2
            mm = w.mean()
            rows.append((float(te), float(abs(w[h:].mean() - w[:h].mean()) / mm * 100.0)))
        out[str(W)] = rows
    return out


def pass_times(curve: list[tuple], thr: float) -> dict:
    if not curve:
        return {"first_pass_ns": None, "passes_from_ns": None, "n_evals": 0}
    t = np.array([c[0] for c in curve])
    ok = np.array([c[1] < thr for c in curve])
    first = float(t[ok][0]) if ok.any() else None
    stay = None
    if ok[-1]:
        bad = np.where(~ok)[0]
        stay = float(t[bad[-1] + 1]) if len(bad) else float(t[0])
    return {"first_pass_ns": first, "passes_from_ns": stay, "n_evals": int(len(t)), "last_eval_ns": float(t[-1]),
            "last_drift_percent": float(curve[-1][1])}


def iact(y: np.ndarray, dt: float) -> float:
    """Integrated autocorrelation time (same units as dt), summed to the first zero crossing of the ACF."""
    y = np.asarray(y, float) - np.mean(y)
    n = len(y)
    if n < 20 or np.var(y) == 0:
        return float("nan")
    f = np.fft.rfft(y, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    z = np.where(acf <= 0)[0]
    cut = z[0] if len(z) else n
    return float(dt * (0.5 + acf[1:cut].sum()))


def block_se(y: np.ndarray, n_blocks: int = 5) -> float:
    y = np.asarray(y, float)
    y = y[~np.isnan(y)]
    if len(y) < n_blocks * 2:
        return float("nan")
    b = np.array_split(y, n_blocks)
    m = np.array([x.mean() for x in b])
    return float(m.std(ddof=1) / math.sqrt(n_blocks))


def two_line_fit(T: np.ndarray, v: np.ndarray, margin: float = 30.0) -> dict | None:
    """Continuous piecewise-linear least squares, breakpoint scanned every 1 K."""
    if len(T) < 10 or T.max() - T.min() < 3 * margin:
        return None
    best = None
    for Tb in np.arange(T.min() + margin, T.max() - margin + 1e-9, 1.0):
        X = np.column_stack([np.ones_like(T), T - Tb, np.maximum(T - Tb, 0.0)])
        coef, *_ = np.linalg.lstsq(X, v, rcond=None)
        sse = float(((X @ coef - v) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, Tb, coef)
    sse, Tb, c = best
    sst = float(((v - v.mean()) ** 2).sum())
    vb = c[0]
    return {"T_break_K": float(Tb), "v_break_cm3_g": float(vb), "slope_low_cm3_gK": float(c[1]),
            "slope_high_cm3_gK": float(c[1] + c[2]), "alpha_low_per_K": float(c[1] / vb),
            "alpha_high_per_K": float((c[1] + c[2]) / vb), "r2": 1 - sse / sst, "T_range_K": [float(T.min()), float(T.max())]}


def log_analysis(mol_dir: Path, mol_id: str) -> dict:
    res: dict = {}
    an = read_log(mol_dir / "anneal" / "log.csv")
    pr = read_log(mol_dir / "production_r1" / "log.csv")
    thr = 0.5
    # melt
    melt = seg(an, "melt")
    if not melt.empty:
        cur = drift_curve(melt)
        last40 = melt[melt["t_ns"] > melt["t_ns"].iloc[-1] - 40.0]
        tau = iact(last40["density_g_cm3"].to_numpy(), 0.001)
        res["melt"] = {"length_ns": float(melt["t_ns"].iloc[-1]), "done": (mol_dir / "anneal" / "DONE").exists(),
                       "drift": {W: pass_times(c, thr) for W, c in cur.items()}, "drift_curve": cur,
                       "density_iact_ns": tau, "density_neff_20ns": (20.0 / (2 * tau)) if tau and tau > 0 else None,
                       "density_mean_last20": float(melt[melt["t_ns"] > melt["t_ns"].iloc[-1] - 20]["density_g_cm3"].mean()),
                       "density_block10": [float(x) for x in melt.groupby((melt["t_ns"] // 10).astype(int))["density_g_cm3"].mean()]}
    # cool
    cool = seg(pr, "cool")
    if not cool.empty:
        Tb = (cool["T_target_K"] / 5.0).round() * 5.0
        g = cool.assign(Tbin=Tb).groupby("Tbin")["density_g_cm3"].mean().sort_index()
        T, v = g.index.to_numpy(float), 1.0 / g.to_numpy(float)
        fits = {}
        for lo, hi in ((300, 650), (320, 630), (350, 600)):
            m = (T >= lo) & (T <= hi)
            fits[f"{lo}-{hi}"] = two_line_fit(T[m], v[m]) if cool["T_target_K"].min() <= lo + 5 else None
        res["cool"] = {"length_ns": float(cool["t_ns"].iloc[-1]), "T_reached_K": float(cool["T_target_K"].iloc[-1]),
                       "complete": bool(cool["T_target_K"].iloc[-1] <= 300.0 + 1e-6),
                       "v_T": [[float(a), float(b)] for a, b in zip(T, v)], "two_line": fits,
                       "density_end_2ns": float(cool[cool["t_ns"] > cool["t_ns"].iloc[-1] - 2]["density_g_cm3"].mean())}
    # equilibrate + production at 300 K
    eq, prod = seg(pr, "equilibrate"), seg(pr, "production")
    if not eq.empty:
        cur = drift_curve(eq)
        e = {"length_ns": float(eq["t_ns"].iloc[-1]), "drift": {W: pass_times(c, thr) for W, c in cur.items()},
             "drift_curve": cur,
             "density_block10": [float(x) for x in eq.groupby((eq["t_ns"] // 10).astype(int))["density_g_cm3"].mean()],
             "PE_block10_kj_mol": [float(x) for x in eq.groupby((eq["t_ns"] // 10).astype(int))["PE_kj_mol"].mean()]}
        if "cool" in res:
            last10 = eq[eq["t_ns"] > eq["t_ns"].iloc[-1] - 10]["density_g_cm3"].mean()
            e["density_last10"] = float(last10)
            e["densification_vs_cool_end_percent"] = float((last10 - res["cool"]["density_end_2ns"]) / res["cool"]["density_end_2ns"] * 100)
        # density vs log10(t at 300 K), equilibrate then production on one clock
        tt = eq["t_ns"].to_numpy()
        yy = eq["density_g_cm3"].to_numpy()
        if not prod.empty:
            tt = np.concatenate([tt, tt[-1] + prod["t_ns"].to_numpy()])
            yy = np.concatenate([yy, prod["density_g_cm3"].to_numpy()])
        bi = np.floor(tt).astype(int)
        bt = pd.Series(tt).groupby(bi).mean().to_numpy()
        by = pd.Series(yy).groupby(bi).mean().to_numpy()
        m = bt >= 5.0
        if m.sum() >= 5:
            x = np.log10(bt[m])
            X = np.column_stack([np.ones_like(x), x])
            coef, *_ = np.linalg.lstsq(X, by[m], rcond=None)
            r = by[m] - X @ coef
            s2 = (r ** 2).sum() / (len(x) - 2)
            se = math.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
            e["density_per_decade"] = {"slope_g_cm3": float(coef[1]), "se": float(se), "t_range_ns": [float(bt[m][0]), float(bt[m][-1])],
                                       "n_blocks": int(m.sum())}
        e["density_t"] = [[float(a), float(b)] for a, b in zip(bt, by)]
        res["equilibrate"] = e
    if not prod.empty:
        cur = drift_curve(prod)
        res["production"] = {"length_ns": float(prod["t_ns"].iloc[-1]), "drift": {W: pass_times(c, thr) for W, c in cur.items()},
                             "density_mean": float(prod["density_g_cm3"].mean()),
                             "density_block10": [float(x) for x in prod.groupby((prod["t_ns"] // 10).astype(int))["density_g_cm3"].mean()]}
    return res


# ---------------------------------------------------------------------------------------------------- trajectories
class Traj:
    def __init__(self, mol_dir: Path, mol_id: str):
        import yaml
        import MDAnalysis as mda
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from mdwf.analysis.groups import groups_from_build
        self.mda = mda
        self.mol_dir = mol_dir
        meta = yaml.safe_load((mol_dir / "pack" / "box_meta.yaml").read_text())
        self.n_mol, self.n_per = int(meta["n_molecules"]), int(meta["n_atoms_per_molecule"])
        self.groups = groups_from_build(mol_dir / "build", mol_id)
        self.top = str(mol_dir / "pack" / "packed.pdb")
        u = mda.Universe(self.top)
        self.mass = u.atoms.masses[: self.n_per].astype(float)
        heavy = np.array([a.element.upper() != "H" if hasattr(a, "element") and a.element else not a.name.startswith("H")
                          for a in u.atoms[: self.n_per]])
        self.heavy = np.where(heavy)[0]
        self.core_ring = np.array(sorted({i for r in self.groups.rings for i in r}))

    def frames(self, stage: str, segment: str, stride_ps: float):
        """Yields (segment time ns, positions (n_mol, n_per, 3) A, box edge A); restart repeats dropped."""
        d = self.mol_dir / stage
        parts = sorted(d.glob(f"traj_{segment}_part*.dcd"), key=lambda p: int(p.stem.rsplit("part", 1)[1]))
        if not parts:
            return
        u = self.mda.Universe(self.top, [str(p) for p in parts], format="DCD")
        t0, last, nxt = None, -1e30, None
        try:
            for ts in u.trajectory:
                t = float(ts.time)
                if t <= last + 1e-6:
                    continue
                last = t
                if t0 is None:
                    t0 = t - float(u.trajectory.dt)        # first frame = end of the first interval
                    nxt = t
                if t + 1e-6 < nxt:
                    continue
                nxt = t + stride_ps
                yield (t - t0) / 1000.0, u.atoms.positions.reshape(self.n_mol, self.n_per, 3).astype(float), float(ts.dimensions[0])
        except Exception as exc:                              # partial last frame of a running job
            print(f"  stopped reading {segment}: {exc}", file=sys.stderr)

    def descriptors(self, pos: np.ndarray):
        com = (pos * self.mass[None, :, None]).sum(1) / self.mass.sum()
        core = pos[:, self.core_ring]
        c = core - core.mean(1, keepdims=True)
        _, _, vh = np.linalg.svd(c, full_matrices=False)
        axis, normal = vh[:, 0, :], vh[:, -1, :]
        return com, axis, normal

    def ref_lengths(self, pos: np.ndarray, L: float) -> dict:
        h = pos[:, self.heavy]
        rg = np.sqrt(((h - h.mean(1, keepdims=True)) ** 2).sum(-1).mean(1)).mean()
        core = pos[:, self.core_ring]
        cl = max(float(np.linalg.norm(core[k][:, None] - core[k][None], axis=-1).max()) for k in range(min(5, self.n_mol)))
        com, _, _ = self.descriptors(pos)
        dv = com[:, None] - com[None]
        dv -= L * np.round(dv / L)
        dd = np.linalg.norm(dv, axis=-1)
        np.fill_diagonal(dd, np.inf)
        return {"rg_heavy_A": float(rg), "core_length_A": cl, "nn_com_A": float(dd.min(1).mean()), "box_A": L}


def msd_c2(t: np.ndarray, com: np.ndarray, ax: np.ndarray, nm: np.ndarray, lags_ns: list[float]) -> list[dict]:
    """com (F, n, 3) unwrapped, box COM drift removed; frames evenly spaced in t."""
    com = com - com.mean(1, keepdims=True)
    dt = float(np.median(np.diff(t)))
    out = []
    for lag in lags_ns:
        k = int(round(lag / dt))
        if k < 1 or k >= len(t):
            continue
        d = com[k:] - com[:-k]
        msd = float((d ** 2).sum(-1).mean())
        ca = np.einsum("fni,fni->fn", ax[k:], ax[:-k])
        cn = np.einsum("fni,fni->fn", nm[k:], nm[:-k])
        out.append({"lag_ns": k * dt, "msd_A2": msd, "c2_axis": float((1.5 * ca ** 2 - 0.5).mean()),
                    "c2_normal": float((1.5 * cn ** 2 - 0.5).mean()), "n_origins": int(len(t) - k)})
    return out


LAGS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 40, 50, 60, 80, 100]


def collect(tr: Traj, stage: str, segment: str, stride_ps: float):
    T, C, A, N, L = [], [], [], [], []
    first = None
    for t, pos, box in tr.frames(stage, segment, stride_ps):
        com, ax, nm = tr.descriptors(pos)
        T.append(t); C.append(com); A.append(ax); N.append(nm); L.append(box)
        if first is None:
            first = (pos, box)
        last = (pos, box)
    if not T:
        return None
    return {"t": np.array(T), "com": np.array(C), "ax": np.array(A), "nm": np.array(N), "L": np.array(L),
            "first": first, "last": last}


def traj_analysis(mol_dir: Path, mol_id: str) -> dict:
    tr = Traj(mol_dir, mol_id)
    res: dict = {"n_molecules": tr.n_mol}
    # melt
    m = collect(tr, "anneal", "melt", 100.0)
    if m is not None:
        res["ref_lengths_melt_end"] = tr.ref_lengths(*m["last"])
        res["melt_dyn"] = msd_c2(m["t"], m["com"], m["ax"], m["nm"], LAGS)
        tot = m["com"][-1] - m["com"][0]
        tot -= tot.mean(0)
        res["melt_total_disp"] = {"over_ns": float(m["t"][-1] - m["t"][0]),
                                  "rms_A": float(np.sqrt((tot ** 2).sum(-1).mean())),
                                  "median_A": float(np.median(np.linalg.norm(tot, axis=-1))),
                                  "c2_axis_first_last": float((1.5 * np.einsum("ni,ni->n", m["ax"][-1], m["ax"][0]) ** 2 - 0.5).mean())}
        # structural scalars every 500 ps
        from mdwf.analysis.frame import FrameAnalyzer
        fa = FrameAnalyzer(tr.groups, tr.n_mol)
        rows = []
        for t, pos, box in tr.frames("anneal", "melt", 500.0):
            r = fa.update(pos.reshape(-1, 3), box, accumulate=False)
            rows.append({"t_ns": t, **r})
        if rows:
            df = pd.DataFrame(rows)
            tmax = df["t_ns"].max()
            keys = [k for k in df.columns if k != "t_ns" and not k.startswith("stack_ff/")]
            first = df[df["t_ns"] <= 20.0]
            last = df[df["t_ns"] > tmax - 20.0]
            res["melt_scalars"] = {k: {"first20_mean": float(first[k].mean()), "first20_se": block_se(first[k].to_numpy()),
                                       "last20_mean": float(last[k].mean()), "last20_se": block_se(last[k].to_numpy()),
                                       "iact_ns": iact(df[k].to_numpy(), 0.5)} for k in keys}
            res["melt_scalars_series"] = df.to_dict(orient="list")
    # cool: 1 ns lag mobility in sliding 5 ns windows
    c = collect(tr, "production_r1", "cool", 100.0)
    if c is not None:
        dt = float(np.median(np.diff(c["t"])))
        k = int(round(1.0 / dt))
        w = int(round(5.0 / dt))
        com = c["com"] - c["com"].mean(1, keepdims=True)
        rows = []
        for s in range(0, len(c["t"]) - w + 1, max(1, w // 2)):
            sl = slice(s, s + w)
            cc, aa = com[sl], c["ax"][sl]
            if len(cc) <= k:
                continue
            d = cc[k:] - cc[:-k]
            ca = np.einsum("fni,fni->fn", aa[k:], aa[:-k])
            tm = float(c["t"][sl].mean())
            rows.append({"t_ns": tm, "T_K": 650.0 - 5.0 * tm, "msd_1ns_A2": float((d ** 2).sum(-1).mean()),
                         "c2_axis_1ns": float((1.5 * ca ** 2 - 0.5).mean())})
        res["cool_mobility"] = rows
        res["cool_reached_ns"] = float(c["t"][-1])
    # 300 K: equilibrate + production (production frames thinned to 100 ps), one clock
    e = collect(tr, "production_r1", "equilibrate", 100.0)
    if e is not None:
        p = collect(tr, "production_r1", "production", 100.0)
        if p is not None:
            for key in ("com", "ax", "nm"):
                e[key] = np.concatenate([e[key], p[key]])
            e["t"] = np.concatenate([e["t"], e["t"][-1] + p["t"]])
            e["last"] = p["last"]
        res["eq_dyn"] = msd_c2(e["t"], e["com"], e["ax"], e["nm"], LAGS)
        res["eq_span_ns"] = float(e["t"][-1])
        res["ref_lengths_300K"] = tr.ref_lengths(*e["last"])
        # baseline for the cool mobility: 1 ns lag over the last 20 ns at 300 K
        tail = e["t"] > e["t"][-1] - 20.0
        if tail.sum() > 20:
            dd = msd_c2(e["t"][tail], e["com"][tail], e["ax"][tail], e["nm"][tail], [1.0])
            res["msd_1ns_300K_last20"] = dd[0] if dd else None
    return res


# ---------------------------------------------------------------------------------------------------- figures
def figures(results: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888888", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "lines.linewidth": 2.0, "legend.frameon": False})
    def split_id(k):
        core, _, side = k.partition("_")
        return core, (side or "-")

    cores = sorted({split_id(k)[0] for k in results})
    sides = []                                           # side-chain variants, in first-seen order
    for k in results:
        sc = split_id(k)[1]
        if sc not in sides:
            sides.append(sc)
    side_color = {sc: PALETTE[i % len(PALETTE)] for i, sc in enumerate(sides)}

    def grid(title):
        fig, axs = plt.subplots(1, len(cores), figsize=(3.2 * len(cores), 3.0), sharey=True, squeeze=False)
        fig.suptitle(title, x=0.01, ha="left", fontsize=10)
        return fig, axs[0]

    def each(core):
        for sc in sides:
            k = core if sc == "-" else f"{core}_{sc}"
            if k in results:
                yield sc, results[k]

    # 1 melt drift curve (20 ns window)
    for W in ("20.0", "10.0"):
        fig, axs = grid(f"Melt, 650 K: density drift test re-evaluated every 0.5 ns ({W[:-2]} ns trailing window)")
        for ax, core in zip(axs, cores):
            for sc, r in each(core):
                cur = r.get("log", {}).get("melt", {}).get("drift_curve", {}).get(W, [])
                if cur:
                    ax.plot([a for a, _ in cur], [b for _, b in cur], color=side_color[sc], label=sc)
            ax.axhline(0.5, color="#666666", lw=1, ls="--")
            ax.set_title(core, loc="left")
            ax.set_xlabel("time in melt (ns)")
        axs[0].set_ylabel("drift (%)")
        axs[0].legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(out / f"fig_melt_drift_W{W[:-2]}.png", dpi=160)
        plt.close(fig)

    # 2 melt MSD and C2 vs lag
    for key, ylab, fname, logy in (("msd_A2", "COM MSD (Å²)", "fig_melt_msd.png", True),
                                   ("c2_axis", "C2 core long axis", "fig_melt_c2.png", False)):
        fig, axs = grid("Melt, 650 K: " + ylab + " vs lag")
        for ax, core in zip(axs, cores):
            for sc, r in each(core):
                d = r.get("traj", {}).get("melt_dyn", [])
                if d:
                    ax.plot([x["lag_ns"] for x in d], [x[key] for x in d], color=side_color[sc], label=sc, marker="o", ms=4)
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
            ax.set_title(core, loc="left")
            ax.set_xlabel("lag (ns)")
        axs[0].set_ylabel(ylab)
        axs[0].legend(loc="best")
        fig.tight_layout()
        fig.savefig(out / fname, dpi=160)
        plt.close(fig)

    # 3 cool: specific volume vs T with two-line fit; 1 ns mobility vs T
    fig, axs = grid("Cool, 5 K/ns: specific volume vs T (5 K bins) with the two-line fit on 300-650 K")
    for ax, core in zip(axs, cores):
        for sc, r in each(core):
            c = r.get("log", {}).get("cool", {})
            if c.get("v_T"):
                T = [a for a, _ in c["v_T"]]
                v = [b for _, b in c["v_T"]]
                ax.plot(T, v, color=side_color[sc], label=sc, lw=1.5)
                f = (c.get("two_line") or {}).get("300-650")
                if f:
                    Tb, vb = f["T_break_K"], f["v_break_cm3_g"]
                    xs = np.array([min(T), Tb, max(T)])
                    ys = vb + np.where(xs < Tb, f["slope_low_cm3_gK"], f["slope_high_cm3_gK"]) * (xs - Tb)
                    ax.plot(xs, ys, color="#191919", lw=1, ls=":")
                    ax.plot([Tb], [vb], "o", color=side_color[sc], ms=6, mec="white", mew=2)
        ax.set_title(core, loc="left")
        ax.set_xlabel("T (K)")
    axs[0].set_ylabel("specific volume (cm³/g)")
    axs[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig_cool_vT.png", dpi=160)
    plt.close(fig)

    fig, axs = grid("Cool, 5 K/ns: COM MSD at 1 ns lag (time per 5 K), 5 ns windows; dashed = same at 300 K (last 20 ns)")
    for ax, core in zip(axs, cores):
        for sc, r in each(core):
            rows = r.get("traj", {}).get("cool_mobility", [])
            if rows:
                ax.plot([x["T_K"] for x in rows], [x["msd_1ns_A2"] for x in rows], color=side_color[sc], label=sc)
            b = r.get("traj", {}).get("msd_1ns_300K_last20")
            if b:
                ax.axhline(b["msd_A2"], color=side_color[sc], lw=1, ls="--")
        ax.set_yscale("log")
        ax.invert_xaxis()
        ax.set_title(core, loc="left")
        ax.set_xlabel("T (K)")
    axs[0].set_ylabel("COM MSD at 1 ns (Å²)")
    axs[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig_cool_mobility.png", dpi=160)
    plt.close(fig)

    # 4 300 K: density vs time (1 ns blocks) and drift curve
    fig, axs = grid("300 K equilibrate (+ production): density, 1 ns block means")
    for ax, core in zip(axs, cores):
        for sc, r in each(core):
            d = r.get("log", {}).get("equilibrate", {}).get("density_t", [])
            if d:
                ax.plot([a for a, _ in d], [b for _, b in d], color=side_color[sc], label=sc, lw=1.5)
        ax.set_title(core, loc="left")
        ax.set_xlabel("time at 300 K (ns)")
    axs[0].set_ylabel("density (g/cm³)")
    axs[0].legend(loc="best")
    fig.tight_layout()
    fig.savefig(out / "fig_eq_density.png", dpi=160)
    plt.close(fig)

    fig, axs = grid("300 K equilibrate: density drift test re-evaluated every 0.5 ns (20 ns window; 10 ns thin)")
    for ax, core in zip(axs, cores):
        for sc, r in each(core):
            cur = r.get("log", {}).get("equilibrate", {}).get("drift_curve", {})
            if cur.get("20.0"):
                ax.plot([a for a, _ in cur["20.0"]], [b for _, b in cur["20.0"]], color=side_color[sc], label=sc)
            if cur.get("10.0"):
                ax.plot([a for a, _ in cur["10.0"]], [b for _, b in cur["10.0"]], color=side_color[sc], lw=0.8)
        ax.axhline(0.5, color="#666666", lw=1, ls="--")
        ax.set_title(core, loc="left")
        ax.set_xlabel("time in equilibrate (ns)")
    axs[0].set_ylabel("drift (%)")
    axs[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig_eq_drift.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- tables
def tables(results: dict, out: Path):
    rows = []
    for mid, r in sorted(results.items()):
        lg, tj = r.get("log", {}), r.get("traj", {})
        row = {"id": mid}
        me = lg.get("melt", {})
        for W in ("20.0", "10.0", "5.0"):
            d = me.get("drift", {}).get(W, {})
            row[f"melt_W{W[:-2]}_first_pass_ns"] = d.get("first_pass_ns")
            row[f"melt_W{W[:-2]}_passes_from_ns"] = d.get("passes_from_ns")
        row["melt_density_iact_ns"] = me.get("density_iact_ns")
        rl = tj.get("ref_lengths_melt_end", {})
        row.update({f"ref_{k}": v for k, v in rl.items()})
        td = tj.get("melt_total_disp", {})
        row["melt_com_rms_disp_A"] = td.get("rms_A")
        row["melt_c2_axis_first_last"] = td.get("c2_axis_first_last")
        for x in tj.get("melt_dyn", []):
            if abs(x["lag_ns"] - 20) < 1e-6:
                row["melt_msd_20ns_A2"], row["melt_c2axis_20ns"], row["melt_c2normal_20ns"] = x["msd_A2"], x["c2_axis"], x["c2_normal"]
        co = lg.get("cool", {})
        row["cool_T_reached_K"] = co.get("T_reached_K")
        for rng in ("300-650", "320-630", "350-600"):
            f = (co.get("two_line") or {}).get(rng)
            row[f"cool_Tbreak_{rng}_K"] = f["T_break_K"] if f else None
        eq = lg.get("equilibrate", {})
        row["eq_length_ns"] = eq.get("length_ns")
        for W in ("20.0", "10.0", "5.0"):
            d = eq.get("drift", {}).get(W, {})
            row[f"eq_W{W[:-2]}_first_pass_ns"] = d.get("first_pass_ns")
            row[f"eq_W{W[:-2]}_passes_from_ns"] = d.get("passes_from_ns")
        row["eq_densification_vs_cool_end_pct"] = eq.get("densification_vs_cool_end_percent")
        dpd = eq.get("density_per_decade") or {}
        row["eq_density_per_decade"] = dpd.get("slope_g_cm3")
        row["eq_density_per_decade_se"] = dpd.get("se")
        b = tj.get("msd_1ns_300K_last20")
        row["msd_1ns_300K_A2"] = b["msd_A2"] if b else None
        for x in tj.get("eq_dyn", []):
            if abs(x["lag_ns"] - 20) < 1e-6:
                row["eq_msd_20ns_A2"], row["eq_c2axis_20ns"] = x["msd_A2"], x["c2_axis"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    # melt structural scalars, first vs last 20 ns
    srows = []
    for mid, r in sorted(results.items()):
        for k, d in r.get("traj", {}).get("melt_scalars", {}).items():
            srows.append({"id": mid, "metric": k, **d})
    if srows:
        pd.DataFrame(srows).to_csv(out / "melt_scalars_first_vs_last20.csv", index=False)
    crow = []
    for mid, r in sorted(results.items()):
        for x in r.get("traj", {}).get("cool_mobility", []):
            crow.append({"id": mid, **x})
    if crow:
        pd.DataFrame(crow).to_csv(out / "cool_mobility.csv", index=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", action="append", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--no-traj", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for rr in args.run_root:
        for md in sorted((rr / "mols").iterdir()):
            mid = md.name
            if args.only and mid not in args.only:
                continue
            print(f"{mid}", flush=True)
            r = {"run_root": str(rr)}
            try:
                r["log"] = log_analysis(md, mid)
            except Exception as exc:
                r["log_error"] = repr(exc)
                print(f"  log analysis failed: {exc!r}", flush=True)
            if not args.no_traj:
                try:
                    r["traj"] = traj_analysis(md, mid)
                except Exception as exc:
                    r["traj_error"] = repr(exc)
                    print(f"  trajectory analysis failed: {exc!r}", flush=True)
            (args.out / f"{mid}.json").write_text(json.dumps(r, indent=1, default=float))
            results[mid] = r
    tables(results, args.out)
    figures(results, args.out)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
