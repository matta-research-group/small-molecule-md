import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="MD box viewer")


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import MDAnalysis as mda
    import numpy as np
    import pandas as pd
    from MDAnalysis.lib.distances import self_capped_distance

    import bpy
    import molecularnodes as mn

    return Path, bpy, json, mda, mn, mo, np, pd, plt, self_capped_distance


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    # MD box viewer

    MolecularNodes (Blender 5.2 as the `bpy` module) + MDAnalysis on boxes exported from CREATE with
    `scripts/export_viz.py`. Pick a molecule and a segment, set the style, move through the frames, then render a
    still, an animation, or save a `.blend` to open in Blender 5.2 (with the Molecular Nodes add-on).

    **Getting data** (on CREATE, MD env; then copy to this machine):
    ```bash
    cd <your repo on CREATE>
    python scripts/export_viz.py --run-root runs/<batch> --ids <MOL_A> <MOL_B> --out viz_export --frames 200
    rsync -a $USER@hpc.create.kcl.ac.uk:<your repo on CREATE>/viz_export/ ~/md_viz_data/
    ```
    Exported frames: molecules whole, centres of mass wrapped into the box. π-stacking (face-to-face) uses the
    project's criteria from `config/analysis.yaml` (copied into each `groups.json`).
    """
    )
    return


@app.cell
def _(Path, mo):
    data_dir = mo.ui.text(value=str(Path.home() / "md_viz_data"), label="data folder", full_width=True)
    data_dir
    return (data_dir,)


@app.cell
def _(Path, data_dir, mo):
    _root = Path(data_dir.value).expanduser()
    _ids = sorted(p.name for p in _root.glob("*") if (p / "groups.json").exists()) if _root.is_dir() else []
    mo.stop(not _ids, mo.callout(mo.md(f"No exported molecules in `{_root}`."), kind="warn"))
    molecule = mo.ui.dropdown(options=_ids, value=_ids[0], label="molecule")
    return (molecule,)


@app.cell
def _(Path, data_dir, mo, molecule):
    mol_dir = Path(data_dir.value).expanduser() / molecule.value
    _segs = sorted(p.stem for p in mol_dir.glob("*.dcd"))
    _order = ["anneal__compress", "anneal__melt", "production_r1__cool", "production_r1__equilibrate",
              "production_r1__production"]
    _segs = sorted(_segs, key=lambda s: _order.index(s) if s in _order else 99)
    segment = mo.ui.dropdown(options=_segs, value=_segs[-1], label="segment")
    return mol_dir, segment


@app.cell
def _(mo):
    scheme = mo.ui.dropdown(
        options=["component", "π-stack aggregate", "core orientation |n·z|", "molecule", "element"],
        value="component", label="colour")
    core_style = mo.ui.dropdown(options=["ball_and_stick", "sticks", "spheres"], value="sticks", label="core")
    side_style = mo.ui.dropdown(options=["sticks", "hidden"], value="sticks", label="side chains")
    show = mo.ui.dropdown(options=["all molecules", "stacked molecules only", "largest aggregate only", "slab"],
                          value="all molecules", label="show")
    slab_centre = mo.ui.slider(0.0, 1.0, step=0.05, value=0.5, label="slab centre (box fraction, z)")
    slab_width = mo.ui.slider(5.0, 40.0, step=1.0, value=12.0, label="slab width (Å)")
    hide_h = mo.ui.checkbox(value=True, label="hide H")
    box_outline = mo.ui.checkbox(value=True, label="box outline")
    material = mo.ui.dropdown(options=["Default", "AmbientOcclusion", "Flat"], value="Default", label="material")
    engine = mo.ui.dropdown(options=["EEVEE", "CYCLES"], value="EEVEE", label="engine")
    resolution = mo.ui.dropdown(options=["640x480", "1280x720", "1920x1080", "1080x1080"], value="1280x720",
                                label="resolution")
    viewpoint = mo.ui.dropdown(options=["default", "front", "top", "left", "pca"], value="default", label="view")
    return (box_outline, core_style, engine, hide_h, material, resolution, scheme, show, side_style, slab_centre,
            slab_width, viewpoint)


@app.cell
def _(box_outline, core_style, engine, hide_h, material, mo, molecule, resolution, scheme, segment, show,
      side_style, slab_centre, slab_width, viewpoint):
    mo.vstack([
        mo.hstack([molecule, segment], justify="start"),
        mo.hstack([scheme, core_style, side_style, material], justify="start"),
        mo.hstack([show, slab_centre, slab_width], justify="start"),
        mo.hstack([hide_h, box_outline, engine, resolution, viewpoint], justify="start"),
    ])
    return


@app.cell
def _(json, mda, mol_dir, np, pd, segment):
    # data: universe, groups, per-frame state
    groups = json.loads((mol_dir / "groups.json").read_text())
    universe = mda.Universe(str(mol_dir / "top.pdb"), str(mol_dir / f"{segment.value}.dcd"))
    frames_df = pd.read_csv(mol_dir / f"{segment.value}.csv") if (mol_dir / f"{segment.value}.csv").exists() else None
    n_mol, n_per = groups["n_molecules"], groups["n_atoms_per_molecule"]
    assert universe.atoms.n_atoms == n_mol * n_per, "topology does not match groups.json"
    box_dims = np.array([ts.dimensions.copy() for ts in universe.trajectory])
    universe.trajectory[0]
    return box_dims, frames_df, groups, n_mol, n_per, universe


@app.cell
def _(mn, np, self_capped_distance):
    # palette: categorical slots in fixed order (sRGB hex; converted to linear for Blender)
    SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    CORE_OTHER, SIDE, ETHER_O, ISOLATED, OTHER_AGG = "#4d4d4d", "#c8c8c8", "#ec4647", "#d9d9d9", "#8c8c8c"
    ELEMENT = {"C": "#909090", "N": "#3050f8", "O": "#ff0d0d", "S": "#ffd123", "H": "#ffffff"}
    RAMP = ("#dbe9f9", "#0b3d91")      # one hue, light -> dark (sequential)

    def lin(hexcol):
        c = list(mn.color.parse_color(hexcol))[:4]      # linear RGB(A)
        return np.array(c + [1.0] * (4 - len(c)), dtype=np.float32)

    def ramp(x):
        a, b = lin(RAMP[0]), lin(RAMP[1])
        x = np.clip(np.asarray(x, float), 0, 1)[:, None]
        return (a + (b - a) * x).astype(np.float32)

    class Box:
        """Per-molecule descriptors of one frame: core-plane normals, COMs, face-to-face pi-stack clusters."""

        def __init__(self, groups, universe):
            self.n, self.per = groups["n_molecules"], groups["n_atoms_per_molecule"]
            self.rings = [np.array(r) for r in groups["rings"]]
            self.core_ring = np.array(sorted({i for r in groups["rings"] for i in r}))
            th = {"ff_d": 4.4, "ff_theta": 30.0, "ff_offset": 2.0, **(groups.get("thresholds") or {})}
            self.th = th
            self.by_size = {}
            for k, r in enumerate(self.rings):
                self.by_size.setdefault(len(r), []).append(k)
            self.ring_mol = np.repeat(np.arange(self.n), len(self.rings))
            self.mass = universe.atoms.masses[: self.per]
            self._cache = {}

        def frame(self, universe):
            f = universe.trajectory.frame
            if f in self._cache:
                return self._cache[f]
            pos, dims = universe.atoms.positions.astype(float), universe.dimensions
            n, per, nr = self.n, self.per, len(self.rings)
            cen, nrm = np.empty((n * nr, 3)), np.empty((n * nr, 3))
            off = np.arange(n)[:, None] * per
            for s, ks in self.by_size.items():
                idx = np.stack([self.rings[k] for k in ks])
                xyz = pos[(off[:, None, :] + idx[None]).reshape(-1, s)]
                c = xyz.mean(1)
                _, _, vh = np.linalg.svd(xyz - c[:, None], full_matrices=False)
                rows = (np.arange(n)[:, None] * nr + np.array(ks)[None]).ravel()
                cen[rows], nrm[rows] = c, vh[:, -1]
            pairs, d = self_capped_distance(cen.astype(np.float32), self.th["ff_d"], box=dims)
            i, j = pairs[:, 0], pairs[:, 1]
            m = self.ring_mol[i] != self.ring_mol[j]
            i, j, d = i[m], j[m], d[m]
            L = dims[:3]
            v = cen[j] - cen[i]
            v -= L * np.round(v / L)
            cos = np.abs((nrm[i] * nrm[j]).sum(1)).clip(0, 1)
            theta = np.degrees(np.arccos(cos))
            oi = np.sqrt(np.maximum(d ** 2 - (v * nrm[i]).sum(1) ** 2, 0))
            oj = np.sqrt(np.maximum(d ** 2 - (v * nrm[j]).sum(1) ** 2, 0))
            ff = (d <= self.th["ff_d"]) & (theta <= self.th["ff_theta"]) & (0.5 * (oi + oj) <= self.th["ff_offset"])
            parent = np.arange(n)

            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            for a, b in zip(self.ring_mol[i[ff]], self.ring_mol[j[ff]]):
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
            roots = np.array([find(k) for k in range(n)])
            _, inv, counts = np.unique(roots, return_inverse=True, return_counts=True)
            size = counts[inv]                                   # cluster size of each molecule
            # rank clusters (>= 2 molecules) by size, largest first: rank 0 = largest
            big = np.unique(inv[size >= 2])
            order = big[np.argsort(-counts[big], kind="stable")]
            rank = np.full(n, -1)
            for r_, cl in enumerate(order):
                rank[inv == cl] = r_
            core = pos.reshape(n, per, 3)[:, self.core_ring]
            cc = core - core.mean(1, keepdims=True)
            _, _, vh = np.linalg.svd(cc, full_matrices=False)
            com = (pos.reshape(n, per, 3) * self.mass[None, :, None]).sum(1) / self.mass.sum()
            out = {"size": size, "rank": rank, "n_ff_pairs": int(ff.sum()), "normal": vh[:, -1], "com": com,
                   "n_clusters": int(len(order)), "largest": int(counts.max())}
            self._cache[f] = out
            return out

    return Box, CORE_OTHER, ELEMENT, ETHER_O, ISOLATED, OTHER_AGG, SIDE, SLOTS, lin, ramp


@app.cell
def _(Box, groups, universe):
    box_info = Box(groups, universe)
    return (box_info,)


@app.cell
def _(CORE_OTHER, ELEMENT, ETHER_O, SIDE, SLOTS, groups, lin, n_mol, n_per, np, universe):
    # static per-atom labels and colours (one molecule's local indices, tiled over the box)
    local = np.arange(universe.atoms.n_atoms) % n_per
    mol_index = np.arange(universe.atoms.n_atoms) // n_per
    _m0 = universe.atoms[:n_per]
    elements = np.array([(a.element or a.name[:1]).capitalize() for a in universe.atoms])
    is_h = elements == "H"
    # hydrogen -> its bonded heavy atom (local), so H atoms take their parent's colour
    parent_local = np.arange(n_per)
    for _a in _m0:
        if _a.element == "H" and len(_a.bonded_atoms):
            parent_local[_a.index] = _a.bonded_atoms[0].index
    core_local = np.zeros(n_per, bool)
    core_local[groups["core_atoms"]] = True
    ring_group_local = np.full(n_per, -1)
    for _r, _gi in zip(groups["rings"], groups["ring_group"]):
        ring_group_local[_r] = _gi
    ether_local = np.zeros(n_per, bool)
    for _c in groups["chains"]:
        ether_local[_c["ether_o"]] = True
    is_core = core_local[parent_local][local]
    is_side = ~is_core

    def component_colors():
        lc = np.tile(lin(SIDE), (n_per, 1))
        lc[core_local] = lin(CORE_OTHER)
        for gi in range(len(groups["ring_group_labels"])):
            lc[ring_group_local == gi] = lin(SLOTS[gi % len(SLOTS)])
        lc[ether_local] = lin(ETHER_O)
        lc = lc[parent_local]                          # H inherit
        return np.tile(lc, (n_mol, 1))

    def element_colors():
        return np.stack([lin(ELEMENT.get(e, "#ff00ff")) for e in elements])

    def molecule_colors():
        import colorsys
        hues = (np.arange(n_mol) * 0.618034) % 1.0
        rgb = np.array([colorsys.hsv_to_rgb(h, 0.55, 0.85) for h in hues])
        hexes = ["#%02x%02x%02x" % tuple(int(round(255 * c)) for c in x) for x in rgb]
        return np.stack([lin(h) for h in hexes])[mol_index]

    legend_component = [(SLOTS[gi % len(SLOTS)], f"ring group {lab}") for gi, lab in enumerate(groups["ring_group_labels"])]
    legend_component += [(CORE_OTHER, "core, non-ring atoms"), (SIDE, "side chain"), (ETHER_O, "side-chain ether O")]
    return (component_colors, element_colors, is_core, is_h, is_side, legend_component, local, mol_index,
            molecule_colors)


@app.cell
def _(mn):
    canvas = mn.Canvas(engine="EEVEE", resolution=(1280, 720))
    return (canvas,)


@app.cell
def _(ISOLATED, OTHER_AGG, SIDE, SLOTS, box_dims, box_info, box_outline, bpy, canvas, component_colors,
      core_style, element_colors, engine, hide_h, is_core, is_h, is_side, legend_component, lin, material, mn,
      mol_index, molecule, molecule_colors, n_mol, np, ramp, resolution, scheme, show, side_style, slab_centre,
      slab_width, universe, viewpoint):
    # build the scene (re-runs when the data or any style control changes)
    canvas.clear()
    canvas.engine = engine.value
    canvas.resolution = tuple(int(x) for x in resolution.value.split("x"))
    for _h in [h for h in bpy.app.handlers.frame_change_post if getattr(h, "__name__", "") == "_box_handler"]:
        bpy.app.handlers.frame_change_post.remove(_h)
    universe.trajectory[0]
    mol = mn.Molecule(universe, name=molecule.value)

    # colour
    _side_rgba = lin(SIDE)
    if scheme.value == "component":
        mol["Color"] = component_colors()
        legend = legend_component
    elif scheme.value == "element":
        mol["Color"] = element_colors()
        legend = [("#909090", "C"), ("#3050f8", "N"), ("#ff0d0d", "O"), ("#ffd123", "S"), ("#ffffff", "H")]
    elif scheme.value == "molecule":
        mol["Color"] = molecule_colors()
        legend = [("#888888", "one colour per molecule (golden-ratio hues)")]
    elif scheme.value == "π-stack aggregate":
        def _agg_color(u):
            fr = box_info.frame(u)
            per_mol = np.tile(lin(ISOLATED), (n_mol, 1))
            for r_ in range(fr["n_clusters"]):
                per_mol[fr["rank"] == r_] = lin(SLOTS[r_]) if r_ < len(SLOTS) - 1 else lin(OTHER_AGG)
            c = per_mol[mol_index]
            c[is_side] = _side_rgba
            return c.astype(np.float32)
        mol.calculations["Color"] = _agg_color
        legend = [(SLOTS[k], f"aggregate #{k + 1} by size") for k in range(len(SLOTS) - 1)]
        legend += [(OTHER_AGG, "smaller aggregates"), ("#d9d9d9", "not face-to-face stacked"), (SIDE, "side chains")]
    else:   # core orientation
        def _orient_color(u):
            fr = box_info.frame(u)
            c = ramp(np.abs(fr["normal"][:, 2]))[mol_index]
            c[is_side] = _side_rgba
            return c
        mol.calculations["Color"] = _orient_color
        legend = [("#dbe9f9", "|n·z| = 0 (core plane contains z)"), ("#0b3d91", "|n·z| = 1 (core plane ⟂ z)"),
                  (SIDE, "side chains")]

    # visibility (per frame when it depends on aggregates or COMs)
    def _hidden(u):
        hid = is_h.copy() if hide_h.value else np.zeros(len(is_h), bool)
        if side_style.value == "hidden":
            hid |= is_side
        if show.value == "all molecules":
            return hid
        fr = box_info.frame(u)
        if show.value == "stacked molecules only":
            keep = fr["size"] >= 2
        elif show.value == "largest aggregate only":
            keep = fr["rank"] == 0
        else:
            Lz = u.dimensions[2]
            z0 = slab_centre.value * Lz
            dz = (fr["com"][:, 2] - z0 + Lz / 2) % Lz - Lz / 2
            keep = np.abs(dz) <= slab_width.value / 2
        return hid | ~keep[mol_index]

    mol.calculations["hidden"] = _hidden

    # styles
    _mat = {"Default": "Default", "AmbientOcclusion": mn.material.AmbientOcclusion(),
            "Flat": mn.material.Flat()}[material.value]
    mol["is_core_atom"] = is_core
    mol["is_side_atom"] = is_side
    mol.add_style(core_style.value, selection="is_core_atom", material=_mat)
    if side_style.value != "hidden":
        mol.add_style("sticks", selection="is_side_atom", material=_mat)

    # box outline, rescaled on every frame change (NPT box)
    box_obj = None
    if box_outline.value:
        _s = mol.world_scale
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        box_obj = bpy.context.active_object
        box_obj.name = "box"
        _w = box_obj.modifiers.new("wire", "WIREFRAME")
        _w.thickness = 0.15 * _s
        _w.use_replace = True

        def _box_handler(scene, *_):
            k = int(np.clip(scene.frame_current, 0, len(box_dims) - 1))
            L = box_dims[k][:3] * _s
            box_obj.scale = tuple(L)
            box_obj.location = tuple(L / 2)

        bpy.app.handlers.frame_change_post.append(_box_handler)
        _box_handler(bpy.context.scene)

    canvas.frame_range = (0, universe.trajectory.n_frames - 1)
    bpy.context.scene.frame_set(0)
    canvas.look_at(mol, viewpoint=viewpoint.value)
    return legend, mol


@app.cell
def _(legend, mo):
    _items = "".join(
        f'<span style="display:inline-flex;align-items:center;margin-right:14px">'
        f'<span style="width:12px;height:12px;border-radius:3px;background:{c};border:1px solid #999;'
        f'margin-right:6px"></span>{t}</span>' for c, t in legend)
    mo.Html(f'<div style="font-size:0.85em;line-height:1.9">{_items}</div>')
    return


@app.cell
def _(mo, universe):
    frame = mo.ui.slider(0, universe.trajectory.n_frames - 1, step=1, value=universe.trajectory.n_frames - 1,
                         label="frame", full_width=True)
    frame
    return (frame,)


@app.cell
def _(box_info, bpy, frame, frames_df, mo, mol, universe):
    # move the scene (and MolecularNodes) to the frame; report the frame's state
    bpy.context.scene.frame_set(frame.value)
    universe.trajectory[frame.value]
    _fr = box_info.frame(universe)
    _row = frames_df.iloc[frame.value] if frames_df is not None and frame.value < len(frames_df) else None
    _txt = f"frame {frame.value}"
    if _row is not None:
        _txt += f" · t = {_row['time_ns']:.2f} ns in segment"
        if "T_target_K" in _row:
            _txt += f" · T = {_row['T_K']:.1f} K (target {_row['T_target_K']:.1f}) · ρ = {_row['density_g_cm3']:.4f} g/cm³"
    _txt += (f" · face-to-face ring pairs {_fr['n_ff_pairs']} · aggregates (≥ 2 molecules) {_fr['n_clusters']}"
             f" · largest {_fr['largest']} molecules")
    mo.md(_txt)
    return


@app.cell
def _(box_info, frames_df, mol, np, universe):
    # per-frame traces of the segment, computed once per segment (one measure per panel)
    _agg = []
    for _ts in universe.trajectory:
        _f = box_info.frame(universe)
        _agg.append((_f["largest"], _f["n_ff_pairs"]))
    universe.trajectory[0]
    _agg = np.array(_agg)
    trace_t = frames_df["time_ns"].to_numpy() if frames_df is not None else np.arange(len(_agg))
    trace_panels = [("largest aggregate (molecules)", _agg[:, 0]), ("face-to-face ring pairs", _agg[:, 1])]
    if frames_df is not None and "density_g_cm3" in frames_df:
        trace_panels = [("density (g/cm³)", frames_df["density_g_cm3"].to_numpy()),
                        ("T (K)", frames_df["T_K"].to_numpy())] + trace_panels
    return trace_panels, trace_t


@app.cell
def _(frame, np, plt, trace_panels, trace_t):
    # dashed line = current frame
    _t, _panels = trace_t, trace_panels
    _fig, _axs = plt.subplots(1, len(_panels), figsize=(3.0 * len(_panels), 2.3))
    for _ax, (_lab, _y) in zip(np.atleast_1d(_axs), _panels):
        _ax.plot(_t, _y, color="#257de0", lw=1.5)
        _ax.axvline(_t[frame.value], color="#666666", lw=1, ls="--")
        _ax.set_title(_lab, fontsize=9, loc="left")
        _ax.set_xlabel("time in segment (ns)", fontsize=8)
        _ax.tick_params(labelsize=8)
        for _sp in ("top", "right"):
            _ax.spines[_sp].set_visible(False)
        _ax.grid(color="#e6e6e6", lw=0.6)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    render_still = mo.ui.run_button(label="render still")
    samples = mo.ui.number(start=8, stop=1024, step=8, value=64, label="Cycles samples")
    mo.hstack([render_still, samples], justify="start")
    return render_still, samples


@app.cell
def _(Path, canvas, engine, frame, mo, molecule, mol_dir, render_still, samples, segment):
    mo.stop(not render_still.value)
    if engine.value == "CYCLES":
        canvas.samples = samples.value
    _out = mol_dir.parent / "renders" / molecule.value
    _out.mkdir(parents=True, exist_ok=True)
    still_path = _out / f"{segment.value}_f{frame.value:04d}.png"
    canvas.snapshot(str(still_path), frame=frame.value)
    mo.vstack([mo.image(src=str(still_path)), mo.md(f"`{still_path}`")])
    return


@app.cell
def _(mo, universe):
    anim_range = mo.ui.range_slider(0, universe.trajectory.n_frames - 1, step=1,
                                    value=[0, universe.trajectory.n_frames - 1], label="frames", full_width=True)
    anim_step = mo.ui.number(start=1, stop=50, step=1, value=2, label="every n-th frame")
    anim_fps = mo.ui.number(start=1, stop=60, step=1, value=12, label="fps")
    anim_format = mo.ui.dropdown(options=["MP4", "GIF"], value="MP4", label="format")
    render_anim = mo.ui.run_button(label="render animation")
    mo.vstack([anim_range, mo.hstack([anim_step, anim_fps, anim_format, render_anim], justify="start")])
    return anim_format, anim_fps, anim_range, anim_step, render_anim


@app.cell
def _(anim_format, anim_fps, anim_range, anim_step, bpy, canvas, mo, molecule, mol_dir, render_anim, segment):
    mo.stop(not render_anim.value)
    _out = mol_dir.parent / "renders" / molecule.value
    _out.mkdir(parents=True, exist_ok=True)
    _a, _b = anim_range.value
    anim_path = _out / f"{segment.value}_f{_a:04d}-{_b:04d}_s{anim_step.value}.{anim_format.value.lower()}"
    bpy.context.scene.frame_step = int(anim_step.value)
    try:
        canvas.animation(str(anim_path), frame_start=_a, frame_end=_b, fps=anim_fps.value, format=anim_format.value)
    finally:
        bpy.context.scene.frame_step = 1
    _view = mo.video(src=str(anim_path), controls=True, loop=True) if anim_format.value == "MP4" else mo.image(src=str(anim_path))
    mo.vstack([_view, mo.md(f"`{anim_path}`")])
    return


@app.cell
def _(mo):
    save_blend = mo.ui.run_button(label="save .blend")
    save_blend
    return (save_blend,)


@app.cell
def _(bpy, mo, molecule, mol_dir, save_blend, segment):
    mo.stop(not save_blend.value)
    _out = mol_dir.parent / "blend"
    _out.mkdir(parents=True, exist_ok=True)
    blend_path = _out / f"{molecule.value}__{segment.value}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    mo.md(f"Saved `{blend_path}`. Open it in Blender 5.2 with the Molecular Nodes add-on (520.x): the trajectory "
          f"is read again from `{mol_dir}`. Colours or visibility that change per frame (aggregate, orientation, "
          "slab) are Python calculations and are not stored in the file; the colours of the saved frame stay.")
    return


if __name__ == "__main__":
    app.run()
