"""Stage `pack`: lowest-energy conformer -> dilute cubic box (packmol) -> OpenMM system.xml, all checked.

    python -m mdwf.pack --id <ID> --build-dir <run>/mols/<ID>/build --config <run>/batch/inputs/pack.yaml --out <...>/pack

1. Conformer: ETKDG ensemble (seeded), each minimised in vacuum with <ID>.offxml plus the E/Z restraint; keep the
   lowest force-field energy (restraint energy excluded) whose E/Z is intact. Used for every copy.
2. Box-size check: the cube at expected_final_density must exceed the conformer's longest dimension + the vdW
   cutoff; otherwise N is raised for this molecule only (logged).
3. Pack with OpenFF pack_box from the Molecule (atom order cannot drift), UNIT_CUBE, explicit box edge from N, MW
   and pack_density (pack_box's target_density would scale the box up by 1.1). packmol output captured to packmol.log.
4. Interchange with <ID>.offxml -> system.xml (no barostat, no restraints: the runner adds them).
5. Checks (exit 1 on failure): packmol Success!, PBC packing used, min intermolecular distance >= 0.9 x tolerance,
   density within 1 % of target, n_atoms = N x molecule, system charges = AshGC for every copy, finite energy and
   forces after a whole-box minimisation (with E/Z restraints), E/Z of every copy intact.
Outputs: packed.pdb, system.xml, topology.json, conformer.sdf, packmol_input.txt, packmol.log, box_meta.yaml.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("mdwf.pack")
AVOGADRO = 6.02214076e23
DEFAULTS = {"n_molecules": 100, "pack_density": 0.1, "expected_final_density": 1.1, "tolerance_angstrom": 2.0,
            "n_conformers": 20, "conformer_seed": 2026, "minimise_max_iterations": 2000}


def edge_nm(n: int, mw: float, density_g_cm3: float) -> float:
    """Cube edge (nm) holding n molecules of molar mass mw (g/mol) at the given density."""
    vol_cm3 = n * mw / (AVOGADRO * density_g_cm3)
    return (vol_cm3 * 1e21) ** (1.0 / 3.0)


def gas_system(ff, mol):
    from openff.interchange import Interchange
    inter = Interchange.from_smirnoff(force_field=ff, topology=mol.to_topology())
    return inter.to_openmm_system()


def pick_conformer(mol, ff, restraints, n_conf: int, seed: int, threads: int):
    import openmm
    from openmm import unit as u
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from mdwf.restraints import RESTRAINT_FORCE_GROUP, add_ez_restraints, deviations_deg

    rd = mol.to_rdkit()
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = threads
    cids = list(AllChem.EmbedMultipleConfs(rd, numConfs=n_conf, params=params))
    embed = {"default": len(cids)}
    if len(cids) < n_conf:
        # large flexible molecules (e.g. 225-atom glycol dimers) often fail the default embedding:
        # retry from random coordinates with more iterations (what OpenFF's generate_conformers does), same seed
        params.useRandomCoords = True
        params.maxIterations = 2000
        rd.RemoveAllConformers()
        cids = list(AllChem.EmbedMultipleConfs(rd, numConfs=n_conf, params=params))
        embed["random_coords"] = len(cids)
    if not cids:
        raise RuntimeError(f"ETKDG produced no conformer ({embed})")
    system = gas_system(ff, mol)
    add_ez_restraints(system, restraints)
    for i, f in enumerate(system.getForces()):
        if f.getForceGroup() != RESTRAINT_FORCE_GROUP:
            f.setForceGroup(0)
    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("CPU"),
                         {"Threads": str(threads)})
    results = []
    for cid in cids:
        ctx.setPositions(rd.GetConformer(cid).GetPositions() / 10.0)   # A -> nm
        openmm.LocalEnergyMinimizer.minimize(ctx, 1.0, 5000)
        st = ctx.getState(getPositions=True, getEnergy=True, groups={0})
        e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        xyz = st.getPositions(asNumpy=True).value_in_unit(u.angstrom)
        dev = deviations_deg(xyz, restraints)
        results.append({"conf": cid, "energy_kj_mol": e, "ez_ok": all(d < 90 for d in dev), "xyz": xyz})
    ok = [r for r in results if r["ez_ok"] and math.isfinite(r["energy_kj_mol"])]
    if not ok:
        raise RuntimeError("no conformer kept its E/Z stereo after minimisation")
    best = min(ok, key=lambda r: r["energy_kj_mol"])
    energies = sorted(r["energy_kj_mol"] for r in ok)
    return best, {"n_embedded": len(cids), "embedding": embed, "n_ok": len(ok), "best_energy_kj_mol": round(best["energy_kj_mol"], 2),
                  "energy_spread_kj_mol": round(energies[-1] - energies[0], 2)}


def longest_dimension_nm(xyz_angstrom: np.ndarray) -> float:
    d = xyz_angstrom[:, None, :] - xyz_angstrom[None, :, :]
    return float(np.sqrt((d ** 2).sum(-1)).max()) / 10.0


def min_intermolecular_distance(pos_nm: np.ndarray, box_nm: float, n_per_mol: int, cutoff_nm: float):
    """Smallest distance between atoms of different molecules under PBC (cubic box), searched up to cutoff_nm."""
    from scipy.spatial import cKDTree
    p = np.mod(pos_nm, box_nm)
    tree = cKDTree(p, boxsize=box_nm)
    pairs = tree.query_pairs(r=cutoff_nm, output_type="ndarray")
    if len(pairs) == 0:
        return None, 0
    inter = pairs[(pairs[:, 0] // n_per_mol) != (pairs[:, 1] // n_per_mol)]
    if len(inter) == 0:
        return None, 0
    d = p[inter[:, 0]] - p[inter[:, 1]]
    d -= box_nm * np.round(d / box_nm)
    dist = np.sqrt((d ** 2).sum(1))
    return float(dist.min()), int(len(inter))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--build-dir", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    import yaml
    import openmm
    from openmm import app, unit as u
    from openff.toolkit import ForceField, Molecule
    from openff.units import Quantity
    from openff.interchange import Interchange
    from openff.interchange.components import _packmol as pm
    from importlib.metadata import version as pkg_version
    from mdwf.restraints import add_ez_restraints, deviations_deg, load_restraints

    cfg = {**DEFAULTS, **(yaml.safe_load(args.config.read_text()) or {})}
    mid, bdir, out = args.id, args.build_dir.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    failures: list[str] = []
    meta: dict = {"id": mid, "config": cfg}

    def fail(msg):
        failures.append(msg)
        log.error(msg)

    info = json.loads((bdir / f"{mid}.json").read_text())
    mol = Molecule.from_file(str(bdir / f"{mid}.sdf"), allow_undefined_stereo=False)
    if mol.to_smiles(mapped=True) != info["mapped_smiles"]:
        raise RuntimeError(f"{mid}.sdf atom order differs from {mid}.json")
    ff_path = bdir / f"{mid}.offxml"
    ff = ForceField(str(ff_path), load_plugins=True)
    restraints = load_restraints(bdir / "restraints.json")
    q_ref = np.array(info["partial_charges_e"])
    mw = float(sum(a.mass.m_as("dalton") for a in mol.atoms))
    rc_nm = ff.get_parameter_handler("vdW").cutoff.m_as("nanometer")
    meta.update({"n_atoms_per_molecule": mol.n_atoms, "mw_g_mol": round(mw, 3), "vdw_cutoff_nm": rc_nm})

    # 1. conformer
    t0 = time.time()
    best, cinfo = pick_conformer(mol, ff, restraints, cfg["n_conformers"], cfg["conformer_seed"], threads)
    mol._conformers = None
    mol.add_conformer(Quantity(best["xyz"], "angstrom"))
    mol.to_file(str(out / "conformer.sdf"), file_format="SDF")
    L = longest_dimension_nm(best["xyz"])
    cinfo.update({"longest_dimension_nm": round(L, 3), "wall_s": round(time.time() - t0, 1)})
    meta["conformer"] = cinfo
    log.info("conformer: %s", cinfo)

    # 2. box-size check (N raised for this molecule only if needed)
    n = int(cfg["n_molecules"])
    need = L + rc_nm
    if edge_nm(n, mw, cfg["expected_final_density"]) < need:
        n_new = math.ceil(need ** 3 * 1e-21 * AVOGADRO * cfg["expected_final_density"] / mw)
        log.warning("box at %.2f g/cm3 (%.2f nm) < longest dimension + cutoff (%.2f nm): N %d -> %d",
                    cfg["expected_final_density"], edge_nm(n, mw, cfg["expected_final_density"]), need, n, n_new)
        meta["n_raised_from"] = n
        n = n_new
    edge_final = edge_nm(n, mw, cfg["expected_final_density"])
    edge_pack = edge_nm(n, mw, cfg["pack_density"])
    meta.update({"n_molecules": n, "box_edge_pack_nm": round(edge_pack, 4),
                 "box_edge_at_expected_final_density_nm": round(edge_final, 3),
                 "box_check": {"needed_nm": round(need, 3), "ok": edge_final >= need}})

    # 3. pack (capture packmol's stdout, which pack_box does not keep)
    work = out / "packmol_work"
    if work.exists():
        shutil.rmtree(work)
    real_check_output = subprocess.check_output

    def logged_check_output(*a, **kw):
        res = real_check_output(*a, **kw)
        (out / "packmol.log").write_bytes(res)
        return res

    pm.subprocess.check_output = logged_check_output
    packmol_path = shutil.which("packmol")
    try:
        t0 = time.time()
        top = pm.pack_box(molecules=[mol], number_of_copies=[n],
                          tolerance=Quantity(cfg["tolerance_angstrom"], "angstrom"),
                          box_vectors=Quantity(pm.UNIT_CUBE * edge_pack, "nanometer"),
                          box_shape=pm.UNIT_CUBE, working_directory=str(work), retain_working_files=True)
        meta["packmol_wall_s"] = round(time.time() - t0, 1)
    finally:
        pm.subprocess.check_output = real_check_output
    inp = next((p for p in work.iterdir() if p.is_file() and "output packmol_output.pdb" in p.read_text(errors="ignore")
                and p.suffix != ".pdb"), None)
    if inp is None:
        fail("packmol input file not found in the working directory")
    else:
        shutil.copy(inp, out / "packmol_input.txt")
        text = inp.read_text()
        meta["packmol"] = {"path": packmol_path, "pbc": "pbc " in text,
                           "seed": next((l.split()[1] for l in text.splitlines() if l.startswith("seed")),
                                        "packmol default (1234567)")}
        if not meta["packmol"]["pbc"]:
            fail("packmol did not use PBC packing (no 'pbc' line): check the packmol version (needs >= 20.15)")
    plog = (out / "packmol.log").read_text(errors="ignore") if (out / "packmol.log").exists() else ""
    if "Success!" not in plog:
        fail("packmol.log does not report Success!")
    vline = next((l for l in plog.splitlines() if "Version" in l), "")
    meta.setdefault("packmol", {})["version_line"] = vline.strip()

    pos = top.get_positions().m_as("nanometer")
    if top.n_atoms != n * mol.n_atoms:
        fail(f"topology has {top.n_atoms} atoms, expected {n} x {mol.n_atoms}")
    dmin, n_close = min_intermolecular_distance(pos, edge_pack, mol.n_atoms, 0.5)
    meta["min_intermolecular_distance_nm"] = None if dmin is None else round(dmin, 4)
    if dmin is not None and dmin < 0.9 * cfg["tolerance_angstrom"] / 10.0:
        fail(f"min intermolecular distance {dmin:.3f} nm < 0.9 x tolerance")
    mass_g = n * mw / AVOGADRO
    density = mass_g / (edge_pack ** 3 * 1e-21)
    meta["density_packed_g_cm3"] = round(density, 5)
    if abs(density - cfg["pack_density"]) / cfg["pack_density"] > 0.01:
        fail(f"packed density {density:.4f} differs from target {cfg['pack_density']} by > 1 %")

    # 4. system.xml
    t0 = time.time()
    inter = Interchange.from_smirnoff(force_field=ff, topology=top)
    system = inter.to_openmm_system()
    meta["interchange_wall_s"] = round(time.time() - t0, 1)
    nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    q_sys = np.array([nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge) for i in range(top.n_atoms)])
    dq = float(np.max(np.abs(q_sys - np.tile(q_ref, n))))
    meta["nonbonded"] = {"method": nb.getNonbondedMethod(), "cutoff_nm": nb.getCutoffDistance().value_in_unit(u.nanometer),
                         "switching": nb.getUseSwitchingFunction(),
                         "switch_nm": nb.getSwitchingDistance().value_in_unit(u.nanometer),
                         "dispersion_correction": nb.getUseDispersionCorrection(),
                         "max_abs_dq_vs_ashgc": dq, "n_forces": system.getNumForces()}
    if dq > 1e-6:
        fail(f"system charges differ from AshGC by {dq:.2e} e")
    (out / "system.xml").write_text(openmm.XmlSerializer.serialize(system))
    omm_top = inter.to_openmm_topology()
    with open(out / "packed.pdb", "w") as fh:
        app.PDBFile.writeFile(omm_top, pos * 10.0 * u.angstrom, fh, keepIds=False)
    (out / "topology.json").write_text(top.to_json())

    # 5. whole-box minimisation (with E/Z restraints for every copy) on a copy of the system
    sys_min = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))
    add_ez_restraints(sys_min, restraints, n_atoms_per_molecule=mol.n_atoms, n_molecules=n)
    ctx = openmm.Context(sys_min, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("CPU"),
                         {"Threads": str(threads)})
    ctx.setPeriodicBoxVectors(*[openmm.Vec3(*row) for row in np.eye(3) * edge_pack])
    ctx.setPositions(pos)
    t0 = time.time()
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    openmm.LocalEnergyMinimizer.minimize(ctx, 10.0, int(cfg["minimise_max_iterations"]))
    st = ctx.getState(getEnergy=True, getForces=True, getPositions=True)
    e1 = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    fmax = float(np.abs(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)).max())
    xyz = st.getPositions(asNumpy=True).value_in_unit(u.angstrom)
    worst = max(max(deviations_deg(xyz, restraints, offset=k * mol.n_atoms)) for k in range(n)) if restraints["dihedrals"] else 0.0
    meta["minimisation"] = {"energy_before_kj_mol": round(e0, 1), "energy_after_kj_mol": round(e1, 1),
                            "max_force_kj_mol_nm": round(fmax, 1), "wall_s": round(time.time() - t0, 1),
                            "worst_ez_deviation_deg": round(worst, 1)}
    log.info("minimisation: %s", meta["minimisation"])
    if not (math.isfinite(e1) and math.isfinite(fmax)):
        fail("non-finite energy or forces after minimisation")
    if worst >= 90:
        fail(f"an E/Z dihedral is {worst:.0f} deg from its reference after minimisation")

    meta["versions"] = {p: pkg_version(p) for p in ("openff-toolkit", "openff-interchange", "openmm", "rdkit")}
    meta["failures"] = failures
    meta["ok"] = not failures
    (out / "box_meta.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(meta, default=str)), sort_keys=False))
    log.info("%s: %s (N=%d, box %.2f nm, %d atoms)", mid, "pack OK" if not failures else f"{len(failures)} failure(s)",
             n, edge_pack, top.n_atoms)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
