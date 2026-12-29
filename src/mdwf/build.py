"""Stage `build`: transfer the presto fit of a molecule's stub onto the full molecule, verify, test.

    python -m mdwf.build --id <ID> --fit-dir <run>/presto/<stub> --out <run>/mols/<ID>/build [--smiles-csv ...]

Inputs: mols/<ID>/prepare/{full.json, stub.json} (atom order), <fit>/{stub.sdf, bespoke_ff.offxml,
workflow_settings.yaml}. Transfer and verification are presto-polymer-frag's `transfer_bespoke_parameters` /
`verify_transfer` (pinned commit fe4ad6f).

Outputs (out/): <ID>.offxml, <ID>.sdf (one conformer, AshGC charges), <ID>.json (mapped SMILES, charges),
restraints.json (E/Z flat-bottom dihedral restraints), <ID>_coverage.json (every check).

Fails (exit 1) on: stub map differs from prepare's; verify_transfer failures (missing / wrong-value transferred terms,
spill-over onto side chains, library charges); negative control (raw bespoke_ff matching a core-only term of the full
molecule); charges not neutral or wrong NAGL model; OpenMM system charges differ from AshGC; conformer stereo wrong;
NaN or any E/Z excursion past 90 deg in the RESTRAINED gas-phase test at T_hot, or NaN in the unrestrained one.
The unrestrained test is reported only (largest twist, lasting flips).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

log = logging.getLogger("mdwf.build")

ASHGC = "openff-gnn-am1bcc-1.0.0.pt"
GAS_T_K = 650.0          # = anneal T_hot default: the hottest stage the force field must survive
GAS_PS = 100.0
REPORT_EVERY = 500       # steps (0.5 ps at 1 fs)
LASTING_FRAMES = 20      # >= 10 ps beyond 90 deg counts as a lasting E/Z flip


def gas_md(ff_path: Path, mol, restraints: dict, apply_restraints: bool, seed: int, threads: int):
    """Single molecule, no cutoff, 1 fs LangevinMiddle at GAS_T_K for GAS_PS on the CPU platform.
    The E/Z dihedrals are always measured; the restraint force is added only if apply_restraints."""
    import openmm
    from openff.interchange import Interchange
    from openff.toolkit import ForceField
    from openmm import unit as u
    from mdwf.restraints import add_ez_restraints, deviations_deg

    inter = Interchange.from_smirnoff(force_field=ForceField(str(ff_path), load_plugins=True),
                                      topology=mol.to_topology())
    system = inter.to_openmm_system() if hasattr(inter, "to_openmm_system") else inter.to_openmm()
    nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    q_sys = np.array([nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge) for i in range(mol.n_atoms)])
    q_mol = np.array([q.m_as("elementary_charge") for q in mol.partial_charges])
    dq = float(np.max(np.abs(q_sys - q_mol)))
    if apply_restraints:
        add_ez_restraints(system, restraints)
    integ = openmm.LangevinMiddleIntegrator(GAS_T_K * u.kelvin, 1.0 / u.picosecond, 1.0 * u.femtosecond)
    integ.setRandomNumberSeed(seed)
    plat = openmm.Platform.getPlatformByName("CPU")
    ctx = openmm.Context(system, integ, plat, {"Threads": str(threads)})
    ctx.setPositions(mol.conformers[0].m_as("nanometer"))
    openmm.LocalEnergyMinimizer.minimize(ctx, 10.0, 2000)
    ctx.setVelocitiesToTemperature(GAS_T_K * u.kelvin, seed)
    n_chunks = int(GAS_PS * 1000 / REPORT_EVERY)
    devs, nan_at, t0 = [], None, time.time()
    for i in range(n_chunks):
        integ.step(REPORT_EVERY)
        st = ctx.getState(getPositions=True, getEnergy=True)
        e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        if not math.isfinite(e):
            nan_at = (i + 1) * REPORT_EVERY
            break
        xyz = st.getPositions(asNumpy=True).value_in_unit(u.angstrom)
        devs.append(deviations_deg(xyz, restraints))
    wall = time.time() - t0
    res = {"restrained": apply_restraints, "T_K": GAS_T_K, "ps": GAS_PS, "frames": len(devs),
           "nan_at_step": nan_at, "max_abs_dq_system_vs_ashgc": dq,
           "ns_per_day": round(len(devs) * REPORT_EVERY * 1e-6 / max(wall, 1e-9) * 86400, 1)}
    return res, devs


def summarise_twists(devs: list[list[float]]) -> dict:
    if not devs or not devs[0]:
        return {"n_ez": 0}
    a = np.array(devs)                     # frames x bonds, deviation from phi0 in degrees
    beyond = a > 90.0
    longest = []
    for j in range(a.shape[1]):
        run = best = 0
        for b in beyond[:, j]:
            run = run + 1 if b else 0
            best = max(best, run)
        longest.append(best)
    return {"n_ez": int(a.shape[1]), "max_dev_deg": [round(float(x), 1) for x in a.max(axis=0)],
            "median_dev_deg": [round(float(x), 1) for x in np.median(a, axis=0)],
            "frames_beyond_90": [int(x) for x in beyond.sum(axis=0)],
            "longest_run_beyond_90_frames": longest,
            "lasting_flips": int(sum(lr >= LASTING_FRAMES for lr in longest))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--fit-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--smiles-csv", type=Path, help="unused (atom order comes from prepare/full.json)")
    ap.add_argument("--restraint-width-deg", type=float, default=None)
    ap.add_argument("--restraint-k", type=float, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    import yaml
    from openff.toolkit import ForceField, Molecule
    from rdkit import Chem
    from presto_polymer_frag.transfer import transfer_bespoke_parameters, verify_transfer
    from importlib.metadata import version as pkg_version
    from mdwf.chem import canonical_isomeric
    from mdwf.restraints import DEFAULT_K, DEFAULT_WIDTH_DEG, ez_dihedrals_from_conformer, write_restraints

    mid, out, fit_dir = args.id, args.out.resolve(), args.fit_dir.resolve()
    prep = out.parent / "prepare"
    out.mkdir(parents=True, exist_ok=True)
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))
    failures: list[str] = []
    cov: dict = {"id": mid, "fit_dir": str(fit_dir),
                 "versions": {p: pkg_version(p) for p in ("openff-toolkit", "openff-interchange", "openmm",
                                                          "presto-polymer-frag", "openff-nagl")}}

    def fail(msg):
        failures.append(msg)
        log.error(msg)

    full_info = json.loads((prep / "full.json").read_text())
    stub_info = json.loads((prep / "stub.json").read_text())
    full = Molecule.from_mapped_smiles(full_info["mapped_smiles"], allow_undefined_stereo=False)
    fit = Molecule.from_file(str(fit_dir / "stub.sdf"), allow_undefined_stereo=True)
    bespoke = fit_dir / "bespoke_ff.offxml"
    base = yaml.safe_load((fit_dir / "workflow_settings.yaml").read_text())["param_settings"]["initial_force_field"]
    log.info("%s: full %d atoms, fit %d atoms, base %s", mid, full.n_atoms, fit.n_atoms, base)
    cov["base_ff"] = base

    # 1-2. transfer (presto-polymer-frag re-truncates `full` itself and maps `fit` by isomorphism)
    t0 = time.time()
    result = transfer_bespoke_parameters(full, fit, str(bespoke), base, include_junction=True, charge_model=ASHGC)
    log.info("transfer: %d terms in %.0f s, skipped %s", len(result.terms), time.time() - t0, result.skipped)
    prep_map = {int(k): int(v) for k, v in stub_info["stub_to_full"].items()}
    mism = {k: (v, prep_map.get(k)) for k, v in result.maps.stub_to_full.items() if prep_map.get(k) != v}
    cov["stub_map_check"] = {"ppf_map_size": len(result.maps.stub_to_full), "mismatches": len(mism)}
    if mism:
        fail(f"stub->full map from transfer differs from prepare's at {len(mism)} atoms: {list(mism.items())[:5]}")

    # 3. write, reload, verify the written file
    ff_path = out / f"{mid}.offxml"
    result.force_field.to_file(str(ff_path))
    reloaded = dataclasses.replace(result, force_field=ForceField(str(ff_path), load_plugins=True))
    ver = verify_transfer(reloaded, str(bespoke))
    cov["verify_transfer"] = ver
    for f in ver["failures"]:
        fail(f"verify_transfer: {f}")
    nc = ver.get("negative_control", {})
    if nc.get("core_only_bespoke_matches_on_full", 1) != 0:
        fail(f"negative control: raw bespoke_ff matches {nc.get('core_only_bespoke_matches_on_full')} core-only terms")
    nagl = ET.parse(ff_path).getroot().find("NAGLCharges")
    q = np.array([c.m_as("elementary_charge") for c in result.molecule.partial_charges])
    cov["charges"] = {"model_in_offxml": nagl.get("model_file") if nagl is not None else None,
                      "sum": float(q.sum()), "min": float(q.min()), "max": float(q.max())}
    if cov["charges"]["model_in_offxml"] != ASHGC:
        fail(f"offxml NAGL model is {cov['charges']['model_in_offxml']}, expected {ASHGC}")
    if abs(q.sum()) > 1e-4:
        fail(f"charges sum to {q.sum():.6f}, expected 0")

    # 4. conformer with checked stereo, charges carried; restraints from it
    mol = result.molecule
    mol.generate_conformers(n_conformers=1)
    rd = mol.to_rdkit()
    chk = Chem.Mol(rd)
    Chem.AssignStereochemistryFrom3D(chk)
    ref = Chem.MolFromSmiles(Chem.MolToSmiles(Chem.RemoveHs(full.to_rdkit())))
    cov["conformer_stereo_ok"] = canonical_isomeric(chk) == canonical_isomeric(ref)
    if not cov["conformer_stereo_ok"]:
        fail("generated conformer does not reproduce the input stereo")
    mol.to_file(str(out / f"{mid}.sdf"), file_format="SDF")
    (out / f"{mid}.json").write_text(json.dumps({"id": mid, "mapped_smiles": mol.to_smiles(mapped=True),
                                                 "n_atoms": mol.n_atoms, "partial_charges_e": [float(x) for x in q],
                                                 "charge_model": ASHGC}, indent=2))
    rest = write_restraints(out / "restraints.json", ez_dihedrals_from_conformer(rd),
                            args.restraint_width_deg or DEFAULT_WIDTH_DEG, args.restraint_k or DEFAULT_K)
    cov["restraints"] = {"n": len(rest["dihedrals"]), "width_deg": rest["width_deg"], "k": rest["k_kj_per_mol_rad2"]}
    log.info("%d E/Z restraints (width %.0f deg, k %.0f)", len(rest["dihedrals"]), rest["width_deg"],
             rest["k_kj_per_mol_rad2"])

    # 5. gas-phase tests at T_hot, with and without the restraint
    for label, apply in (("restrained", True), ("unrestrained", False)):
        res, devs = gas_md(ff_path, mol, rest, apply, args.seed, threads)
        res["twists"] = summarise_twists(devs)
        cov[f"gas_{label}"] = res
        log.info("gas %s: %s", label, {k: v for k, v in res.items() if k != "twists"})
        if res["nan_at_step"] is not None:
            fail(f"gas-phase {label} MD: NaN energy at step {res['nan_at_step']}")
        if res["max_abs_dq_system_vs_ashgc"] > 1e-6:
            fail(f"OpenMM system charges differ from AshGC by {res['max_abs_dq_system_vs_ashgc']:.2e} e")
    tw = cov["gas_restrained"]["twists"]
    if tw and any(n > 0 for n in tw["frames_beyond_90"]):
        fail(f"E/Z dihedral past 90 deg in the restrained gas-phase test: {tw['frames_beyond_90']}")

    cov["failures"] = failures
    cov["ok"] = not failures
    (out / f"{mid}_coverage.json").write_text(json.dumps(cov, indent=2, default=str))
    log.info("%s: %s", mid, "build OK" if not failures else f"{len(failures)} failure(s)")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
