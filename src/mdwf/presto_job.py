"""Stage `presto_fit`: one presto 0.9.0 fit of one stub. Runs INSIDE presto's pixi env (not the MD env).

    pixi run --manifest-path <presto>/pyproject.toml -e default --frozen \
        python -m mdwf.presto_job --stub-sdf <run>/batch/stubs/<hash>.sdf --out <fit>/presto_out --report <fit>/fit_report.json

Settings are built with presto's own pydantic classes (so field names are validated by presto), starting from its
defaults and setting every value this workflow depends on explicitly; each one is then asserted, so a future change
of presto defaults cannot slip in silently. Charges: the Sage 2.3.0 starting force field carries <NAGLCharges>
(AshGC, openff-gnn-am1bcc-1.0.0.pt); this is checked in the output offxml.

--validate-only builds and writes workflow_settings.yaml without training (use --device cpu on a CPU node).

fit_report.json: settings summary, presto/torch versions, loss per iteration (first/last epoch, train and test),
stereo kept in every frame of every trajectory_mol0.pdb, coverage of the inter-ring torsions in the training
trajectories, offxml checks. No pass/fail thresholds on loss or coverage yet: they are set after the pilot.
Hard failures (exit 1): missing bespoke_ff.offxml, offxml does not load, wrong charge model.
E/Z: frames where a stereo C=C dihedral is past 90 deg during presto's own sampling are REPORTED (warning), not a
failure: decision 22 Dec 2026 is to keep the fit and restrain E/Z dihedrals in every MD stage instead (see build/runner).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("mdwf.presto_job")

EXPECTED = {
    "initial_force_field": "openff_unconstrained-2.3.0.offxml",
    "ml_potential": "aimnet2",
    "n_iterations": 2,
    "training_protocol": "mm_md_metadynamics_torsion_minimisation",
    "training_temperature_K": 500.0,
    "training_timestep_fs": 1.0,
    "training_n_conformers": 10,
    "training_production_ps": 100.0,
    "testing_protocol": "ml_md",
    "testing_temperature_K": 298.0,
    "max_extend_distance": -1,
    "charge_model_file": "openff-gnn-am1bcc-1.0.0.pt",
}


def build_settings(stub_sdf: Path, out: Path, device: str):
    from openmm import unit
    from presto.settings import (MLPSettings, MLMDSamplingSettings, MMMDMetadynamicsTorsionMinimisationSamplingSettings,
                                 MSMSettings, ParamSettings, WorkflowSettings)

    mlp = lambda: MLPSettings(ml_potential=EXPECTED["ml_potential"])  # noqa: E731
    param = ParamSettings(
        molecule_input_type="sdf",                 # SDF keeps our atom order (needed to map back to the full molecule)
        molecules=[str(stub_sdf)],
        initial_force_field=EXPECTED["initial_force_field"],
        msm_settings=MSMSettings(mlp_settings=mlp()),
    )
    for handler, tgs in param.type_generation_settings.items():
        tgs.max_extend_distance = EXPECTED["max_extend_distance"]   # whole-molecule types: the transfer relies on it
    train = MMMDMetadynamicsTorsionMinimisationSamplingSettings(
        mlp_settings=mlp(),
        temperature=EXPECTED["training_temperature_K"] * unit.kelvin,
        timestep=EXPECTED["training_timestep_fs"] * unit.femtoseconds,
        n_conformers=EXPECTED["training_n_conformers"],
        production_sampling_time_per_conformer=EXPECTED["training_production_ps"] * unit.picoseconds,
    )
    test = MLMDSamplingSettings(
        mlp_settings=mlp(),
        temperature=EXPECTED["testing_temperature_K"] * unit.kelvin,
        snapshot_interval=20 * unit.femtoseconds,          # presto's default test settings
        production_sampling_time_per_conformer=2 * unit.picoseconds,
    )
    settings = WorkflowSettings(
        output_dir=out,
        device_type=device,
        n_iterations=EXPECTED["n_iterations"],
        param_settings=param,
        training_sampling_settings=train,
        testing_sampling_settings=test,
    )
    return settings


def summarise_and_check(settings) -> dict:
    from openmm import unit
    tr, te, ps = settings.training_sampling_settings, settings.testing_sampling_settings, settings.param_settings
    got = {
        "initial_force_field": ps.initial_force_field,
        "ml_potential": tr.mlp_settings.ml_potential,
        "n_iterations": settings.n_iterations,
        "training_protocol": tr.sampling_protocol,
        "training_temperature_K": tr.temperature.value_in_unit(unit.kelvin),
        "training_timestep_fs": tr.timestep.value_in_unit(unit.femtoseconds),
        "training_n_conformers": tr.n_conformers,
        "training_production_ps": tr.production_sampling_time_per_conformer.value_in_unit(unit.picoseconds),
        "testing_protocol": te.sampling_protocol,
        "testing_temperature_K": te.temperature.value_in_unit(unit.kelvin),
        "max_extend_distance": sorted({t.max_extend_distance for t in ps.type_generation_settings.values()}),
        "mlp_test": te.mlp_settings.ml_potential,
        "mlp_msm": ps.msm_settings.mlp_settings.ml_potential if ps.msm_settings else None,
        "device_type": settings.device_type,
    }
    bad = [k for k, v in EXPECTED.items()
           if k in got and k != "max_extend_distance" and got[k] != v]
    if got["max_extend_distance"] != [EXPECTED["max_extend_distance"]]:
        bad.append("max_extend_distance")
    if got["mlp_test"] != EXPECTED["ml_potential"] or got["mlp_msm"] != EXPECTED["ml_potential"]:
        bad.append("ml_potential (test/msm)")
    if bad:
        raise RuntimeError(f"presto settings differ from the workflow's expectations: {bad}; got {got}")
    return got


def loss_summary(out: Path, n_iter: int) -> dict:
    cols = ["train_energy", "train_forces", "train_regularisation", "test_energy", "test_forces", "test_regularisation"]
    res = {}
    for i in range(1, n_iter + 1):
        f = out / f"training_iteration_{i}" / "metrics.txt"
        if not f.exists():
            res[f"iteration_{i}"] = "metrics.txt missing"
            continue
        a = np.loadtxt(f, ndmin=2)
        res[f"iteration_{i}"] = {"epochs": int(a.shape[0]),
                                 "first": dict(zip(cols, map(float, a[0]))),
                                 "last": dict(zip(cols, map(float, a[-1])))}
    return res


def trajectory_checks(out: Path, stub_sdf: Path, stub_json: Path | None) -> dict:
    from rdkit import Chem
    from mdwf.chem import dihedral, inter_ring_torsions, pdb_elements, read_pdb_frames, stereo_double_bonds
    ref = Chem.MolFromMolFile(str(stub_sdf), removeHs=False)
    Chem.AssignStereochemistryFrom3D(ref)
    n = ref.GetNumAtoms()
    ref_el = [a.GetSymbol() for a in ref.GetAtoms()]
    ref_xyz = ref.GetConformer().GetPositions()
    ez = stereo_double_bonds(ref)
    ref_trans = [abs(dihedral(ref_xyz, e["atoms"])) > 90 for e in ez]
    tors = inter_ring_torsions(ref)
    report = {"stereo_bonds": ez, "inter_ring_torsions": tors, "files": {}, "stereo_ok": True}
    all_train_angles = [[] for _ in tors]
    for pdb in sorted(out.glob("*/trajectory_mol0.pdb")):
        el = pdb_elements(pdb)
        if el != ref_el:
            raise RuntimeError(f"{pdb}: atoms ({len(el)}) do not match the stub SDF ({n}) in order/element")
        frames = read_pdb_frames(pdb, n)
        flips = 0
        for xyz in frames:
            for e, t in zip(ez, ref_trans):
                if (abs(dihedral(xyz, e["atoms"])) > 90) != t:
                    flips += 1
        if pdb.parent.name.startswith("training_iteration"):
            for k, t in enumerate(tors):
                all_train_angles[k] += [dihedral(xyz, t) for xyz in frames]
        report["files"][str(pdb.relative_to(out))] = {"frames": len(frames), "stereo_flips": flips}
        if flips:
            report["stereo_ok"] = False
    cov = []
    for t, ang in zip(tors, all_train_angles):
        if not ang:
            cov.append({"torsion": t, "frames": 0})
            continue
        hist, _ = np.histogram(ang, bins=36, range=(-180, 180))
        cov.append({"torsion": t, "frames": len(ang), "bins_visited_of_36": int((hist > 0).sum()),
                    "min_deg": round(float(np.min(ang)), 1), "max_deg": round(float(np.max(ang)), 1)})
    report["torsion_coverage_training"] = cov
    return report


def offxml_checks(offxml: Path) -> dict:
    import xml.etree.ElementTree as ET
    res = {"path": str(offxml), "exists": offxml.exists()}
    if not offxml.exists():
        return res
    root = ET.parse(offxml).getroot()
    nagl = root.find("NAGLCharges")
    res["nagl_model_file"] = nagl.get("model_file") if nagl is not None else None
    res["charge_model_ok"] = res["nagl_model_file"] == EXPECTED["charge_model_file"]
    counts = {}
    for h in ("Bonds", "Angles", "ProperTorsions", "ImproperTorsions"):
        el = root.find(h)
        if el is not None:
            ids = [c.get("id", "") for c in el]
            counts[h] = {"total": len(ids), "bespoke": sum("bespoke" in i for i in ids)}
    res["parameter_counts"] = counts
    try:
        from openff.toolkit import ForceField
        ForceField(str(offxml), load_plugins=True)
        res["loads_in_openff"] = True
    except Exception as exc:   # report, then fail below
        res["loads_in_openff"] = f"ERROR: {exc}"
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stub-sdf", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="presto output_dir (must not hold earlier output)")
    ap.add_argument("--report", required=True, type=Path)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--report-only", action="store_true",
                    help="no fit: write fit_report.json from an existing presto output dir (--out)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    import presto
    import torch
    from importlib.metadata import version as pkg_version
    versions = {"presto": presto.__version__, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                "openmm": pkg_version("openmm"), "openff-toolkit": pkg_version("openff-toolkit")}
    log.info("versions: %s", versions)
    if args.device == "cuda" and not torch.cuda.is_available():
        log.error("CUDA requested but torch.cuda.is_available() is False")
        return 1

    stub_sdf = args.stub_sdf.resolve()
    out = args.out.resolve()
    from rdkit import Chem
    probe = Chem.MolFromMolFile(str(stub_sdf), removeHs=False)
    if probe is None or any(a.GetNumImplicitHs() for a in probe.GetAtoms()):
        log.error("%s has implicit hydrogens (or does not parse): presto would add its own H. Re-run prepare.", stub_sdf)
        return 1
    if args.report_only:
        settings_yaml = out / "workflow_settings.yaml"
        if not settings_yaml.exists():
            log.error("report-only: %s not found", settings_yaml)
            return 1
        import re, tempfile
        from presto.settings import WorkflowSettings
        text = settings_yaml.read_text()
        fit_device = re.search(r"^device_type:\s*(\S+)", text, re.M).group(1)
        # presto refuses device_type cuda on a node without a GPU even just to load the settings: load a temporary
        # copy with the device set to the one available here; the fit's own settings file is left untouched.
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tmp:
            tmp.write(re.sub(r"^device_type:.*$", f"device_type: {args.device}", text, flags=re.M))
        settings = WorkflowSettings.from_yaml(Path(tmp.name))
        Path(tmp.name).unlink()
        got = summarise_and_check(settings)
        got["device_type"] = fit_device
        report = {"stub_sdf": str(stub_sdf), "output_dir": str(out), "versions": versions,
                  "settings": got, "report_only": True,
                  "note": "fit run earlier; wall time / GPU memory are in the Slurm accounting of that job"}
        return finish_report(report, out, stub_sdf, settings, args.report)
    if out.exists() and any(out.iterdir()):
        log.error("%s is not empty: presto refuses to reuse an output dir (use a fresh one or presto clean)", out)
        return 1
    out.mkdir(parents=True, exist_ok=True)

    settings = build_settings(stub_sdf, out, args.device)
    got = summarise_and_check(settings)
    log.info("settings verified: %s", got)
    report = {"stub_sdf": str(stub_sdf), "output_dir": str(out), "versions": versions, "settings": got}

    if args.validate_only:
        settings.to_yaml(out / "workflow_settings.yaml")
        report["validate_only"] = True
        args.report.write_text(json.dumps(report, indent=2))
        log.info("validate-only: wrote %s", out / "workflow_settings.yaml")
        return 0

    from presto.workflow import get_bespoke_force_field
    try:
        from presto.utils._suppress_output import suppress_unwanted_output
        suppress_unwanted_output()
    except Exception:  # cosmetic only
        pass
    t0 = time.time()
    get_bespoke_force_field(settings, write_settings=True)
    report["wall_s"] = round(time.time() - t0, 1)
    if torch.cuda.is_available():
        report["gpu"] = {"name": torch.cuda.get_device_name(0),
                         "max_memory_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}

    return finish_report(report, out, stub_sdf, settings, args.report)


def finish_report(report: dict, out: Path, stub_sdf: Path, settings, report_path: Path) -> int:
    offxml = out / f"training_iteration_{settings.n_iterations}" / "bespoke_ff.offxml"
    report["offxml"] = offxml_checks(offxml)
    report["loss"] = loss_summary(out, settings.n_iterations)
    report["trajectories"] = trajectory_checks(out, stub_sdf, None)
    report["plots"] = sorted(str(p.relative_to(out)) for p in (out / "plots").glob("*.png")) if (out / "plots").exists() else []
    report_path.write_text(json.dumps(report, indent=2))
    log.info("wrote %s", report_path)

    problems = []
    if not report["offxml"].get("exists"):
        problems.append("bespoke_ff.offxml missing")
    elif report["offxml"].get("loads_in_openff") is not True:
        problems.append(f"offxml does not load: {report['offxml'].get('loads_in_openff')}")
    elif not report["offxml"].get("charge_model_ok"):
        problems.append(f"unexpected charge model: {report['offxml'].get('nagl_model_file')}")
    if not report["trajectories"]["stereo_ok"]:
        twists = {k: v["stereo_flips"] for k, v in report["trajectories"]["files"].items() if v["stereo_flips"]}
        report["warnings"] = report.get("warnings", []) + [
            f"E/Z dihedral past 90 deg in presto sampling frames {twists}: MD stages restrain E/Z dihedrals"]
        report_path.write_text(json.dumps(report, indent=2))
        log.warning("E/Z dihedral past 90 deg in sampling frames %s (warning only; MD restrains E/Z)", twists)
    if problems:
        for p in problems:
            log.error(p)
        return 1
    log.info("fit OK%s", f" in {report['wall_s']:.0f} s" if "wall_s" in report else " (report only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
