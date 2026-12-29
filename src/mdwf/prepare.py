"""Stage `prepare`: preflight every molecule, truncate side chains to stubs, dedupe stubs.

    python -m mdwf.prepare --molecules <run>/batch/inputs/molecules.csv --out <run>/batch --mols-dir <run>/mols

Per molecule (mols/<ID>/prepare/):
    report.json   every check with its value and pass/fail, the cuts made, the stub
    full.json     mapped SMILES of the full molecule with explicit H (fixes atom order for every later stage)
    stub.json     mapped SMILES of this molecule's stub, its hash, stub->full atom map (ppf_parent_idx)
    OK | FAILED   OK only if every hard check passed (FAILED holds the reasons)
Per batch (batch/):
    stubs.tsv          <ID>\t<stub hash> for every molecule that passed
    stubs_unique.txt   one stub hash per line, first-appearance order (= presto_fit array index)
    stubs/<hash>.sdf   3D stub with explicit H, the input presto fits (one per unique stub)
    stubs/<hash>.json  stub SMILES, members, inter-ring torsions, stereo double bonds
    prepare_report.md  one table to review before any GPU time is spent

Hard checks (fail the molecule): parses, one fragment, net charge 0, elements covered by AIMNet2, no undefined
stereo, truncation gives one fragment and keeps the stereo. Flags (warn, molecule continues): presto risk groups
(N-H/O-H, P, sulfonamide), unusually large stub.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

from mdwf.chem import (canonical_isomeric, inter_ring_torsions, mapped_smiles, short_hash,
                       stereo_double_bonds)

log = logging.getLogger("mdwf.prepare")

AIMNET2_ELEMENTS = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As", "Se", "Br", "I"}
RISK_SMARTS = {
    "N-H/O-H (proton hopping in MLP sampling)": "[N,O;!H0]",
    "phosphorus": "[#15]",
    "sulfonamide": "S(=O)(=O)N",
}
LARGE_STUB_ATOMS = 80   # flag only: presto cost grows with stub size; threshold to be revisited after the pilot
EMBED_SEED = 0xF00D


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _undefined_stereo(mol: Chem.Mol) -> list[str]:
    out = []
    for si in Chem.FindPotentialStereo(mol):
        if si.specified == Chem.StereoSpecified.Unspecified:
            kind = "double bond" if si.type == Chem.StereoType.Bond_Double else "centre"
            out.append(f"{kind} at {'bond' if kind == 'double bond' else 'atom'} {si.centeredOn}")
    return out


def _embed_stub(stub: Chem.Mol) -> Chem.Mol:
    """3D conformer for the presto input SDF, deterministic, stereo checked against the 2D assignment."""
    m = Chem.Mol(stub)
    if any(a.GetNumImplicitHs() for a in m.GetAtoms()):
        raise RuntimeError("stub has implicit H: refusing to write an SDF presto would complete on its own")
    params = AllChem.ETKDGv3()
    params.randomSeed = EMBED_SEED
    if AllChem.EmbedMolecule(m, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(m, params) != 0:
            raise RuntimeError("ETKDG embedding of the stub failed")
    AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
    check = Chem.Mol(m)
    Chem.AssignStereochemistryFrom3D(check)
    if canonical_isomeric(check) != canonical_isomeric(stub):
        raise RuntimeError("3D stub conformer does not reproduce the input stereo")
    return m


def prepare_molecule(row: dict, mols_dir: Path, ppf) -> dict:
    mid = row["id"]
    out = mols_dir / mid / "prepare"
    out.mkdir(parents=True, exist_ok=True)
    for f in ("OK", "FAILED"):
        (out / f).unlink(missing_ok=True)
    rep: dict = {"id": mid, "smiles": row["smiles"], "checks": {}, "flags": [], "cuts": []}
    fail: list[str] = []

    def check(name, ok, value=None):
        rep["checks"][name] = {"pass": bool(ok), "value": value}
        log.info("%s: check %-22s %s %s", mid, name, "PASS" if ok else "FAIL", "" if value is None else value)
        if not ok:
            fail.append(f"{name}: {value}")
        return ok

    mol = Chem.MolFromSmiles(row["smiles"])
    if not check("parses", mol is not None, None if mol else "RDKit could not parse the SMILES"):
        return _finish(out, rep, fail)
    check("single_fragment", len(Chem.GetMolFrags(mol)) == 1, len(Chem.GetMolFrags(mol)))
    check("neutral", Chem.GetFormalCharge(mol) == 0, Chem.GetFormalCharge(mol))
    elems = sorted({a.GetSymbol() for a in mol.GetAtoms()})
    check("aimnet2_elements", set(elems) <= AIMNET2_ELEMENTS, elems)
    undefined = _undefined_stereo(mol)
    check("stereo_defined", not undefined, undefined or "all defined")
    for name, smarts in RISK_SMARTS.items():
        n = len(mol.GetSubstructMatches(Chem.MolFromSmarts(smarts)))
        if n:
            rep["flags"].append(f"presto risk: {name} x{n}")
    rep["mw"] = round(Descriptors.MolWt(mol), 2)
    rep["heavy_atoms"] = mol.GetNumHeavyAtoms()
    if fail:
        return _finish(out, rep, fail)

    full = Chem.AddHs(mol)
    rep["n_atoms"] = full.GetNumAtoms()
    rep["stereo_double_bonds_full"] = len(stereo_double_bonds(full))
    _write_json(out / "full.json", {"id": mid, "mapped_smiles": mapped_smiles(full), "n_atoms": full.GetNumAtoms()})

    # side-chain truncation (presto-polymer-frag); empty backbone set = rings + ring-linking chains are backbone
    from presto_polymer_frag.fragmentation import find_truncation_candidates
    for kept, root in sorted(find_truncation_candidates(full, set())):
        rw = Chem.RWMol(full)
        rw.RemoveBond(kept, root)
        comp = next(c for c in Chem.GetMolFrags(rw) if root in c)
        heavy = sum(1 for i in comp if full.GetAtomWithIdx(i).GetAtomicNum() > 1)
        rep["cuts"].append({"backbone_atom": kept, "root_atom": root,
                            "bond": f"{full.GetAtomWithIdx(kept).GetSymbol()}-{full.GetAtomWithIdx(root).GetSymbol()}",
                            "branch_heavy_atoms": heavy})
    stub = ppf.truncate_sidechains_to_stub(full, set())
    check("stub_single_fragment", len(Chem.GetMolFrags(stub)) == 1, len(Chem.GetMolFrags(stub)))
    # presto-polymer-frag leaves the H of each truncated root atom (and the cap H) implicit. Make every H explicit:
    # presto must fit exactly the molecule we map back from (otherwise it adds its own H, unmapped, at the end).
    base_map = ppf.stub_to_parent_atom_map(stub)   # stub idx -> full idx, for the atoms present before AddHs
    n_before = stub.GetNumAtoms()
    stub = Chem.AddHs(stub)
    stub_map = {int(k): int(v) for k, v in base_map.items()}
    for idx in range(n_before, stub.GetNumAtoms()):
        heavy = stub.GetAtomWithIdx(idx).GetNeighbors()[0].GetIdx()
        f_heavy = stub_map.get(heavy)
        if f_heavy is None:
            continue
        used = set(stub_map.values())
        partner = next((n.GetIdx() for n in full.GetAtomWithIdx(f_heavy).GetNeighbors()
                        if n.GetAtomicNum() == 1 and n.GetIdx() not in used), None)
        if partner is not None:
            stub_map[idx] = partner          # an original H of the root atom
        # else: cap H that replaced the cut bond: no partner in the full molecule (gets Sage terms in build)
    rep["stub_cap_h"] = sorted(i for i in range(stub.GetNumAtoms()) if i not in stub_map)
    check("stub_all_h_explicit", all(a.GetNumImplicitHs() == 0 for a in stub.GetAtoms()),
          f"{stub.GetNumAtoms()} atoms, {len(rep['stub_cap_h'])} cap H")
    Chem.AssignStereochemistry(stub, cleanIt=True, force=True)
    stub_undef = _undefined_stereo(stub)
    check("stub_stereo_defined", not stub_undef, stub_undef or "all defined")
    n_ez_stub = len(stereo_double_bonds(stub))
    check("stub_keeps_stereo", n_ez_stub == rep["stereo_double_bonds_full"],
          f"E/Z bonds full={rep['stereo_double_bonds_full']} stub={n_ez_stub}")
    if fail:
        return _finish(out, rep, fail)

    stub_smiles = canonical_isomeric(stub)
    h = short_hash(stub_smiles)
    rep["stub"] = {"hash": h, "smiles": stub_smiles, "n_atoms": stub.GetNumAtoms(),
                   "heavy_atoms": stub.GetNumHeavyAtoms()}
    if stub.GetNumAtoms() > LARGE_STUB_ATOMS:
        rep["flags"].append(f"large stub ({stub.GetNumAtoms()} atoms): presto fit will be slow; see pilot timing")
    _write_json(out / "stub.json", {"id": mid, "hash": h, "smiles": stub_smiles,
                                    "mapped_smiles": mapped_smiles(stub),
                                    "stub_to_full": {str(k): int(v) for k, v in stub_map.items()},
                                    "cap_h": rep["stub_cap_h"]})
    rep["_stub_mol"] = stub
    return _finish(out, rep, fail)


def _finish(out: Path, rep: dict, fail: list[str]) -> dict:
    stub = rep.pop("_stub_mol", None)
    rep["status"] = "OK" if not fail else "FAILED"
    rep["failures"] = fail
    _write_json(out / "report.json", rep)
    if fail:
        (out / "FAILED").write_text("\n".join(fail) + "\n")
        log.error("%s: FAILED: %s", rep["id"], "; ".join(fail))
    else:
        (out / "OK").write_text("ok\n")
    rep["_stub_mol"] = stub
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--molecules", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="<run>/batch")
    ap.add_argument("--mols-dir", required=True, type=Path, help="<run>/mols")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    import presto_polymer_frag as ppf
    from importlib.metadata import PackageNotFoundError, version as pkg_version
    try:
        ppf_version = pkg_version("presto-polymer-frag")
    except PackageNotFoundError:
        ppf_version = "unknown (not installed as a package)"
    log.info("presto-polymer-frag %s from %s, RDKit %s", ppf_version, Path(ppf.__file__).parent, Chem.rdBase.rdkitVersion)

    rows = list(csv.DictReader(open(args.molecules, newline="")))
    if not rows or not {"id", "smiles"} <= set(rows[0]):
        log.error("molecules csv needs columns id,smiles")
        return 2
    (args.out / "stubs").mkdir(parents=True, exist_ok=True)

    reports = [prepare_molecule(r, args.mols_dir, ppf) for r in rows]

    # dedupe stubs (first-appearance order, stable when rows are appended)
    unique: dict[str, dict] = {}
    tsv = []
    for rep in reports:
        if rep["status"] != "OK":
            continue
        h = rep["stub"]["hash"]
        tsv.append(f"{rep['id']}\t{h}")
        if h not in unique:
            stub = rep["_stub_mol"]
            sdf = args.out / "stubs" / f"{h}.sdf"
            m3d = _embed_stub(stub)
            m3d.SetProp("_Name", f"stub_{h}")
            w = Chem.SDWriter(str(sdf))
            w.write(m3d)
            w.close()
            unique[h] = {"hash": h, "smiles": rep["stub"]["smiles"], "n_atoms": stub.GetNumAtoms(),
                         "members": [], "sdf": sdf.name,
                         "inter_ring_torsions": inter_ring_torsions(m3d),
                         "stereo_double_bonds": stereo_double_bonds(m3d)}
            log.info("stub %s: %d atoms, %d inter-ring torsions, %d E/Z bonds", h, stub.GetNumAtoms(),
                     len(unique[h]["inter_ring_torsions"]), len(unique[h]["stereo_double_bonds"]))
        unique[h]["members"].append(rep["id"])
    for h, info in unique.items():
        _write_json(args.out / "stubs" / f"{h}.json", info)
    (args.out / "stubs.tsv").write_text("\n".join(tsv) + ("\n" if tsv else ""))
    (args.out / "stubs_unique.txt").write_text("\n".join(unique) + ("\n" if unique else ""))

    # human-readable review table
    lines = ["# prepare report", "",
             f"{sum(r['status'] == 'OK' for r in reports)}/{len(reports)} molecules passed; {len(unique)} unique stub(s).", "",
             "| id | status | MW | atoms | cuts (bond: branch heavy atoms) | stub | flags / failures |",
             "|---|---|---|---|---|---|---|"]
    for r in reports:
        cuts = ", ".join(f"{c['bond']}:{c['branch_heavy_atoms']}" for c in r.get("cuts", []))
        stub = r.get("stub", {}).get("hash", "-")
        notes = "; ".join(r["failures"] + r["flags"]) or "-"
        lines.append(f"| {r['id']} | {r['status']} | {r.get('mw', '-')} | {r.get('n_atoms', '-')} | {cuts or '-'} | {stub} | {notes} |")
    lines += ["", "## stubs", ""]
    for h, info in unique.items():
        lines.append(f"- `{h}` ({info['n_atoms']} atoms, members: {', '.join(info['members'])}): `{info['smiles']}`")
    (args.out / "prepare_report.md").write_text("\n".join(lines) + "\n")

    n_ok = sum(r["status"] == "OK" for r in reports)
    log.info("%d/%d molecules passed, %d unique stubs", n_ok, len(reports), len(unique))
    if n_ok == 0:
        log.error("no molecule passed prepare")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
