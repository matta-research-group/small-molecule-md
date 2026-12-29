"""E/Z stereo restraints, shared by `build` (gas-phase test) and the MD runner.

Decision (22 Dec 2026): presto strips stereo from its atom types and the fitted C=C twist can be soft, so every MD
stage restrains each E/Z double bond with a flat-bottomed dihedral restraint: zero within +-width of the reference
angle, harmonic beyond it,

    E = k * max(0, d - width)^2,   d = min(|phi - phi0|, 2 pi - |phi - phi0|)  (NaN-safe on GPUs)

with one dihedral (a, b, c, d) across each stereo double bond b=c and phi0 = 0 or pi (the side the substituents a, d
sit on in the correct isomer). Defaults: width 60 deg, k 1000 kJ/mol/rad^2 (protocol settings, may be overridden).
The force sits in its own force group so its energy can be logged separately.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

DEFAULT_WIDTH_DEG = 60.0
DEFAULT_K = 1000.0          # kJ/mol/rad^2
RESTRAINT_FORCE_GROUP = 30


def ez_dihedrals_from_conformer(rdmol) -> list[dict]:
    """One restraint per E/Z double bond, reference side taken from a conformer whose stereo has been checked."""
    from mdwf.chem import dihedral, stereo_double_bonds
    xyz = rdmol.GetConformer().GetPositions()
    out = []
    for e in stereo_double_bonds(rdmol):
        phi = dihedral(xyz, e["atoms"])
        out.append({"atoms": [int(i) for i in e["atoms"]], "phi0_deg": 0.0 if abs(phi) < 90 else 180.0,
                    "stereo": e["stereo"], "phi_conformer_deg": round(phi, 1)})
    return out


def write_restraints(path: Path, dihedrals: list[dict], width_deg: float = DEFAULT_WIDTH_DEG,
                     k: float = DEFAULT_K) -> dict:
    data = {"kind": "ez_flat_bottom_dihedral", "width_deg": width_deg, "k_kj_per_mol_rad2": k,
            "force_group": RESTRAINT_FORCE_GROUP, "dihedrals": dihedrals}
    Path(path).write_text(json.dumps(data, indent=2))
    return data


def load_restraints(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def add_ez_restraints(system, restraints: dict, n_atoms_per_molecule: int | None = None, n_molecules: int = 1,
                      width_deg: float | None = None, k: float | None = None):
    """Add one CustomTorsionForce restraining every E/Z dihedral (of every copy, for a box of identical molecules
    ordered molecule after molecule). Returns the force (or None when the molecule has no E/Z bond)."""
    import openmm
    dih = restraints["dihedrals"]
    if not dih:
        return None
    width = math.radians(restraints["width_deg"] if width_deg is None else width_deg)
    kval = restraints["k_kj_per_mol_rad2"] if k is None else k
    # periodic distance from theta0 without acos(cos(.)): its symbolic derivative is 0/0 = NaN when theta == theta0
    # exactly, which happens in single/mixed precision on GPUs (seen 22 Dec 2026: NaN after ~1e4 steps)
    f = openmm.CustomTorsionForce("k_ez*step(dd-w_ez)*(dd-w_ez)^2; dd=min(dt, 2*pi_ez-dt); dt=abs(theta-theta0)")
    f.addGlobalParameter("pi_ez", math.pi)
    f.addGlobalParameter("k_ez", kval)
    f.addGlobalParameter("w_ez", width)
    f.addPerTorsionParameter("theta0")
    n = n_atoms_per_molecule or 0
    for m in range(n_molecules):
        off = m * n
        for d in dih:
            a, b, c, e = (i + off for i in d["atoms"])
            f.addTorsion(a, b, c, e, [math.radians(d["phi0_deg"])])
    f.setForceGroup(restraints.get("force_group", RESTRAINT_FORCE_GROUP))
    system.addForce(f)
    return f


def deviations_deg(xyz: np.ndarray, restraints: dict, offset: int = 0) -> list[float]:
    """|phi - phi0| in degrees (wrapped, 0..180) for each restrained dihedral of one molecule."""
    from mdwf.chem import dihedral
    out = []
    for d in restraints["dihedrals"]:
        phi = dihedral(xyz, [i + offset for i in d["atoms"]])
        dd = abs((phi - d["phi0_deg"] + 180.0) % 360.0 - 180.0)
        out.append(dd)
    return out
