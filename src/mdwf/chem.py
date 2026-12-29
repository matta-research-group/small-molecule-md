"""Small RDKit helpers shared by the stages. RDKit only (works in the MD env and in presto's pixi env)."""

from __future__ import annotations

import hashlib

import numpy as np
from rdkit import Chem


def mapped_smiles(mol: Chem.Mol) -> str:
    """SMILES with every atom (H included) carrying map number index+1.

    Keeps atom order and stereo without needing a conformer (same convention as OpenFF's
    Molecule.to_smiles(mapped=True)), so later stages can rebuild the exact same atom order.
    """
    m = Chem.Mol(mol)
    for a in m.GetAtoms():
        a.SetAtomMapNum(a.GetIdx() + 1)
    return Chem.MolToSmiles(m, allHsExplicit=True)


def from_mapped_smiles(smi: str) -> Chem.Mol:
    """Inverse of mapped_smiles: atoms reordered so that index == map number - 1, map numbers cleared."""
    params = Chem.SmilesParserParams()
    params.removeHs = False
    m = Chem.MolFromSmiles(smi, params)
    if m is None:
        raise ValueError(f"cannot parse mapped SMILES: {smi[:80]}...")
    order = sorted(range(m.GetNumAtoms()), key=lambda i: m.GetAtomWithIdx(i).GetAtomMapNum())
    if [m.GetAtomWithIdx(i).GetAtomMapNum() for i in order] != list(range(1, m.GetNumAtoms() + 1)):
        raise ValueError("mapped SMILES does not number every atom 1..N")
    m = Chem.RenumberAtoms(m, order)
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    return m


def canonical_isomeric(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)


def short_hash(text: str, n: int = 10) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:n]


def stereo_double_bonds(mol: Chem.Mol) -> list[dict]:
    """Every double bond with defined E/Z, as (a, b, c, d) atom indices with b=c the double bond and
    a, d one heavy-atom (else any) neighbour on each side. Used to check stereo in trajectories."""
    out = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE or bond.GetStereo() == Chem.BondStereo.STEREONONE:
            continue
        b, c = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()

        def pick(center, other):
            nbrs = [n.GetIdx() for n in mol.GetAtomWithIdx(center).GetNeighbors() if n.GetIdx() != other]
            nbrs.sort(key=lambda i: (mol.GetAtomWithIdx(i).GetAtomicNum() <= 1, i))
            return nbrs[0] if nbrs else None

        a, d = pick(b, c), pick(c, b)
        if a is not None and d is not None:
            out.append({"atoms": [a, b, c, d], "stereo": str(bond.GetStereo()).replace("STEREO", "")})
    return out


def dihedral(p: np.ndarray, idx: list[int]) -> float:
    """Dihedral angle in degrees for 4 atom indices of coordinates p (N x 3)."""
    b0 = p[idx[0]] - p[idx[1]]
    b1 = p[idx[2]] - p[idx[1]]
    b2 = p[idx[3]] - p[idx[2]]
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.degrees(np.arctan2(y, x)))


def inter_ring_torsions(mol: Chem.Mol) -> list[list[int]]:
    """Rotatable single bonds joining two ring atoms that are not in the same ring (e.g. aryl-aryl).
    Returned as dihedrals (a, b, c, d) with heavy-atom neighbours where possible."""
    ri = mol.GetRingInfo()
    out = []
    for bond in mol.GetBonds():
        if bond.GetBondType() not in (Chem.BondType.SINGLE,) or bond.IsInRing():
            continue
        b, c = bond.GetBeginAtom(), bond.GetEndAtom()
        if not (b.IsInRing() and c.IsInRing()):
            continue
        if any(b.GetIdx() in r and c.GetIdx() in r for r in ri.AtomRings()):
            continue
        a = sorted((n.GetIdx() for n in b.GetNeighbors() if n.GetIdx() != c.GetIdx() and n.GetAtomicNum() > 1))
        d = sorted((n.GetIdx() for n in c.GetNeighbors() if n.GetIdx() != b.GetIdx() and n.GetAtomicNum() > 1))
        if a and d:
            out.append([a[0], b.GetIdx(), c.GetIdx(), d[0]])
    return out


def read_pdb_frames(path, n_atoms: int | None = None) -> list[np.ndarray]:
    """Coordinates (Angstrom) of every frame of a multi-frame PDB written by OpenMM.
    Frames are MODEL...ENDMDL blocks; without MODEL records, consecutive blocks of n_atoms atoms.
    Every frame must have the same atom count (and equal n_atoms if given)."""
    frames, coords, has_model = [], [], False
    with open(path) as fh:
        for line in fh:
            if line.startswith("MODEL"):
                has_model, coords = True, []
            elif line.startswith(("ATOM", "HETATM")):
                coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
                if not has_model and n_atoms and len(coords) == n_atoms:
                    frames.append(np.array(coords)); coords = []
            elif line.startswith("ENDMDL") and has_model:
                frames.append(np.array(coords)); coords = []
    if coords and not has_model:
        raise ValueError(f"{path}: trailing {len(coords)} atoms do not form a full frame")
    sizes = {len(f) for f in frames}
    if len(sizes) > 1 or (n_atoms and sizes and sizes != {n_atoms}):
        raise ValueError(f"{path}: frame sizes {sorted(sizes)} (expected {n_atoms})")
    return frames


def pdb_elements(path) -> list[str]:
    """Element symbols of the first frame of a PDB (columns 77-78)."""
    out = []
    with open(path) as fh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")):
                out.append(line[76:78].strip().capitalize())
            elif line.startswith("ENDMDL"):
                break
    return out
