"""Atom groups for the analysis, derived from one molecule's build output (indices local to one molecule).

Rings: RDKit smallest set of rings of the core; rings that are symmetry-equivalent in the molecule
(same set of canonical ranks, breakTies=False) form one ring group, labelled by size, composition and
aromaticity, e.g. "5:C4N1(arom)". Side chains: every substituent that presto-polymer-frag's truncation cuts
(single bond, >= 2 heavy atoms); heavy atoms ordered by graph distance from the root (atom bonded to the core).
Chain type: "alkyl" (no O), "spacer_glycol" (O present, >= 3 carbons before the first O), "glycol" (O present,
shorter carbon spacer). RDF selections: ether O of glycol-containing chains (O-O); carbons at the configured
positions (default alkyl: 3rd and last, spacer_glycol: 3rd, glycol: none) for C-C. End-to-end: first and last
heavy atom of each chain (the last = farthest from the root along the chain).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem

DEFAULT_CC_POSITIONS = {"alkyl": [3, "last"], "spacer_glycol": [3], "glycol": []}


@dataclass
class SideChain:
    root: int
    atoms: list[int]            # heavy atoms ordered from the root outwards
    kind: str
    ether_o: list[int]
    cc_atoms: list[int]
    first: int
    last: int


@dataclass
class MolGroups:
    n_atoms: int
    core_atoms: list[int]
    rings: list[list[int]]                  # atom indices of every core ring
    ring_group: list[int]                   # ring -> group index
    group_labels: list[str]
    chains: list[SideChain]
    oo_atoms: list[int] = field(default_factory=list)
    cc_atoms: list[int] = field(default_factory=list)
    chain_kinds: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {"n_atoms": self.n_atoms, "n_core_atoms": len(self.core_atoms), "n_rings": len(self.rings),
                "ring_groups": {lab: sum(1 for g in self.ring_group if g == i)
                                for i, lab in enumerate(self.group_labels)},
                "chains": [{"root": c.root, "kind": c.kind, "n_heavy": len(c.atoms), "n_ether_o": len(c.ether_o),
                            "cc_atoms": c.cc_atoms, "first": c.first, "last": c.last} for c in self.chains],
                "n_oo_atoms": len(self.oo_atoms), "n_cc_atoms": len(self.cc_atoms)}


def _ring_label(mol: Chem.Mol, ring: tuple[int, ...]) -> str:
    els: dict[str, int] = {}
    for i in ring:
        s = mol.GetAtomWithIdx(i).GetSymbol()
        els[s] = els.get(s, 0) + 1
    comp = "".join(f"{e}{n}" for e, n in sorted(els.items(), key=lambda kv: (kv[0] != "C", kv[0])))
    arom = all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
    exo = sum(1 for i in ring for nb in mol.GetAtomWithIdx(i).GetNeighbors()
              if nb.GetIdx() not in ring and nb.GetSymbol() == "O"
              and mol.GetBondBetweenAtoms(i, nb.GetIdx()).GetBondType() == Chem.BondType.DOUBLE)
    return f"{len(ring)}:{comp}{'(arom)' if arom else ''}{f'(C=O x{exo})' if exo else ''}"


def build_groups(mol: Chem.Mol, cc_positions: dict | None = None) -> MolGroups:
    """mol: the full molecule with explicit H, atoms in simulation order."""
    from presto_polymer_frag.fragmentation import find_truncation_candidates

    cc_positions = {**DEFAULT_CC_POSITIONS, **(cc_positions or {})}
    n = mol.GetNumAtoms()

    # side chains from the truncation cuts (single bond to a branch of >= 2 heavy atoms)
    chains: list[SideChain] = []
    side_heavy: set[int] = set()
    for kept, root in sorted(find_truncation_candidates(mol, set())):
        bond = mol.GetBondBetweenAtoms(kept, root)
        if bond is None or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        rw = Chem.RWMol(mol)
        rw.RemoveBond(kept, root)
        comp = next(c for c in Chem.GetMolFrags(rw) if root in c)
        heavy = [i for i in comp if mol.GetAtomWithIdx(i).GetAtomicNum() > 1]
        if len(heavy) < 2:
            continue
        # order heavy atoms by graph distance from the root, within the branch
        dist = {root: 0}
        frontier = [root]
        while frontier:
            nxt = []
            for a in frontier:
                for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                    j = nb.GetIdx()
                    if j in dist or j not in comp or nb.GetAtomicNum() <= 1:
                        continue
                    dist[j] = dist[a] + 1
                    nxt.append(j)
            frontier = nxt
        atoms = sorted(heavy, key=lambda i: (dist[i], i))
        ether_o = [i for i in atoms if mol.GetAtomWithIdx(i).GetSymbol() == "O"]
        n_spacer = 0
        for i in atoms:
            if mol.GetAtomWithIdx(i).GetSymbol() != "C":
                break
            n_spacer += 1
        kind = "alkyl" if not ether_o else ("spacer_glycol" if n_spacer >= 3 else "glycol")
        carbons = [i for i in atoms if mol.GetAtomWithIdx(i).GetSymbol() == "C"]
        cc = []
        for pos in cc_positions.get(kind, []):
            if pos == "last":
                cc.append(carbons[-1])
            elif isinstance(pos, int) and 1 <= pos <= len(carbons):
                cc.append(carbons[pos - 1])
        chains.append(SideChain(root=root, atoms=atoms, kind=kind, ether_o=ether_o if kind != "alkyl" else [],
                                cc_atoms=sorted(set(cc)), first=atoms[0], last=atoms[-1]))
        side_heavy.update(comp)

    core = [i for i in range(n) if i not in side_heavy]
    ri = mol.GetRingInfo()
    rings = [list(r) for r in ri.AtomRings() if all(i not in side_heavy for i in r)]
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    keys, ring_group, labels = {}, [], []
    for r in rings:
        key = tuple(sorted(ranks[i] for i in r))
        if key not in keys:
            keys[key] = len(labels)
            labels.append(_ring_label(mol, tuple(r)))
        ring_group.append(keys[key])
    # position label: graph distance (bonds) from the core's centre (heavy core atom of minimum eccentricity) to the
    # nearest atom of the ring, e.g. "6:C6(arom)@d7" = a benzo ring 7 bonds from the centre (outer vs inner benzo)
    dm = Chem.GetDistanceMatrix(mol)
    core_heavy = [i for i in core if mol.GetAtomWithIdx(i).GetAtomicNum() > 1]
    ecc = {i: max(dm[i][j] for j in core_heavy) for i in core_heavy}
    emin = min(ecc.values())
    centre = [i for i, e in ecc.items() if e == emin]
    group_d = {}
    for r, gi in zip(rings, ring_group):
        d = int(min(dm[c][a] for c in centre for a in r))
        group_d[gi] = min(d, group_d.get(gi, d))
    labels = [f"{lab}@d{group_d[i]}" for i, lab in enumerate(labels)]
    # renumber groups by distance from the centre (stable, interpretable order)
    order = sorted(range(len(labels)), key=lambda i: (group_d[i], labels[i]))
    remap = {old: new for new, old in enumerate(order)}
    labels = [labels[i] for i in order]
    ring_group = [remap[gi] for gi in ring_group]
    g = MolGroups(n_atoms=n, core_atoms=core, rings=rings, ring_group=ring_group, group_labels=labels,
                  chains=chains)
    g.oo_atoms = sorted(i for c in chains for i in c.ether_o)
    g.cc_atoms = sorted(i for c in chains for i in c.cc_atoms)
    g.chain_kinds = sorted({c.kind for c in chains})
    return g


def groups_from_build(build_dir, mol_id: str, cc_positions: dict | None = None) -> MolGroups:
    import json
    from pathlib import Path
    from mdwf.chem import from_mapped_smiles
    info = json.loads((Path(build_dir) / f"{mol_id}.json").read_text())
    return build_groups(from_mapped_smiles(info["mapped_smiles"]), cc_positions)
