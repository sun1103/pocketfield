"""Residue-level hotspot classification from a built probe field.

The field is sampled on concentric shells around the pocket centre. Each
sample is a probe placement; its best (lowest) energy over probe types is the
well depth available at that position. A residue is described by the probe
placements that come within `contact_distance` of any of its atoms:

    PI%        fraction of those placements that are favorable (best energy
               <= favorable_energy), i.e. how consistently the residue offers
               an attractive surface to probes (accessibility analogue).
    mean_energy mean best-energy over the favorable placements (well strength).

Residues are split at the mean PI and at `strong_energy` into Anchor
(accessible + strong), Accessible (accessible + weak), Transient (buried +
strong) and Non-hotspot, mirroring the FMOPhore classification scheme but
using the classical probe field rather than FMO/PIEDA energies.

This is a diagnostic/reporting layer: it does not change scoring or growth.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from pocketfield.atoms import read_pdb_atoms


HOTSPOTS_SCHEMA = "pocketfield.hotspots.v1"


def _residue_key(atom: dict[str, Any]) -> tuple[str, int, str]:
    return (str(atom.get("chain", "")), int(atom.get("residue_id", 0)), str(atom.get("residue", "")))


def _group_residue_atoms(pocket_atoms: list[dict[str, Any]]) -> dict[tuple[str, int, str], np.ndarray]:
    grouped: dict[tuple[str, int, str], list[list[float]]] = {}
    for atom in pocket_atoms:
        grouped.setdefault(_residue_key(atom), []).append(atom["coord"])
    return {key: np.asarray(coords, dtype=np.float64) for key, coords in grouped.items()}


def _best_probe_energies(energies: np.ndarray) -> np.ndarray:
    """Most favorable probe energy at each placement (probes x placements)."""
    energies = np.asarray(energies, dtype=np.float64)
    return energies.reshape(energies.shape[0], -1).min(axis=0)


def residue_hotspots(
    pocket_atoms: list[dict[str, Any]],
    points: np.ndarray,
    energies: np.ndarray,
    *,
    contact_distance: float = 4.0,
    favorable_energy: float = 0.0,
    strong_energy: float = -4.0,
    min_contacts: int = 5,
) -> dict[str, Any]:
    """Classify pocket residues from probe-placement energies.

    `points` is (n_shells, n_directions, 3) and `energies` is
    (n_probes, n_shells, n_directions), as stored in field.npz.
    """
    flat_points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    best = _best_probe_energies(energies)
    if best.size != flat_points.shape[0]:
        raise ValueError(
            f"energies/points size mismatch: {best.size} energies vs {flat_points.shape[0]} points"
        )
    grouped = _group_residue_atoms(pocket_atoms)
    favorable_mask = best <= favorable_energy

    entries = []
    for (chain, residue_id, residue), coords in grouped.items():
        distances = np.linalg.norm(flat_points[:, None, :] - coords[None, :, :], axis=2)
        contact_mask = distances.min(axis=1) <= contact_distance
        n_contacts = int(contact_mask.sum())
        if n_contacts >= min_contacts:
            favorable = contact_mask & favorable_mask
            n_favorable = int(favorable.sum())
            pi_percent = 100.0 * n_favorable / n_contacts
            mean_energy = float(best[favorable].mean()) if n_favorable else 0.0
        else:
            n_favorable = 0
            pi_percent = 0.0
            mean_energy = 0.0
        entries.append(
            {
                "residue": residue,
                "residue_id": residue_id,
                "chain": chain,
                "pi_percent": pi_percent,
                "mean_energy": mean_energy,
                "n_contacts": n_contacts,
                "n_favorable": n_favorable,
            }
        )

    mean_pi = float(np.mean([entry["pi_percent"] for entry in entries])) if entries else 0.0
    for entry in entries:
        # A residue with too few contacts has no accessibility evidence; without
        # this guard a zero-mean pocket would label every such residue Accessible.
        accessible = entry["n_contacts"] >= min_contacts and entry["pi_percent"] >= mean_pi
        strong = entry["mean_energy"] <= strong_energy
        if accessible and strong:
            entry["category"] = "Anchor"
        elif accessible:
            entry["category"] = "Accessible"
        elif strong:
            entry["category"] = "Transient"
        else:
            entry["category"] = "Non-hotspot"
    entries.sort(key=lambda item: (-item["pi_percent"], item["mean_energy"], item["residue_id"]))

    summary = {"Anchor": 0, "Accessible": 0, "Transient": 0, "Non-hotspot": 0}
    for entry in entries:
        summary[entry["category"]] += 1

    return {
        "schema": HOTSPOTS_SCHEMA,
        "parameters": {
            "contact_distance": float(contact_distance),
            "favorable_energy": float(favorable_energy),
            "strong_energy": float(strong_energy),
            "min_contacts": int(min_contacts),
        },
        "mean_pi": mean_pi,
        "summary": summary,
        "residues": entries,
    }


def _read_ligand_coords(path: str | Path) -> np.ndarray:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".pdb", ".ent"}:
        atoms = read_pdb_atoms(path, include_hetatm=True)
        return np.asarray([atom.coord for atom in atoms if atom.element != "H"], dtype=np.float64)
    try:
        from rdkit import Chem
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "Reading an SDF/MOL reference ligand requires RDKit; use a PDB file instead."
        ) from exc
    if suffix in {".sdf", ".mol"}:
        mol = Chem.MolFromMolFile(str(path), removeHs=True)
        if mol is None:
            raise ValueError(f"Could not read ligand structure from {path}")
        return np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)
    raise ValueError(f"Unsupported reference ligand format: {path.suffix}")


def ligand_contact_residues(
    residue_atoms: dict[tuple[str, int, str], np.ndarray],
    ligand_coords: np.ndarray,
    contact_distance: float,
) -> list[tuple[str, int, str]]:
    contacted = []
    for key, coords in residue_atoms.items():
        distances = np.linalg.norm(ligand_coords[:, None, :] - coords[None, :, :], axis=2)
        if float(distances.min()) <= contact_distance:
            contacted.append(key)
    return contacted


def hotspots_from_files(
    field_path: str | Path,
    metadata_path: str | Path,
    *,
    reference_ligand: str | Path | None = None,
    contact_distance: float = 4.0,
    favorable_energy: float = 0.0,
    strong_energy: float = -4.0,
    min_contacts: int = 5,
) -> dict[str, Any]:
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    pocket_atoms = metadata.get("pocket_atoms", [])
    if not pocket_atoms:
        raise ValueError(f"No pocket_atoms found in {metadata_path}")
    field = np.load(field_path, allow_pickle=False)
    report = residue_hotspots(
        pocket_atoms,
        np.asarray(field["points"], dtype=np.float64),
        np.asarray(field["energies"], dtype=np.float64),
        contact_distance=contact_distance,
        favorable_energy=favorable_energy,
        strong_energy=strong_energy,
        min_contacts=min_contacts,
    )
    report["field"] = str(field_path)
    report["metadata"] = str(metadata_path)

    if reference_ligand is not None:
        coords = _read_ligand_coords(reference_ligand)
        grouped = _group_residue_atoms(pocket_atoms)
        contacted = ligand_contact_residues(grouped, coords, contact_distance)
        contacted_keys = set(contacted)
        by_key = {(e["chain"], e["residue_id"], e["residue"]): e for e in report["residues"]}
        contacted_entries = [by_key[key] for key in contacted if key in by_key]
        high_pi = sum(1 for entry in contacted_entries if entry["pi_percent"] >= report["mean_pi"])
        anchors = sum(1 for entry in contacted_entries if entry["category"] == "Anchor")
        report["reference_ligand"] = {
            "path": str(reference_ligand),
            "n_contacts": len(contacted_keys),
            "contacted_residues": [
                {"residue": key[2], "residue_id": key[1], "chain": key[0]} for key in contacted
            ],
            "contacted_high_pi": high_pi,
            "recall_high_pi": (high_pi / len(contacted_entries)) if contacted_entries else 0.0,
            "contacted_anchors": anchors,
            "recall_anchor": (anchors / len(contacted_entries)) if contacted_entries else 0.0,
        }
    return report
