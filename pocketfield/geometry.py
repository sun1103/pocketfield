"""Anchor placement and 3D geometry helpers.

Reading anchor structures (SDF/MOL/PDB), extracting anchor poses and dummy
exit vectors, rigid alignment (Kabsch / axis-angle rotations), and assigning
pocket sectors to each anchor dummy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pocketfield.sphere import cone_directions

LOCAL_SECTOR_ID_BASE = 1_000_000


def _read_anchor_structure(Chem: Any, path: str | Path) -> Any:
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".sdf":
        supplier = Chem.SDMolSupplier(str(source), removeHs=False, sanitize=False)
        mol = supplier[0] if supplier and len(supplier) else None
    elif suffix == ".mol":
        mol = Chem.MolFromMolFile(str(source), removeHs=False, sanitize=False)
    elif suffix == ".pdb":
        mol = Chem.MolFromPDBFile(str(source), removeHs=False, sanitize=False)
    else:
        raise ValueError("--anchor-structure must be .sdf, .mol, or .pdb")
    if mol is None:
        raise ValueError(f"Could not read anchor structure: {source}")
    if mol.GetNumConformers() == 0:
        raise ValueError("--anchor-structure must contain 3D coordinates.")
    return mol


def _anchor_pose(Chem: Any, anchor_structure: str | Path | None) -> dict[str, Any] | None:
    if anchor_structure is None:
        return None
    mol = _read_anchor_structure(Chem, anchor_structure)
    conf = mol.GetConformer()
    heavy_coords = []
    dummy_coords: dict[int, np.ndarray] = {}
    dummy_neighbor_coords: dict[int, np.ndarray] = {}

    for atom in mol.GetAtoms():
        pos = np.asarray(list(conf.GetAtomPosition(atom.GetIdx())), dtype=np.float64)
        if atom.GetAtomicNum() == 0:
            anchor_map = atom.GetIsotope() or atom.GetAtomMapNum()
            if anchor_map <= 0:
                continue
            dummy_coords[anchor_map] = pos
            neighbors = atom.GetNeighbors()
            if len(neighbors) == 1:
                dummy_neighbor_coords[anchor_map] = np.asarray(
                    list(conf.GetAtomPosition(neighbors[0].GetIdx())),
                    dtype=np.float64,
                )
        elif atom.GetAtomicNum() > 1:
            heavy_coords.append(pos)

    return {
        "heavy_coords": np.asarray(heavy_coords, dtype=np.float64),
        "dummy_coords": dummy_coords,
        "dummy_neighbor_coords": dummy_neighbor_coords,
    }


def _anchor_coord_map(
    Chem: Any,
    mol: Any,
    anchor_smiles: str,
    anchor_structure: str | Path | None,
) -> tuple[dict[int, Any], tuple[float, float, float]]:
    """Build a coordMap for EmbedMolecule from the full anchor structure.

    Returns ``(coordMap, translation)`` where *coordMap* positions are
    centred at the origin and *translation* is the SDF centroid that
    should be added back after embedding.

    Matches each fragment from *anchor_smiles* against both the assembled
    *mol* and the anchor SDF, then constrains every matched fragment atom
    to its docked coordinate.  Only linker atoms are left free.

    Falls back to constraining only the two connection-point atoms (tagged
    with ``pocketfield_anchor_map``) when full substructure matching fails.
    """
    from rdkit import Geometry

    zero_translation = (0.0, 0.0, 0.0)

    if anchor_structure is None:
        return {}, zero_translation

    anchor_mol = _read_anchor_structure(Chem, anchor_structure)
    try:
        Chem.SanitizeMol(anchor_mol)
    except Exception:
        pass
    anchor_conf = anchor_mol.GetConformer()

    coordMap: dict[int, Any] = {}

    # ---- primary: full substructure matching ----
    for frag_smi in anchor_smiles.split("."):
        frag_mol = Chem.MolFromSmiles(frag_smi)
        if frag_mol is None:
            continue
        frag_no_dummy = Chem.RWMol(frag_mol)
        for idx in sorted(
            [a.GetIdx() for a in frag_no_dummy.GetAtoms() if a.GetAtomicNum() == 0],
            reverse=True,
        ):
            frag_no_dummy.RemoveAtom(idx)
        frag_query = frag_no_dummy.GetMol()
        Chem.SanitizeMol(frag_query)

        anchor_match = anchor_mol.GetSubstructMatch(frag_query)
        if not anchor_match:
            continue
        mol_match = mol.GetSubstructMatch(frag_query)
        if not mol_match or len(mol_match) != len(anchor_match):
            continue

        for mol_idx, anchor_idx in zip(mol_match, anchor_match):
            pos = anchor_conf.GetAtomPosition(anchor_idx)
            coordMap[mol_idx] = Geometry.Point3D(pos.x, pos.y, pos.z)

    # ---- fallback: connection-point-only constraints ----
    if len(coordMap) < 2:
        print(
            f"[pocketfield] Full substructure matching produced only {len(coordMap)} "
            f"coordMap entries (expected ~{anchor_mol.GetNumHeavyAtoms()}). "
            f"Falling back to connection-point constraints."
        )
        sdf_neighbor_pos: dict[int, Geometry.Point3D] = {}
        for atom in anchor_mol.GetAtoms():
            if atom.GetAtomicNum() == 0:
                anchor_map = atom.GetIsotope() or atom.GetAtomMapNum()
                if anchor_map <= 0:
                    continue
                neighbors = atom.GetNeighbors()
                if len(neighbors) == 1:
                    pos = anchor_conf.GetAtomPosition(neighbors[0].GetIdx())
                    sdf_neighbor_pos[anchor_map] = Geometry.Point3D(pos.x, pos.y, pos.z)

        for atom in mol.GetAtoms():
            if atom.HasProp("pocketfield_anchor_map") and atom.GetAtomicNum() > 1:
                anchor_map = atom.GetIntProp("pocketfield_anchor_map")
                if anchor_map in sdf_neighbor_pos:
                    coordMap[atom.GetIdx()] = sdf_neighbor_pos[anchor_map]

    # ---- centre coordinates at origin so RDKit distance geometry can use them ----
    if len(coordMap) >= 2:
        cx = sum(p.x for p in coordMap.values()) / len(coordMap)
        cy = sum(p.y for p in coordMap.values()) / len(coordMap)
        cz = sum(p.z for p in coordMap.values()) / len(coordMap)
        centred = {}
        for idx, p in coordMap.items():
            centred[idx] = Geometry.Point3D(p.x - cx, p.y - cy, p.z - cz)
        return centred, (cx, cy, cz)

    return coordMap, zero_translation


def _anchor_frozen_indices(mol: Any, relax_radius: int = 1) -> list[int]:
    """Anchor heavy atoms to freeze during UFF, with the connection region relaxed.

    Freezing every anchor atom while the linker moves strains the junction
    bond angles. Instead, freeze only anchor atoms that are more than
    *relax_radius* bonds (within the anchor subgraph) from any connection
    atom; the connection atoms (tagged ``pocketfield_anchor_map``), their
    immediate neighbours, and the linker stay free to relax.

    Any ring that overlaps the relaxed region is relaxed in full (and this
    propagates through fused ring systems and across biaryl single bonds): a
    rigid ring cannot relieve strain by moving one atom alone, so it must be
    released as a unit or it distorts.

    Falls back to freezing every anchor atom when no connection atoms are
    tagged (single-replacement mode marks the connection with an isotope that
    is stripped before optimisation).
    """
    from collections import deque

    anchor_set = {
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.HasProp("pocketfield_anchor") and atom.GetAtomicNum() > 1
    }
    connection = [
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.HasProp("pocketfield_anchor_map") and atom.GetAtomicNum() > 1
    ]
    if not connection:
        return sorted(anchor_set)

    relax: set[int] = set()
    for start in connection:
        queue = deque([(start, 0)])
        seen = {start}
        while queue:
            idx, dist = queue.popleft()
            if dist > relax_radius:
                continue
            relax.add(idx)
            if dist == relax_radius:
                continue
            for neighbour in mol.GetAtomWithIdx(idx).GetNeighbors():
                nidx = neighbour.GetIdx()
                if nidx in anchor_set and nidx not in seen:
                    seen.add(nidx)
                    queue.append((nidx, dist + 1))

    # Expand to whole rings touching the relaxed region (fixpoint over fused
    # systems), so aromatic/aliphatic rings move rigidly instead of deforming.
    # A released aromatic ring also pulls linked aromatic neighbours with it:
    # a biaryl (biphenyl) single bond between two aromatic atoms cannot twist
    # one ring while the other stays frozen without straining the junction.
    rings = [set(ring) for ring in mol.GetRingInfo().AtomRings()]
    changed = True
    while changed:
        changed = False
        for ring in rings:
            if ring & relax and not ring <= relax:
                relax |= ring
                changed = True
                continue
            if ring & relax:
                continue
            for idx in ring:
                atom = mol.GetAtomWithIdx(idx)
                if not atom.GetIsAromatic():
                    continue
                for neighbour in atom.GetNeighbors():
                    nidx = neighbour.GetIdx()
                    if nidx not in relax or not neighbour.GetIsAromatic():
                        continue
                    bond = mol.GetBondBetweenAtoms(idx, nidx)
                    if str(bond.GetBondType()) == "SINGLE":
                        relax |= ring
                        changed = True
                        break
                if ring & relax:
                    break

    return [idx for idx in sorted(anchor_set) if idx not in relax]


def _fit_to_coord_map(
    mol: Any,
    coord_map: dict[int, Any],
    translation: tuple[float, float, float],
    conf_id: int = 0,
) -> None:
    """Rigidly re-register the whole molecule onto the docked anchor pose.

    The correspondence comes from *coord_map* (mol atom idx -> SDF coordinate),
    which is built by substructure matching and is therefore order-independent —
    unlike pairing anchor atoms with the SDF by list order, which silently maps
    atoms onto the wrong scaffold positions. ``translation`` re-adds the SDF
    centroid that :func:`_anchor_coord_map` subtracted before embedding. Only
    anchor atoms are used as Kabsch landmarks (linker-attachment pins are
    excluded) so the grown/linker region is left free.
    """
    cx, cy, cz = translation
    landmark_idx = [
        idx
        for idx in coord_map
        if mol.GetAtomWithIdx(idx).HasProp("pocketfield_anchor")
    ]
    if not landmark_idx:
        return
    conf = mol.GetConformer(conf_id)
    current = np.asarray(
        [list(conf.GetAtomPosition(idx)) for idx in landmark_idx], dtype=np.float64
    )
    target = np.asarray(
        [
            [coord_map[idx].x + cx, coord_map[idx].y + cy, coord_map[idx].z + cz]
            for idx in landmark_idx
        ],
        dtype=np.float64,
    )
    all_positions = np.asarray(
        [list(conf.GetAtomPosition(index)) for index in range(mol.GetNumAtoms())],
        dtype=np.float64,
    )
    if len(landmark_idx) == 1:
        transformed = all_positions + (target[0] - current[0])
    else:
        rotation, trans = _kabsch_transform(current, target)
        transformed = all_positions @ rotation + trans
    for index, xyz in enumerate(transformed):
        conf.SetAtomPosition(index, tuple(float(value) for value in xyz))


def _kabsch_transform(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_centroid = np.mean(source, axis=0)
    target_centroid = np.mean(target, axis=0)
    source_centered = source - source_centroid
    target_centered = target - target_centroid
    covariance = source_centered.T @ target_centered
    u, _, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vt
    translation = target_centroid - source_centroid @ rotation
    return rotation, translation


def _dummy_sector_assignments(
    Chem: Any,
    anchor_structure: str | Path | None,
    anchor_maps: list[int],
    center: np.ndarray,
    sector_coefficients: dict[int, dict[str, Any]],
    sectors_per_dummy: int,
    angle_cutoff: float,
) -> dict[int, list[dict[str, Any]]]:
    if anchor_structure is None:
        ranked = sorted(
            sector_coefficients.values(),
            key=lambda item: float(item.get("score", 0.0)),
        )
        return {
            anchor_map: [
                _sector_assignment(item, angle_deg=None, angular_score=0.0)
                for item in ranked[: max(1, sectors_per_dummy)]
            ]
            for anchor_map in anchor_maps
        }

    mol = _read_anchor_structure(Chem, anchor_structure)
    conf = mol.GetConformer()
    assignments: dict[int, list[dict[str, Any]]] = {}
    for dummy in [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]:
        anchor_map = dummy.GetIsotope() or dummy.GetAtomMapNum()
        if anchor_map not in anchor_maps:
            continue
        neighbors = dummy.GetNeighbors()
        if len(neighbors) != 1:
            raise ValueError("Anchor dummy atoms in --anchor-structure must have exactly one neighbor.")
        dummy_pos = np.asarray(list(conf.GetAtomPosition(dummy.GetIdx())), dtype=np.float64)
        neighbor_pos = np.asarray(list(conf.GetAtomPosition(neighbors[0].GetIdx())), dtype=np.float64)
        exit_vector = dummy_pos - neighbor_pos
        if np.linalg.norm(exit_vector) < 1e-8:
            exit_vector = dummy_pos - center
        exit_vector = exit_vector / max(np.linalg.norm(exit_vector), 1e-8)
        ranked = []
        for sector in sector_coefficients.values():
            direction = np.asarray(sector["direction"], dtype=np.float64)
            direction = direction / max(np.linalg.norm(direction), 1e-8)
            cosine = float(np.clip(np.dot(exit_vector, direction), -1.0, 1.0))
            angle = float(np.degrees(np.arccos(cosine)))
            if angle > angle_cutoff:
                continue
            # Favor sectors near this dummy vector, then sector field score.
            angular_score = angle / max(angle_cutoff, 1e-8)
            ranked.append(_sector_assignment(sector, angle_deg=angle, angular_score=angular_score))
        ranked.sort(key=lambda item: (item["angular_score"], item["sector_score"]))
        assignments[anchor_map] = ranked[: max(1, sectors_per_dummy)]

    missing = [anchor_map for anchor_map in anchor_maps if anchor_map not in assignments]
    if missing:
        raise ValueError(f"--anchor-structure is missing dummy isotope/map labels for: {missing}")
    return assignments


def _local_sector_assignments(
    Chem: Any,
    anchor_structure: str | Path,
    anchor_maps: list[int],
    center: np.ndarray,
    evaluate: Any,
    radii: list[float],
    directions_per_dummy: int,
    angle_cutoff: float,
    sectors_per_dummy: int,
) -> dict[int, list[dict[str, Any]]]:
    """Assign each dummy locally sampled cone directions instead of global sectors.

    Samples the probe field at ``dummy + r * dir`` for directions inside the
    cone of half-angle *angle_cutoff* around the dummy exit vector, and scores
    each direction by the mean of its lowest 25% energies across (probe, radius)
    — mirroring :func:`pocketfield.sectors.rank_single_sectors`. ``evaluate``
    maps an ``(N, 3)`` point array to probe energies ``(n_probes, N)``.

    Pseudo sector ids are offset by :data:`LOCAL_SECTOR_ID_BASE` so they cannot
    collide with global sector ids.
    """
    mol = _read_anchor_structure(Chem, anchor_structure)
    conf = mol.GetConformer()
    radius_array = np.asarray(radii, dtype=np.float64)
    if radius_array.size == 0 or np.any(radius_array <= 0):
        raise ValueError("Local sector radii must be a non-empty list of positive values.")
    assignments: dict[int, list[dict[str, Any]]] = {}
    for dummy in [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]:
        anchor_map = dummy.GetIsotope() or dummy.GetAtomMapNum()
        if anchor_map not in anchor_maps:
            continue
        neighbors = dummy.GetNeighbors()
        if len(neighbors) != 1:
            raise ValueError("Anchor dummy atoms in --anchor-structure must have exactly one neighbor.")
        dummy_pos = np.asarray(list(conf.GetAtomPosition(dummy.GetIdx())), dtype=np.float64)
        neighbor_pos = np.asarray(
            list(conf.GetAtomPosition(neighbors[0].GetIdx())), dtype=np.float64
        )
        exit_vector = dummy_pos - neighbor_pos
        norm = float(np.linalg.norm(exit_vector))
        if norm < 1e-8:
            exit_vector = dummy_pos - np.asarray(center, dtype=np.float64)
            norm = float(np.linalg.norm(exit_vector))
        if norm < 1e-8:
            raise ValueError(f"Dummy {anchor_map} has no usable exit vector.")
        exit_vector = exit_vector / norm

        directions = cone_directions(exit_vector, angle_cutoff, max(1, directions_per_dummy))
        cosine = np.clip(directions @ exit_vector, -1.0, 1.0)
        angles = np.degrees(np.arccos(cosine))
        points = dummy_pos[None, None, :] + radius_array[:, None, None] * directions[None, :, :]
        energies = np.asarray(evaluate(points.reshape(-1, 3)), dtype=np.float64)
        energy_grid = energies.reshape(energies.shape[0], radius_array.size, directions.shape[0])

        ranked: list[dict[str, Any]] = []
        for index in range(directions.shape[0]):
            values = energy_grid[:, :, index].ravel()
            q = max(1, int(np.ceil(values.size * 0.25)))
            score = float(np.mean(np.partition(values, q - 1)[:q]))
            angle = float(angles[index])
            ranked.append(
                {
                    "sector_id": 0,
                    "sector_score": score,
                    "angle_deg": angle,
                    "angular_score": angle / max(angle_cutoff, 1e-8),
                    "direction": directions[index].tolist(),
                    "local": True,
                }
            )
        ranked.sort(key=lambda item: (item["sector_score"], item["angular_score"]))
        selected = ranked[: max(1, sectors_per_dummy)]
        for rank, item in enumerate(selected):
            item["sector_id"] = LOCAL_SECTOR_ID_BASE + int(anchor_map) * 1000 + rank
        assignments[anchor_map] = selected

    missing = [anchor_map for anchor_map in anchor_maps if anchor_map not in assignments]
    if missing:
        raise ValueError(f"--anchor-structure is missing dummy isotope/map labels for: {missing}")
    return assignments


def _all_sector_geometry(
    energies: np.ndarray,
    sector_ids: np.ndarray,
    sector_centers: np.ndarray,
) -> dict[int, dict[str, Any]]:
    """Geometry + well-depth score for *every* sector (not just plan top-N).

    Used by reachability-aware dummy assignment so a dummy can be bound to the
    geometrically reachable sector even when the build plan ranked it low.
    ``score`` mirrors :func:`rank_single_sectors` (mean of the lowest 25% of
    energies in the sector); lower is a deeper, more favourable well.
    """
    geometry: dict[int, dict[str, Any]] = {}
    for sector_id in range(sector_centers.shape[0]):
        mask = sector_ids == sector_id
        if not np.any(mask):
            continue
        flat = np.sort(energies[:, :, mask].ravel())
        q = max(1, int(np.ceil(flat.size * 0.25)))
        geometry[int(sector_id)] = {
            "sector_id": int(sector_id),
            "direction": np.asarray(sector_centers[sector_id], dtype=np.float64).tolist(),
            "score": float(np.mean(flat[:q])),
        }
    return geometry


def _sector_assignment(
    sector: dict[str, Any],
    angle_deg: float | None,
    angular_score: float,
) -> dict[str, Any]:
    return {
        "sector_id": int(sector["sector_id"]),
        "sector_score": float(sector.get("score", 0.0)),
        "angle_deg": angle_deg,
        "angular_score": float(angular_score),
        "direction": sector["direction"],
    }


def _anchor_maps(Chem: Any, anchor_smiles: str) -> list[int]:
    mol = Chem.MolFromSmiles(anchor_smiles)
    if mol is None:
        raise ValueError(f"Invalid anchor SMILES: {anchor_smiles}")
    dummy_atoms = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]
    unmapped = [atom.GetIdx() for atom in dummy_atoms if atom.GetAtomMapNum() <= 0]
    if unmapped:
        raise ValueError(
            "Anchor dummy atoms must use atom-map labels, for example [*:1]SMI1.[*:2]SMI2."
        )
    maps = sorted(atom.GetAtomMapNum() for atom in dummy_atoms)
    if len(maps) != len(set(maps)):
        raise ValueError("Anchor dummy atom-map labels must be unique.")
    return maps


def _linker_anchor_mapping(mol: Any) -> dict[int, int]:
    """Map linker attachment atom-map (1/2) to the anchor dummy map it bonds to.

    Reads the correspondence from the assembled molecule's topology (each linker
    attachment atom, tagged ``pocketfield_linker_map``, is bonded to the anchor
    connection atom tagged ``pocketfield_anchor_map``), so it holds for any
    anchor dummy map labels and for 3+-dummy anchors alike.
    """
    mapping: dict[int, int] = {}
    for atom in mol.GetAtoms():
        if not (atom.HasProp("pocketfield_linker_map") and atom.GetAtomicNum() > 1):
            continue
        for neighbor in atom.GetNeighbors():
            if neighbor.HasProp("pocketfield_anchor_map"):
                mapping[atom.GetIntProp("pocketfield_linker_map")] = neighbor.GetIntProp(
                    "pocketfield_anchor_map"
                )
                break
    return mapping


def _linker_attachment_coord_map(
    Chem: Any,
    mol: Any,
    anchor_pose: dict[str, Any],
    translation: tuple[float, float, float],
) -> dict[int, Any]:
    """Pin linker attachment atoms to the anchor dummy-tip coordinates.

    In bridge mode the linker's attachment heavy atoms (tagged
    ``pocketfield_linker_map``) replace the anchor dummies, bonding to the
    anchor's connection atoms. Pinning each to the dummy-tip coordinate — the
    SDF position of the dummy it replaces — closes the linker between the two
    fixed anchor points before embedding, so the distance-geometry embed only
    has to resolve the linker's free internal torsions.

    Returns a coordMap in the same origin-centred frame as
    :func:`_anchor_coord_map` (i.e. SDF coordinates minus *translation*).
    """
    from rdkit import Geometry

    coord_map: dict[int, Any] = {}
    dummy_coords = anchor_pose.get("dummy_coords", {})
    if not dummy_coords:
        return coord_map
    link_to_anchor = _linker_anchor_mapping(mol)
    cx, cy, cz = translation
    for atom in mol.GetAtoms():
        if not (atom.HasProp("pocketfield_linker_map") and atom.GetAtomicNum() > 1):
            continue
        anchor_map = link_to_anchor.get(atom.GetIntProp("pocketfield_linker_map"))
        if anchor_map is None:
            continue
        target = dummy_coords.get(anchor_map)
        if target is None:
            continue
        coord_map[atom.GetIdx()] = Geometry.Point3D(
            target[0] - cx, target[1] - cy, target[2] - cz
        )
    return coord_map


def _mean_direction(directions: list[list[float]]) -> np.ndarray:
    direction = np.sum(np.asarray(directions, dtype=np.float64), axis=0)
    norm = np.linalg.norm(direction)
    if norm < 1e-8:
        return np.array([1.0, 0.0, 0.0])
    return direction / norm


def _dummy_assignment_payload(assignments: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    return {
        "schema": "pocketfield.dummy_sector_assignments.v1",
        "assignments": [
            {"anchor_map": anchor_map, "sectors": sectors}
            for anchor_map, sectors in sorted(assignments.items())
        ],
    }


def _reference_occupied_sectors(
    Chem: Any,
    reference_path: str | Path,
    center: np.ndarray,
    sector_centers: np.ndarray,
    exclude_path: str | Path | None = None,
) -> tuple[list[int], dict[int, int], list[int]]:
    """Map a reference ligand's non-anchor ("arm") atoms to pocket sectors.

    Returns ``(occupied_ids, occupancy_counts, excluded_ids)``. When the
    reference contains the amide junction ``aryl-C(=O)-N(arm)``, the arm atoms
    are identified directly and projected (atom-level). Otherwise the full
    ligand's heavy atoms are projected and, if *exclude_path* is given, any
    sector the anchor touches is removed (sector-level fallback).
    """
    mol = _read_anchor_structure(Chem, reference_path)
    arm_counts = _arm_heavy_atom_sector_counts(Chem, mol, center, sector_centers)
    if arm_counts is not None:
        return sorted(arm_counts), arm_counts, []

    occupied = _project_heavy_atoms_to_sectors(mol, center, sector_centers)
    excluded: dict[int, int] = {}
    if exclude_path is not None:
        excluded = _project_heavy_atoms_to_sectors(
            _read_anchor_structure(Chem, exclude_path), center, sector_centers,
        )
    arm_occupied = {sid: count for sid, count in occupied.items() if sid not in excluded}
    return sorted(arm_occupied), arm_occupied, sorted(excluded)


def _arm_heavy_atom_sector_counts(
    Chem: Any,
    mol: Any,
    center: np.ndarray,
    sector_centers: np.ndarray,
) -> dict[int, int] | None:
    """Identify a reference ligand's arm heavy atoms via the amide junction.

    The arm attaches to the anchor's aryl ring as ``aryl-C(=O)-N(arm)`` (the
    same decomposition :mod:`scripts.prepare_arm_fragments` uses). The aryl side
    of that bond is the anchor; everything else (carbonyl C, =O, N, and its
    substituents) is the arm. Returns ``None`` when no such amide is found, so
    the caller can fall back to whole-ligand / sector-subtraction occupancy.
    """
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    pattern = Chem.MolFromSmarts("[c:1][C:2](=[O:3])[N:4]")
    if pattern is None:
        return None
    matches = mol.GetSubstructMatches(pattern)
    if not matches:
        return None
    aryl_c, carbonyl_c, _o, _n = matches[0]

    aryl_side: set[int] = set()
    stack = [aryl_c]
    while stack:
        atom = stack.pop()
        if atom in aryl_side:
            continue
        aryl_side.add(atom)
        for nb in mol.GetAtomWithIdx(atom).GetNeighbors():
            ni = nb.GetIdx()
            if ni != carbonyl_c and ni not in aryl_side:
                stack.append(ni)

    conf = mol.GetConformer()
    counts: dict[int, int] = {}
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        if atom.GetAtomicNum() <= 1 or idx in aryl_side:
            continue
        coord = np.asarray(list(conf.GetAtomPosition(idx)), dtype=np.float64)
        direction = coord - center
        norm = np.linalg.norm(direction)
        if norm < 1e-8:
            continue
        direction = direction / norm
        sid = int(np.argmax(sector_centers @ direction))
        counts[sid] = counts.get(sid, 0) + 1
    return counts


def _project_heavy_atoms_to_sectors(
    mol: Any,
    center: np.ndarray,
    sector_centers: np.ndarray,
) -> dict[int, int]:
    conf = mol.GetConformer()
    counts: dict[int, int] = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        coord = np.asarray(list(conf.GetAtomPosition(atom.GetIdx())), dtype=np.float64)
        direction = coord - center
        norm = np.linalg.norm(direction)
        if norm < 1e-8:
            continue
        direction = direction / norm
        sid = int(np.argmax(sector_centers @ direction))
        counts[sid] = counts.get(sid, 0) + 1
    return counts
