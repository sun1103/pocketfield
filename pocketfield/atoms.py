from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


VDW_RADII = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "FE": 1.80,
    "ZN": 1.39,
    "MG": 1.73,
    "CA": 2.31,
    "NA": 2.27,
    "K": 2.75,
}

ATOM_EPSILON = {
    "H": 0.02,
    "C": 0.08,
    "N": 0.12,
    "O": 0.12,
    "F": 0.10,
    "P": 0.16,
    "S": 0.20,
    "CL": 0.18,
    "BR": 0.22,
    "I": 0.26,
}

AROMATIC_RESIDUES = {"PHE", "TYR", "TRP", "HIS"}
POSITIVE_RESIDUES = {"LYS", "ARG", "HIP"}
NEGATIVE_RESIDUES = {"ASP", "GLU"}


@dataclass(frozen=True)
class Atom:
    serial: int
    name: str
    residue: str
    chain: str
    residue_id: int
    element: str
    coord: np.ndarray
    radius: float
    epsilon: float
    charge: float
    donor: bool
    acceptor: bool
    hydrophobic: bool
    aromatic: bool
    # Candidate H-bond directions, one row per rotamer/lone-pair hypothesis.
    # Donor directions point from the heavy atom toward the hydrogen; acceptor
    # directions point from the heavy atom along a lone pair. None = isotropic.
    donor_dirs: np.ndarray | None = None
    acceptor_dirs: np.ndarray | None = None

    def to_json(self) -> dict:
        payload = {
            "serial": self.serial,
            "name": self.name,
            "residue": self.residue,
            "chain": self.chain,
            "residue_id": self.residue_id,
            "element": self.element,
            "coord": self.coord.tolist(),
            "radius": self.radius,
            "charge": self.charge,
            "donor": self.donor,
            "acceptor": self.acceptor,
            "hydrophobic": self.hydrophobic,
            "aromatic": self.aromatic,
        }
        if self.donor_dirs is not None:
            payload["donor_dirs"] = np.asarray(self.donor_dirs, dtype=np.float64).tolist()
        if self.acceptor_dirs is not None:
            payload["acceptor_dirs"] = np.asarray(self.acceptor_dirs, dtype=np.float64).tolist()
        return payload

    @classmethod
    def from_json(cls, payload: dict) -> "Atom":
        element = str(payload.get("element", "C")).upper()
        return cls(
            serial=int(payload.get("serial", 0)),
            name=str(payload.get("name", "")),
            residue=str(payload.get("residue", "")),
            chain=str(payload.get("chain", "")),
            residue_id=int(payload.get("residue_id", 0)),
            element=element,
            coord=np.asarray(payload["coord"], dtype=np.float64),
            radius=float(payload.get("radius", VDW_RADII.get(element, 1.70))),
            epsilon=float(payload.get("epsilon", ATOM_EPSILON.get(element, 0.10))),
            charge=float(payload.get("charge", 0.0)),
            donor=bool(payload.get("donor", False)),
            acceptor=bool(payload.get("acceptor", False)),
            hydrophobic=bool(payload.get("hydrophobic", False)),
            aromatic=bool(payload.get("aromatic", False)),
            donor_dirs=_directions_from_json(payload.get("donor_dirs")),
            acceptor_dirs=_directions_from_json(payload.get("acceptor_dirs")),
        )


def _directions_from_json(raw: object) -> np.ndarray | None:
    if raw is None:
        return None
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, 3)
    return array


def read_pdb_atoms(path: str | Path, include_hetatm: bool = True) -> list[Atom]:
    atoms: list[Atom] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            record = line[:6].strip()
            if record != "ATOM" and not (include_hetatm and record == "HETATM"):
                continue
            if len(line) < 54:
                continue

            try:
                serial = int(line[6:11])
                name = line[12:16].strip()
                residue = line[17:20].strip().upper()
                chain = line[21].strip()
                residue_id = int(line[22:26])
                coord = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=np.float64,
                )
            except ValueError:
                continue

            element = _pdb_element(line, name)
            if element == "H":
                continue
            atoms.append(_type_atom(serial, name, residue, chain, residue_id, element, coord))
    return atoms


def read_pdb_coordinates(path: str | Path) -> np.ndarray:
    coords = [atom.coord for atom in read_pdb_atoms(path, include_hetatm=True)]
    if not coords:
        raise ValueError(f"No atoms found in {path}")
    return np.vstack(coords)


def select_pocket_atoms(atoms: list[Atom], center: np.ndarray, radius: float) -> list[Atom]:
    selected = [atom for atom in atoms if np.linalg.norm(atom.coord - center) <= radius]
    if not selected:
        raise ValueError("No pocket atoms found. Increase --pocket-radius or check the center.")
    return selected


def _pdb_element(line: str, name: str) -> str:
    raw = line[76:78].strip().upper() if len(line) >= 78 else ""
    if raw:
        return raw
    stripped = "".join(ch for ch in name.upper() if ch.isalpha())
    if not stripped:
        return "C"
    if len(stripped) >= 2 and stripped[:2] in VDW_RADII:
        return stripped[:2]
    return stripped[0]


def _type_atom(
    serial: int,
    name: str,
    residue: str,
    chain: str,
    residue_id: int,
    element: str,
    coord: np.ndarray,
) -> Atom:
    radius = VDW_RADII.get(element, 1.70)
    epsilon = ATOM_EPSILON.get(element, 0.10)
    donor = element in {"N", "O", "S"} and not name.startswith("OXT")
    acceptor = element in {"O", "N", "S"}
    aromatic = residue in AROMATIC_RESIDUES and element == "C"
    hydrophobic = element in {"C", "S", "CL", "BR", "I"} or aromatic

    charge = 0.0
    atom_name = name.upper()
    if residue in POSITIVE_RESIDUES and element == "N":
        charge = 0.35
    elif residue in NEGATIVE_RESIDUES and element == "O":
        charge = -0.35
    elif element == "N":
        charge = 0.15
    elif element == "O":
        charge = -0.15
    elif element == "S":
        charge = -0.05
    elif element in {"ZN", "MG", "CA", "NA", "K", "FE"}:
        charge = 0.5
    elif atom_name.startswith("C") and residue in NEGATIVE_RESIDUES:
        charge = 0.15

    return Atom(
        serial=serial,
        name=name,
        residue=residue,
        chain=chain,
        residue_id=residue_id,
        element=element,
        coord=coord,
        radius=radius,
        epsilon=epsilon,
        charge=charge,
        donor=donor,
        acceptor=acceptor,
        hydrophobic=hydrophobic,
        aromatic=aromatic,
    )


HBOND_SEARCH_RADIUS = 1.9
HYDROXYL_ANGLE_DEG = 109.5
TYR_PLANE_TOLERANCE_DEG = 30.0
HIS_TAUTOMER_PROTONATED = {
    "HID": {"ND1"},
    "HIE": {"NE2"},
    "HIP": {"ND1", "NE2"},
}
HIS_RING_NEIGHBORS = {
    "ND1": {"CG", "CE1"},
    "NE2": {"CD2", "CE1"},
}
TYR_RING_ATOMS = {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}
STANDARD_AMINO_ACIDS = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP",
}


def estimate_hbond_directions(atoms: list[Atom]) -> list[Atom]:
    """Fill ``donor_dirs``/``acceptor_dirs`` from heavy-atom geometry.

    PDB hydrogens are dropped at parse, so these are estimates. Sites with a
    well-defined heavy-atom frame get one direction (backbone N/O, ASN/GLN,
    LYS, ARG, named His tautomers); rotors get a small set (hydroxyl H at six
    azimuths, Tyr restricted to the ring plane; carboxylates two in-plane lone
    pairs). Sites with no heavy-atom-derivable orientation — generic HIS, Met /
    Cys sulfur, HETATM — stay isotropic (``None``).
    """
    if not atoms:
        return []
    coords = np.vstack([atom.coord for atom in atoms])
    neighbors = _neighbor_indices(coords, HBOND_SEARCH_RADIUS)
    updated: list[Atom] = []
    for index, atom in enumerate(atoms):
        donor_dirs, acceptor_dirs = _site_directions(atoms, neighbors[index], index)
        if donor_dirs is None and acceptor_dirs is None:
            updated.append(atom)
        else:
            updated.append(
                replace(atom, donor_dirs=donor_dirs, acceptor_dirs=acceptor_dirs)
            )
    return updated


def _site_directions(
    atoms: list[Atom], neighbors: np.ndarray, index: int
) -> tuple[np.ndarray | None, np.ndarray | None]:
    atom = atoms[index]
    residue = atom.residue.upper()
    name = atom.name.upper()

    def position(other: int) -> np.ndarray:
        return atoms[other].coord

    def find(names: set[str], residue_id: int | None = None) -> int | None:
        for other in neighbors:
            candidate = atoms[int(other)]
            if candidate.name.upper() not in names or candidate.chain != atom.chain:
                continue
            if residue_id is not None and candidate.residue_id != residue_id:
                continue
            return int(other)
        return None

    def as_row(direction: np.ndarray | None) -> np.ndarray | None:
        return None if direction is None else direction.reshape(1, 3)

    donor_dirs: np.ndarray | None = None
    acceptor_dirs: np.ndarray | None = None

    if name == "N" and residue != "PRO" and residue in STANDARD_AMINO_ACIDS:
        ca = find({"CA"})
        c_previous = find({"C"}, residue_id=atom.residue_id - 1)
        if ca is not None and c_previous is not None:
            to_ca = _unit(position(ca) - atom.coord)
            to_c_prev = _unit(position(c_previous) - atom.coord)
            if to_ca is not None and to_c_prev is not None:
                donor_dirs = as_row(_unit(-(to_ca + to_c_prev)))
    elif name == "O" and residue in STANDARD_AMINO_ACIDS:
        carbon = find({"C"})
        if carbon is not None:
            acceptor_dirs = as_row(_unit(atom.coord - position(carbon)))
    elif (residue, name) in {("ASN", "OD1"), ("GLN", "OE1")}:
        carbon = find({"CG", "CD"})
        if carbon is not None:
            acceptor_dirs = as_row(_unit(atom.coord - position(carbon)))
    elif (residue, name) in {("ASN", "ND2"), ("GLN", "NE2")}:
        carbon = find({"CG", "CD"})
        if carbon is not None:
            donor_dirs = as_row(_unit(atom.coord - position(carbon)))
    elif residue == "LYS" and name == "NZ":
        carbon = find({"CE"})
        if carbon is not None:
            donor_dirs = as_row(_unit(atom.coord - position(carbon)))
    elif residue == "ARG" and name in {"NH1", "NH2"}:
        carbon = find({"CZ"})
        if carbon is not None:
            donor_dirs = as_row(_unit(atom.coord - position(carbon)))
    elif residue == "ARG" and name == "NE":
        cd = find({"CD"})
        cz = find({"CZ"})
        if cd is not None and cz is not None:
            to_cd = _unit(position(cd) - atom.coord)
            to_cz = _unit(position(cz) - atom.coord)
            if to_cd is not None and to_cz is not None:
                donor_dirs = as_row(_unit(-(to_cd + to_cz)))
    elif residue in HIS_TAUTOMER_PROTONATED and name in HIS_TAUTOMER_PROTONATED[residue]:
        expected = HIS_RING_NEIGHBORS[name]
        vectors = [
            _unit(position(int(other)) - atom.coord)
            for other in neighbors
            if atoms[int(other)].name.upper() in expected
        ]
        vectors = [vector for vector in vectors if vector is not None]
        if len(vectors) == 2:
            donor_dirs = as_row(_unit(-(vectors[0] + vectors[1])))
    elif residue in {"SER", "THR", "TYR"} and name in {"OG", "OG1", "OH"}:
        carbon_name = "CZ" if residue == "TYR" else "CB"
        carbon = find({carbon_name})
        if carbon is not None:
            axis = _unit(position(carbon) - atom.coord)
            normal = _tyr_ring_normal(atoms, atom) if residue == "TYR" else None
            hydroxyl = _hydroxyl_directions(axis, normal)
            if hydroxyl:
                donor_dirs = np.vstack(hydroxyl)
    elif (residue, name) in {
        ("ASP", "OD1"),
        ("ASP", "OD2"),
        ("GLU", "OE1"),
        ("GLU", "OE2"),
    }:
        carbon_name = "CG" if residue == "ASP" else "CD"
        oxygen_names = {"OD1", "OD2"} if residue == "ASP" else {"OE1", "OE2"}
        carbon = find({carbon_name})
        # The two carboxylate oxygens are ~2.2 A apart, beyond the H-bond
        # search radius, so find the partner by residue instead of proximity.
        partner = _same_residue_atom(atoms, atom, oxygen_names - {name})
        if carbon is not None and partner is not None:
            # Lone pairs point outward along the C-O bond, as for the backbone
            # O and ASN/GLN carbonyl acceptors.
            axis = _unit(atom.coord - position(carbon))
            partner_vec = _unit(position(partner) - atom.coord)
            if axis is not None and partner_vec is not None:
                in_plane = _unit(partner_vec - np.dot(partner_vec, axis) * axis)
                if in_plane is not None:
                    angle = np.radians(60.0)
                    acceptor_dirs = np.vstack(
                        (
                            np.cos(angle) * axis + np.sin(angle) * in_plane,
                            np.cos(angle) * axis - np.sin(angle) * in_plane,
                        )
                    )

    return donor_dirs, acceptor_dirs


def _hydroxyl_directions(
    axis: np.ndarray | None, ring_normal: np.ndarray | None, count: int = 6
) -> list[np.ndarray]:
    axis = _unit(axis)
    if axis is None:
        return []
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = _unit(np.cross(axis, helper))
    if e1 is None:
        return []
    e2 = np.cross(axis, e1)
    theta = np.radians(HYDROXYL_ANGLE_DEG)
    plane_limit = np.sin(np.radians(TYR_PLANE_TOLERANCE_DEG))
    directions: list[np.ndarray] = []
    for step in range(count):
        phi = 2.0 * np.pi * step / count
        direction = np.cos(theta) * axis + np.sin(theta) * (
            np.cos(phi) * e1 + np.sin(phi) * e2
        )
        if ring_normal is not None and abs(float(direction @ ring_normal)) > plane_limit:
            continue
        unit = _unit(direction)
        if unit is not None:
            directions.append(unit)
    return directions


def _same_residue_atom(atoms: list[Atom], atom: Atom, names: set[str]) -> int | None:
    for index, other in enumerate(atoms):
        if (
            other.chain == atom.chain
            and other.residue_id == atom.residue_id
            and other.name.upper() in names
        ):
            return index
    return None


def _tyr_ring_normal(atoms: list[Atom], atom: Atom) -> np.ndarray | None:
    points = [
        other.coord
        for other in atoms
        if other.chain == atom.chain
        and other.residue_id == atom.residue_id
        and other.name.upper() in TYR_RING_ATOMS
    ]
    if len(points) < 3:
        return None
    centered = np.vstack(points)
    centered = centered - centered.mean(axis=0)
    _, _, vh = np.linalg.svd(centered)
    return _unit(vh[-1])


def _neighbor_indices(coords: np.ndarray, max_distance: float, chunk: int = 512) -> list[np.ndarray]:
    count = coords.shape[0]
    indices: list[np.ndarray] = []
    rows = np.arange(count)
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        diff = coords[start:stop, None, :] - coords[None, :, :]
        distance = np.linalg.norm(diff, axis=2)
        for offset in range(stop - start):
            row = start + offset
            close = np.nonzero((distance[offset] <= max_distance) & (rows != row))[0]
            indices.append(close)
    return indices


def _unit(vector: np.ndarray | None) -> np.ndarray | None:
    if vector is None:
        return None
    array = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(array))
    if norm < 1e-8:
        return None
    return array / norm

