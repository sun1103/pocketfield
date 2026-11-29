from __future__ import annotations

from typing import Any

import numpy as np

from pocketfield.atoms import Atom
from pocketfield.probes import Probe


def compute_field(
    pocket_atoms: list[Atom],
    points: np.ndarray,
    probes: list[Probe],
    dielectric: float = 20.0,
    vdw_cap: float = 20.0,
    directional: bool = False,
    hbond_angle_cutoff: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return energies and Cartesian energy gradients for probes/shells/samples.

    ``vdw_cap`` clips the per-pair Lennard-Jones repulsion at +``vdw_cap``
    kcal/mol (with a zero gradient in the capped region). The raw 12-6 wall
    reaches ~10^7 kcal/mol for grid points inside a pocket atom; the cap only
    bounds that region — it does not touch the attractive well or dipole /
    H-bond terms, and leaves the 50 kcal/mol field-score normalisation
    unchanged. Set ``vdw_cap <= 0`` to disable (hard wall).

    ``directional`` gates the H-bond well by the angle between the probe-atom
    vector and the atom's estimated H-bond direction(s) (``Atom.donor_dirs`` /
    ``Atom.acceptor_dirs``). The best-aligned direction of each set is used;
    atoms without directions stay isotropic. Off by default (bit-identical).
    """
    (
        atom_coords,
        atom_radii,
        atom_eps,
        atom_charges,
        atom_donor,
        atom_acceptor,
        atom_hydrophobic,
    ) = _atom_arrays(pocket_atoms)

    flat_points = points.reshape(-1, 3)
    n_probes = len(probes)
    n_points = flat_points.shape[0]
    energies = np.zeros((n_probes, n_points), dtype=np.float64)
    gradients = np.zeros((n_probes, n_points, 3), dtype=np.float64)

    donor_dirs = donor_mask = acceptor_dirs = acceptor_mask = None
    if directional:
        donor_dirs, donor_mask = _atom_direction_arrays(pocket_atoms, "donor_dirs")
        acceptor_dirs, acceptor_mask = _atom_direction_arrays(pocket_atoms, "acceptor_dirs")

    for probe_index, probe in enumerate(probes):
        energy, gradient = _probe_energy_gradient(
            flat_points,
            atom_coords,
            atom_radii,
            atom_eps,
            atom_charges,
            atom_donor,
            atom_acceptor,
            atom_hydrophobic,
            probe,
            dielectric,
            vdw_cap,
            donor_dirs=donor_dirs,
            donor_mask=donor_mask,
            acceptor_dirs=acceptor_dirs,
            acceptor_mask=acceptor_mask,
            hbond_angle_cutoff=hbond_angle_cutoff,
        )
        energies[probe_index] = energy
        gradients[probe_index] = gradient

    shell_count, sample_count, _ = points.shape
    return (
        energies.reshape(n_probes, shell_count, sample_count),
        gradients.reshape(n_probes, shell_count, sample_count, 3),
    )


def evaluate_points(
    pocket_atoms: list[Any],
    points: np.ndarray,
    probes: list[Probe],
    dielectric: float = 20.0,
    vdw_cap: float = 20.0,
    directional: bool = False,
    hbond_angle_cutoff: float = 60.0,
) -> np.ndarray:
    """Probe energies at arbitrary Cartesian points, shape ``(n_probes, N)``.

    ``pocket_atoms`` may be ``Atom`` objects or the metadata.json dicts written
    by ``build`` (epsilon is recovered from the element table, which is exactly
    how the build typed the atoms).
    """
    flat = np.asarray(points, dtype=np.float64).reshape(1, -1, 3)
    energies, _gradients = compute_field(
        pocket_atoms,
        flat,
        probes,
        dielectric,
        vdw_cap,
        directional=directional,
        hbond_angle_cutoff=hbond_angle_cutoff,
    )
    return energies[:, 0, :]


def _atom_arrays(
    atoms: list[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(coords, radii, epsilons, charges, donor, acceptor, hydrophobic) arrays."""
    from pocketfield.atoms import ATOM_EPSILON

    coords: list[np.ndarray] = []
    radii: list[float] = []
    epsilons: list[float] = []
    charges: list[float] = []
    donor: list[bool] = []
    acceptor: list[bool] = []
    hydrophobic: list[bool] = []
    for atom in atoms:
        if isinstance(atom, dict):
            coords.append(np.asarray(atom["coord"], dtype=np.float64))
            radii.append(float(atom.get("radius", 1.70)))
            epsilon = atom.get("epsilon")
            if epsilon is None:
                epsilon = ATOM_EPSILON.get(str(atom.get("element", "C")).upper(), 0.10)
            epsilons.append(float(epsilon))
            charges.append(float(atom.get("charge", 0.0)))
            donor.append(bool(atom.get("donor", False)))
            acceptor.append(bool(atom.get("acceptor", False)))
            hydrophobic.append(bool(atom.get("hydrophobic", False)))
        else:
            coords.append(np.asarray(atom.coord, dtype=np.float64))
            radii.append(float(atom.radius))
            epsilons.append(float(atom.epsilon))
            charges.append(float(atom.charge))
            donor.append(bool(atom.donor))
            acceptor.append(bool(atom.acceptor))
            hydrophobic.append(bool(atom.hydrophobic))
    return (
        np.vstack(coords),
        np.asarray(radii, dtype=np.float64),
        np.asarray(epsilons, dtype=np.float64),
        np.asarray(charges, dtype=np.float64),
        np.asarray(donor, dtype=bool),
        np.asarray(acceptor, dtype=bool),
        np.asarray(hydrophobic, dtype=bool),
    )


def _atom_direction_arrays(
    atoms: list[Any], key: str
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Padded per-atom direction sets ``(n_atoms, k, 3)`` and validity mask.

    Accepts ``Atom`` objects or metadata dicts. Returns ``(None, None)`` when no
    atom carries the attribute, so directional mode falls back to isotropic.
    """
    rows: list[np.ndarray | None] = []
    for atom in atoms:
        raw = atom.get(key) if isinstance(atom, dict) else getattr(atom, key, None)
        if raw is None:
            rows.append(None)
            continue
        array = np.asarray(raw, dtype=np.float64)
        if array.ndim == 1:
            array = array.reshape(1, 3)
        if array.size == 0:
            rows.append(None)
            continue
        norm = np.linalg.norm(array, axis=1)
        good = norm > 1e-8
        if not np.any(good):
            rows.append(None)
            continue
        rows.append(array[good] / norm[good][:, None])
    width = max((row.shape[0] for row in rows if row is not None), default=0)
    if width == 0:
        return None, None
    directions = np.zeros((len(rows), width, 3), dtype=np.float64)
    mask = np.zeros((len(rows), width), dtype=bool)
    for index, row in enumerate(rows):
        if row is None:
            continue
        directions[index, : row.shape[0]] = row
        mask[index, : row.shape[0]] = True
    return directions, mask


def _angular_factor(
    unit: np.ndarray,
    directions: np.ndarray,
    mask: np.ndarray,
    cutoff_deg: float,
) -> np.ndarray:
    """Best-aligned angular weight in ``[0, 1]``, shape ``(n_points, n_atoms)``.

    ``unit`` points from each atom to the probe. A direction reaching the
    cutoff cosine or beyond is fully open (1); the opposite side is closed (0).
    Atoms without any direction slot stay isotropic (1).
    """
    cos_cutoff = np.cos(np.radians(cutoff_deg))
    denom = max(1.0 - cos_cutoff, 1e-8)
    cosine = np.einsum("pnc,nkc->pnk", unit, directions)
    scaled = np.clip((cosine - cos_cutoff) / denom, 0.0, 1.0)
    best = scaled.max(axis=2)
    has_direction = mask.any(axis=1)
    return np.where(has_direction[None, :], best, 1.0)


def _probe_energy_gradient(
    points: np.ndarray,
    atom_coords: np.ndarray,
    atom_radii: np.ndarray,
    atom_eps: np.ndarray,
    atom_charges: np.ndarray,
    atom_donor: np.ndarray,
    atom_acceptor: np.ndarray,
    atom_hydrophobic: np.ndarray,
    probe: Probe,
    dielectric: float,
    vdw_cap: float = 20.0,
    donor_dirs: np.ndarray | None = None,
    donor_mask: np.ndarray | None = None,
    acceptor_dirs: np.ndarray | None = None,
    acceptor_mask: np.ndarray | None = None,
    hbond_angle_cutoff: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
    energy = np.zeros(points.shape[0], dtype=np.float64)
    gradient = np.zeros((points.shape[0], 3), dtype=np.float64)
    chunk_size = 4096

    for start in range(0, points.shape[0], chunk_size):
        stop = min(start + chunk_size, points.shape[0])
        chunk = points[start:stop]
        diff = chunk[:, None, :] - atom_coords[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        safe_dist = np.maximum(dist, 0.75)
        unit = diff / safe_dist[:, :, None]

        sigma = probe.radius + atom_radii
        epsilon = np.sqrt(probe.epsilon * atom_eps)
        ratio = sigma[None, :] / safe_dist
        ratio6 = ratio**6
        ratio12 = ratio6**2

        lj_energy = epsilon[None, :] * (ratio12 - 2.0 * ratio6)
        d_lj_dr = epsilon[None, :] * (-12.0 * ratio12 / safe_dist + 12.0 * ratio6 / safe_dist)
        if vdw_cap > 0.0:
            capped = lj_energy > vdw_cap
            lj_energy = np.where(capped, vdw_cap, lj_energy)
            d_lj_dr = np.where(capped, 0.0, d_lj_dr)

        total_pair_energy = lj_energy
        total_d_dr = d_lj_dr

        if probe.charge != 0.0:
            coulomb = 332.0636 * probe.charge * atom_charges[None, :] / (dielectric * safe_dist)
            coulomb = np.clip(coulomb, -20.0, 20.0)
            d_coulomb_dr = -332.0636 * probe.charge * atom_charges[None, :] / (
                dielectric * safe_dist**2
            )
            active = atom_charges != 0.0
            total_pair_energy = total_pair_energy + np.where(active[None, :], coulomb, 0.0)
            total_d_dr = total_d_dr + np.where(active[None, :], d_coulomb_dr, 0.0)

        hbond_mask = np.zeros(atom_acceptor.shape, dtype=bool)
        if probe.donor:
            hbond_mask = np.logical_or(hbond_mask, atom_acceptor)
        if probe.acceptor:
            hbond_mask = np.logical_or(hbond_mask, atom_donor)
        if np.any(hbond_mask):
            hbond_energy, hbond_d_dr = _gaussian_well(
                safe_dist,
                center=sigma[None, :] + 0.15,
                width=0.45,
                strength=probe.hbond_strength,
            )
            factor = None
            if acceptor_dirs is not None and probe.donor:
                factor = np.where(
                    atom_acceptor[None, :],
                    _angular_factor(unit, acceptor_dirs, acceptor_mask, hbond_angle_cutoff),
                    1.0,
                )
            if donor_dirs is not None and probe.acceptor:
                donor_factor = np.where(
                    atom_donor[None, :],
                    _angular_factor(unit, donor_dirs, donor_mask, hbond_angle_cutoff),
                    1.0,
                )
                factor = donor_factor if factor is None else factor * donor_factor
            if factor is not None:
                hbond_energy = hbond_energy * factor
                hbond_d_dr = hbond_d_dr * factor
            total_pair_energy = total_pair_energy + np.where(hbond_mask[None, :], hbond_energy, 0.0)
            total_d_dr = total_d_dr + np.where(hbond_mask[None, :], hbond_d_dr, 0.0)

        if probe.hydrophobic and np.any(atom_hydrophobic):
            hydro_energy, hydro_d_dr = _gaussian_well(
                safe_dist,
                center=sigma[None, :] + 0.35,
                width=0.75,
                strength=probe.hydrophobic_strength,
            )
            total_pair_energy = total_pair_energy + np.where(
                atom_hydrophobic[None, :], hydro_energy, 0.0
            )
            total_d_dr = total_d_dr + np.where(atom_hydrophobic[None, :], hydro_d_dr, 0.0)

        energy[start:stop] = np.sum(total_pair_energy, axis=1)
        gradient[start:stop] = np.sum(total_d_dr[:, :, None] * unit, axis=1)

    return energy, gradient


def _gaussian_well(
    dist: np.ndarray,
    center: np.ndarray,
    width: float,
    strength: float,
) -> tuple[np.ndarray, np.ndarray]:
    delta = dist - center
    exponent = -((delta / width) ** 2)
    well = -strength * np.exp(exponent)
    d_dr = well * (-2.0 * delta / (width**2))
    return well, d_dr
