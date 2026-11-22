"""Candidate scoring against the pocket field.

Scores a 3D candidate molecule by its interaction-energy fit to the field
plus a steric clash term (lower is better). The field and clash components
are normalised to [0, 1]; the final score is their weighted sum plus a mild
heavy-atom penalty (weights sum to 0.70). In anchored growth the field term
is averaged over the grown atoms only, since the docked anchor is constant
across candidates. Also holds the atom-type probe/radius tables used for
field evaluation.
"""

from __future__ import annotations

from typing import Any

import numpy as np


LIGAND_RADII = {
    6: 1.70,
    7: 1.55,
    8: 1.52,
    9: 1.47,
    15: 1.80,
    16: 1.80,
    17: 1.75,
    35: 1.85,
    53: 1.98,
}

# Scale for the heavy-atom prior: a molecule with this many heavy atoms
# contributes its full `size_prior` weight. This is only a reference, not a
# cap — larger molecules exceed `size_prior`, and the effective per-atom
# strength is `size_prior / SIZE_REFERENCE_HEAVY_ATOMS`. The 0.05 default was
# calibrated on single-arm growth candidates (37-54 heavy atoms, where the
# prior contributes 0.026-0.039). A ~70-heavy-atom linker contributes ~40%
# more at the same setting, so use about 0.034 there to match the calibrated
# absolute strength.
SIZE_REFERENCE_HEAVY_ATOMS = 70.0

PROBE_BY_ATOM = {
    6: ["hydrophobic", "aromatic"],
    7: ["hbond_acceptor", "hbond_donor", "positive"],
    8: ["hbond_acceptor", "negative"],
    9: ["hbond_acceptor", "hydrophobic"],
    15: ["hydrophobic"],
    16: ["hydrophobic", "hbond_acceptor"],
    17: ["hydrophobic"],
    35: ["hydrophobic"],
    53: ["hydrophobic"],
}


def _score_candidate(
    mol: Any,
    center: np.ndarray,
    shells: np.ndarray,
    directions: np.ndarray,
    energies: np.ndarray,
    probe_names: list[str],
    pocket_atoms: list[dict[str, Any]],
    field_mins: np.ndarray,
    field_ranges: np.ndarray,
    clash_cap: float = 0.5,
    conf_id: int = 0,
    clash_atom_indices: Any = None,
    clash_top_k: int = 3,
    field_atom_indices: Any = None,
    size_prior: float = 0.05,
) -> dict[str, float | None]:
    """Score a candidate molecule against the pocket field.

    Most components are normalised to [0, 1] where 0 = best; the final score
    is a weighted sum with weights 0.35 + 0.30 + 0.05 = 0.70.

    Field score
    -----------
    Per-atom field energy normalised to [0, 1] using a fixed 50 kcal/mol cap
    above the per-(probe, shell) minimum:  norm = (raw - min) / 50, clipped.
    The cap avoids compression by the VDW repulsive wall (~10^6 kcal/mol).
    field_score = mean(norm) across ``field_atom_indices`` when given, else
    across all heavy atoms. In anchored growth the docked anchor is identical
    across candidates, so averaging over the whole molecule mostly measures
    the constant anchor and dilutes the part being designed; the caller passes
    the grown atom indices instead. The whole-molecule mean is still returned
    as ``field_score_whole`` for diagnostics. De-novo has no fixed anchor (the
    whole molecule moves), so field_atom_indices stays ``None``.

    Clash score
    -----------
    Per-atom steric severity c_i = max over pocket atoms of w * overlap²,
    overlap = r_pocket + r_ligand - 0.45 - d (Å); backbone w = 1, sidechain
    w = 0.3 (sidechains yield). The molecular clash term C is the mean of the
    clash_top_k largest c_i — a fixed-count top-k mean so a single severe
    penetration cannot be diluted away by a large, otherwise-clean molecule.
    clash_score = C / (C + clash_cap): monotone, bounded in [0, 1), never
    hard-clipped. clash_max_atom (the single worst atom severity) is returned
    separately for a hard per-atom rejection gate.

    Only atoms in ``clash_atom_indices`` contribute to clash (default: all
    heavy atoms). In anchored growth the docked anchor pose is constant, so
    its clash is not candidate-discriminative; the caller passes the grown
    atom indices instead.

    Final score
    -----------
    score = (
        0.35 * field_score
        + 0.30 * clash_score
        + size_prior * (n_heavy / SIZE_REFERENCE_HEAVY_ATOMS)
    )

    ``size_prior`` defaults to 0.05: a mild compactness preference, small next
    to the field and clash terms so size does not drive the ranking. That
    default was calibrated on 37-54 heavy-atom single-arm growth; for
    ~70-heavy-atom linker designs the term is ~40% larger in absolute terms,
    so lower it to about 0.034 to keep the same strength.

    Sector match is computed separately (z-scored then sigmoid-normalised)
    and used for fragment selection, but NOT included in the final score
    due to 0.93 correlation with field_score.

    Parameters
    ----------
    clash_cap : float
        Severity C (Å²) at which the normalised clash score reaches 0.5.
    clash_atom_indices : iterable of int, optional
        Atom indices eligible for the clash term. ``None`` uses all heavy atoms.
    clash_top_k : int
        Number of worst per-atom severities averaged into C.
    field_atom_indices : iterable of int, optional
        Atom indices whose field norms are averaged into ``field_score``.
        ``None`` averages all heavy atoms.
    size_prior : float
        Weight of the heavy-atom penalty ``n_heavy / SIZE_REFERENCE_HEAVY_ATOMS``
        in the final score (see the module comment on calibrated strength).
    """
    BACKBONE_NAMES = {'N', 'CA', 'C', 'O', 'H', 'HA', 'OXT'}
    sidechain_flex = 0.3
    conf = mol.GetConformer(conf_id)
    probe_index = {name: index for index, name in enumerate(probe_names)}
    field_terms = []
    field_subset_terms = []
    severities: list[float] = []
    clash_bb = 0.0
    clash_sc = 0.0

    pocket_coords = np.asarray([atom["coord"] for atom in pocket_atoms], dtype=np.float64)
    pocket_radii = np.asarray([atom.get("radius", 1.7) for atom in pocket_atoms], dtype=np.float64)
    is_backbone = np.array(
        [atom.get("name", "X") in BACKBONE_NAMES for atom in pocket_atoms],
        dtype=bool,
    )
    pocket_weight = np.where(is_backbone, 1.0, sidechain_flex)
    clash_set = None if clash_atom_indices is None else {int(i) for i in clash_atom_indices}
    field_set = None if field_atom_indices is None else {int(i) for i in field_atom_indices}
    n_heavy = 0

    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        n_heavy += 1
        idx = atom.GetIdx()
        pos = np.asarray(list(conf.GetAtomPosition(idx)), dtype=np.float64)
        vec = pos - center
        radius = np.linalg.norm(vec)
        if radius < 1e-8:
            continue
        direction = vec / radius
        shell_idx = int(np.argmin(np.abs(shells - radius)))
        sample_idx = int(np.argmax(np.einsum("ij,j->i", directions, direction, optimize=False)))
        compatible = [
            probe_index[name]
            for name in PROBE_BY_ATOM.get(atom.GetAtomicNum(), ["hydrophobic"])
            if name in probe_index
        ]
        if compatible:
            raw = float(np.min(energies[compatible, shell_idx, sample_idx]))
            # Normalise to [0, 1] using the per-(probe, shell) min/max range.
            # We take the best (lowest) compatible probe at this position.
            best_probe = int(np.argmin(energies[compatible, shell_idx, sample_idx]))
            pidx = compatible[best_probe]
            norm = (raw - field_mins[pidx, shell_idx]) / field_ranges[pidx, shell_idx]
            norm = max(0.0, min(1.0, float(norm)))  # clip for safety
            field_terms.append(norm)
            if field_set is not None and idx in field_set:
                field_subset_terms.append(norm)

        if len(pocket_coords) and (clash_set is None or idx in clash_set):
            ligand_radius = LIGAND_RADII.get(atom.GetAtomicNum(), 1.70)
            distances = np.linalg.norm(pocket_coords - pos[None, :], axis=1)
            overlap2 = np.maximum(0.0, pocket_radii + ligand_radius - 0.45 - distances) ** 2
            clash_bb += float(np.sum(overlap2[is_backbone]))
            clash_sc += float(np.sum(overlap2[~is_backbone]))
            severities.append(float(np.max(pocket_weight * overlap2)))

    field_whole = float(np.mean(field_terms)) if field_terms else 0.0
    if field_set is not None and field_subset_terms:
        field_grown: float | None = float(np.mean(field_subset_terms))
        field_score = field_grown
    else:
        field_grown = None
        field_score = field_whole
    if severities:
        ordered = np.sort(np.asarray(severities, dtype=np.float64))[::-1]
        k = max(1, min(int(clash_top_k), ordered.size))
        clash_raw = float(ordered[:k].mean())
        clash_max_atom = float(ordered[0])
    else:
        clash_raw = 0.0
        clash_max_atom = 0.0
    clash_norm = clash_raw / (clash_raw + clash_cap) if clash_raw > 0.0 else 0.0
    # Size prior scale (see SIZE_REFERENCE_HEAVY_ATOMS): not a cap.
    heavy_penalty = n_heavy / SIZE_REFERENCE_HEAVY_ATOMS

    score = 0.35 * field_score + 0.30 * clash_norm + size_prior * heavy_penalty
    return {
        "field_score": field_score,
        "field_score_whole": field_whole,
        "field_score_grown": field_grown,
        "size_prior": size_prior,
        "clash_score": clash_norm,
        "clash_score_raw": clash_raw,
        "clash_max_atom": clash_max_atom,
        "clash_score_bb": clash_bb,
        "clash_score_sc": clash_sc,
        "score": score,
    }


def _record_rejection(rejections: dict[str, int], reason: str) -> None:
    rejections[reason] = rejections.get(reason, 0) + 1


def _dedupe_scored_candidates(
    candidates: list[tuple[dict[str, Any], Any]],
    rejections: dict[str, int],
) -> list[tuple[dict[str, Any], Any]]:
    seen: set[str] = set()
    deduped = []
    for candidate in candidates:
        smiles = candidate[0]["smiles"]
        if smiles in seen:
            _record_rejection(rejections, "duplicate_smiles_after_scoring")
            continue
        seen.add(smiles)
        deduped.append(candidate)
    return deduped
