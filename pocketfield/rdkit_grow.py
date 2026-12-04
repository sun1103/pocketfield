"""Fragment/linker growth: the ``pocketfield grow`` orchestrator.

This module is the thin entry point that ties the growth pipeline together:
loading libraries, building feature vectors, ranking fragments/linkers,
assigning sectors to anchor dummies, generating growth requests, assembling
and scoring 3D candidates, and writing the ranked outputs.

The individual pieces live in :mod:`pocketfield.library`,
:mod:`pocketfield.features`, :mod:`pocketfield.geometry`,
:mod:`pocketfield.assembly`, :mod:`pocketfield.scoring`, and
:mod:`pocketfield.growth`. Several names are re-exported here for backward
compatibility with the pre-split single-file layout.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np

from pocketfield.attention import cross_attention_refine
from pocketfield.field import evaluate_points
from pocketfield.io import write_json

from pocketfield.assembly import (
    _align_candidate_to_field,
    _assemble_molecule,
    _axis_angle,
    _clear_attachment_double_bond_stereo,
    _count_bad_bonds,
    _formed_bond_disallowed,
    _strip_isotopes,
)
from pocketfield.features import (
    _fragment_features,
    _linker_features,
    _load_vina_lookup,
    _rank_fragments_by_sector,
    _rank_linkers_by_sector,
    _reference_screening_report,
    _reference_sector_coefficients,
    _score_vector_match,  # noqa: F401  (re-export for scripts/demo_attention.py)
    _sector_coefficients,
    _vector_payload,
)
from pocketfield.geometry import (
    _all_sector_geometry,
    _anchor_coord_map,
    _anchor_frozen_indices,
    _anchor_maps,
    _anchor_pose,
    _dummy_assignment_payload,
    _dummy_sector_assignments,
    _fit_to_coord_map,
    _linker_anchor_mapping,
    _linker_attachment_coord_map,
    _local_sector_assignments,
    _reference_occupied_sectors,
)
from pocketfield.growth import (
    _growth_requests,
    _linker_n_heavy,
    _load_linker_span_cache,
    _sample_linker_spans,
    _save_linker_span_cache,
)
from pocketfield.library import (
    _validate_fragment_library,
    _validate_linker_library,
    load_fragments,
    load_linkers,
)
from pocketfield.probes import Probe
from pocketfield.sphere import parse_float_list
from pocketfield.scoring import (
    DEFAULT_ENSEMBLE_KT,
    ENSEMBLE_MODES,
    _clash_only,
    _dedupe_scored_candidates,
    _record_rejection,
    _score_candidate,  # noqa: F401  (re-export for scripts/score_docked.py)
    aggregate_conformer_components,
)


def _anchor_jitter_transform(
    rng: np.random.Generator, translation: float, rotation_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a small rigid transform: random-axis rotation and a ball translation.

    The rotation angle is uniform in [0, rotation_deg]; the translation is uniform
    inside a ball of radius ``translation`` Angstrom. Returns (rotation, displacement)
    with the convention x' = R x + displacement.
    """
    axis = rng.normal(size=3)
    norm = float(np.linalg.norm(axis))
    axis = axis / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0])
    angle = np.deg2rad(float(rng.uniform(0.0, rotation_deg)))
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    k = 1.0 - c
    rotation = np.array(
        [
            [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
            [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
            [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
        ]
    )
    direction = rng.normal(size=3)
    dnorm = float(np.linalg.norm(direction))
    direction = direction / dnorm if dnorm > 1e-12 else np.array([0.0, 0.0, 1.0])
    displacement = direction * translation * float(rng.uniform()) ** (1.0 / 3.0)
    return rotation, displacement


def _apply_rigid_transform(
    conf: Any, pivot: np.ndarray, rotation: np.ndarray, displacement: np.ndarray
) -> None:
    """Rotate conformer coordinates about ``pivot`` then translate, in place."""
    positions = np.asarray(conf.GetPositions(), dtype=np.float64)
    conf.SetPositions((positions - pivot) @ rotation.T + pivot + displacement)


def grow_candidates(
    field_path: str | Path,
    plan_path: str | Path,
    metadata_path: str | Path,
    out_dir: str | Path,
    anchor_smiles: str,
    anchor_structure: str | Path | None,
    sectors_per_dummy: int,
    dummy_angle_cutoff: float,
    connect_anchor_dummies: bool,
    linker_distance_tolerance: float,
    linker_conformers: int,
    max_candidates: int,
    top_sectors: int,
    fragments_per_sector: int,
    growth_depth: int,
    request_limit: int,
    include_pairs: bool,
    fragment_library: str | Path | None,
    linker_library: str | Path | None,
    max_heavy_atoms: int | None,
    max_linker_atoms: int | None,
    max_clash_score: float,
    max_clash_atom: float,
    max_field_score: float | None,
    sector_match_weight: float,
    retro_rules: str | Path | None,
    retro_script: str | Path | None,
    random_seed: int,
    mode: str = "auto",
    cross_attention_weight: float = 0.0,
    reference_ligand: str | Path | None = None,
    conformers: int = 10,
    size_prior: float = 0.05,
    score_ensemble: str = "best",
    ensemble_kt: float = DEFAULT_ENSEMBLE_KT,
    clash_quantile: float = 90.0,
    relax_in_pocket: bool = False,
    relax_iters: int = 60,
    relax_strain_weight: float = 1.0,
    anchor_jitter: int = 0,
    anchor_jitter_translation: float = 0.3,
    anchor_jitter_rotation: float = 5.0,
    anchor_jitter_seed: int = 17,
    jitter_lambda: float = 1.0,
    funnel_keep: int = 0,
    pose_refine: bool = False,
    pose_refine_iters: int = 60,
    linker_fit_rmsd_tolerance: float = 3.0,
    diversity_threshold: float = 1.0,
    drop_2d: bool = True,
    reachable_sectors: bool = False,
    reachable_angle: float = 30.0,
    local_sectors: bool = False,
    local_directions: int = 64,
    local_radii: str = "1.5,2.5,3.5,4.5",
    branch_fragments: str | Path | None = None,
    feature_log: str | Path | None = None,
    expand_attachment_stereo: bool = False,
) -> dict[str, Any]:
    try:
        from rdkit import Chem, Geometry
        from rdkit.Chem import AllChem
        from rdkit import DataStructs
        from rdkit.Chem import rdFingerprintGenerator
    except ImportError as exc:
        raise RuntimeError(
            "RDKit is required for 'pocketfield grow'. Run in a Python environment that has "
            "RDKit installed, for example: python -m pocketfield.cli grow ..."
        ) from exc

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    score_ensemble = score_ensemble.lower()
    if score_ensemble not in ENSEMBLE_MODES:
        raise ValueError(
            f"Unknown score ensemble mode: {score_ensemble!r} (choose from {ENSEMBLE_MODES})."
        )
    if anchor_jitter < 0:
        raise ValueError("--anchor-jitter must be >= 0.")
    if anchor_jitter > 0:
        if anchor_structure is None:
            raise ValueError(
                "--anchor-jitter requires --anchor-structure (anchored growth only)."
            )
        if score_ensemble != "best":
            raise ValueError(
                "--anchor-jitter composes with --score-ensemble best only; "
                f"got {score_ensemble!r}."
            )
    if funnel_keep < 0:
        raise ValueError("--funnel-keep must be >= 0.")

    field = np.load(field_path, allow_pickle=False)
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    retro_validator = _load_retro_validator(retro_rules, retro_script)

    center = np.asarray(field["center"], dtype=np.float64)
    shells = np.asarray(field["shells"], dtype=np.float64)
    directions = np.asarray(field["directions"], dtype=np.float64)
    energies = np.asarray(field["energies"], dtype=np.float64)
    probe_names = [str(item) for item in field["probe_names"].tolist()]
    sector_ids = np.asarray(field["sector_ids"], dtype=np.int32)
    sector_centers = np.asarray(field["sector_centers"], dtype=np.float64)
    pocket_atoms = metadata.get("pocket_atoms", [])

    # Resolve growth mode early so linker features/rankings are computed and
    # written only when bridge mode actually uses linkers.
    anchor_maps = _anchor_maps(Chem, anchor_smiles)
    if not anchor_maps:
        raise ValueError("Anchor SMILES must contain at least one dummy atom such as [*:1].")
    mode = mode.lower()
    if mode == "fragment":
        connect_anchor_dummies = False
    elif mode == "bridge":
        connect_anchor_dummies = True
    # "auto" — keep connect_anchor_dummies flag as-is.

    # Precompute per-(probe, shell) minimum field energy across all directions.
    # Normalisation uses a fixed 50 kcal/mol cap rather than the actual max,
    # because the global max is dominated by the VDW repulsive wall (~10^6
    # kcal/mol), which compresses the chemically meaningful region to near-zero.
    field_mins = energies.min(axis=2)   # (n_probes, n_shells)
    field_cap = 50.0  # kcal/mol above minimum saturates at 1.0
    field_ranges = np.full_like(field_mins, field_cap)
    fragments = load_fragments(
        fragment_library, expand_attachment_stereo=expand_attachment_stereo
    )
    _validate_fragment_library(Chem, fragments)

    # Per-dummy fragment sets. ``--branch-fragments`` is a JSON map of dummy
    # map number -> fragment library path; a listed dummy grows only its own
    # library, unlisted dummies fall back to the shared library. The union is
    # used for reference screening / 2D features so those see every candidate.
    branch_libs: dict[int, list[Any]] = {}
    if branch_fragments is not None:
        spec = json.loads(Path(branch_fragments).read_text(encoding="utf-8"))
        if not isinstance(spec, dict):
            raise ValueError("--branch-fragments must be a JSON object mapping map number to library path.")
        for key, lib_path in spec.items():
            lib = load_fragments(
                lib_path, expand_attachment_stereo=expand_attachment_stereo
            )
            _validate_fragment_library(Chem, lib)
            branch_libs[int(key)] = lib
        unknown = set(branch_libs) - set(anchor_maps)
        if unknown:
            raise ValueError(
                f"--branch-fragments references dummy map(s) {sorted(unknown)} "
                f"not present in the anchor {sorted(anchor_maps)}."
            )
        merged = {frag.name: frag for frag in fragments}
        for lib in branch_libs.values():
            for frag in lib:
                merged.setdefault(frag.name, frag)
        fragments_union = list(merged.values())
    else:
        fragments_union = fragments
    if connect_anchor_dummies:
        linkers = load_linkers(linker_library)
        _validate_linker_library(Chem, linkers)
        if max_linker_atoms is not None:
            linkers = [
                linker
                for linker in linkers
                if _linker_n_heavy(Chem, linker) <= max_linker_atoms
            ]
    else:
        linkers = []
    # Lightweight sector geometry straight from the build plan (id, direction,
    # well-depth score). This is all the dummy-sector assignment needs; the full
    # 15-dim vector + per-sector rankings + cross-attention are 2D match signals
    # that proved anti-predictive of 3D fit, so under --drop-2d they are skipped.
    sector_geometry = {
        int(s["sector_id"]): {
            "sector_id": int(s["sector_id"]),
            "direction": s["direction"],
            "score": s.get("score"),
        }
        for s in plan.get("single_sector_growing", [])
    }

    compute_2d = not drop_2d
    if compute_2d:
        sector_coefficients = _sector_coefficients(
            plan=plan,
            energies=energies,
            shells=shells,
            sector_ids=sector_ids,
            probe_names=probe_names,
            pocket_atoms=pocket_atoms,
            center=center,
        )
        fragment_features = _fragment_features(Chem, fragments_union)
        linker_features = _linker_features(Chem, linkers) if connect_anchor_dummies else {}
        fragment_rankings, sector_stats = _rank_fragments_by_sector(sector_coefficients, fragment_features)
        fragment_rankings_by_map: dict[int, dict[int, list[dict[str, Any]]]] = {}
        sector_stats_by_map: dict[int, dict[int, dict[str, float]]] = {}
        for branch_map, branch_lib in branch_libs.items():
            branch_features = _fragment_features(Chem, branch_lib)
            branch_rankings, branch_stats = _rank_fragments_by_sector(
                sector_coefficients, branch_features
            )
            fragment_rankings_by_map[branch_map] = branch_rankings
            sector_stats_by_map[branch_map] = branch_stats
        linker_rankings = (
            _rank_linkers_by_sector(sector_coefficients, linker_features)
            if connect_anchor_dummies
            else {}
        )
    else:
        # Drop-2d: enumerate the whole library and let the 3D score rank, so the
        # 2D feature extraction/ranking is skipped. Only reference screening
        # (--reference-ligand) still needs fragment vectors.
        sector_coefficients = {}
        fragment_features = _fragment_features(Chem, fragments_union) if reference_ligand is not None else {}
        linker_features = {}
        fragment_rankings = {}
        linker_rankings = {}
        sector_stats = {}
        fragment_rankings_by_map = {}
        sector_stats_by_map = {}

    # ── Dummy-sector assignments (geometry only; cross-attention needs co-occupancy) ──
    if local_sectors:
        # Local pseudo-sector ids are not global sector ids, so anything keyed on
        # the latter (2D match, reference screening, reachable sector geometry)
        # is incompatible. Anchored poses ignore request direction, so single
        # mode is unaffected beyond recorded angles; bridge mode still ranks
        # linkers by span.
        if anchor_structure is None:
            raise ValueError("--local-sectors requires --anchor-structure.")
        if not drop_2d:
            raise ValueError("--local-sectors requires --drop-2d (the default).")
        if reachable_sectors:
            raise ValueError("--local-sectors cannot be combined with --reachable-sectors.")
        if reference_ligand is not None:
            raise ValueError("--local-sectors cannot be combined with --reference-ligand.")
        metadata_probes = [Probe.from_json(item) for item in metadata.get("probes", [])]
        if not metadata_probes:
            raise ValueError("--local-sectors requires probe metadata in metadata.json.")
        dielectric = float(metadata.get("dielectric", 20.0))
        vdw_cap = float(metadata.get("vdw_cap", 20.0))
        # Match the field that was actually built: metadata carries both the
        # directional flag and the per-atom direction sets.
        directional = bool(metadata.get("hbond_directional", False))
        hbond_angle_cutoff = float(metadata.get("hbond_angle_cutoff", 60.0))

        def _evaluate_local(points: np.ndarray) -> np.ndarray:
            return evaluate_points(
                pocket_atoms,
                points,
                metadata_probes,
                dielectric,
                vdw_cap,
                directional=directional,
                hbond_angle_cutoff=hbond_angle_cutoff,
            )

        dummy_sectors = _local_sector_assignments(
            Chem=Chem,
            anchor_structure=anchor_structure,
            anchor_maps=anchor_maps,
            center=center,
            evaluate=_evaluate_local,
            radii=parse_float_list(local_radii),
            directions_per_dummy=local_directions,
            angle_cutoff=dummy_angle_cutoff,
            sectors_per_dummy=sectors_per_dummy,
        )
    else:
        if reachable_sectors:
            # Consider every sector within a tight cone of each dummy's exit vector,
            # ranked by field well-depth — not just the plan's top-N sectors.
            assignment_geometry = _all_sector_geometry(energies, sector_ids, sector_centers)
            assignment_angle = reachable_angle
        else:
            assignment_geometry = sector_geometry
            assignment_angle = dummy_angle_cutoff
        dummy_sectors = _dummy_sector_assignments(
            Chem=Chem,
            anchor_structure=anchor_structure,
            anchor_maps=anchor_maps,
            center=center,
            sector_coefficients=assignment_geometry,
            sectors_per_dummy=sectors_per_dummy,
            angle_cutoff=assignment_angle,
        )
    # Build co-assignment map and collect assigned sector IDs.
    # Only sectors assigned to at least one dummy host fragments;
    # unassigned sectors are noise in both ranking and cross-attention.
    co_assignment: dict[int, set[int]] = {}
    assigned_sids: set[int] = set()
    for sectors in dummy_sectors.values():
        sids = [s["sector_id"] for s in sectors]
        assigned_sids.update(sids)
        for sid in sids:
            co_assignment.setdefault(sid, set()).update(sids)

    # Reachable sectors may fall outside the plan's top-N, which are the only
    # ones _sector_coefficients built 2D vectors for. Rebuild over the union so
    # every assigned sector has a consistently normalised vector for matching.
    if compute_2d and reachable_sectors:
        union_sids = sorted(set(int(s["sector_id"]) for s in plan.get("single_sector_growing", [])) | assigned_sids)
        sector_coefficients = _reference_sector_coefficients(
            union_sids, sector_centers, energies, shells, sector_ids, probe_names, pocket_atoms, center,
        )
        fragment_rankings, sector_stats = _rank_fragments_by_sector(sector_coefficients, fragment_features)
        linker_rankings = (
            _rank_linkers_by_sector(sector_coefficients, linker_features)
            if connect_anchor_dummies
            else {}
        )

    # ── Cross-attention: fragment attends to nearby sector feature vectors ──
    # Restricted to assigned sectors only — unassigned sectors will never
    # host a fragment and would only add noise.
    if compute_2d and cross_attention_weight > 0:
        if len(assigned_sids) > 1:
            ca_coeffs = {s: sector_coefficients[s] for s in assigned_sids}
            ca_rankings = {s: fragment_rankings[s] for s in assigned_sids}
            ca_rankings = cross_attention_refine(
                ca_rankings, fragment_features,
                ca_coeffs, sector_centers,
                context_weight=cross_attention_weight,
                co_assignment=co_assignment,
            )
            fragment_rankings.update(ca_rankings)
            # Recompute per-sector stats from updated scores.
            for sid, ranked in fragment_rankings.items():
                scores = [item["score"] for item in ranked]
                arr = np.asarray(scores, dtype=np.float64)
                sector_stats[sid] = {"mean": float(np.mean(arr)), "std": float(np.std(arr))}
    if compute_2d:
        write_json(out / "sector_coefficients.json", _vector_payload("sector_coefficients", sector_coefficients))
        write_json(out / "fragment_features.json", _vector_payload("fragment_features", fragment_features))
        if connect_anchor_dummies:
            write_json(out / "linker_features.json", _vector_payload("linker_features", linker_features))
        write_json(out / "sector_stats.json", {
            "schema": "pocketfield.sector_stats.v1",
            "stats": {str(k): v for k, v in sector_stats.items()},
        })
    write_json(out / "dummy_sector_assignments.json", _dummy_assignment_payload(dummy_sectors))

    # ── Reference-occupancy screening ──
    # Screen fragments against the sectors the reference ligand (or its non-anchor
    # arm) actually occupies, rather than the dummy exit-vector sectors. Optional;
    # only runs when --reference-ligand is supplied.
    if reference_ligand is not None:
        occupied_ids, occupancy, excluded_ids = _reference_occupied_sectors(
            Chem=Chem,
            reference_path=reference_ligand,
            center=center,
            sector_centers=sector_centers,
            exclude_path=anchor_structure,
        )
        reference_coefficients = _reference_sector_coefficients(
            sector_ids=occupied_ids,
            sector_centers=sector_centers,
            energies=energies,
            shells=shells,
            field_sector_ids=sector_ids,
            probe_names=probe_names,
            pocket_atoms=pocket_atoms,
            center=center,
        )
        reference_rankings, _ = _rank_fragments_by_sector(reference_coefficients, fragment_features)
        screening = _reference_screening_report(
            reference_ligand=str(reference_ligand),
            anchor_structure=str(anchor_structure) if anchor_structure else None,
            occupied_sectors=occupied_ids,
            occupancy=occupancy,
            excluded_sectors=excluded_ids,
            reference_coefficients=reference_coefficients,
            reference_rankings=reference_rankings,
            fragment_features=fragment_features,
            vina_lookup=_load_vina_lookup(str(fragment_library) if fragment_library else None),
            top=top_sectors,
        )
        write_json(out / "reference_screening.json", screening)
        write_json(
            out / "reference_sector_coefficients.json",
            _vector_payload("reference_sector_coefficients", reference_coefficients),
        )

    anchor_pose = _anchor_pose(Chem, anchor_structure)

    # Restore linker span cache from disk so conformer sampling is skipped on reruns.
    span_cache = _load_linker_span_cache(linker_library) if linker_library is not None else {}
    if span_cache:
        setattr(_sample_linker_spans, "_cache", span_cache)

    if mode == "fragment" and growth_depth > len(anchor_maps):
        growth_depth = len(anchor_maps)

    growth_depth = min(max(1, growth_depth), len(anchor_maps), top_sectors)
    requests = _growth_requests(
        plan=plan,
        fragment_rankings=fragment_rankings,
        linker_rankings=linker_rankings,
        fragments=fragments,
        linkers=linkers,
        dummy_sectors=dummy_sectors,
        top_sectors=top_sectors,
        fragments_per_sector=fragments_per_sector,
        growth_depth=growth_depth,
        request_limit=request_limit,
        include_pairs=include_pairs,
        connect_anchor_dummies=connect_anchor_dummies,
        anchor_pose=anchor_pose,
        linker_distance_tolerance=linker_distance_tolerance,
        linker_conformers=linker_conformers,
        Chem=Chem,
        anchor_maps=anchor_maps,
        sector_stats=sector_stats,
        random_seed=random_seed,
        drop_2d=drop_2d,
        fragments_by_map=branch_libs,
        fragment_rankings_by_map=fragment_rankings_by_map,
        sector_stats_by_map=sector_stats_by_map,
    )
    candidates = []
    attempted = 0
    rejections: dict[str, int] = {}
    feature_rows: list[dict[str, Any]] = []
    accepted_patterns: list[dict[int, Any]] = []
    fp_cache: dict[str, Any] = {}
    linker_ends_cache: dict[str, tuple[Any, Any]] = {}
    morgan_gen: Any | None = None

    if diversity_threshold < 1.0:
        # Pre-step diversity: sort requests by the cheap (pre-3D) sector-match
        # score so the greedy max-min picker keeps the most promising member of
        # each cluster, then filter near-duplicate *fragments* (not whole
        # molecules — the anchor is constant and would swamp the similarity).
        morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

        def _cheap_score(request: dict[str, Any]) -> float:
            scores = [a["sector_fragment_score"] for a in request["attachments"]]
            return float(np.mean(scores)) if scores else 0.0

        def _linker_ends(smi: str) -> tuple[Any, Any]:
            # Morgan ignores atom-map numbers, so to tell the two ends of an
            # asymmetric linker apart we relabel one dummy with a collision-free
            # marker element (Po, Z=84) and fingerprint the linker twice.
            mol = Chem.MolFromSmiles(smi)

            def _end(keep_map: int) -> Any:
                rw = Chem.RWMol(mol)
                for atom in rw.GetAtoms():
                    if atom.GetAtomicNum() != 0:
                        continue
                    if atom.GetAtomMapNum() == keep_map:
                        atom.SetAtomicNum(84)
                    atom.SetAtomMapNum(0)
                return morgan_gen.GetFingerprint(rw.GetMol())

            return _end(1), _end(2)

        def _duplicate(pattern: dict[int, Any], accepted: list[dict[int, Any]]) -> bool:
            # A candidate duplicates an accepted one only when they fill the
            # same anchor maps with similar fragments at every map.
            for acc in accepted:
                if set(acc) != set(pattern):
                    continue
                if all(
                    DataStructs.TanimotoSimilarity(pattern[m], acc[m]) > diversity_threshold
                    for m in pattern
                ):
                    return True
            return False

        requests = sorted(requests, key=_cheap_score)

    for request_index, request in enumerate(requests):
        attempted += 1
        feat_row: dict[str, Any] | None = None
        if feature_log is not None and request.get("mode") == "bridge":
            link = request["attachments"][0]["linker"]
            geom = request.get("linker_geometry") or {}
            feat_row = {
                "linker_name": link.name,
                "linker_smiles": link.smiles,
                "target_span": geom.get("target_span"),
                "linker_span": geom.get("linker_span"),
                "span_error": geom.get("span_error"),
                "exit_angle_mean": geom.get("exit_angle_mean"),
                "exit_angle_min": geom.get("exit_angle_min"),
                "exit_angle_max": geom.get("exit_angle_max"),
            }
            feat_row.update(_linker_2d_features(Chem, link.smiles))
        try:
            mol = _assemble_molecule(
                Chem,
                anchor_smiles,
                request["attachments"],
                connect_anchor_dummies=connect_anchor_dummies,
            )
            if _formed_bond_disallowed(mol):
                _record_rejection(rejections, "disallowed_bond")
                continue
            if retro_validator is not None and not retro_validator.validate(mol):
                _record_rejection(rejections, "retrosynthesis_filter")
                continue
            mol = _strip_isotopes(Chem, mol)
            smiles = Chem.MolToSmiles(mol)
            if max_heavy_atoms is not None and mol.GetNumHeavyAtoms() > max_heavy_atoms:
                _record_rejection(rejections, "too_many_heavy_atoms")
                continue
            if morgan_gen is not None:
                pattern: dict[int, Any] = {}
                linker_end_idx: dict[str, int] = {}
                for a in request["attachments"]:
                    m = a["map"]
                    if "fragment" in a:
                        smi = a["fragment"].smiles
                        fp = fp_cache.get(smi)
                        if fp is None:
                            fp = morgan_gen.GetFingerprint(Chem.MolFromSmiles(smi))
                            fp_cache[smi] = fp
                        pattern[m] = fp
                    else:
                        smi = a["linker"].smiles
                        ends = linker_ends_cache.get(smi)
                        if ends is None:
                            ends = _linker_ends(smi)
                            linker_ends_cache[smi] = ends
                        idx = linker_end_idx.get(smi, 0)
                        pattern[m] = ends[idx]
                        linker_end_idx[smi] = idx + 1
                if _duplicate(pattern, accepted_patterns):
                    _record_rejection(rejections, "duplicate_similar")
                    continue
                accepted_patterns.append(pattern)

            mol3d = Chem.AddHs(mol)
            _clear_attachment_double_bond_stereo(Chem, mol3d)
            # In anchored growth the docked anchor pose is identical across
            # candidates, so only the newly grown atoms are candidate-
            # discriminative. Score field fit and clash over those atoms
            # alone; averaging in the constant anchor would mostly measure
            # the anchor and dilute the part being designed. De-novo scores
            # all atoms (the whole molecule moves).
            grown_indices = None
            if anchor_pose is not None:
                grown_indices = [
                    a.GetIdx()
                    for a in mol3d.GetAtoms()
                    if a.GetAtomicNum() > 1 and a.HasProp("pocketfield_fragment")
                ]
                if not grown_indices:
                    grown_indices = None
            relax_quartets = (
                _grown_rotatable_quartets(Chem, mol3d)
                if relax_in_pocket and anchor_pose is not None and grown_indices
                else []
            )
            anchor_core_indices: list[int] = []
            if anchor_pose is not None:
                coordMap, coordTranslation = _anchor_coord_map(
                    Chem, mol3d, anchor_smiles, anchor_structure,
                )
                anchor_core_indices = list(coordMap)
                if connect_anchor_dummies and len(coordMap) >= 2:
                    coordMap.update(
                        _linker_attachment_coord_map(
                            Chem, mol3d, anchor_pose, coordTranslation
                        )
                    )
            else:
                coordMap = {}
                coordTranslation = (0.0, 0.0, 0.0)
            use_coordmap = len(coordMap) >= 2
            params = AllChem.ETKDGv3()
            params.randomSeed = random_seed + request_index
            params.pruneRmsThresh = -1.0
            if use_coordmap:
                params.SetCoordMap(coordMap)
            conf_ids = AllChem.EmbedMultipleConfs(mol3d, max(1, conformers), params)
            if not conf_ids:
                if feat_row is not None:
                    feat_row.update({"outcome": "embedding_failed", "fit_rmsd": None})
                    feature_rows.append(feat_row)
                _record_rejection(rejections, "embedding_failed")
                continue
            # Optimize each conformer, then translate from origin-centred back
            # to the SDF coordinate frame.
            cx, cy, cz = coordTranslation
            freeze_anchor = len(coordMap) >= 2
            anchor_frozen_indices = (
                _anchor_frozen_indices(mol3d, relax_radius=1)
                if freeze_anchor else []
            )
            for conf_id in list(conf_ids):
                try:
                    if freeze_anchor:
                        ff = AllChem.UFFGetMoleculeForceField(mol3d, confId=conf_id)
                        for idx in anchor_frozen_indices:
                            ff.AddFixedPoint(idx)
                        ff.Minimize(maxIts=200)
                    else:
                        AllChem.UFFOptimizeMolecule(mol3d, confId=conf_id, maxIters=200)
                except Exception:
                    pass
                if len(coordMap) >= 2 and coordTranslation != (0.0, 0.0, 0.0):
                    conf = mol3d.GetConformer(conf_id)
                    for i in range(mol3d.GetNumAtoms()):
                        p = conf.GetAtomPosition(i)
                        conf.SetAtomPosition(i, Geometry.Point3D(p.x + cx, p.y + cy, p.z + cz))

            # Align every conformer into the pocket frame. The funnel screens on
            # the cheap clash-only score here, before field scoring, relaxation
            # and anchor jitter are paid for each surviving conformer.
            aligned_conf_ids: list[int] = []
            funnel_clash: list[float] = []
            for conf_id in list(conf_ids):
                if _count_bad_bonds(mol3d, conf_id=conf_id) > max(3, mol.GetNumHeavyAtoms() // 10):
                    continue
                if anchor_pose is not None:
                    # coordMap is a soft bias: embedding reproduces the docked
                    # pose only to ~5 A. Rigidly re-register onto the SDF anchor
                    # pose using the coordMap's true atom correspondence.
                    _fit_to_coord_map(mol3d, coordMap, coordTranslation, conf_id=conf_id)
                else:
                    _align_candidate_to_field(mol3d, center, request["direction"], conf_id=conf_id)
                aligned_conf_ids.append(conf_id)
                if funnel_keep > 0:
                    funnel_clash.append(
                        _clash_only(
                            mol3d,
                            pocket_atoms,
                            conf_id=conf_id,
                            clash_atom_indices=grown_indices,
                        )["clash_score"]
                    )
            kept_conf_ids = list(aligned_conf_ids)
            if funnel_keep > 0 and len(aligned_conf_ids) > funnel_keep:
                cheapest = sorted(range(len(aligned_conf_ids)), key=lambda i: funnel_clash[i])
                kept_conf_ids = [aligned_conf_ids[i] for i in cheapest[:funnel_keep]]

            # Score the surviving conformers; aggregate the ensemble.
            components: list[dict[str, float | None]] = []
            component_conf_ids: list[int] = []
            torsion_deltas: list[float | None] = []
            jitter_scores: list[list[float]] = []
            for conf_id in kept_conf_ids:
                # Reference UFF energy at the vacuum-minimised geometry. Strain
                # is (current - reference); penalising it keeps relaxation from
                # buying pocket fit with an unphysical torsion. Commensurate
                # scale: 0.35 weight x (strain / 50 kcal/mol), mirroring the
                # field term's normalisation, so 50 kcal/mol of strain costs as
                # much as the whole field term.
                relax_ff = None
                relax_e_ref = None
                if relax_quartets:
                    try:
                        relax_ff = AllChem.UFFGetMoleculeForceField(mol3d, confId=conf_id)
                        relax_e_ref = float(relax_ff.CalcEnergy())
                    except Exception:
                        relax_ff = None
                        relax_e_ref = None

                def _relax_strain() -> float:
                    if relax_ff is None or relax_e_ref is None:
                        return 0.0
                    relax_ff.Initialize()  # refresh cached positions after torsion moves
                    return max(0.0, float(relax_ff.CalcEnergy()) - relax_e_ref)

                if relax_quartets:
                    def _relax_objective(_cid: int = conf_id) -> float:
                        base = float(
                            _score_candidate(
                                mol3d,
                                center,
                                shells,
                                directions,
                                energies,
                                probe_names,
                                pocket_atoms,
                                field_mins,
                                field_ranges,
                                conf_id=_cid,
                                clash_atom_indices=grown_indices,
                                field_atom_indices=grown_indices,
                                size_prior=size_prior,
                            )["score"]
                        )
                        return base + relax_strain_weight * 0.35 * _relax_strain() / 50.0

                    torsion_deltas.append(
                        _relax_torsions_in_pocket(
                            Chem,
                            mol3d,
                            relax_quartets,
                            _relax_objective,
                            conf_id=conf_id,
                            iters=relax_iters,
                        )
                    )
                else:
                    torsion_deltas.append(None)
                conf_score = _score_candidate(
                    mol3d,
                    center,
                    shells,
                    directions,
                    energies,
                    probe_names,
                    pocket_atoms,
                    field_mins,
                    field_ranges,
                    conf_id=conf_id,
                    clash_atom_indices=grown_indices,
                    field_atom_indices=grown_indices,
                    size_prior=size_prior,
                )
                strain_penalty = 0.0
                if relax_ff is not None and relax_e_ref is not None:
                    strain = _relax_strain()
                    strain_penalty = relax_strain_weight * 0.35 * strain / 50.0
                    conf_score = dict(conf_score)
                    conf_score["score"] = float(conf_score["score"]) + strain_penalty
                    conf_score["relax_strain_kcal"] = strain
                # Anchor-pose jitter: re-score the same conformer after small rigid
                # perturbations of the docked anchor, pivoting on the anchor atoms so
                # the grown arm swings more than the core. Strain is intramolecular
                # and pose-invariant, so the identity-pose penalty is reused.
                conformer_jitter: list[float] = []
                if anchor_jitter > 0:
                    conf = mol3d.GetConformer(conf_id)
                    identity_positions = np.asarray(conf.GetPositions(), dtype=np.float64)
                    pivot_slice = anchor_core_indices if anchor_core_indices else slice(None)
                    pivot = identity_positions[pivot_slice].mean(axis=0)
                    rng = np.random.default_rng(
                        (int(anchor_jitter_seed), int(request_index), int(conf_id))
                    )
                    conformer_jitter.append(float(conf_score["score"]))
                    try:
                        for _ in range(anchor_jitter):
                            rotation, displacement = _anchor_jitter_transform(
                                rng, anchor_jitter_translation, anchor_jitter_rotation
                            )
                            _apply_rigid_transform(conf, pivot, rotation, displacement)
                            jittered = _score_candidate(
                                mol3d,
                                center,
                                shells,
                                directions,
                                energies,
                                probe_names,
                                pocket_atoms,
                                field_mins,
                                field_ranges,
                                conf_id=conf_id,
                                clash_atom_indices=grown_indices,
                                field_atom_indices=grown_indices,
                                size_prior=size_prior,
                            )
                            conformer_jitter.append(
                                float(jittered["score"]) + strain_penalty
                            )
                    finally:
                        conf.SetPositions(identity_positions)
                jitter_scores.append(conformer_jitter)
                components.append(conf_score)
                component_conf_ids.append(conf_id)
            if not components:
                if feat_row is not None:
                    feat_row.update({"outcome": "bad_bond_geometry", "fit_rmsd": None})
                    feature_rows.append(feat_row)
                _record_rejection(rejections, "bad_bond_geometry")
                continue
            conformer_scores = [float(c["score"]) for c in components]
            best_index = int(np.argmin(conformer_scores))
            best_conf_id = component_conf_ids[best_index]
            score = aggregate_conformer_components(
                components, mode=score_ensemble, kt=ensemble_kt, clash_quantile=clash_quantile
            )
            # Hard gates stay on the identity-pose ensemble: a molecule with one
            # acceptable conformer should not be rejected because the jitter
            # selection prefers a different representative.
            gate_score = score
            final_score = float(score["score"])
            jitter_mean: list[float] = []
            jitter_std: list[float] = []
            jitter_robust: list[float] = []
            if anchor_jitter > 0:
                for values in jitter_scores:
                    arr = np.asarray(values, dtype=np.float64)
                    jitter_mean.append(float(arr.mean()))
                    jitter_std.append(float(arr.std()))
                    jitter_robust.append(float(arr.mean() + jitter_lambda * arr.std()))
                # Robust-best conformer: keep its identity-pose field/clash record
                # but rank by mu + lambda*sigma across the jittered anchor poses.
                best_index = int(np.argmin(jitter_robust))
                best_conf_id = component_conf_ids[best_index]
                score = dict(components[best_index])
                score["score"] = jitter_robust[best_index]
                final_score = jitter_robust[best_index]
            if pose_refine and anchor_pose is None:
                _refine_pose(
                    mol3d,
                    center,
                    shells,
                    directions,
                    energies,
                    probe_names,
                    pocket_atoms,
                    field_mins,
                    field_ranges,
                    conf_id=best_conf_id,
                    iters=pose_refine_iters,
                    size_prior=size_prior,
                )
                components[best_index] = _score_candidate(
                    mol3d,
                    center,
                    shells,
                    directions,
                    energies,
                    probe_names,
                    pocket_atoms,
                    field_mins,
                    field_ranges,
                    conf_id=best_conf_id,
                    clash_atom_indices=grown_indices,
                    field_atom_indices=grown_indices,
                    size_prior=size_prior,
                )
                conformer_scores[best_index] = float(components[best_index]["score"])
                score = aggregate_conformer_components(
                    components, mode=score_ensemble, kt=ensemble_kt, clash_quantile=clash_quantile
                )
                gate_score = score
                final_score = float(score["score"])
            if gate_score["clash_score"] > max_clash_score:
                _record_rejection(rejections, "clash_filter")
                continue
            if gate_score["clash_max_atom"] > max_clash_atom:
                _record_rejection(rejections, "clash_atom_filter")
                continue
            if max_field_score is not None and gate_score["field_score"] > max_field_score:
                _record_rejection(rejections, "field_filter")
                continue
            linker_fit_rmsd = _linker_fit_rmsd(mol3d, anchor_pose, conf_id=best_conf_id)
            if (
                linker_fit_rmsd is not None
                and linker_fit_rmsd_tolerance is not None
                and linker_fit_rmsd > linker_fit_rmsd_tolerance
            ):
                if feat_row is not None:
                    feat_row.update({"outcome": "poor_linker_closure", "fit_rmsd": linker_fit_rmsd})
                    feature_rows.append(feat_row)
                _record_rejection(rejections, "poor_linker_closure")
                continue
            if feat_row is not None:
                feat_row.update({"outcome": "kept", "fit_rmsd": linker_fit_rmsd})
                feature_rows.append(feat_row)
            _keep_single_conformer(Chem, mol3d, best_conf_id)
            sector_match_score = float(
                np.mean([attachment["sector_fragment_score"] for attachment in request["attachments"]])
            )
            # Sector match was already used for fragment selection.
            # Final score uses only field + clash (orthogonal 3D fit signals).
            candidate = {
                "rank": 0,
                "smiles": smiles,
                "fragments": [
                    attachment["fragment"].name
                    for attachment in request["attachments"]
                    if "fragment" in attachment
                ],
                "linkers": [
                    attachment["linker"].name
                    for attachment in request["attachments"]
                    if "linker" in attachment
                ],
                "sector_ids": request["sector_ids"],
                "dummy_sector_angles": request["dummy_sector_angles"],
                "linker_geometry": (
                    {**request["linker_geometry"], "fit_rmsd": linker_fit_rmsd}
                    if request.get("linker_geometry") is not None and linker_fit_rmsd is not None
                    else request.get("linker_geometry")
                ),
                "sector_fragment_scores": [
                    attachment["sector_fragment_score"] for attachment in request["attachments"]
                ],
                "sector_match_score": sector_match_score,
                "attachment_maps": [attachment["map"] for attachment in request["attachments"]],
                "mode": request["mode"],
                "field_score": score["field_score"],
                "field_score_whole": score.get("field_score_whole", score["field_score"]),
                "field_score_grown": score.get("field_score_grown"),
                "clash_score": score["clash_score"],
                "clash_score_raw": score.get("clash_score_raw", 0.0),
                "clash_max_atom": score.get("clash_max_atom", 0.0),
                "clash_score_bb": score.get("clash_score_bb", 0.0),
                "clash_score_sc": score.get("clash_score_sc", 0.0),
                "raw_score": score["score"],
                "score": final_score,
                "score_ensemble": score_ensemble,
                "ensemble_kt": float(ensemble_kt),
                "clash_quantile": float(clash_quantile),
                "conformer_scores": conformer_scores,
                "conformer_field_scores": [float(c["field_score"]) for c in components],
                "conformer_clash_scores": [float(c["clash_score"]) for c in components],
                "relax_in_pocket": bool(relax_in_pocket),
                "relax_iters": int(relax_iters),
                "relax_strain_weight": float(relax_strain_weight),
                "conformer_torsion_delta_deg": torsion_deltas,
                "conformer_relax_strain_kcal": [c.get("relax_strain_kcal") for c in components],
                "anchor_jitter": int(anchor_jitter),
                "anchor_jitter_translation": float(anchor_jitter_translation),
                "anchor_jitter_rotation_deg": float(anchor_jitter_rotation),
                "anchor_jitter_seed": int(anchor_jitter_seed),
                "jitter_lambda": float(jitter_lambda),
                "n_jitter_poses": int(anchor_jitter + 1) if anchor_jitter > 0 else 0,
                "conformer_jitter_scores": jitter_scores if anchor_jitter > 0 else None,
                "conformer_jitter_mean": jitter_mean or None,
                "conformer_jitter_std": jitter_std or None,
                "conformer_robust_scores": jitter_robust or None,
                "score_no_jitter": float(min(conformer_scores)) if conformer_scores else 0.0,
                "funnel_keep": int(funnel_keep),
                "conformer_funnel_clash_scores": funnel_clash if funnel_keep > 0 else None,
                "conformer_funnel_screened_ids": aligned_conf_ids if funnel_keep > 0 else None,
                "conformer_funnel_kept_ids": kept_conf_ids if funnel_keep > 0 else None,
                "heavy_atoms": mol.GetNumHeavyAtoms(),
                "n_conformers": len(components),
                "score_mean": float(np.mean(conformer_scores)) if conformer_scores else 0.0,
                "score_std": float(np.std(conformer_scores)) if conformer_scores else 0.0,
                "best_conf_id": int(best_conf_id),
            }
            mol3d.SetProp("_Name", f"pocketfield_{len(candidates) + 1}")
            for key, value in candidate.items():
                mol3d.SetProp(str(key), json.dumps(value) if isinstance(value, list) else str(value))
            candidates.append((candidate, mol3d))
        except Exception:
            _record_rejection(rejections, "assembly_or_scoring_failed")
            continue

    candidates.sort(key=lambda item: item[0]["score"])
    candidates = _dedupe_scored_candidates(candidates, rejections)
    candidates = candidates[:max_candidates]
    for index, (candidate, mol) in enumerate(candidates, start=1):
        candidate["rank"] = index
        mol.SetProp("_Name", f"pocketfield_{index}")
        mol.SetProp("rank", str(index))

    writer = Chem.SDWriter(str(out / "candidates.sdf"))
    for _, mol in candidates:
        writer.write(mol)
    writer.close()

    result = {
        "schema": "pocketfield.candidates.v1",
        "anchor_smiles": anchor_smiles,
        "anchor_structure": str(anchor_structure) if anchor_structure else None,
        "field": str(field_path),
        "plan": str(plan_path),
        "metadata": str(metadata_path),
        "candidate_count": len(candidates),
        "attempted_requests": attempted,
        "total_requests": len(requests),
        "rejections": rejections,
        "filters": {
            "max_candidates": max_candidates,
            "max_heavy_atoms": max_heavy_atoms,
            "max_linker_atoms": max_linker_atoms,
            "diversity_threshold": diversity_threshold,
            "max_clash_score": max_clash_score,
            "max_clash_atom": max_clash_atom,
            "max_field_score": max_field_score,
            "size_prior": size_prior,
            "sector_match_weight": sector_match_weight,
            "sectors_per_dummy": sectors_per_dummy,
            "dummy_angle_cutoff": dummy_angle_cutoff,
            "connect_anchor_dummies": connect_anchor_dummies,
            "linker_distance_tolerance": linker_distance_tolerance,
            "linker_conformers": linker_conformers,
            "funnel_keep": funnel_keep,
            "retro_rules": str(retro_rules) if retro_rules else None,
            "expand_attachment_stereo": expand_attachment_stereo,
        },
        "fragment_library": str(fragment_library) if fragment_library else "built-in",
        "linker_library": str(linker_library) if linker_library else "built-in",
        "candidates": [candidate for candidate, _ in candidates],
        "outputs": {
            "sdf": "candidates.sdf",
            "json": "candidates.json",
            **(
                {
                    "sector_coefficients": "sector_coefficients.json",
                    "fragment_features": "fragment_features.json",
                    **({"linker_features": "linker_features.json"} if connect_anchor_dummies else {}),
                }
                if compute_2d
                else {}
            ),
            "dummy_sector_assignments": "dummy_sector_assignments.json",
            **(
                {
                    "reference_screening": "reference_screening.json",
                    "reference_sector_coefficients": "reference_sector_coefficients.json",
                }
                if reference_ligand is not None
                else {}
            ),
        },
    }
    write_json(out / "candidates.json", result)

    # Persist linker span cache to disk for faster reruns.
    span_cache = getattr(_sample_linker_spans, "_cache", None)
    if linker_library is not None and span_cache:
        _save_linker_span_cache(linker_library, span_cache)

    if feature_log is not None and feature_rows:
        log_path = Path(feature_log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as fh:
            for row in feature_rows:
                fh.write(json.dumps(row) + "\n")

    return result


def _load_retro_validator(rules_path: str | Path | None, script_path: str | Path | None) -> Any | None:
    if rules_path is None:
        return None
    if script_path is None:
        script = Path(__file__).resolve().parent / "merge_utils.py"
    else:
        script = Path(script_path)
    if not script.exists():
        raise ValueError(f"Retrosynthesis validator script does not exist: {script}")
    try:
        spec = importlib.util.spec_from_file_location("pocketfield_retro_merge_utils", script)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load module spec from {script}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        validator_cls = getattr(module, "RetrosynthesisValidator")
        return validator_cls(str(rules_path))
    except ImportError as exc:
        raise RuntimeError(
            "Retrosynthesis validation requires an environment with rdchiral. "
            "Run in a Python environment that has rdchiral, or disable --retro-rules."
        ) from exc


def _linker_2d_features(Chem: Any, smiles: str) -> dict[str, Any]:
    """Cheap 2D descriptors of a linker (dummies stripped), for fail analysis."""
    try:
        from rdkit.Chem import Lipinski, rdMolDescriptors

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {}
        rw = Chem.RWMol(mol)
        for idx in sorted(
            [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0], reverse=True
        ):
            rw.RemoveAtom(idx)
        core = rw.GetMol()
        Chem.SanitizeMol(core)
        return {
            "n_heavy": sum(1 for a in core.GetAtoms() if a.GetAtomicNum() > 1),
            "n_rotatable": int(Lipinski.NumRotatableBonds(core)),
            "n_rings": int(rdMolDescriptors.CalcNumRings(core)),
        }
    except Exception:
        return {}


def _keep_single_conformer(Chem: Any, mol: Any, conf_id: int) -> None:
    """Drop all conformers except *conf_id*, re-homed as conformer 0."""
    conf = mol.GetConformer(conf_id)
    positions = [conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())]
    mol.RemoveAllConformers()
    new_conf = Chem.Conformer(mol.GetNumAtoms())
    new_conf.SetId(0)
    for i, p in enumerate(positions):
        new_conf.SetAtomPosition(i, p)
    mol.AddConformer(new_conf, assignId=False)


def _linker_fit_rmsd(mol: Any, anchor_pose: dict[str, Any] | None, conf_id: int = 0) -> float | None:
    """RMSD (Å) of linker attachment atoms vs their anchor connection atoms.

    The linker's attachment atom bonds to the anchor's connection atom, so the
    connection-atom position (``dummy_neighbor_coords``) is the correct
    reference — a well-formed bond sits ~1.4 Å away. The dummy tip
    (``dummy_coords``) is a further ~1.4 Å out along the exit vector and is the
    wrong reference for closure.
    """
    if anchor_pose is None:
        return None
    neighbor_coords = anchor_pose.get("dummy_neighbor_coords", {})
    dummy_coords = anchor_pose.get("dummy_coords", {})
    if not neighbor_coords and not dummy_coords:
        return None
    link_to_anchor = _linker_anchor_mapping(mol)
    conf = mol.GetConformer(conf_id)
    errs = []
    for atom in mol.GetAtoms():
        if atom.HasProp("pocketfield_linker_map") and atom.GetAtomicNum() > 1:
            anchor_map = link_to_anchor.get(atom.GetIntProp("pocketfield_linker_map"))
            if anchor_map is None:
                continue
            target = neighbor_coords.get(anchor_map)
            if target is None:
                target = dummy_coords.get(anchor_map)
            if target is None:
                continue
            p = conf.GetAtomPosition(atom.GetIdx())
            errs.append(float(np.linalg.norm([p.x - target[0], p.y - target[1], p.z - target[2]])))
    if not errs:
        return None
    return float(np.sqrt(np.mean(np.square(errs))))


def _nelder_mead(
    f: Any,
    x0: np.ndarray,
    step: np.ndarray,
    max_iter: int,
    alpha: float = 1.0,
    gamma: float = 2.0,
    rho: float = 0.5,
    sigma: float = 0.5,
) -> tuple[np.ndarray, float]:
    """Deterministic Nelder-Mead simplex (NumPy-only, no scipy)."""
    n = len(x0)
    # np.array (not asarray) is required: asarray returns x0 itself for an
    # ndarray, so the in-place step below would mutate x0 and leave every
    # simplex vertex aliased to the same array (all vertices identical).
    simplex = [np.array(x0, dtype=np.float64)]
    for i in range(n):
        p = np.array(x0, dtype=np.float64)
        p[i] += step[i]
        simplex.append(p)
    fvals = [float(f(p)) for p in simplex]

    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda i: fvals[i])
        simplex = [simplex[i] for i in order]
        fvals = [fvals[i] for i in order]

        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + alpha * (centroid - simplex[-1])
        fr = float(f(xr))

        if fr < fvals[0]:
            xe = centroid + gamma * (xr - centroid)
            fe = float(f(xe))
            if fe < fr:
                simplex[-1], fvals[-1] = xe, fe
            else:
                simplex[-1], fvals[-1] = xr, fr
        elif fr < fvals[-2]:
            simplex[-1], fvals[-1] = xr, fr
        else:
            if fr < fvals[-1]:
                simplex[-1], fvals[-1] = xr, fr
            xc = centroid + rho * (simplex[-1] - centroid)
            fc = float(f(xc))
            if fc < fvals[-1]:
                simplex[-1], fvals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = simplex[0] + sigma * (simplex[i] - simplex[0])
                    fvals[i] = float(f(simplex[i]))

    best = int(np.argmin(fvals))
    return simplex[best], fvals[best]


def _grown_rotatable_quartets(Chem: Any, mol: Any) -> list[tuple[int, int, int, int]]:
    """Rotatable-bond dihedral quartets whose moving side is grown-only.

    Each eligible single, non-ring bond is oriented so the fixed end (index
    ``j``) is on the anchor side and the moving end (``k``) is on the grown
    side. ``SetDihedralDeg(i, j, k, l, x)`` rotates the ``l``-side subtree, so
    relaxing these torsions never moves the docked anchor. Amide C-N bonds and
    ring bonds are excluded; a bond whose moving subtree contains an anchor
    atom is skipped (it would drag the docked pose).
    """
    anchor = {a.GetIdx() for a in mol.GetAtoms() if a.HasProp("pocketfield_anchor")}
    grown = {
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.HasProp("pocketfield_fragment") and a.GetAtomicNum() > 1
    }
    if not anchor or not grown:
        return []
    neighbors = {a.GetIdx(): [n.GetIdx() for n in a.GetNeighbors()] for a in mol.GetAtoms()}

    # Multi-source BFS from the anchor atoms: shallower = fixed side.
    depth: dict[int, int] = {}
    queue = list(anchor)
    head = 0
    for idx in queue:
        depth[idx] = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in neighbors[u]:
            if v not in depth:
                depth[v] = depth[u] + 1
                queue.append(v)

    def anchor_in_subtree(start: int, blocked: int) -> bool:
        seen = {blocked}
        stack = [start]
        while stack:
            u = stack.pop()
            if u in anchor:
                return True
            for v in neighbors[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return False

    def is_amide(a: Any, b: Any) -> bool:
        for n_atom, c_atom in ((a, b), (b, a)):
            if n_atom.GetAtomicNum() != 7 or c_atom.GetAtomicNum() != 6:
                continue
            if any(
                bond.GetBondType() == Chem.BondType.DOUBLE
                and bond.GetOtherAtom(c_atom).GetAtomicNum() in (8, 16)
                for bond in c_atom.GetBonds()
            ):
                return True
        return False

    quartets: list[tuple[int, int, int, int]] = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if a.GetAtomicNum() <= 1 or b.GetAtomicNum() <= 1:
            continue
        ia, ib = a.GetIdx(), b.GetIdx()
        if ia not in depth or ib not in depth:
            continue
        j_atom, k_atom = (a, b) if depth[ia] <= depth[ib] else (b, a)
        j, k = j_atom.GetIdx(), k_atom.GetIdx()
        if k not in grown:
            continue
        i_choices = [n.GetIdx() for n in j_atom.GetNeighbors() if n.GetIdx() != k]
        l_choices = [n.GetIdx() for n in k_atom.GetNeighbors() if n.GetIdx() != j]
        if not i_choices or not l_choices:
            continue
        if is_amide(a, b) or anchor_in_subtree(k, j):
            continue
        i, l = i_choices[0], l_choices[0]
        if len({i, j, k, l}) < 4:
            continue
        quartets.append((i, j, k, l))
    return quartets


def _relax_torsions_in_pocket(
    Chem: Any,
    mol: Any,
    quartets: list[tuple[int, int, int, int]],
    objective: Any,
    conf_id: int = 0,
    iters: int = 60,
) -> float | None:
    """Local torsion relaxation against *objective* with the anchor fixed.

    Optimises the selected dihedrals with Nelder-Mead starting from the
    embedded geometry. Torsion rotations preserve bond lengths/angles, so the
    result stays a valid conformer; only torsions change. Returns the largest
    absolute torsion change (degrees), or ``None`` when there is nothing to
    rotate.
    """
    if not quartets:
        return None
    from rdkit.Chem import rdMolTransforms

    conf = mol.GetConformer(conf_id)
    x0 = np.asarray(
        [rdMolTransforms.GetDihedralDeg(conf, q[0], q[1], q[2], q[3]) for q in quartets],
        dtype=np.float64,
    )

    def evaluate(x: np.ndarray) -> float:
        for (i, j, k, l), angle in zip(quartets, x):
            rdMolTransforms.SetDihedralDeg(conf, i, j, k, l, float(angle))
        return float(objective())

    best_x, _ = _nelder_mead(evaluate, x0, np.full(len(quartets), 15.0), iters)
    evaluate(best_x)
    delta = np.abs((best_x - x0 + 180.0) % 360.0 - 180.0)
    return float(delta.max())


def _refine_pose(
    mol: Any,
    center: np.ndarray,
    shells: np.ndarray,
    directions: np.ndarray,
    energies: np.ndarray,
    probe_names: list[str],
    pocket_atoms: list[dict[str, Any]],
    field_mins: np.ndarray,
    field_ranges: np.ndarray,
    conf_id: int = 0,
    iters: int = 60,
    size_prior: float = 0.05,
) -> None:
    """Deterministic rigid-body (6-DOF) pose refinement for the de-novo case.

    Minimises the PocketField score over translation + rotation (axis-angle),
    seeded from the current conformer and left at the refined pose.
    """
    from rdkit import Geometry

    conf = mol.GetConformer(conf_id)
    base = np.asarray(
        [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())],
        dtype=np.float64,
    )
    center0 = base.mean(axis=0)

    def objective(x: np.ndarray) -> float:
        tx, ty, tz, rx, ry, rz = x
        t = np.array([tx, ty, tz], dtype=np.float64)
        axis = np.array([rx, ry, rz], dtype=np.float64)
        angle = float(np.linalg.norm(axis))
        rot = _axis_angle(axis / angle, angle) if angle > 1e-8 else np.eye(3)
        moved = (base - center0) @ rot.T + center0 + t
        for i, xyz in enumerate(moved):
            conf.SetAtomPosition(i, Geometry.Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))
        return _score_candidate(
            mol, center, shells, directions, energies, probe_names,
            pocket_atoms, field_mins, field_ranges, conf_id=conf_id,
            size_prior=size_prior,
        )["score"]

    step = np.array([1.0, 1.0, 1.0, 0.3, 0.3, 0.3], dtype=np.float64)
    best_x, _ = _nelder_mead(objective, np.zeros(6), step, iters)
    objective(best_x)  # leave the conformer at the refined pose
