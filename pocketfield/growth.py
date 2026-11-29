"""Growth request generation.

Turns ranked fragments/linkers and dummy-sector assignments into concrete
"growth requests": a list of attachments (fragment or linker + anchor map)
plus a target direction, which :func:`pocketfield.rdkit_grow.grow_candidates`
assembles and scores.
"""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from pocketfield.assembly import _find_dummy
from pocketfield.geometry import _mean_direction


def _fragment_sector_cover(
    fragment_rankings: dict[int, list[dict[str, Any]]],
    sectors: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Group fragments by which sectors they cover (are in top-`limit` of).

    Returns list of {fragment, fragment_name, covered_sectors, sector_scores}
    sorted by number of covered sectors (descending), then mean score.
    """
    by_name: dict[str, dict[str, Any]] = {}
    for sector in sectors:
        sid = sector["sector_id"]
        for ranked in _ranked_fragments(fragment_rankings, sid, limit):
            name = ranked["fragment_name"]
            if name not in by_name:
                by_name[name] = {
                    "fragment": ranked["fragment"],
                    "fragment_name": name,
                    "covered_sectors": [],
                    "sector_scores": {},
                }
            entry = by_name[name]
            if not any(s["sector_id"] == sid for s in entry["covered_sectors"]):
                entry["covered_sectors"].append(sector)
                entry["sector_scores"][sid] = ranked["score"]

    result = list(by_name.values())
    result.sort(key=lambda e: (
        -len(e["covered_sectors"]),
        float(np.mean(list(e["sector_scores"].values()))) if e["sector_scores"] else 0.0,
    ))
    return result


def _enumerate_fragments(fragments: list[Any]) -> list[Any]:
    """Unique fragments in stable (name) order.

    Used by the drop-2d path to grow every fragment instead of the top-N by
    vector-match, letting the 3D score do the ranking.
    """
    seen: dict[str, Any] = {}
    for fragment in fragments:
        seen.setdefault(fragment.name, fragment)
    return [seen[name] for name in sorted(seen)]


def _resolve_sector_competition(
    covers: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Resolve overlapping sectors by score competition across fragments.

    For sectors claimed by multiple fragments, the best (lowest) score wins.
    Returns resolved covers with sectors removed from losers, or None if
    any fragment is left with zero sectors.
    """
    sector_claims: dict[int, list[tuple[int, float]]] = {}
    for i, cover in enumerate(covers):
        for sid, score in cover["sector_scores"].items():
            if sid not in sector_claims:
                sector_claims[sid] = []
            sector_claims[sid].append((i, score))

    contested = {sid: claims for sid, claims in sector_claims.items() if len(claims) > 1}

    resolved: list[dict[str, Any]] = []
    for i, cover in enumerate(covers):
        kept_sectors = []
        kept_scores: dict[int, float] = {}
        for sector in cover["covered_sectors"]:
            sid = sector["sector_id"]
            if sid in contested:
                claims = contested[sid]
                best_idx, _best_score = min(claims, key=lambda x: x[1])
                if best_idx == i:
                    kept_sectors.append(sector)
                    kept_scores[sid] = cover["sector_scores"][sid]
            else:
                kept_sectors.append(sector)
                kept_scores[sid] = cover["sector_scores"][sid]

        if not kept_sectors:
            return None

        resolved.append({
            "fragment": cover["fragment"],
            "fragment_name": cover["fragment_name"],
            "covered_sectors": kept_sectors,
            "sector_scores": kept_scores,
        })

    return resolved


def _growth_requests(
    plan: dict[str, Any],
    fragment_rankings: dict[int, list[dict[str, Any]]],
    linker_rankings: dict[int, list[dict[str, Any]]],
    dummy_sectors: dict[int, list[dict[str, Any]]],
    top_sectors: int,
    fragments_per_sector: int,
    growth_depth: int,
    request_limit: int,
    include_pairs: bool,
    connect_anchor_dummies: bool,
    anchor_pose: dict[str, Any] | None,
    linker_distance_tolerance: float,
    linker_conformers: int,
    Chem: Any,
    anchor_maps: list[int],
    sector_stats: dict[int, dict[str, float]],
    random_seed: int,
    fragments: list[Any],
    linkers: list[Any],
    drop_2d: bool = True,
    fragments_by_map: dict[int, list[Any]] | None = None,
    fragment_rankings_by_map: dict[int, dict[int, list[dict[str, Any]]]] | None = None,
    sector_stats_by_map: dict[int, dict[int, dict[str, float]]] | None = None,
) -> list[dict[str, Any]]:
    del plan
    del top_sectors
    requests: list[dict[str, Any]] = []
    request_limit = max(1, request_limit)

    # Per-dummy fragment sets: a branch (dummy) may restrict growth to its own
    # library. Unlisted dummies fall back to the shared library/rankings/stats.
    fragments_by_map = fragments_by_map or {}
    fragment_rankings_by_map = fragment_rankings_by_map or {}
    sector_stats_by_map = sector_stats_by_map or {}

    def frags_for(anchor_map: int) -> list[Any]:
        return fragments_by_map.get(anchor_map, fragments)

    def rankings_for(anchor_map: int) -> dict[int, list[dict[str, Any]]]:
        return fragment_rankings_by_map.get(anchor_map, fragment_rankings)

    def stats_for(anchor_map: int) -> dict[int, dict[str, float]]:
        return sector_stats_by_map.get(anchor_map, sector_stats)

    dummy_options = [
        (anchor_map, dummy_sectors.get(anchor_map, []))
        for anchor_map in anchor_maps
        if dummy_sectors.get(anchor_map)
    ]

    if connect_anchor_dummies:
        return _bridge_requests(
            linker_rankings=linker_rankings,
            linkers=linkers,
            dummy_options=dummy_options,
            fragments_per_sector=fragments_per_sector,
            request_limit=request_limit,
            anchor_pose=anchor_pose,
            linker_distance_tolerance=linker_distance_tolerance,
            linker_conformers=linker_conformers,
            Chem=Chem,
            random_seed=random_seed,
            drop_2d=drop_2d,
        )

    # Drop-2d: grow every fragment on each dummy as a single substitution and
    # let the 3D score rank. Pair/multi growth is skipped — enumerating all
    # fragment combinations there is intractable without a prefilter.
    if drop_2d:
        for anchor_map, sectors in dummy_options:
            direction = _mean_direction([s["direction"] for s in sectors])
            for fragment in _enumerate_fragments(frags_for(anchor_map)):
                requests.append(
                    {
                        "mode": "single",
                        "sector_ids": [s["sector_id"] for s in sectors],
                        "dummy_sector_angles": [s["angle_deg"] for s in sectors],
                        "direction": direction,
                        "attachments": [
                            {
                                "map": anchor_map,
                                "fragment": fragment,
                                "sector_fragment_score": 0.0,
                            }
                        ],
                    }
                )
                if len(requests) >= request_limit:
                    return requests
        return requests

    for anchor_map, sectors in dummy_options:
        covers = _fragment_sector_cover(
            rankings_for(anchor_map), sectors, fragments_per_sector,
        )
        map_stats = stats_for(anchor_map)
        for cover in covers:
            covered = cover["covered_sectors"]
            direction = _mean_direction([s["direction"] for s in covered])
            scores = [
                _sector_normalized_score(
                    cover["sector_scores"][s["sector_id"]], s,
                    map_stats[s["sector_id"]],
                )
                for s in covered
            ]
            requests.append(
                {
                    "mode": "single",
                    "sector_ids": [s["sector_id"] for s in covered],
                    "dummy_sector_angles": [s["angle_deg"] for s in covered],
                    "direction": direction,
                    "attachments": [
                        {
                            "map": anchor_map,
                            "fragment": cover["fragment"],
                            "sector_fragment_score": float(np.mean(scores)),
                        }
                    ],
                }
            )
            if len(requests) >= request_limit:
                return requests

    if include_pairs and len(dummy_options) >= 2:
        pair_limit = max(1, fragments_per_sector // 2)
        for dummy_pair in itertools.combinations(dummy_options, 2):
            (map_a, sectors_a), (map_b, sectors_b) = dummy_pair
            covers_a = _fragment_sector_cover(rankings_for(map_a), sectors_a, pair_limit)
            covers_b = _fragment_sector_cover(rankings_for(map_b), sectors_b, pair_limit)
            if not covers_a or not covers_b:
                continue
            stats_a = stats_for(map_a)
            stats_b = stats_for(map_b)
            for cover_a in covers_a:
                for cover_b in covers_b:
                    resolved = _resolve_sector_competition([cover_a, cover_b])
                    if resolved is None:
                        continue
                    res_a, res_b = resolved
                    all_sectors = res_a["covered_sectors"] + res_b["covered_sectors"]
                    direction = _mean_direction([s["direction"] for s in all_sectors])
                    score_a = float(np.mean([
                        _sector_normalized_score(
                            res_a["sector_scores"][s["sector_id"]],
                            s, stats_a[s["sector_id"]],
                        )
                        for s in res_a["covered_sectors"]
                    ])) if res_a["covered_sectors"] else 0.0
                    score_b = float(np.mean([
                        _sector_normalized_score(
                            res_b["sector_scores"][s["sector_id"]],
                            s, stats_b[s["sector_id"]],
                        )
                        for s in res_b["covered_sectors"]
                    ])) if res_b["covered_sectors"] else 0.0

                    requests.append(
                        {
                            "mode": "pair",
                            "sector_ids": [s["sector_id"] for s in all_sectors],
                            "dummy_sector_angles": [s["angle_deg"] for s in all_sectors],
                            "direction": direction,
                            "attachments": [
                                {
                                    "map": map_a,
                                    "fragment": res_a["fragment"],
                                    "sector_fragment_score": score_a,
                                },
                                {
                                    "map": map_b,
                                    "fragment": res_b["fragment"],
                                    "sector_fragment_score": score_b,
                                },
                            ],
                        }
                    )
                    if len(requests) >= request_limit:
                        return requests

    for depth in range(3, min(growth_depth, len(dummy_options)) + 1):
        for dummy_combo in itertools.combinations(dummy_options, depth):
            cover_lists = [
                _fragment_sector_cover(
                    rankings_for(anchor_map),
                    dummy_sectors[anchor_map],
                    fragments_per_sector,
                )
                for anchor_map, _sectors in dummy_combo
            ]
            if any(not cl for cl in cover_lists):
                continue
            for fragment_combo in itertools.product(*cover_lists):
                resolved = _resolve_sector_competition(list(fragment_combo))
                if resolved is None:
                    continue
                all_sectors = [s for r in resolved for s in r["covered_sectors"]]
                direction = _mean_direction([s["direction"] for s in all_sectors])
                requests.append(
                    {
                        "mode": f"multi_{depth}",
                        "sector_ids": [s["sector_id"] for s in all_sectors],
                        "dummy_sector_angles": [s["angle_deg"] for s in all_sectors],
                        "direction": direction,
                        "attachments": [
                            {
                                "map": dummy_combo[index][0],
                                "fragment": resolved[index]["fragment"],
                                "sector_fragment_score": float(np.mean([
                                    _sector_normalized_score(
                                        resolved[index]["sector_scores"][s["sector_id"]],
                                        s,
                                        stats_for(dummy_combo[index][0])[s["sector_id"]],
                                    )
                                    for s in resolved[index]["covered_sectors"]
                                ])),
                            }
                            for index in range(len(resolved))
                        ],
                    }
                )
                if len(requests) >= request_limit:
                    return requests
    return requests


def _dummy_adjusted_score(fragment_score: float, sector: dict[str, Any]) -> float:
    return float(fragment_score + 0.25 * sector["angular_score"])


def _sector_normalized_score(raw_score: float, sector: dict[str, Any],
                              stats: dict[str, float]) -> float:
    """Z-score normalise then sigmoid to [0,1] (0=best match), then add angular penalty."""
    z = (raw_score - stats["mean"]) / max(stats["std"], 1e-8)
    norm = float(1.0 / (1.0 + np.exp(-z)))  # sigmoid: 0=best fragment
    return float(norm + 0.25 * sector["angular_score"])


def _bridge_requests(
    linker_rankings: dict[int, list[dict[str, Any]]],
    linkers: list[Any],
    dummy_options: list[tuple[int, list[dict[str, Any]]]],
    fragments_per_sector: int,
    request_limit: int,
    anchor_pose: dict[str, Any] | None,
    linker_distance_tolerance: float,
    linker_conformers: int,
    Chem: Any,
    random_seed: int,
    drop_2d: bool = True,
) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    for dummy_pair in itertools.combinations(dummy_options, 2):
        (map_a, sectors_a), (map_b, sectors_b) = dummy_pair
        # A given linker is re-ranked for every (sector_a, sector_b) pair, so the
        # same top linkers would otherwise be requested many times. Dedupe by
        # linker so each unique linker is embedded/scored once per dummy pair.
        seen_linkers: set[str] = set()
        # Union of sectors from both dummies — one linker spans the full pocket
        union_sectors = sectors_a + sectors_b
        union_sector_ids = [s["sector_id"] for s in union_sectors]
        union_angles = [s["angle_deg"] for s in union_sectors]
        union_direction = _mean_direction([s["direction"] for s in union_sectors])
        for sector_a in sectors_a:
            for sector_b in sectors_b:
                ranked_linkers = _rank_bridge_linkers(
                    linker_rankings=linker_rankings,
                    linkers=linkers,
                    sector_a=sector_a,
                    sector_b=sector_b,
                    limit=fragments_per_sector,
                    anchor_pose=anchor_pose,
                    map_a=map_a,
                    map_b=map_b,
                    linker_distance_tolerance=linker_distance_tolerance,
                    linker_conformers=linker_conformers,
                    Chem=Chem,
                    random_seed=random_seed,
                    drop_2d=drop_2d,
                )
                for linker in ranked_linkers:
                    if linker["linker_name"] in seen_linkers:
                        continue
                    seen_linkers.add(linker["linker_name"])
                    if drop_2d:
                        score_a = linker["score"]
                        score_b = linker["score"]
                    else:
                        score_a = _dummy_adjusted_score(linker["score"], sector_a)
                        score_b = _dummy_adjusted_score(linker["score"], sector_b)
                    requests.append(
                        {
                            "mode": "bridge",
                            "sector_ids": union_sector_ids,
                            "dummy_sector_angles": union_angles,
                            "linker_geometry": {
                                "target_span": linker.get("target_span"),
                                "linker_span": linker.get("linker_span"),
                                "span_error": linker.get("span_error"),
                                "exit_angle_mean": linker.get("exit_angle_mean"),
                                "exit_angle_min": linker.get("exit_angle_min"),
                                "exit_angle_max": linker.get("exit_angle_max"),
                            },
                            "direction": union_direction,
                            "attachments": [
                                {
                                    "map": map_a,
                                    "linker": linker["linker"],
                                    "sector_fragment_score": score_a,
                                },
                                {
                                    "map": map_b,
                                    "linker": linker["linker"],
                                    "sector_fragment_score": score_b,
                                },
                            ],
                        }
                    )
                    if len(requests) >= request_limit:
                        return requests
    return requests


def _rank_bridge_linkers(
    linker_rankings: dict[int, list[dict[str, Any]]],
    linkers: list[Any],
    sector_a: dict[str, Any],
    sector_b: dict[str, Any],
    limit: int,
    anchor_pose: dict[str, Any] | None,
    map_a: int,
    map_b: int,
    linker_distance_tolerance: float,
    linker_conformers: int,
    Chem: Any,
    random_seed: int,
    drop_2d: bool = True,
) -> list[dict[str, Any]]:
    if drop_2d:
        # Geometry-only: every linker is span-tested against the anchor gap and
        # ranked by span penalty; the 2D vector match is dropped. Shuffle first
        # so the request-limit cap samples a representative slice of the
        # span-fitting linkers instead of favouring library order.
        ranked: list[dict[str, Any]] = []
        for linker in linkers:
            geometry = _linker_geometry_score(
                Chem=Chem,
                linker=linker,
                anchor_pose=anchor_pose,
                map_a=map_a,
                map_b=map_b,
                tolerance=linker_distance_tolerance,
                conformers=linker_conformers,
            )
            if geometry is None:
                continue
            ranked.append(
                {
                    "linker": linker,
                    "linker_name": linker.name,
                    "score": float(geometry["penalty"]),
                    "linker_span": geometry["span"],
                    "target_span": geometry["target"],
                    "span_error": geometry["error"],
                    "exit_angle_mean": geometry.get("exit_angle_mean"),
                    "exit_angle_min": geometry.get("exit_angle_min"),
                    "exit_angle_max": geometry.get("exit_angle_max"),
                }
            )
        rng = random.Random(random_seed)
        rng.shuffle(ranked)
        ranked.sort(key=lambda item: item["score"])
        return ranked

    by_name: dict[str, dict[str, Any]] = {}
    for ranked in linker_rankings.get(int(sector_a["sector_id"]), []):
        by_name[ranked["linker_name"]] = {
            "linker": ranked["linker"],
            "linker_name": ranked["linker_name"],
            "score_a": ranked["score"],
        }
    ranked_linkers = []
    for ranked in linker_rankings.get(int(sector_b["sector_id"]), []):
        existing = by_name.get(ranked["linker_name"])
        if existing is None:
            continue
        geometry = _linker_geometry_score(
            Chem=Chem,
            linker=ranked["linker"],
            anchor_pose=anchor_pose,
            map_a=map_a,
            map_b=map_b,
            tolerance=linker_distance_tolerance,
            conformers=linker_conformers,
        )
        if geometry is None:
            continue
        score = 0.5 * (existing["score_a"] + ranked["score"]) + geometry["penalty"]
        ranked_linkers.append(
            {
                "linker": ranked["linker"],
                "linker_name": ranked["linker_name"],
                "score": float(score),
                "linker_span": geometry["span"],
                "target_span": geometry["target"],
                "span_error": geometry["error"],
                "exit_angle_mean": geometry.get("exit_angle_mean"),
                "exit_angle_min": geometry.get("exit_angle_min"),
                "exit_angle_max": geometry.get("exit_angle_max"),
            }
        )
    ranked_linkers.sort(key=lambda item: item["score"])
    return ranked_linkers[: max(1, limit)]


def _ranked_fragments(
    fragment_rankings: dict[int, list[dict[str, Any]]],
    sector_id: int,
    limit: int,
) -> list[dict[str, Any]]:
    ranked = fragment_rankings.get(int(sector_id), [])
    return ranked[: max(1, limit)]


def _linker_n_heavy(Chem: Any, linker: Any) -> int:
    """Heavy-atom count of a linker (dummies excluded)."""
    mol = Chem.MolFromSmiles(linker.smiles)
    if mol is None:
        return 0
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1)


def _linker_geometry_score(
    Chem: Any,
    linker: Any,
    anchor_pose: dict[str, Any] | None,
    map_a: int,
    map_b: int,
    tolerance: float,
    conformers: int,
) -> dict[str, float] | None:
    if anchor_pose is None:
        return {"target": 0.0, "span": 0.0, "error": 0.0, "penalty": 0.0}
    # The linker's attachment atoms replace the anchor dummies, so the gap the
    # linker must span is the dummy-tip-to-dummy-tip distance. The connection
    # atoms sit one bond length beyond the tips (inward/outward depending on
    # the exit vectors) and bias the distance by ~a bond; using them as the
    # target would let through linkers a full bond length too short.
    dummy_coords = anchor_pose.get("dummy_coords", {})
    if map_a in dummy_coords and map_b in dummy_coords:
        target = float(np.linalg.norm(dummy_coords[map_a] - dummy_coords[map_b]))
    else:
        neighbor_coords = anchor_pose.get("dummy_neighbor_coords", {})
        if map_a not in neighbor_coords or map_b not in neighbor_coords:
            return {"target": 0.0, "span": 0.0, "error": 0.0, "penalty": 0.0}
        target = float(np.linalg.norm(neighbor_coords[map_a] - neighbor_coords[map_b]))
    spans, exit_angles = _sample_linker_geometry(Chem, linker, conformers)
    if not spans:
        return None
    # Reject linkers too short to span the gap, and also linkers whose most
    # compact sampled conformation is still longer than the gap (these cannot
    # close the anchor in rigid mode and would fail the constrained embedding).
    best_span = max(spans)
    min_span = min(spans)
    shortfall = max(0.0, target - best_span)
    if shortfall > tolerance:
        return None
    if min_span > target + tolerance:
        return None
    geometry = {
        "target": target,
        "span": float(best_span),
        "error": float(shortfall),
        "penalty": float(shortfall / max(tolerance, 1e-6)) if tolerance > 0.0 else 0.0,
    }
    geometry.update(_exit_angle_stats(exit_angles))
    return geometry


def _sample_linker_geometry(
    Chem: Any,
    linker: Any,
    conformers: int,
) -> tuple[list[float], list[float] | None]:
    """Sample linker span and attachment exit-angle across conformers.

    Span is the attachment-atom-to-attachment-atom distance (the heavy
    neighbours of the two dummies; a dummy-to-dummy span would overstate reach).
    The exit angle is the angle between the two attachment atoms' inward
    continuation directions, each the mean unit vector to its non-dummy heavy
    neighbours: 180 deg is linear (para-like), ~120/60 deg is meta/ortho-like.
    The measure is invariant to flipping either direction. ``exit_angles`` is
    ``None`` when the linker cannot be embedded or its two attachments are the
    same atom.
    """
    cache = getattr(_sample_linker_spans, "_cache", None)
    if cache is None:
        cache = {}
        setattr(_sample_linker_spans, "_cache", cache)
    cache_key = (linker.smiles, max(1, conformers))
    if cache_key in cache:
        entry = cache[cache_key]
        if isinstance(entry, dict):
            return list(entry.get("spans", [])), entry.get("exit_angles")
        # Legacy span-only entries (in-memory list form).
        return list(entry), None

    try:
        from rdkit import RDLogger
        from rdkit.Chem import AllChem
    except ImportError:
        return [], None

    RDLogger.DisableLog("rdApp.*")
    try:
        mol = Chem.AddHs(Chem.MolFromSmiles(linker.smiles))
        attach_a = _find_dummy(mol, 1).GetNeighbors()[0].GetIdx()
        attach_b = _find_dummy(mol, 2).GetNeighbors()[0].GetIdx()
        conf_ids = AllChem.EmbedMultipleConfs(
            mol,
            numConfs=max(1, conformers),
            randomSeed=17,
            pruneRmsThresh=0.25,
        )
        spans: list[float] = []
        angles: list[float] | None = [] if attach_a != attach_b else None
        for conf_id in conf_ids:
            conf = mol.GetConformer(conf_id)
            span = conf.GetAtomPosition(attach_a).Distance(conf.GetAtomPosition(attach_b))
            spans.append(float(span))
            if angles is None:
                continue
            inward_a = _attachment_inward_direction(mol, conf, attach_a)
            inward_b = _attachment_inward_direction(mol, conf, attach_b)
            if inward_a is None or inward_b is None:
                angles = None
                continue
            cosine = float(np.clip(np.dot(inward_a, inward_b), -1.0, 1.0))
            angles.append(float(np.degrees(np.arccos(cosine))))
        cache[cache_key] = {"spans": spans, "exit_angles": angles}
        return spans, angles
    except Exception:
        cache[cache_key] = {"spans": [], "exit_angles": None}
        return [], None
    finally:
        RDLogger.EnableLog("rdApp.*")


def _attachment_inward_direction(mol: Any, conf: Any, atom_idx: int) -> np.ndarray | None:
    """Mean unit vector from an attachment atom toward its non-dummy heavy neighbours."""
    origin = np.asarray(list(conf.GetAtomPosition(atom_idx)), dtype=np.float64)
    direction = np.zeros(3, dtype=np.float64)
    for neighbor in mol.GetAtomWithIdx(atom_idx).GetNeighbors():
        if neighbor.GetAtomicNum() <= 1:
            continue
        vec = np.asarray(list(conf.GetAtomPosition(neighbor.GetIdx())), dtype=np.float64) - origin
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            direction += vec / norm
    norm = float(np.linalg.norm(direction))
    if norm < 1e-8:
        return None
    return direction / norm


def _exit_angle_stats(angles: list[float] | None) -> dict[str, float]:
    if not angles:
        return {}
    values = np.asarray([angle for angle in angles if np.isfinite(angle)], dtype=np.float64)
    if values.size == 0:
        return {}
    return {
        "exit_angle_mean": float(values.mean()),
        "exit_angle_min": float(values.min()),
        "exit_angle_max": float(values.max()),
    }


def _sample_linker_spans(Chem: Any, linker: Any, conformers: int) -> list[float]:
    """Span-only view of :func:`_sample_linker_geometry` (shared cache)."""
    spans, _angles = _sample_linker_geometry(Chem, linker, conformers)
    return spans


def _load_linker_span_cache(
    linker_library: str | Path,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Load the linker span/exit-angle cache, preferring v3 over span-only v2."""
    base = str(linker_library)
    for suffix, has_angles in ((".spans.v3.json", True), (".spans.v2.json", False)):
        cache_path = Path(base + suffix)
        if not cache_path.exists():
            continue
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        cache: dict[tuple[str, int], dict[str, Any]] = {}
        for key, value in raw.items():
            smiles, conf = key.split("||")
            if has_angles and isinstance(value, dict):
                cache[(smiles, int(conf))] = {
                    "spans": value.get("spans", []),
                    "exit_angles": value.get("exit_angles"),
                }
            else:
                cache[(smiles, int(conf))] = {"spans": value, "exit_angles": None}
        return cache
    return {}


def _save_linker_span_cache(linker_library: str | Path, cache: dict) -> None:
    """Persist the span/exit-angle cache as v3 (angles may be None)."""
    cache_path = Path(str(linker_library) + ".spans.v3.json")
    serializable: dict[str, dict[str, Any]] = {}
    for (smiles, conf), entry in cache.items():
        if isinstance(entry, dict):
            serializable[f"{smiles}||{conf}"] = {
                "spans": entry.get("spans", []),
                "exit_angles": entry.get("exit_angles"),
            }
        else:
            serializable[f"{smiles}||{conf}"] = {"spans": entry, "exit_angles": None}
    cache_path.write_text(json.dumps(serializable, ensure_ascii=False), encoding="utf-8")
