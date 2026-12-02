"""External-oracle evaluation of a PocketField candidate pool.

Compares the ranking produced by ``grow`` against an external oracle (a docking
score, an experimental label, or a costlier scorer) on the molecules present in
both. Reports ranking agreement, top-K overlap / recall / enrichment / NDCG, and
a Murcko-scaffold (chemotype) breakdown.

PocketField's ``score`` is lower-is-better. The oracle is lower-is-better by
default (as for docking scores); pass ``oracle_higher_is_better`` to flip it.
Metrics are computed on the intersection of the pool and the oracle, so a pool
that is much smaller than the oracle is scored fairly only on what it could
generate; ``n_oracle_absent`` reports how many oracle molecules were missing.

Pure analysis: writes nothing.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:  # RDKit is required for SMILES canonicalisation and scaffold extraction.
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    _HAS_RDKIT = True
except Exception:  # pragma: no cover - environment dependent
    Chem = None
    MurckoScaffold = None
    _HAS_RDKIT = False


def has_rdkit() -> bool:
    return _HAS_RDKIT


# --------------------------------------------------------------------------- #
# Small ranking metrics (pure NumPy; no SciPy in the runtime environment).
# --------------------------------------------------------------------------- #


def rankdata(values: Iterable[float]) -> np.ndarray:
    """Average ranks for ties (equivalent to ``scipy.stats.rankdata``)."""
    values = np.asarray(list(values), dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    sorted_vals = values[order]
    i = 0
    while i < values.size:
        j = i
        while j + 1 < values.size and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(a: Iterable[float], b: Iterable[float]) -> float:
    """Spearman rank correlation. Returns 0.0 for a constant vector."""
    ra = rankdata(a)
    rb = rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float(ra @ rb / denom) if denom else 0.0


def ndcg_at_k(scores: Iterable[float], relevance: Iterable[float], k: int) -> float:
    """NDCG@k for a lower-is-better ``scores`` ordering and higher-is-better relevance."""
    scores = np.asarray(list(scores), dtype=np.float64)
    relevance = np.asarray(list(relevance), dtype=np.float64)
    k = min(int(k), scores.size)
    if k <= 0:
        return 0.0
    order = np.argsort(scores, kind="mergesort")[:k]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(relevance[order] * discounts))
    ideal = np.sort(relevance)[::-1][:k]
    idcg = float(np.sum(ideal * discounts))
    return dcg / idcg if idcg > 0 else 0.0


# --------------------------------------------------------------------------- #
# SMILES canonicalisation and Murcko scaffolds.
# --------------------------------------------------------------------------- #


def canonical_smiles(smiles: str) -> str:
    if not _HAS_RDKIT:
        return smiles
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else smiles


def murcko_scaffold(smiles: str, generic: bool = False) -> str | None:
    """Canonical Murcko scaffold SMILES, or None if the molecule cannot be parsed.

    An empty string means the molecule is acyclic; callers label that case.
    """
    if not _HAS_RDKIT:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if generic:
            scaffold = MurckoScaffold.MakeScaffoldGeneric(scaffold)
        return Chem.MolToSmiles(scaffold)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Input loading.
# --------------------------------------------------------------------------- #


def load_candidates(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return (candidates, full_result) from a grow ``candidates.json``."""
    payload = json.loads(Path(path).read_text())
    if isinstance(payload, dict) and isinstance(payload.get("candidates"), list):
        return payload["candidates"], payload
    if isinstance(payload, list):
        return payload, {}
    raise ValueError(f"{path} is not a candidates.json (no 'candidates' list)")


def _oracle_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8-sig")
    if suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if suffix == ".json":
        payload = json.loads(text)
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            rows = []
            for key, value in payload.items():
                row = dict(value) if isinstance(value, dict) else {"score": value}
                row.setdefault("smiles", key)
                rows.append(row)
            return rows
        raise ValueError(f"{path} is not a JSON list or object")
    # Default: CSV with a header row.
    reader = csv.DictReader(text.splitlines())
    return list(reader)


def load_oracle(
    path: str | Path,
    smiles_column: str = "smiles",
    score_column: str = "score",
) -> tuple[dict[str, float], dict[str, int]]:
    """Return (canonical_smiles -> score, {"duplicates", "skipped"})."""
    rows = _oracle_rows(Path(path))
    scores: dict[str, float] = {}
    duplicates = 0
    skipped = 0
    for row in rows:
        if not isinstance(row, dict):
            skipped += 1
            continue
        smiles = row.get(smiles_column)
        value = row.get(score_column)
        if smiles is None or value is None:
            skipped += 1
            continue
        try:
            score = float(value)
        except (TypeError, ValueError):
            skipped += 1
            continue
        key = canonical_smiles(str(smiles).strip())
        if key in scores:
            duplicates += 1
            continue
        scores[key] = score
    return scores, {"duplicates": duplicates, "skipped": skipped}


# --------------------------------------------------------------------------- #
# Scaffold breakdown.
# --------------------------------------------------------------------------- #


def _scaffold_labels(smiles_list: list[str], generic: bool) -> tuple[list[str], int]:
    labels: list[str] = []
    unparsed = 0
    for smiles in smiles_list:
        scaffold = murcko_scaffold(smiles, generic=generic)
        if scaffold is None:
            labels.append("<unparsed>")
            unparsed += 1
        elif scaffold == "":
            labels.append("<acyclic>")
        else:
            labels.append(scaffold)
    return labels, unparsed


def _counts(codes: np.ndarray, order: np.ndarray, k: int) -> dict[int, int]:
    counts: dict[int, int] = defaultdict(int)
    for code in codes[order[:k]]:
        counts[int(code)] += 1
    return counts


def _normalized_entropy(counts: dict[int, int], k: int) -> float:
    if not counts or k <= 1:
        return 0.0
    probs = np.array(list(counts.values()), dtype=np.float64) / float(k)
    entropy = -float(np.sum(probs * np.log(probs)))
    max_entropy = float(np.log(min(len(counts), k)))
    return entropy / max_entropy if max_entropy > 0 else 0.0


def _scaffold_report(
    smiles_list: list[str],
    pf_order: np.ndarray,
    oracle_order: np.ndarray,
    k: int,
    generic: bool,
    min_group_size: int,
    top_groups: int,
) -> dict[str, Any]:
    labels, unparsed = _scaffold_labels(smiles_list, generic)
    vocabulary = sorted(set(labels))
    code_of = {label: index for index, label in enumerate(vocabulary)}
    codes = np.array([code_of[label] for label in labels], dtype=np.int64)
    n_scaffolds = len(vocabulary)

    pf_pos = np.empty(pf_order.size, dtype=np.int64)
    pf_pos[pf_order] = np.arange(pf_order.size)
    oracle_pos = np.empty(oracle_order.size, dtype=np.int64)
    oracle_pos[oracle_order] = np.arange(oracle_order.size)

    pf_counts = _counts(codes, pf_order, k)
    oracle_counts = _counts(codes, oracle_order, k)
    top_share_pf = max(pf_counts.values()) / k if pf_counts else 0.0
    top_share_oracle = max(oracle_counts.values()) / k if oracle_counts else 0.0

    groups = []
    for code, label in enumerate(vocabulary):
        members = np.flatnonzero(codes == code)
        if members.size < min_group_size:
            continue
        in_pf = int(np.sum(pf_pos[members] < k))
        in_oracle = int(np.sum(oracle_pos[members] < k))
        overlap = int(np.sum((pf_pos[members] < k) & (oracle_pos[members] < k)))
        groups.append(
            {
                "scaffold": label,
                "n": int(members.size),
                "pf_top": in_pf,
                "oracle_top": in_oracle,
                "overlap": overlap,
                "mean_pf_rank_pct": float(100.0 * pf_pos[members].mean() / max(pf_order.size - 1, 1)),
            }
        )
    groups.sort(key=lambda row: (-row["n"], row["scaffold"]))

    return {
        "kind": "murcko_generic" if generic else "murcko",
        "n_scaffolds": n_scaffolds,
        "n_unparsed": unparsed,
        "k": k,
        "top_scaffold_share_pf": float(top_share_pf),
        "top_scaffold_share_oracle": float(top_share_oracle),
        "entropy_pf": _normalized_entropy(pf_counts, k),
        "entropy_oracle": _normalized_entropy(oracle_counts, k),
        "groups": groups[:top_groups],
    }


# --------------------------------------------------------------------------- #
# Main entry points.
# --------------------------------------------------------------------------- #


def evaluate_pool(
    candidates: list[dict[str, Any]],
    oracle_scores: dict[str, float],
    *,
    k_values: Iterable[int] = (10, 25, 50, 100),
    oracle_higher_is_better: bool = False,
    scaffolds: bool = True,
    min_group_size: int = 2,
    top_groups: int = 10,
) -> dict[str, Any]:
    # Collapse duplicate pool molecules, keeping the best (lowest) PocketField score.
    pool: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        smiles = candidate.get("smiles")
        if not smiles:
            continue
        try:
            score = float(candidate["score"])
        except (KeyError, TypeError, ValueError):
            continue
        key = canonical_smiles(str(smiles))
        previous = pool.get(key)
        if previous is None or score < previous["score"]:
            pool[key] = {"smiles": str(smiles), "score": score}

    matched = [
        {"smiles": row["smiles"], "pf": row["score"], "oracle": oracle_scores[key]}
        for key, row in pool.items()
        if key in oracle_scores
    ]
    n = len(matched)
    if n == 0:
        raise ValueError("no molecules are common to the candidate pool and the oracle")

    pf = np.array([row["pf"] for row in matched], dtype=np.float64)
    oracle_raw = np.array([row["oracle"] for row in matched], dtype=np.float64)
    oracle_oriented = -oracle_raw if oracle_higher_is_better else oracle_raw

    pf_order = np.argsort(pf, kind="mergesort")
    oracle_order = np.argsort(oracle_oriented, kind="mergesort")
    oracle_rank = np.empty(n, dtype=np.int64)
    oracle_rank[oracle_order] = np.arange(n)
    relevance = (n - oracle_rank).astype(np.float64)  # best oracle molecule has relevance n

    metrics = []
    for k in sorted({int(value) for value in k_values}):
        if k <= 0 or k > n:
            continue
        overlap = len(set(pf_order[:k].tolist()) & set(oracle_order[:k].tolist()))
        recall = overlap / k
        metrics.append(
            {
                "k": k,
                "overlap": overlap,
                "recall": recall,
                "precision": recall,
                "enrichment_factor": recall / (k / n),
                "ndcg": ndcg_at_k(pf, relevance, k),
            }
        )

    report: dict[str, Any] = {
        "schema": "pocketfield.evaluate.v1",
        "n_pool": len(pool),
        "n_oracle": len(oracle_scores),
        "n_matched": n,
        "n_oracle_absent": max(len(oracle_scores) - n, 0),
        "n_pool_unscored": max(len(pool) - n, 0),
        "oracle_orientation": "higher_is_better" if oracle_higher_is_better else "lower_is_better",
        "spearman": spearman(pf, oracle_oriented),
        "metrics": metrics,
    }

    if scaffolds:
        if _HAS_RDKIT:
            k_max = min(max((m["k"] for m in metrics), default=min(n, 10)), n)
            smiles_list = [row["smiles"] for row in matched]
            report["scaffolds"] = {
                kind: _scaffold_report(
                    smiles_list, pf_order, oracle_order, k_max, generic, min_group_size, top_groups
                )
                for kind, generic in (("murcko", False), ("generic", True))
            }
        else:
            report["scaffolds"] = None
            report["scaffold_note"] = "RDKit unavailable; scaffold split skipped"
    return report


def evaluate_files(
    candidates_path: str | Path,
    oracle_path: str | Path,
    *,
    oracle_smiles_column: str = "smiles",
    oracle_score_column: str = "score",
    oracle_higher_is_better: bool = False,
    k_values: Iterable[int] = (10, 25, 50, 100),
    scaffolds: bool = True,
    min_group_size: int = 2,
    top_groups: int = 10,
) -> dict[str, Any]:
    candidates, result = load_candidates(candidates_path)
    oracle_scores, oracle_info = load_oracle(
        oracle_path, smiles_column=oracle_smiles_column, score_column=oracle_score_column
    )
    if not oracle_scores:
        raise ValueError(f"no usable oracle scores found in {oracle_path}")

    report = evaluate_pool(
        candidates,
        oracle_scores,
        k_values=k_values,
        oracle_higher_is_better=oracle_higher_is_better,
        scaffolds=scaffolds,
        min_group_size=min_group_size,
        top_groups=top_groups,
    )
    report["candidates_path"] = str(candidates_path)
    report["oracle_path"] = str(oracle_path)
    report["oracle_duplicates"] = oracle_info["duplicates"]
    report["oracle_skipped"] = oracle_info["skipped"]

    max_candidates = None
    if isinstance(result, dict):
        filters = result.get("filters")
        if isinstance(filters, dict):
            max_candidates = filters.get("max_candidates")
    truncated = False
    if max_candidates is not None:
        try:
            max_candidates = int(max_candidates)
            truncated = max_candidates > 0 and len(candidates) >= max_candidates
        except (TypeError, ValueError):
            max_candidates = None
    report["max_candidates"] = max_candidates
    report["pool_truncated"] = truncated
    return report
