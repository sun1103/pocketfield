#!/usr/bin/env python
"""Select a mixed fragment library for ``pocketfield grow``.

Two arms are mixed into one PocketField-compatible CSV:

* reference-like -- single-attachment fragments from the rigorous terminal
  table of the local fragment bank (Postgres), ranked by Morgan (radius 2,
  1024-bit) Tanimoto to the reference fragment F, fusing a global and an
  attachment-marked fingerprint.
* novel -- H-capped fragments retrieved from a ``frase_rich`` triplet index
  by the reference fragment's weighted pocket-environment fingerprint, with
  an upper 2D-similarity bound to F so the arm stays distinct.

F is the part of the reference ligand that was stripped off, i.e. the
reference ligand minus the anchor core. It is derived from the ligand pose
and the anchor structure so the environment query keeps the ligand's frame.

Example::

    python mixed_bank_select.py \
        --reference-ligand out/6duk_denovo/jbj_ligand.sdf \
        --anchor-structure out/6duk_denovo/anchor_core.sdf \
        --protein tests/6duk_protein.pdb \
        --output out/6duk_denovo/mixed_fragments.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

FP_RADIUS = 2
FP_BITS = 1024

# Local-checkout default; the project is public at
# https://github.com/sun1103/frase_rich (override with --frase-root).
DEFAULT_FRASE_ROOT = Path("/Users/mai/Software/frase_rich")
DEFAULT_FRASE_WORK = DEFAULT_FRASE_ROOT / "work"
DEFAULT_INDEX_CHUNKS = [
    DEFAULT_FRASE_WORK / "rich_pocket_pdbbind.pkl",
    DEFAULT_FRASE_WORK / "rich_pocket_rcsbq0.pkl",
    DEFAULT_FRASE_WORK / "rich_pocket_rcsbq1.pkl",
    DEFAULT_FRASE_WORK / "rich_pocket_rcsbq2.pkl",
    DEFAULT_FRASE_WORK / "rich_pocket_rcsbq3.pkl",
]
DEFAULT_UNION_INDEX = DEFAULT_FRASE_WORK / "rich_pocket_union.pkl"


# ---------------------------------------------------------------- RDKit utils

def _neutral(mol: Chem.Mol) -> Chem.Mol:
    from rdkit.Chem.MolStandardize import rdMolStandardize

    try:
        out = rdMolStandardize.Uncharger().uncharge(mol)
    except Exception:
        return mol
    if out is None or out.GetNumAtoms() != mol.GetNumAtoms():
        return mol
    return out


def _with_dummy_marks(mol: Chem.Mol, attach_idx: int) -> Chem.Mol:
    """Replace one attachment H cap with an unlabeled dummy bond.

    Mirrors ``frase_rich.patent_place._with_dummy_marks`` for a single site:
    an implicit H, an explicit H count, or a separate H atom can all be the
    cap.
    """
    rw = Chem.RWMol(mol)
    atom = rw.GetAtomWithIdx(attach_idx)
    free = [
        n.GetIdx()
        for n in atom.GetNeighbors()
        if n.GetAtomicNum() == 1 and n.GetIsotope() == 0
    ]
    if free:
        rw.RemoveAtom(free[0])
        attach_idx = attach_idx - 1 if free[0] < attach_idx else attach_idx
        atom = rw.GetAtomWithIdx(attach_idx)
    if atom.GetNumExplicitHs() > 0:
        atom.SetNumExplicitHs(atom.GetNumExplicitHs() - 1)
    dummy = rw.AddAtom(Chem.Atom(0))
    rw.AddBond(attach_idx, dummy, Chem.BondType.SINGLE)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out


def _strip_dummy(mol: Chem.Mol) -> Chem.Mol:
    """H-capped copy of a single-dummy molecule."""
    rw = Chem.RWMol(mol)
    dummies = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1:
        raise ValueError(f"expected exactly one dummy, found {len(dummies)}")
    rw.RemoveAtom(dummies[0])
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out


def _mapped_smiles(mol: Chem.Mol) -> str | None:
    """Dummy-marked SMILES with the attachment mapped as ``[*:1]``."""
    dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1:
        return None
    out = Chem.Mol(mol)
    out.GetAtomWithIdx(dummies[0].GetIdx()).SetAtomMapNum(1)
    return Chem.MolToSmiles(out)


def _fp(mol: Chem.Mol) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS, fpSize=FP_BITS
    )
    return np.asarray(gen.GetFingerprintAsNumPy(mol), dtype=np.uint8)


def _tanimoto(query: np.ndarray, library: np.ndarray) -> np.ndarray:
    shared = library @ query
    denom = library.sum(axis=1) + int(query.sum()) - shared
    return np.divide(shared, denom, out=np.zeros_like(shared, dtype=float), where=denom > 0)


def _read_molecule(path: str | Path) -> Chem.Mol:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".sdf", ".mol"}:
        mol = Chem.MolFromMolFile(str(path), removeHs=True, sanitize=True)
    elif suffix in {".pdb", ".ent"}:
        mol = Chem.MolFromPDBFile(str(path), removeHs=True, sanitize=True)
    elif suffix == ".smi":
        smiles = path.read_text(encoding="utf-8").split()[0]
        mol = Chem.MolFromSmiles(smiles)
    else:
        raise ValueError(f"unsupported molecule format: {path.suffix}")
    if mol is None:
        raise ValueError(f"RDKit could not parse {path}")
    return mol


# ------------------------------------------------------- reference fragment F

def _derive_fragment_from_ligand(
    ligand: Chem.Mol, anchor: Chem.Mol
) -> dict[str, Any]:
    dummies = [a.GetIdx() for a in anchor.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1:
        raise ValueError("anchor structure must contain exactly one dummy [*:1]")

    rw = Chem.RWMol(anchor)
    rw.RemoveAtom(dummies[0])
    core = rw.GetMol()
    Chem.SanitizeMol(core)

    matches = ligand.GetSubstructMatches(core, uniquify=True)
    if not matches:
        raise ValueError(
            "anchor core is not a substructure of the reference ligand; "
            "pass --reference-fragment instead"
        )
    if len(matches) > 1:
        raise ValueError(
            f"anchor core matches the ligand {len(matches)} times; "
            "pass --reference-fragment instead"
        )
    inside = set(int(i) for i in matches[0])
    boundary = [
        b
        for b in ligand.GetBonds()
        if (b.GetBeginAtomIdx() in inside) != (b.GetEndAtomIdx() in inside)
    ]
    if len(boundary) != 1:
        raise ValueError(
            f"expected one bond between anchor and reference fragment, found {len(boundary)}"
        )
    if boundary[0].GetBondType() != Chem.BondType.SINGLE:
        raise ValueError("anchor-reference boundary bond is not single")

    outside = [i for i in range(ligand.GetNumAtoms()) if i not in inside]
    remap = {old: new for new, old in enumerate(outside)}
    rw = Chem.RWMol(ligand)
    for idx in sorted(inside, reverse=True):
        rw.RemoveAtom(idx)
    frag = rw.GetMol()
    Chem.SanitizeMol(frag)
    if len(Chem.GetMolFrags(frag)) != 1:
        raise ValueError("reference fragment is disconnected after stripping the anchor")

    boundary_atom = (
        boundary[0].GetBeginAtomIdx()
        if boundary[0].GetBeginAtomIdx() not in inside
        else boundary[0].GetEndAtomIdx()
    )
    attach_idx = remap[boundary_atom]
    return _fragment_record(frag, attach_idx, source="ligand_minus_anchor")


def _fragment_record(frag: Chem.Mol, attach_idx: int, *, source: str) -> dict[str, Any]:
    atom = frag.GetAtomWithIdx(attach_idx)
    h_capped = Chem.Mol(frag)
    return {
        "mol": h_capped,
        "attach_idx": attach_idx,
        "attach_element": atom.GetSymbol(),
        "smiles": Chem.MolToSmiles(h_capped),
        "canonical": Chem.MolToSmiles(_neutral(h_capped)),
        "n_heavy": sum(1 for a in h_capped.GetAtoms() if a.GetAtomicNum() > 1),
        "source": source,
    }


def _fragment_from_argument(
    value: str, attach_atom: int | None, ligand_path: str | None
) -> dict[str, Any]:
    path = Path(value)
    if path.suffix.lower() in {".sdf", ".mol", ".pdb", ".ent"}:
        frag = _read_molecule(path)
        dummies = [a.GetIdx() for a in frag.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummies) == 1:
            attach_idx = frag.GetAtomWithIdx(dummies[0]).GetNeighbors()[0].GetIdx()
            h_capped = _strip_dummy(frag)
            attach_idx = attach_idx - 1 if dummies[0] < attach_idx else attach_idx
            record = _fragment_record(h_capped, attach_idx, source="sdf")
        elif dummies:
            raise ValueError("reference fragment SDF must have at most one dummy")
        elif attach_atom is None:
            raise ValueError(
                "reference fragment SDF has no dummy; pass --reference-attach-atom"
            )
        else:
            record = _fragment_record(frag, attach_atom, source="sdf")
        if record["mol"].GetNumConformers() == 0:
            raise ValueError("reference fragment SDF has no 3D conformer for the environment query")
        return record

    mol = Chem.MolFromSmiles(value)
    if mol is None:
        raise ValueError(f"cannot parse --reference-fragment SMILES: {value!r}")
    dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) == 1:
        attach_atom = mol.GetAtomWithIdx(dummies[0]).GetNeighbors()[0].GetIdx()
        h_capped = _strip_dummy(mol)
        attach_atom = attach_atom - 1 if dummies[0] < attach_atom else attach_atom
    elif dummies:
        raise ValueError("--reference-fragment must have at most one dummy")
    elif attach_atom is None:
        raise ValueError(
            "--reference-fragment without a dummy needs --reference-attach-atom"
        )
    else:
        h_capped = mol

    if ligand_path:
        ligand = _read_molecule(ligand_path)
        matches = ligand.GetSubstructMatches(h_capped, uniquify=True)
        if not matches:
            raise ValueError(
                "--reference-fragment is not a substructure of --reference-ligand"
            )
        match = matches[0]
        conf = Chem.Conformer(h_capped.GetNumAtoms())
        lig_conf = ligand.GetConformer()
        for frag_idx, lig_idx in enumerate(match):
            conf.SetAtomPosition(frag_idx, lig_conf.GetAtomPosition(int(lig_idx)))
        posed = Chem.Mol(h_capped)
        posed.RemoveAllConformers()
        posed.AddConformer(conf)
        h_capped = posed
    return _fragment_record(h_capped, attach_atom, source="smiles")


# ------------------------------------------------------------ reference arm

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _bank_rows(dsn: str, table: str):
    if not _IDENT.match(table):
        raise ValueError(f"unsafe bank table name: {table!r}")
    query = (
        f"COPY (SELECT id, smiles, frequency, n_heavy, n_rings, mw, n_rot "
        f"FROM {table} ORDER BY id) TO STDOUT WITH (FORMAT text, DELIMITER E'\\t', NULL '')"
    )
    proc = subprocess.Popen(
        ["psql", "-X", "-q", dsn, "-c", query],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        fields = line.rstrip("\n").split("\t")
        if len(fields) != 7:
            continue
        yield fields
    stderr = proc.stderr.read() if proc.stderr is not None else ""
    if proc.wait() != 0:
        raise RuntimeError(f"psql bank read failed: {stderr.strip()}")


def _select_reference_arm(
    query_global: np.ndarray,
    query_attach: np.ndarray,
    query_canonical: str,
    *,
    dsn: str,
    table: str,
    attach_elements: set[str],
    heavy_min: int,
    heavy_max: int,
    top_n: int,
    min_tanimoto: float,
    scan_limit: int | None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    global_fps: list[np.ndarray] = []
    attach_fps: list[np.ndarray] = []
    canon_seen: set[str] = set()

    for row in _bank_rows(dsn, table):
        if scan_limit is not None and len(records) >= scan_limit:
            break
        bank_id, smiles, frequency, n_heavy, n_rings, mw, n_rot = row
        try:
            n_heavy_i = int(n_heavy)
            frequency_i = int(frequency)
        except ValueError:
            continue
        if not (heavy_min <= n_heavy_i <= heavy_max):
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummies) != 1:
            continue
        attach_idx = dummies[0].GetNeighbors()[0].GetIdx()
        if mol.GetAtomWithIdx(attach_idx).GetSymbol() not in attach_elements:
            continue
        try:
            h_capped = _neutral(_strip_dummy(mol))
            marked = _neutral(mol)
        except Exception:
            continue
        canonical = Chem.MolToSmiles(h_capped)
        if canonical == query_canonical or canonical in canon_seen:
            continue

        mapped = _mapped_smiles(mol)
        if mapped is None:
            continue
        records.append(
            {
                "name": f"bank_{bank_id}",
                "smiles": mapped,
                "arm": "reference",
                "source": f"bank:{table}",
                "bank_id": bank_id,
                "frequency": frequency_i,
                "heavy_atoms": n_heavy_i,
                "n_rings": int(n_rings) if n_rings else 0,
                "n_rot": int(n_rot) if n_rot else 0,
                "mw": float(mw) if mw else 0.0,
                "attach_element": mol.GetAtomWithIdx(attach_idx).GetSymbol(),
                "pdb_id": "",
                "parent_smiles": "",
                "_canonical": canonical,
            }
        )
        canon_seen.add(canonical)
        global_fps.append(_fp(h_capped))
        attach_fps.append(_fp(marked))

    if not records:
        return []
    global_arr = np.vstack(global_fps)
    attach_arr = np.vstack(attach_fps)
    tan_global = _tanimoto(query_global, global_arr)
    tan_attach = _tanimoto(query_attach, attach_arr)

    order_g = np.argsort(-tan_global, kind="stable")
    order_a = np.argsort(-tan_attach, kind="stable")
    rank_g = np.empty_like(order_g)
    rank_a = np.empty_like(order_a)
    rank_g[order_g] = np.arange(len(order_g))
    rank_a[order_a] = np.arange(len(order_a))
    fused = 1.0 / (10.0 + rank_g) + 1.0 / (10.0 + rank_a)

    chosen: list[dict[str, Any]] = []
    for idx in np.argsort(-fused, kind="stable"):
        tg = float(tan_global[idx])
        if tg < min_tanimoto:
            continue
        record = dict(records[int(idx)])
        record["score"] = float(fused[idx])
        record["reference_tanimoto"] = tg
        record["attachment_tanimoto"] = float(tan_attach[idx])
        chosen.append(record)
        if len(chosen) >= top_n:
            break
    return chosen


# ---------------------------------------------------------------- novel arm

def _attach_index_from_parent(
    frag_smiles: str, parent_smiles: str, attach_elements: set[str]
) -> tuple[int, str] | None:
    frag = Chem.MolFromSmiles(frag_smiles)
    parent = Chem.MolFromSmiles(parent_smiles)
    if frag is None or parent is None:
        return None
    options = []
    for match in parent.GetSubstructMatches(frag, uniquify=True):
        inside = set(int(i) for i in match)
        boundary = [
            b
            for b in parent.GetBonds()
            if (b.GetBeginAtomIdx() in inside) != (b.GetEndAtomIdx() in inside)
        ]
        if len(boundary) != 1:
            continue
        atom_idx = (
            boundary[0].GetBeginAtomIdx()
            if boundary[0].GetBeginAtomIdx() in inside
            else boundary[0].GetEndAtomIdx()
        )
        frag_idx = match.index(atom_idx)
        element = frag.GetAtomWithIdx(frag_idx).GetSymbol()
        if element in attach_elements:
            options.append((frag_idx, element))
    unique = list(dict.fromkeys(options))
    return unique[0] if len(unique) == 1 else None


def _select_novel_arm(
    frag: dict[str, Any],
    env: list,
    table: Any,
    kwargs: dict[str, Any],
    *,
    index_paths: list[Path],
    pdb_id: str | None,
    attach_elements: set[str],
    heavy_min: int,
    heavy_max: int,
    top_n: int,
    candidate_pool: int,
    max_tanimoto: float,
) -> list[dict[str, Any]]:
    from frase_rich.index import WeightedTripletIndex
    from frase_rich.weighting import fp_weights_in_env

    raw, _env_res, method = fp_weights_in_env(
        frag["mol"],
        env,
        table=table,
        exclude_donor_atoms={frag["attach_idx"]},
        **kwargs,
    )
    if not raw:
        print("warning: environment weighting produced no fingerprints", file=sys.stderr)
        return []

    query_fp = _fp(_neutral(frag["mol"]))
    seen: set[str] = set()
    candidates: list[dict[str, Any]] = []

    for path in index_paths:
        index = WeightedTripletIndex.load(str(path))
        rows = index.query(
            [],
            query_fp_weights=raw,
            top_k=candidate_pool,
            min_matches=1,
            exclude_pdb=pdb_id,
            method="weighted",
        )
        for row in rows:
            smiles = row.get("frag_smiles")
            parent = row.get("parent_smiles")
            if not smiles or not parent:
                continue
            if int(row.get("n_attach", 0) or 0) != 1:
                continue
            n_heavy = int(row.get("n_heavy", 0) or 0)
            if not (heavy_min <= n_heavy <= heavy_max):
                continue
            resolved = _attach_index_from_parent(smiles, parent, attach_elements)
            if resolved is None:
                continue
            attach_idx, element = resolved
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            try:
                marked = _with_dummy_marks(mol, attach_idx)
            except Exception:
                continue
            mapped = _mapped_smiles(marked)
            if mapped is None:
                continue
            canonical = Chem.MolToSmiles(_neutral(mol))
            if canonical == frag["canonical"] or canonical in seen:
                continue
            tan = float(_tanimoto(query_fp, _fp(_neutral(mol))[None, :])[0])
            if tan > max_tanimoto:
                continue
            seen.add(canonical)
            candidates.append(
                {
                    "name": f"novel_{row['frag_id']}",
                    "smiles": mapped,
                    "arm": "novel",
                    "source": f"frase:{path.stem}",
                    "bank_id": row.get("frag_id", ""),
                    "frequency": "",
                    "heavy_atoms": n_heavy,
                    "n_rings": "",
                    "n_rot": "",
                    "mw": "",
                    "attach_element": element,
                    "pdb_id": row.get("pdb_id", ""),
                    "parent_smiles": parent,
                    "score": float(row.get("score_weighted", 0.0)),
                    "reference_tanimoto": tan,
                    "attachment_tanimoto": "",
                    "weight_method": method,
                    "_canonical": canonical,
                }
            )
        del index

    candidates.sort(key=lambda item: -item["score"])
    return candidates[:top_n]


# --------------------------------------------------------------------- main

def _default_heavy_band(n_heavy: int) -> tuple[int, int]:
    return max(3, n_heavy - 8), n_heavy + 8


def _index_paths(value: str | None, frase_root: Path) -> list[Path]:
    work = frase_root / "work"
    if value:
        paths = [Path(item) for item in value.split(",") if item.strip()]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise ValueError(f"index file not found: {missing[0]}")
        return paths
    chunks = [work / p.name for p in DEFAULT_INDEX_CHUNKS]
    if all(p.exists() for p in chunks):
        return chunks
    if (work / DEFAULT_UNION_INDEX.name).exists():
        return [work / DEFAULT_UNION_INDEX.name]
    raise ValueError(f"no frase_rich index found under {work}")


def _pdb_id_from_path(path: str | None) -> str | None:
    if not path:
        return None
    stem = Path(path).stem.lower()
    for suffix in ("_protein", "_receptor", "_pocket"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem or None


def _environment(protein_path: str, ligand_xyz: np.ndarray, radius: float) -> list:
    from frase_rich.protein import protein_residues
    from frase_rich.weighting import pocket_environment

    block = Path(protein_path).read_text(encoding="utf-8")
    residues = protein_residues(block)
    if not residues:
        raise ValueError(f"could not parse protein residues from {protein_path}")
    env = pocket_environment(residues, ligand_xyz, radius)
    if len(env) < 3:
        raise ValueError(f"only {len(env)} residues within {radius} A of the reference ligand")
    return env


def _mix(
    reference: list[dict[str, Any]],
    novel: list[dict[str, Any]],
    total: int,
    reference_fraction: float,
) -> list[dict[str, Any]]:
    target_ref = min(total, max(0, round(total * reference_fraction)))
    target_nov = total - target_ref
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()

    def take(rows, limit):
        added = 0
        for row in rows:
            if added >= limit:
                break
            if row["_canonical"] in seen:
                continue
            seen.add(row["_canonical"])
            chosen.append(row)
            added += 1
        return added

    take(reference, target_ref)
    take(novel, target_nov)
    if len(chosen) < total:
        take(reference[target_ref:], total - len(chosen))
    if len(chosen) < total:
        take(novel[target_nov:], total - len(chosen))
    return chosen


def _expand_attachment_stereo(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Duplicate fragments whose attachment atom is an unassigned stereocenter.

    The assembler replaces the dummy with the anchor bond; when the attachment
    atom is a tetrahedral center, the grown molecule has two enantiomers. A
    plain SMILES fixes neither, and RDKit embeds one arbitrary configuration,
    so score-based selection never sees the other. Emit both.
    """
    expanded: list[dict[str, Any]] = []
    for row in rows:
        mol = Chem.MolFromSmiles(row["smiles"])
        dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0] if mol is not None else []
        if len(dummies) != 1:
            expanded.append(row)
            continue
        attach = dummies[0].GetNeighbors()[0].GetIdx()
        centers = dict(Chem.FindMolChiralCenters(
            mol, includeUnassigned=True, useLegacyImplementation=False))
        if centers.get(attach) != "?":
            expanded.append(row)
            continue
        for tag, label in (
            (Chem.ChiralType.CHI_TETRAHEDRAL_CW, "cw"),
            (Chem.ChiralType.CHI_TETRAHEDRAL_CCW, "ccw"),
        ):
            variant = Chem.RWMol(mol)
            variant.GetAtomWithIdx(attach).SetChiralTag(tag)
            entry = dict(row)
            entry["smiles"] = Chem.MolToSmiles(variant)
            entry["name"] = f"{row['name']}_{label}"
            expanded.append(entry)
    return expanded


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    from pocketfield.linker_export import compute_probes

    columns = [
        "name", "smiles", "probes", "arm", "mode", "score", "source",
        "heavy_atoms", "attach_element", "reference_tanimoto",
        "attachment_tanimoto", "frequency", "bank_id", "pdb_id",
        "parent_smiles",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            out = {key: row.get(key, "") for key in columns}
            out["mode"] = row["arm"]
            out["probes"] = compute_probes(row["smiles"])
            writer.writerow(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = parser.add_argument_group("reference fragment")
    source.add_argument("--reference-ligand", help="Reference ligand whose pose frames the query.")
    source.add_argument("--anchor-structure", help="Anchor core SDF/MOL with one [*:1] dummy.")
    source.add_argument("--reference-fragment", help="F as SMILES or posed SDF; replaces ligand+anchor.")
    source.add_argument("--reference-attach-atom", type=int, help="Attachment atom index when F has no dummy.")
    source.add_argument("--protein", help="Receptor PDB in the reference ligand frame (novel arm).")
    source.add_argument("--pdb-id", help="Exclude this PDB's own fragments from the novel arm.")

    nov = parser.add_argument_group("novel arm")
    nov.add_argument("--frase-root", default=str(DEFAULT_FRASE_ROOT))
    nov.add_argument("--index", help="Comma-separated frase_rich index pickles; default: work chunks.")
    nov.add_argument("--env-radius", type=float, default=12.0)
    nov.add_argument("--candidate-pool", type=int, default=500, help="Rows fetched per index before gating.")
    nov.add_argument("--novel-max-tanimoto", type=float, default=0.6,
                     help="Reject novel-arm fragments at least this similar to F.")

    ref = parser.add_argument_group("reference arm")
    ref.add_argument("--bank-dsn", default="postgresql://localhost:5432/fragenv")
    ref.add_argument("--bank-table", default="frag_terminal_rigorous")
    ref.add_argument("--reference-min-tanimoto", type=float, default=0.2)
    ref.add_argument("--scan-limit", type=int, help="Stop after this many passed bank rows (debug).")

    common = parser.add_argument_group("selection")
    common.add_argument("--attach-element", help="Allowed attachment element(s), comma-separated.")
    common.add_argument("--heavy-min", type=int)
    common.add_argument("--heavy-max", type=int)
    common.add_argument("--total", type=int, default=50)
    common.add_argument("--reference-fraction", type=float, default=0.5)
    common.add_argument("--expand-attachment-stereo", action="store_true",
                        help="Emit both configurations when the attachment atom is an "
                             "unassigned stereocenter.")
    common.add_argument("--output", required=True)

    args = parser.parse_args(argv)

    if args.reference_fragment:
        frag = _fragment_from_argument(
            args.reference_fragment, args.reference_attach_atom, args.reference_ligand
        )
    elif args.reference_ligand and args.anchor_structure:
        ligand = _read_molecule(args.reference_ligand)
        anchor = _read_molecule(args.anchor_structure)
        frag = _derive_fragment_from_ligand(ligand, anchor)
    else:
        parser.error("pass --reference-ligand and --anchor-structure, or --reference-fragment")

    attach_elements = (
        {item.strip() for item in args.attach_element.split(",") if item.strip()}
        if args.attach_element
        else {frag["attach_element"]}
    )
    heavy_min, heavy_max = _default_heavy_band(frag["n_heavy"])
    if args.heavy_min is not None:
        heavy_min = args.heavy_min
    if args.heavy_max is not None:
        heavy_max = args.heavy_max

    target_ref = round(args.total * args.reference_fraction)
    target_nov = args.total - target_ref
    print(
        f"F: {frag['smiles']} ({frag['n_heavy']} heavy, attach {frag['attach_element']}, "
        f"{frag['source']}); band {heavy_min}-{heavy_max} heavy",
        file=sys.stderr,
    )

    query_global = _fp(_neutral(frag["mol"]))
    marked = _with_dummy_marks(frag["mol"], frag["attach_idx"])
    query_attach = _fp(_neutral(marked))

    reference_rows = []
    if target_ref:
        reference_rows = _select_reference_arm(
            query_global,
            query_attach,
            frag["canonical"],
            dsn=args.bank_dsn,
            table=args.bank_table,
            attach_elements=attach_elements,
            heavy_min=heavy_min,
            heavy_max=heavy_max,
            top_n=target_ref,
            min_tanimoto=args.reference_min_tanimoto,
            scan_limit=args.scan_limit,
        )
        print(f"reference arm: {len(reference_rows)} candidates", file=sys.stderr)

    novel_rows = []
    if target_nov:
        if not args.protein:
            parser.error("--protein is required for the novel arm (or set --reference-fraction 0)")
        if frag["mol"].GetNumConformers() == 0:
            parser.error("the novel arm needs a posed reference fragment (3D conformer)")
        sys.path.insert(0, args.frase_root)
        from frase_rich.weighting import triplet_table

        ligand = _read_molecule(args.reference_ligand) if args.reference_ligand else frag["mol"]
        ligand_xyz = np.asarray(ligand.GetConformer().GetPositions(), dtype=np.float64)
        env = _environment(args.protein, ligand_xyz, args.env_radius)
        table = triplet_table(env, d_lo=8.0, d_hi=12.0, use_pair_bias=True)
        kwargs = {
            "d_lo": 8.0, "d_hi": 12.0, "temperature": 1.0, "use_energy": True,
            "use_content": True, "pooling": "mean", "contact_cutoff": 6.0,
            "use_angles": True, "backbone": True, "energy_scale": 0.2,
            "content_scale": 0.3, "charge_method": "eem", "fp_aggregate": "mean",
            "use_pair_bias": True, "legacy_hbond": False,
        }
        index_paths = _index_paths(args.index, Path(args.frase_root))
        novel_rows = _select_novel_arm(
            frag,
            env,
            table,
            kwargs,
            index_paths=index_paths,
            pdb_id=args.pdb_id or _pdb_id_from_path(args.protein),
            attach_elements=attach_elements,
            heavy_min=heavy_min,
            heavy_max=heavy_max,
            top_n=target_nov,
            candidate_pool=args.candidate_pool,
            max_tanimoto=args.novel_max_tanimoto,
        )
        print(
            f"novel arm: {len(novel_rows)} candidates from {len(index_paths)} index file(s)",
            file=sys.stderr,
        )

    chosen = _mix(reference_rows, novel_rows, args.total, args.reference_fraction)
    if not chosen:
        print("error: no candidates passed the gates", file=sys.stderr)
        return 1
    if args.expand_attachment_stereo:
        n_before = len(chosen)
        chosen = _expand_attachment_stereo(chosen)
        print(f"stereo expansion: {n_before} -> {len(chosen)} fragments", file=sys.stderr)
    _write_csv(Path(args.output), chosen)
    n_ref = sum(1 for row in chosen if row["arm"] == "reference")
    print(
        f"wrote {len(chosen)} fragments ({n_ref} reference, {len(chosen) - n_ref} novel) "
        f"to {args.output}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
