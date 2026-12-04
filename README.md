# PocketField

Probe-based spherical interaction-energy fields for pocket-conditioned molecule generation. PocketField ranks growth sectors from a 3D chemical-probe field around a protein binding pocket, then enumerates fragments and linkers from mapped anchor dummy atoms and scores the resulting RDKit candidates.

It is a deterministic, non-learned pipeline — an MVP of a CMB-like workflow. Candidates are ranked by 3D field/clash/solvation scoring; the 15-dim coefficient-vector match is an opt-in prefilter (`--no-drop-2d`) that is off by default.

---

## Overview

```
receptor PDB ─┐
              ├─► build ──► field.npz
ligand PDB ───┘             metadata.json
                            growth_plan.json
                                   │
                                   ▼
                              grow ──► candidates.sdf
                                        candidates.json
                                        sector_coefficients.json
                                        fragment_features.json
                                        dummy_sector_assignments.json
                                   │
                ┌──────────────────┴───────────────────┐
                ▼                                      ▼
       scripts/score_docked.py                scripts/solvation.py
       PocketField fit + OBC-GBSA             OBC-GBSA / explicit TIP3P
       → ranked.sdf (one combined score)      → solvation energies only
```

```
pocketfield build ──► pocketfield grow ──► docked/candidate poses
      │                    │                        │
      ▼                    ▼                        ▼
   field.npz          candidates.sdf         two independent downstream tools:
   metadata.json      candidates.json        • score_docked.py (fit + solvation)
   growth_plan.json   sector/fragment vectors  • solvation.py (solvation only)
```

The two scripts are alternatives, not stages: `score_docked.py` folds OBC-GBSA solvation into a single PocketField ranking, while `solvation.py` reports solvation alone (and is the one that offers explicit TIP3P water).

The field is not a raw conformal ESP map. Each value is an interaction-energy well computed at the original 3D sample point before spherical indexing, which avoids treating the 2D spherical projection as the physical object.

---

## Installation

```bash
python3 -m pip install -e .
```

The core field builder needs only NumPy. Candidate growth requires RDKit; solvation scoring additionally requires the OpenFF Toolkit (and OpenMM for explicit water).

```bash
# Recommended: a conda env with RDKit + OpenFF + OpenMM
conda create -n pocketfield python=3.12
conda activate pocketfield
pip install -e .
pip install rdkit openff-toolkit openmm
```

Optional retrosynthesis validation needs `rdchiral` (see [Filtering](#filtering)).

---

## Quick Start

### 1. Build a field

```bash
pocketfield build \
  --protein receptor.pdb \
  --center 12.4,3.1,-8.0 \
  --out-dir out/pocket_001/field
```

Or use ligand atoms to define the pocket center:

```bash
pocketfield build \
  --protein receptor.pdb \
  --ligand ligand.pdb \
  --out-dir out/pocket_001/field
```

Outputs `field.npz`, `metadata.json`, and `growth_plan.json` into `out/pocket_001/field/`.

### 2. Grow candidates

```bash
python -m pocketfield.cli grow \
  --field out/pocket_001/field/field.npz \
  --plan out/pocket_001/field/growth_plan.json \
  --metadata out/pocket_001/field/metadata.json \
  --out-dir out/pocket_001/grow
```

The default anchor is `C([*:1])([*:2])([*:3])[*:4]`. Dummy atoms mark growth sites. The generator attaches built-in probe-compatible fragments, embeds and optimizes 3D conformers with RDKit, aligns them toward ranked sectors, penalizes pocket clashes, and writes `candidates.sdf` and `candidates.json` (the sector/fragment feature vectors are written only under `--no-drop-2d`).

### 3. One-step design

```bash
pocketfield design \
  --protein receptor.pdb \
  --ligand ligand.pdb \
  --out-dir out/pocket_001 \
  --fragment-library examples/fragments.csv
```

Writes `out/pocket_001/field/` and `out/pocket_001/grow/`.

### 4. Inspect growth outputs

```bash
python -m pocketfield.cli inspect \
  --grow-dir out/pocket_001/grow \
  --top 10 \
  --json-out out/pocket_001/grow/inspection.json
```

Read-only (except `--json-out`); audits sector chemistry, dummy assignments, fragment/linker matches, desolvation penalties, and candidate score summaries.

### 5. Score docked poses (PocketField + solvation)

```bash
python scripts/score_docked.py \
  --field out/pocket_001/field/field.npz \
  --metadata out/pocket_001/field/metadata.json \
  --sdf docked_poses.sdf \
  --output ranked.sdf \
  --solvation obc \
  --solvation-weight 0.15
```

Computes a PocketField fit score per molecule plus an OBC-GBSA solvation free energy, then combines them into one ranking. See [Scoring](#scoring).

### 6. Solvation free energy (standalone)

```bash
python scripts/solvation.py --sdf out/pocket_001/grow/candidates.sdf
```

Reports OBC-GBSA and (optionally) explicit TIP3P solvation energies for each molecule.

### 7. Evaluate a candidate pool against an external oracle

```bash
python -m pocketfield.cli evaluate \
  --candidates out/pocket_001/grow/candidates.json \
  --oracle oracle_scores.csv \
  --oracle-score-column dock_score \
  --k 10,25,50,100 \
  --json-out out/pocket_001/grow/evaluation.json
```

Compares PocketField's 3D ranking with an external oracle (docking score, experimental label, or a costlier scorer) on the shared molecules and reports Spearman, top-K overlap / recall, enrichment factor, NDCG, and a Murcko-scaffold breakdown. `--oracle-higher-is-better` flips the oracle orientation (default: lower is better, as for docking). Run `grow` with a large `--max-candidates` first — a truncated pool biases the head metrics, and the command warns when the pool size hits the cap. The scaffold split is whole-molecule Murcko (or `murcko_generic`) chemistry; with a fixed anchor every candidate shares the anchor rings, so groups reflect the full molecule, not just the grown arm.

### 8. Residue hotspots (diagnostic)

```bash
python -m pocketfield.cli hotspots \
  --field out/pocket_001/field/field.npz \
  --metadata out/pocket_001/field/metadata.json \
  --reference-ligand ligand.pdb \
  --json-out out/pocket_001/field/hotspots.json
```

Summarizes a built probe field per pocket residue, mirroring the PI/energy hotspot split from FMOPhore. Each field placement is attributed to every residue with an atom within `--contact-distance` (default 4.0 Å). PI% is the fraction of those placements whose best probe energy is favorable (`--favorable-energy`, default 0); `mean_energy` averages that best energy over the favorable placements only. Residues with `--min-contacts` (default 5) or fewer placements, or with no favorable placement, get PI% = 0. Residues are split at the pocket mean PI and at `--energy-cutoff` (default −4.0 kcal/mol): **Anchor** (accessible + strong), **Accessible** (accessible + weak), **Transient** (buried + strong), **Non-hotspot**. `--reference-ligand` (PDB/SDF/MOL) adds a crystal-contact recall block.

This is reporting only — it does not affect scoring, ranking, or growth. Treat the categories as a field-derived description, not a validated predictor: on the 6DUK and 1M17 fields, ligand-contact high-PI recall was 73% and 83%, but the fraction of a grown arm's contacts landing on Anchor/high-PI residues showed no meaningful correlation with candidate score (Spearman −0.14 to +0.10).

### 9. Mixed fragment library from the local bank

```bash
python mixed_bank_select.py \
  --reference-ligand out/pocket_001/ligand.sdf \
  --anchor-structure out/pocket_001/anchor_core.sdf \
  --protein out/pocket_001/receptor_A.pdb \
  --output out/pocket_001/mixed_fragments.csv

python -m pocketfield.cli grow ... \
  --mode fragment \
  --fragment-library out/pocket_001/mixed_fragments.csv
```

Builds a fragment library from two sources and mixes them. **Reference-like** candidates come from `frag_terminal_rigorous` in the local Postgres bank (`--bank-dsn`, default `postgresql://localhost:5432/fragenv`), ranked by Morgan radius 2 / 1024-bit Tanimoto to the reference fragment F, fusing a global and an attachment-marked fingerprint (reciprocal-rank fusion; `--reference-min-tanimoto`, default 0.2). **Novel** candidates come from a `frase_rich` weighted triplet index: the reference fragment's pocket-environment fingerprint is queried against the index files (`--index`; defaults to the `rich_pocket_pdbbind` + `rich_pocket_rcsbq0..3` chunks under `frase_rich/work`), the same PDB is excluded, and fragments more than `--novel-max-tanimoto` (default 0.6) similar to F are rejected. `--reference-fraction` (default 0.5) sets the mix; a shortfall in one arm is filled from the other.

F is the part of the reference ligand that was replaced, i.e. the ligand minus the anchor core (`--reference-ligand` + `--anchor-structure`). It is derived from the posed ligand so the environment query stays in the pocket frame. `--reference-fragment` accepts an explicit F instead: a SMILES with one `[*:1]`, or a posed SDF (with `--reference-attach-atom` when it has no dummy). A SMILES-only F still needs `--reference-ligand` (for coordinates) when the novel arm is enabled, and `--protein` (or `--pdb-id`) is required to build the environment. Common gates: exactly one attachment, attachment element matching F (`--attach-element`), and a heavy-atom band of `n_F ± 8` (`--heavy-min`/`--heavy-max`). The reference bank's rigorous terminal fragments top out at 12 heavy atoms, so on a large F the bank arm supplies only the smaller analogs.

The output is a normal PocketField fragment CSV: `smiles` carries a mapped `[*:1]`, `probes` is derived from the atom types, and `name`/`arm`/`mode`/`score`/`source` plus per-arm similarity columns are extra metadata ignored by the loader. `score` is not comparable across arms (RRF fusion for reference, weighted environment overlap for novel). This path needs RDKit, `psql`, and a [frase_rich](https://github.com/sun1103/frase_rich) checkout (`--frase-root`); it does not import `frase_rich.patent_place`, so `pyarrow` is not required.

---

## Important Options

```bash
# build
--shells 2.5,3.5,4.5,6.0
--samples 2048
--sectors 64
--pocket-radius 8.0
--probes hydrophobic,hbond_donor,hbond_acceptor,positive,negative
--hbond-directional            # opt-in: gate H-bonds by estimated donor/lone-pair directions
--hbond-angle-cutoff 60       # cone half-angle for --hbond-directional

# grow / design
--anchor-smiles 'c1cc([*:1])ccc1[*:2]'
--anchor-structure examples/anchor_dummy.sdf
--reference-ligand path/to/reference.sdf
--sectors-per-dummy 4
--dummy-angle-cutoff 80
--local-sectors          # sample the field in a cone around each dummy exit vector
--local-directions 64    # cone directions per dummy under --local-sectors
--local-radii 1.5,2.5,3.5,4.5
--bridge-anchor-dummies
--linker-library examples/linkers.csv
--fragment-library examples/fragments.csv
--branch-fragments branches.json  # per-dummy fragment libraries: {"1": "aryl.csv", "2": "amide.csv"}
--expand-attachment-stereo  # duplicate fragments with an unassigned attachment stereocenter into cw/ccw variants
--growth-depth 3
--request-limit 5000
--max-heavy-atoms 45   # optional hard cap; off by default (soft size penalty ranks)
--max-linker-atoms 17  # bridge mode: drop linkers with more heavy atoms before 3D embed
--diversity-threshold 0.5   # pre-step fragment-level ECFP4 diversity; 1.0 = off
--max-clash-score 0.5   # soft top-3 clash; rejects C > 0.5 Å²
--max-clash-atom 1.0    # hard per-atom gate: reject any atom with severity > 1.0 Å²
--max-field-score 0.5
--size-prior 0.05    # weight of n_heavy/70 (scale only); 0 disables. ~0.034 for linker-scale (~70 atoms)
--sector-match-weight 0.25
--drop-2d            # default: grow every fragment (single mode) / every span-fitting linker (bridge), rank by 3D score
--no-drop-2d         # restore 2D vector-match prefilter selection
--cross-attention-weight 0.25
--linker-distance-tolerance 2.0
--linker-conformers 20
--linker-fit-rmsd-tolerance 3.0
--conformers 10
--score-ensemble best   # best | mean | median | p10 | robust (see Scoring below)
--ensemble-kt 0.012     # robust only: field soft-min temperature (normalised; 0.6 kcal/mol / 50)
--clash-quantile 90     # robust only: clash-score percentile (penalises fragile conformers)
--relax-in-pocket       # anchored only: rotate grown-atom torsions against field+clash before scoring
--relax-iters 60        # Nelder-Mead iterations for the torsion relaxation
--relax-strain-weight 1 # UFF strain penalty weight (0 disables; see Scoring)
--anchor-jitter 0       # anchored only: perturbed anchor poses per conformer (0 off; see Scoring)
--anchor-jitter-translation 0.3   # max translation jitter (A), uniform in a ball
--anchor-jitter-rotation 5        # max rotation jitter (deg), random axis, pivots on the anchor
--anchor-jitter-seed 17
--jitter-lambda 1       # jitter score = mean + lambda*std across poses
--funnel-keep 0         # cheap clash-only conformer screen; keep N before full scoring (0 off)
--pose-refine
--pose-refine-iters 60
```

---

## Pipeline Modules

| Module | Role |
|--------|------|
| `pocketfield/cli.py` | Command-line entry point — `build`, `grow`, `design`, `fragments`, `inspect`, `evaluate`, `hotspots` |
| `pocketfield/atoms.py` | PDB parsing, atom typing, pocket-atom selection by radius |
| `pocketfield/sphere.py` | Fibonacci sphere directions, shell sampling, numeric arg parsing |
| `pocketfield/probes.py` | Chemical probe definitions (hydrophobic, donor, acceptor, ±charge) |
| `pocketfield/field.py` | Spherical interaction-energy field (energy + Cartesian gradient) |
| `pocketfield/sectors.py` | Sector assignment and single/pair sector ranking |
| `pocketfield/plan.py` | Growth plan (ranked single sectors and adjacent pairs) |
| `pocketfield/library.py` | Fragment/linker library definitions, loading, and validation |
| `pocketfield/features.py` | 15-dim sector/fragment/linker vectors, match ranking, reference-occupancy screening |
| `pocketfield/geometry.py` | Anchor placement, exit vectors, dummy-sector assignment, reference occupancy |
| `pocketfield/growth.py` | Growth-request generation (sector cover, bridge linker span prefilter) |
| `pocketfield/assembly.py` | Bonds fragments/linkers onto the anchor through mapped dummies, 3D alignment |
| `pocketfield/rdkit_grow.py` | `pocketfield grow` orchestrator — embedding, scoring, candidate assembly |
| `pocketfield/scoring.py` | Candidate field/clash scoring against the pocket field |
| `pocketfield/evaluate.py` | External-oracle ranking metrics (top-K recall, EF, NDCG) and Murcko scaffold split |
| `pocketfield/hotspots.py` | Residue-level PI/energy hotspot classification from a built probe field |
| `pocketfield/attention.py` | Multi-head cross-attention fragment re-ranking (no learned params) |
| `pocketfield/solvation.py` | OBC-GBSA implicit-solvent free energy (pure NumPy) |
| `pocketfield/linker_export.py` | Linker SMILES normalization (`[*:1]`/`[*:2]`) and probe annotation |
| `pocketfield/merge_utils.py` | Fragment assembly + optional rdchiral retrosynthesis validation |
| `pocketfield/io.py` | JSON write helper |

### Scripts

| Script | Role |
|--------|------|
| `scripts/solvation.py` | Solvation free energy CLI — OBC-GBSA + explicit TIP3P water |
| `scripts/score_docked.py` | Score docked poses — PocketField fit + solvation, combined ranking |
| `scripts/demo_attention.py` | Demonstrates the production cross-attention re-ranking |
| `scripts/export_linkers.py` | Exports linker SMILES from an external database to a PocketField CSV |
| `scripts/prepare_arm_fragments.py` | Converts docked ARM fragments (plain SMILES) into a `[*:1]`-capped PocketField fragment library |
| `mixed_bank_select.py` | Mixes bank 2D analogs and `frase_rich` environment hits into a PocketField fragment CSV |

---

## Key Concepts

### Pocket field

For each sample point on several spherical shells, PocketField evaluates the interaction energy of chemical probes (hydrophobic, H-bond donor/acceptor, positive, negative — plus aromatic if requested). Energies are computed in 3D first, then indexed by sphere direction and shell radius.

`field.npz` contains:

- `directions`: `(samples, 3)` unit vectors.
- `points`: `(shells, samples, 3)` Cartesian sample points.
- `energies`: `(probes, shells, samples)` interaction energies (kcal/mol-like).
- `gradients`: `(probes, shells, samples, 3)` energy gradients.
- `sector_ids`: `(samples,)` sector assignment per direction.
- `sector_centers`: `(sectors, 3)` unit sector-center directions.

The Lennard-Jones repulsion is capped per atom pair at `+--vdw-cap` kcal/mol (default 20, `0` disables). The raw 12-6 wall reaches ~10⁷ kcal/mol at grid points inside a pocket atom; the cap bounds that region (zero gradient inside it) while leaving the attractive well and the 50 kcal/mol field-score normalisation untouched, so candidate scores are unchanged. Electrostatics use a constant `--dielectric` (default 20).

**Directional H-bonds (`--hbond-directional`, off by default).** PDB hydrogens are dropped at parse, so donor/lone-pair directions are estimated from heavy atoms only: backbone N (`−unit(N→CA + N→C_prev)`), backbone O (`O→C`), ASN/GLN amide carbonyl, LYS NZ, the three ARG guanidinium N, and named His tautomers (HID/HIE/HIP, protonated ring N). Rotors get a small direction *set*: hydroxyl H at six azimuths 109.5° from O→C (Tyr restricted to ±30° of the ring plane), and carboxylates two in-plane lone pairs at ±60° from the outward C→O axis (pointing away from the carbon). Generic `HIS`, Met/Cys sulfur, and HETATM stay isotropic — no heavy-atom-derivable orientation. For each probe–atom pair the best-aligned direction of the set is used and the Gaussian H-bond well is scaled by `clip((cosθ − cos(cutoff)) / (1 − cos(cutoff)), 0, 1)`, so a probe within `--hbond-angle-cutoff` (default 60°) sees the full well and one on the wrong side sees none. LJ, Coulomb, hydrophobic, and gradients of the angular term are unaffected; with the flag off the field is bit-identical. The flag and cutoff are recorded in `metadata.json` (`hbond_directional`, `hbond_angle_cutoff`), and `--local-sectors` local evaluation reuses them — **rebuild the field** when toggling.

### Sectors

The sphere is partitioned into approximately equal sectors. Each sector gets a best probe, best shell, field score, direction vector, and gradient-derived growth vector. Sectors are not the same as growth sites: when an anchor is spatially known, sectors are clustered around each anchor dummy exit vector.

**Local cone sectors (`--local-sectors`, off by default).** Instead of assigning global build-plan sectors, `grow` samples the probe field at `dummy + r·dir` for directions inside the `--dummy-angle-cutoff` cone around each dummy exit vector and radii from `--local-radii`, scoring each direction by the mean of its lowest 25% energies across (probe, radius) — the same well-depth criterion used for global sectors. Output `dummy_sector_assignments.json` entries carry `"local": true` and pseudo ids `1000000 + anchor_map·1000 + rank`, so they cannot be confused with global sector ids. Because an anchored candidate's pose and score come from the anchor landmarks (not `request["direction"]`), this changes recorded angles/ordering only — in single mode every fragment is still enumerated; in bridge mode linkers are still ranked by span. Its payoff is as a direction prefilter for large libraries later. It requires `--anchor-structure` and the default `--drop-2d`, and is incompatible with `--reachable-sectors` and `--reference-ligand` (both key on global sector ids).

### Anchor

The anchor is the fixed starting scaffold. It must use mapped RDKit dummy atoms (`[*:1]`, `[*:2]`, `[*:3]`, …). Bare `*` atoms are rejected because they cannot be mapped to spatial dummy positions.

Valid:

```text
c1cc([*:1])ccc1[*:2]
[*:1]c1ccccc1.[*:2]CC
```

Invalid:

```text
*c1ccccc1.*CC
```

`--anchor-structure` (SDF/MOL/PDB) is optional but important when the anchor is already placed in the pocket. Dummy isotope labels `1`, `2`, `3`, … map to `[*:1]`, `[*:2]`, `[*:3]`, …. PocketField clusters and ranks sectors around each dummy exit vector instead of assigning global top sectors blindly.

### Fragments and linkers

Fragments are one-dummy substituents (`[*:1]C`, `[*:1]O`, `[*:1]C(=O)O`). Linkers are two-dummy bridges (`[*:1]CC[*:2]`, `[*:1]C(=O)N[*:2]`) used in bridge mode to connect two anchor dummy sites:

```text
anchor [*:1] -> linker [*:1]
anchor [*:2] -> linker [*:2]
```

Fragment and linker libraries may be `.csv`, `.json`, or `.jsonl`. Only `smiles` is required; optional `name` and `probes` columns are honored. Minimal CSV:

```csv
smiles
[*:1]CCO
[*:1]c1ccccc1
```

Linker CSV:

```csv
smiles
[*:1]CC[*:2]
[*:1]C(=O)N[*:2]
```

**Per-branch fragment libraries (`--branch-fragments`).** A two-dummy anchor such as a stereocenter that carried two heavy substituents needs each branch grown from its own chemistry. `--branch-fragments` takes a JSON map of dummy map number → fragment library path:

```json
{"1": "aryl.csv", "2": "amide.csv"}
```

Each referenced library must use `[*:1]` dummies (validated at load). Under the default `--drop-2d` this applies to every anchor map, so single growth on map 1 only samples `aryl.csv` and map 2 only `amide.csv`; pair growth draws one fragment from each, filling both dummies in one molecule. Dummies absent from the map fall back to the shared `--fragment-library`. The union of all libraries supplies fragment-level features and 2D reference stats; per-dummy rankings under `--no-drop-2d` come from that dummy's own library. Unknown map keys are rejected.

**Attachment stereochemistry (`--expand-attachment-stereo`, off by default).** With a one-dummy exit, a fragment whose attachment atom carries two heavy substituents introduces a new stereocenter. RDKit ETKDG samples both configurations across conformers for an unassigned center, but the conformer funnel (`--conformers`, `--funnel-keep`) can drop the better one before scoring. This flag duplicates each such fragment into explicit `_cw`/`_ccw` variants (stated SMILES, same probes, names suffixed) so each configuration is searched independently; fragments that already specify the center or have none (linear/sp2 attachments) pass through unchanged. Applies to `--fragment-library` and every `--branch-fragments` library. Expect a modest attempt increase proportional to the unassigned-stereocenter fraction (roughly a fifth of a bank-like library in practice). The choice is recorded as `filters.expand_attachment_stereo` in `candidates.json`.

**Linker exit-vector geometry.** Alongside its span, each linker's attachment geometry is recorded: the angle between the mean inward directions at its two attachment atoms (averaged over non-dummy heavy neighbours, so ring attachments are handled). The angle is sign-invariant: a para-phenylene is ≈ 180° (linear), meta ≈ 120° (bent), ortho ≈ 60°. Bridge candidate records expose it as `linker_geometry.exit_angle_mean/min/max` (300 K conformer envelope), next to `target_span`/`linker_span`/`span_error`. These are **metadata only** — no ranking or filtering consumes them. Span and angle samples cache in `<linker-library>.spans.v3.json` keyed by `smiles||conformers`; an existing `.spans.v2.json` still loads (spans only, angles stay `None` until the linker is re-embedded).

### Bridge mode

Use bridge mode when disconnected anchor components should be connected through an enumerated linker:

```bash
pocketfield design \
  --protein receptor.pdb \
  --ligand ligand.pdb \
  --anchor-smiles '[*:1]c1ccccc1.[*:2]CC' \
  --bridge-anchor-dummies \
  --linker-library examples/linkers.csv
```

In bridge mode PocketField uses true two-dummy linkers, bonds anchor site `[*:1]` to the linker `[*:1]` neighbor and `[*:2]` to the linker `[*:2]` neighbor, then removes all dummy atoms. Candidate records use `mode: bridge` and produce connected SMILES.

When `--anchor-structure` is supplied, the two anchor components are held at their docked coordinates while the linker is fit between them. The anchor atoms are kept fixed during a constrained UFF minimization, so the linker's torsions relax to close the gap rather than the anchor moving off its docked pose. A candidate whose linker attachment atoms land farther than `--linker-fit-rmsd-tolerance` (default 3.0 Å) from their anchor dummy targets is rejected as `poor_linker_closure`; the residual is recorded in each candidate's `linker_fit_rmsd`.

### Vector matching (`--no-drop-2d` only)

PocketField computes a 15-dim coefficient vector for each sector and a matching feature vector for each fragment/linker. These are **only computed and written under `--no-drop-2d`**; under the default `--drop-2d` the vector match is skipped entirely because it proved anti-predictive of the 3D field fit (see "2D vector-match prefilter (dropped)").

```text
[0] hydrophobic       [1] hbond_donor   [2] hbond_acceptor
[3] positive          [4] negative      [5] aromatic
[6] steric_openness   [7] small_size    [8] medium_size
[9] large_size        [10] rigidity     [11] polarity
[12] depth            [13] water_displacement  [14] buried_polar_support
```

Sector coefficients come from probe-well strength, best-shell depth, steric openness, polarity/rigidity preference, and burial-dependent water-displacement and buried-polar support. Fragment/linker features come from atom types, donor/acceptor counts, formal charge, aromaticity, heavy-atom count, bond-rigidity proxy, and probe tags. The three size dims are a soft partition (`small/medium/large` peak at different sizes) rather than copies of a single size scalar.

Only the **six chemistry dims** (`hydrophobic`, `hbond_donor`, `hbond_acceptor`, `positive`, `negative`, `aromatic`) are matched: "pocket wants X" and "molecule has X" point the same way. Matching uses **cosine similarity**, not a raw dot product. A raw dot grows with the number of features on the candidate, so feature-rich/large fragments scored "better" while `pf_score`'s size penalty works the other way — that magnitude bias was the residual anti-prediction. Cosine is invariant to how much of a composition there is. Size is a one-sided *capacity* relation: a small fragment fits anywhere, so only overfilling a sector's open room is penalised.

```text
sector_match_score =
  -cosine(sector_chem, candidate_chem)
  + 0.5 * max(0, candidate.large_size - sector.steric_openness)   # overfill
  + unsupported_polar_desolvation_penalty
```

Lower is better. The desolvation penalty is applied **outside** the similarity so a desolvation risk penalizes unsupported buried polar atoms rather than rewarding polar fragments.

Evaluated against the real `pf_score` on a 442-candidate enumeration (`test2`):

| descriptor | Spearman(2D, pf_score) | ρ vs field / clash / n_heavy | Top-10 EF | Top-10 mean pf (all = 0.1538) |
|---|---|---|---|---|
| old full-vector dot | −0.68 | −0.26 / −0.15 / −0.75 | 0.0 | 0.1667 (worse than avg) |
| chemistry cosine | **+0.42** | +0.21 / +0.02 / +0.42 | **8.8** | 0.1488 (better than avg) |

The old descriptor was anti-predictive on every component (it rewarded heavy atoms that `pf_score` penalises); the cosine version agrees with all three. Head recall is still modest (2 of the pf Top-10), which is why `--drop-2d` remains the default rather than using this as a hard prefilter.

### Cross-attention re-ranking (`--no-drop-2d` only)

When `--cross-attention-weight > 0` **and `--no-drop-2d` is set**, fragment rankings are refined by multi-head cross-attention over nearby sector feature vectors — a fragment bound in one sub-pocket is influenced by what sits in neighbouring sub-pockets. There are no learned parameters. Cross-attention refines the same 2D fragment rankings that the default `--drop-2d` discards.

| Mechanism | Role |
|-----------|------|
| Co-assignment exclusion | Sectors bound by the same fragment (shared dummy) are self, not neighbours |
| Sparse attention | Only top-k spatially closest active sectors matter |
| Multi-head attention | Pharm (complementarity), shape (similarity), polar (similarity) heads |
| Charge modulation | Charged/polar fragments are more sensitive to neighbour environment |
| Confidence gating | Neighbours agree → amplified; disagree → dampened |
| Self-check | Fragment similarity to its own sector reinforces the base score |
| Mean-centering | Approximately zero-sum re-ranking per sector; above-mean → bonus, below-mean → penalty |

The base score uses **similarity** (the fragment should be what the pocket wants), while neighbour attention uses **complementarity** (a neighbour that wants X will itself be X, so my fragment should complement X).

### Scoring

PocketField scores are lower-is-better; the field and clash components are in `[0, 1]` and the final score is a weighted sum (max 0.70):

```text
per_atom:   norm = (E_raw - E_min) / 50        # clip [0,1], 50 kcal/mol cap
field_score = mean(norm over grown atoms)      # anchored growth
            = mean(norm over all heavy atoms)  # de-novo (no fixed anchor)

per_atom clash severity c_i = max over pocket atoms of w · overlap²
overlap = r_pocket + r_ligand - 0.45 - d (Å);  w = 1.0 backbone, 0.3 sidechain
C           = mean of the 3 largest c_i          # top-3: one crash can't be diluted
clash_score = C / (C + 0.5)                      # monotone, [0,1), never hard-clipped
clash_max_atom = max_i c_i                       # drives the hard per-atom gate

pf_score = 0.35 × field_score + 0.30 × clash_score + 0.05 × (n_heavy / 70)
```

In anchored growth the field term averages over the **grown atoms only**. The docked anchor is identical across candidates, so including it (35 of ~48 heavy atoms) mostly measures the constant anchor and dilutes the part being designed: the whole-molecule mean has a spread of 0.015 across candidates, the grown-only mean 0.057. The whole-molecule value is still stored as `field_score_whole` for diagnostics. De-novo keeps the whole molecule, since nothing is fixed. The clash term uses the same grown-atom set.

The clash term is a **top-3 mean** of per-atom severities, not a per-heavy-atom average: averaging over the whole molecule let a single deep penetration vanish in a large, otherwise-clean candidate.

The size prior is `0.05` (`--size-prior`, `0` disables): a mild compactness preference, small enough that field fit and clash decide the ranking. At the old `0.15` weight the ordering of clash-free candidates was almost purely by size (Spearman with `n_heavy` = +0.96). The default was calibrated on 37–54 heavy-atom single-arm growth, where the term contributes 0.026–0.039; at ~70-heavy-atom linker scale the same setting is ~40% stronger, so use ≈`0.034` to keep the calibrated strength.

`grow` ranks candidates by `pf_score` alone. Under `--no-drop-2d`, the sector-match score selects which fragment fills each sector; under the default `--drop-2d` even that selection is skipped — every fragment is enumerated and only the 3D score decides.

### Conformer ensembles

Each request embeds `--conformers` conformers per candidate and scores every one; `--score-ensemble` reduces those per-conformer components to one ranking score:

- `best` (default) — the historical argmin-of-composite conformer. Back-compatible, but susceptible to winner's curse: the best of N conformers looks better than the molecule really is on the clash-dominated score.
- `mean` / `median` / `p10` — aggregate the composite, field and clash distributions with that statistic.
- `robust` — soft-min the field term with a Boltzmann average (`-kt·log Σ exp(−x/kt)`, `--ensemble-kt`, default `0.6/50 = 0.012` because the field term is normalised, not kcal/mol) and take the clash term at `--clash-quantile` (default 90) so a fragile, high-clash conformer is penalised instead of hidden. The worst per-atom severity across conformers is kept for the hard gate.

Per-candidate records expose `score_ensemble`, `ensemble_kt`, `clash_quantile`, and the full `conformer_scores` / `conformer_field_scores` / `conformer_clash_scores` arrays, so any other mode can be re-derived offline without re-embedding. The Boltzmann form is a soft minimum (at or just below the minimum field term).

### Pocket relaxation (`--relax-in-pocket`, anchored growth only)

By default an embedded conformer is UFF-minimised **in vacuum** (anchor atoms frozen), rigidly registered onto the docked anchor, and scored at that fixed geometry — the pocket only ever contributes to the score, never to the coordinates. `--relax-in-pocket` closes that gap: after registration it selects the grown atoms' rotatable torsions (single, non-ring, non-amide bonds whose moving side contains no anchor atom) and runs a Nelder-Mead local minimisation over those dihedrals with the anchor held fixed (`--relax-iters`, default 60). Torsion rotations preserve bond lengths and angles, so the result stays a valid conformer.

The objective is `field+clash + 0.35 × w × (E_UFF − E_ref) / 50 kcal/mol`, where `E_ref` is the UFF energy of the vacuum-minimised conformer and `w` is `--relax-strain-weight` (default 1, `0` disables). Using the same 50 kcal/mol scale as the field normalisation makes 50 kcal/mol of strain cost about as much as the whole field term; the penalty is added to the **reported** score, so ranking stays consistent with the geometry actually chosen.

On the 6DUK anchor (12 fragments × 3 conformers) relaxation is a **large** effect, tempered by the strain term: with `w=1` every candidate improved, median Δscore −0.07, worst −0.29, clash relief ≈0.21, torsion changes ≤98° (max strain ≈8 kcal/mol). With `w=0` (pure pocket fit) the median is −0.11 but torsions reach 145° and can be unphysical. On a larger 100-candidate, 10-conformer subsample of the same 500-fragment set, relaxation lowered the composite for 98% of candidates (median −0.02, worst −0.19) and re-ranked the top of the list (top-10 overlap with the vacuum ranking 0.30 among matched candidates) — it changes *which* molecules win, not just their scores. Keep the flag off by default until the coupling is validated externally. It does **not**, however, make the ensemble clash quantiles meaningful (see below).

**Calibration warning (6DUK, 10 conformers).** High clash quantiles are *not* a usable robustness signal, with or without pocket relaxation. With vacuum-minimised conformers (474 candidates), aggregating clash at p50–p95 collapses the ranking (Spearman vs `best` 0.33–0.41, top-10 overlap 0.00; `corr(min clash, p90 clash) = +0.05`): the high quantile re-ranks candidates by how many pocket-incompatible torsions ETKDG sampled, not by molecular quality. Re-running the calibration with `--relax-in-pocket` (100-candidate subsample) does not fix this — relaxation shrinks the per-candidate clash spread only ~17% (median max−min 0.76→0.63), leaves `corr(min clash, p90 clash) ≈ 0`, and high quantiles still decay the ranking (robust q90 Spearman +0.12; q-sweep +0.86 / +0.80 / +0.60 / +0.39 / +0.12 at q = 10 / 25 / 50 / 75 / 90). Each conformer relaxes into its own local basin, so the high-clash tail still reflects basin sampling. Only mild quantiles track `best`: `p10` (ρ +0.85, top-10 overlap 0.70) and robust at q≈10 (ρ +0.86). The field soft-min temperature is inert (ρ 0.334→0.314 over kt 0.006–0.05). Use `p10` for a mild winner's-curse guard; do not use `robust` with a high `--clash-quantile` even after relaxation. `best` stays the default until an external oracle validates any change.

### Anchor-pose jitter (`--anchor-jitter`, anchored growth only)

The docked anchor pose is itself uncertain: a rigid placement error of a few tenths of an Angstrom can change the grown arm's field fit and clash. `--anchor-jitter N` measures that sensitivity. For each conformer it scores the identity pose plus `N` perturbed poses — a random-axis rotation (angle uniform in `[0, --anchor-jitter-rotation]`, default 5°) and a translation uniform in a ball of radius `--anchor-jitter-translation` (default 0.3 Å) — pivoting on the anchor atoms so the grown arm swings more than the core. The per-conformer score becomes `mean + λ·std` across those `N+1` scores (`--jitter-lambda`, default 1); the candidate is ranked by the best such conformer and the SDF keeps that conformer at its identity pose. Jitter is deterministic for a given `--anchor-jitter-seed` (default 17).

Records gain `conformer_jitter_scores` (per conformer: identity first, then the jittered poses), `conformer_jitter_mean` / `_std`, `conformer_robust_scores`, `score_no_jitter`, and the jitter settings. It requires `--anchor-structure` and composes with `--score-ensemble best` only — combining it with another ensemble mode raises an error, because the two robustness mechanisms have no well-defined composition. Off by default (bit-identical output). With `--relax-in-pocket`, relaxation runs at the identity pose only; the jittered poses re-score that already-relaxed geometry. The hard clash/field filters are evaluated on the identity-pose ensemble, so jitter only re-ranks and selects the representative conformer — it never rejects a molecule whose identity pose is acceptable.

### Conformer funnel (`--funnel-keep`)

Embedding produces many conformers, but field scoring, `--relax-in-pocket` and `--anchor-jitter` are paid per conformer. `--funnel-keep N` adds a cheap screening stage: after embedding and alignment, each conformer gets a clash-only score (the same top-k severity term used by the full scorer, without the field lookup), and only the `N` lowest-clash conformers proceed to field scoring, relaxation and jitter. The remaining ensemble is aggregated exactly as before (`--score-ensemble` applies to the survivors), so the funnel trades recall on conformers that look sterically bad for a proportional reduction in scoring cost.

The screen is a pure cheapest-clash selection, not a hard rejection: if fewer than `N` conformers were embedded, all are scored. Records gain `funnel_keep`, `conformer_funnel_clash_scores`, `conformer_funnel_screened_ids` and `conformer_funnel_kept_ids`.

Calibration: 15 fragments × 10 conformers, keep 3, on two pockets (6DUK and a 1M17/erlotinib field). Without jitter the ranking was unchanged on both (6DUK zero deltas; 1M17 one delta of 0.003). With `--anchor-jitter 6`: Spearman 0.996 / 0.989, top-5 and top-10 overlap 1.0 on both, max score delta ≤0.014, and 6DUK runtime fell from 66 s to 38 s. With `--relax-in-pocket` the screen sees pre-relaxation geometry: on 1M17 top-5 stayed identical and max score delta was 0.015, but clustered mid-ranks shuffled (Spearman 0.836).

Keep 3 is the calibrated operating point (≈30% of conformers). Aggressive screening is unsafe and pocket-dependent: `--funnel-keep 1` gave Spearman 0.961 on 6DUK but 0.593 on 1M17 (top-5 overlap 0.6), with `--funnel-keep 2` at 0.754 on 1M17. Because the cheap signal ignores the field term, a high-field-fit conformer with middling clash can be screened out; a conformer that relaxation would have rescued can also be dropped. Leave it off when conformer recall matters more than speed. Off by default (bit-identical output).

### OBC-GBSA solvation

`pocketfield/solvation.py` implements Onufriev-Bashford-Case generalized-Born with pairwise-descreened Born radii and a Shrake-Rupley nonpolar surface term:

```text
ΔG_el = -½ (1/ε_in - 1/ε_out) × 332 × ΣᵢΣⱼ qᵢqⱼ / f_GB
f_GB  = √(r² + RᵢRⱼ exp(-r² / 4RᵢRⱼ))

Born radii Rᵢ via HCT pairwise descreening (no bond exclusion)
ΔG_np = 0.005 × SASA           (Shrake-Rupley)
ΔG_solv = ΔG_el + ΔG_np
```

A more negative `ΔG_solv` means more soluble, hence harder to desolvate into the pocket.

### Combined ranking

`score_docked.py` folds the solvation penalty into the PocketField score:

```text
solv_penalty = (ΔG_max - ΔG) / (ΔG_max - ΔG_min)     # [0,1], most soluble → 1
combined = pf_score + w × solv_penalty
```

Default `w = 0.15` — PocketField dominates and solvation serves as a tiebreaker.

---

## Data Files

| Path | Description |
|------|-------------|
| `examples/tiny_receptor.pdb`, `examples/tiny_ligand.pdb` | Minimal smoke-test inputs |
| `examples/anchor_dummy.sdf` | Example 3D anchor with positioned dummy atoms |
| `examples/fragments.csv`, `examples/linkers.csv` | Built-in fragment/linker libraries |
| `examples/fragments_smiles_only.csv`, `examples/linkers_smiles_only.csv` | Minimal SMILES-only libraries |

`tests/6duk_*` (the EGFR reference protein, precomputed field, and grow outputs) are gitignored — they are large, per-experiment reference data supplied separately.

---

## Output Structure

```
out/pocket_001/
├── field/                            # `build` output (also written by `design`)
│   ├── field.npz                     # directions, shells, points, energies, gradients, sectors
│   ├── metadata.json                 # center, pocket atoms, probes, shell/sector settings
│   └── growth_plan.json              # ranked single sectors + adjacent sector pairs
└── grow/                             # `grow` output (also written by `design`)
    ├── candidates.sdf                # ranked 3D molecules with score properties
    ├── candidates.json               # score table, fragments, sector ids, SMILES
    ├── dummy_sector_assignments.json # dummy map -> nearby sectors (geometry + field score)
    ├── sector_coefficients.json      # per-sector 15-dim coefficient vectors (--no-drop-2d only)
    ├── fragment_features.json        # per-fragment 15-dim feature vectors (--no-drop-2d only)
    ├── linker_features.json          # per-linker 15-dim feature vectors (bridge mode + --no-drop-2d only)
    ├── sector_stats.json             # per-sector score mean/std (--no-drop-2d only)
    ├── reference_screening.json      # fragments vs reference-occupied sectors (only with --reference-ligand)
    └── reference_sector_coefficients.json  # 15-dim vectors for reference-occupied sectors (only with --reference-ligand)
```

---

## Filtering

Important filters:

```bash
--max-heavy-atoms 45   # optional; off by default — size is ranked via the soft penalty
--diversity-threshold 0.5   # pre-step fragment-level ECFP4 diversity; 1.0 = off
--max-clash-score 0.5   # soft top-3 clash; rejects C > 0.5 Å²
--max-clash-atom 1.0    # hard per-atom gate: reject any atom with severity > 1.0 Å²
--max-field-score 0.5
```

Optional retrosynthesis validation:

```bash
pocketfield design \
  ... \
  --retro-rules path/to/uspto.templates.classified.json.gz
```

This uses `RetrosynthesisValidator` from the bundled `pocketfield/merge_utils.py` (override with `--retro-script`). PocketField marks newly formed anchor-fragment or anchor-linker bonds with isotope pair `88/99`, calls the validator, then strips isotopes before writing outputs.

To disable the field/clash filters, raise the thresholds above their maxima (`--max-clash-score 1.0 --max-field-score 1.0` disables both soft filters, since `clash_score < 1` and `field_score ≤ 1`; use a large value such as `--max-clash-atom 1e9` to disable the hard per-atom gate); for real pockets, keep them strict.

### Diversity selection

`--diversity-threshold` (default `1.0` = off) is a pre-step diversity filter in the spirit of STELLA's clustering-based selection: instead of spending 3D embedding on every enumerated candidate, PocketField computes an ECFP4 (radius 2) fingerprint on each *grown fragment/linker* (the variable substituent), not the whole molecule — the anchor is constant across candidates and would otherwise swamp the similarity signal. A candidate is dropped when its substituent *pattern* is similar to an already-kept candidate's at **every anchor map** (per-map Tanimoto > threshold); the same fragment on a different dummy stays distinct. This runs *before* `AddHs`/`EmbedMultipleConfs`/UFF, so the expensive 3D + scoring work is only paid for structurally diverse representatives. Requests are first sorted by their cheap sector-match score, so within each cluster the most promising member is the one that gets embedded. The cutoff is a max-Tanimoto on the substituent fingerprint — lower collapses more aggressively (e.g. `[*:1]CC` vs `[*:1]CCC` ≈ 0.56, while `[*:1]C` vs `[*:1]O` ≈ 0.2). A value around `0.5` collapses simple chain-length analogs but keeps distinct functional groups; `1.0` disables the filter. Tune it against the fragment library you want to treat as interchangeable.

### 2D vector-match prefilter (dropped)

`--drop-2d` (default on; `--no-drop-2d` restores the old path) removes the 15-dim vector-match score from candidate *selection*. The match was never part of the final ranking (`score = 0.35·field + 0.30·clash + 0.05·n_heavy/70`); it only pre-filtered which fragments/linkers got embedded. In both growth modes that prefilter was anti-predictive of the 3D field fit, so with it dropped `grow` enumerates every fragment (single mode) or every span-fitting linker (bridge mode — the geometric span check is feasibility, not chemistry, and is kept) and lets the 3D score rank the whole library. Pair/multi growth is skipped under `--drop-2d`, since enumerating all fragment combinations is intractable without a prefilter.

The anti-prediction traced to two compounding size biases: `steric_openness`, `large_size`, and `depth` were all the same size scalar (ρ = ±1.0), so the dot counted size four times; and even after restricting to chemistry dims, a raw dot grows with the number of features, so large fragments still scored "better" while `pf_score`'s size penalty (`0.05·n_heavy/70`) works the other way. Replacing the match with a chemistry **cosine** (magnitude-invariant) plus a one-sided size-capacity term (see "Vector matching") turns it from anti-predictive (Spearman(2D, `pf_score`) = −0.68) into predictive (+0.42) with a Top-10 enrichment factor of ~8.8. Head recall is still only 2/10 of the true Top-10, so a hard prefilter would still drop most of the best candidates — `--drop-2d` (full enumeration, 3D ranking) stays the default.

Under `--drop-2d` the 2D feature vectors and per-sector rankings are not even computed or written — `sector_coefficients.json`, `fragment_features.json`, `linker_features.json`, and `sector_stats.json` are omitted. Only `dummy_sector_assignments.json` remains, carrying the sector geometry (direction) and field well-depth score straight from the build plan; the dummy-sector assignment still needs that geometry to seed the de-novo alignment direction, but the 15-dim chemistry vector itself is unused.

---

## Current Scope

PocketField builds the field, sector plan, and first-pass RDKit candidates with field/clash/vector scoring plus heuristic desolvation. It is not yet a production de novo design engine. Current limitations:

- No external docking (in-house rigid-body pose refinement is opt-in via `--pose-refine`).
- Desolvation inside `grow` is a heuristic coefficient/penalty; explicit thermodynamics is only in the external `scripts/` solvation stage.
- Retrosynthesis validation is optional and does not replace a full synthetic-accessibility model.

---

## License

[MIT](LICENSE)
