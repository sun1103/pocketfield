from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pocketfield.cli import main


ROOT = Path(__file__).resolve().parents[1]


class PocketFieldSmokeTest(unittest.TestCase):
    def test_build_outputs_field_and_growth_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc = main(
                [
                    "build",
                    "--protein",
                    str(ROOT / "examples" / "tiny_receptor.pdb"),
                    "--ligand",
                    str(ROOT / "examples" / "tiny_ligand.pdb"),
                    "--out-dir",
                    tmp,
                    "--samples",
                    "64",
                    "--sectors",
                    "12",
                    "--shells",
                    "2.5,3.5",
                    "--top-k",
                    "3",
                ]
            )

            self.assertEqual(rc, 0)
            field = np.load(Path(tmp) / "field.npz")
            self.assertEqual(field["energies"].shape, (5, 2, 64))
            self.assertEqual(field["gradients"].shape, (5, 2, 64, 3))

            plan = json.loads((Path(tmp) / "growth_plan.json").read_text())
            self.assertEqual(plan["schema"], "pocketfield.growth_plan.v1")
            self.assertEqual(len(plan["single_sector_growing"]), 3)
            self.assertEqual(len(plan["paired_sector_growing"]), 3)

            meta = json.loads((Path(tmp) / "metadata.json").read_text())
            self.assertEqual(meta["vdw_cap"], 20.0)

    def test_vdw_cap_bounds_repulsion_without_touching_well(self) -> None:
        from pocketfield.atoms import Atom
        from pocketfield.field import compute_field
        from pocketfield.probes import get_probes

        atom = Atom(1, "CA", "ALA", "A", 1, "C", np.zeros(3), 1.70, 0.08, 0.0,
                    False, False, True, False)
        overlapping = np.array([[[0.2, 0.0, 0.0]]])   # deep inside the atom
        well = np.array([[[3.2, 0.0, 0.0]]])          # LJ well region
        # 'positive' has no H-bond / hydrophobic well so the capped region is
        # pure Lennard-Jones (the atom carries no charge → no Coulomb either).
        probes = get_probes("positive")
        e_hard, g_hard = compute_field([atom], overlapping, probes, vdw_cap=0.0)
        e_cap, g_cap = compute_field([atom], overlapping, probes, vdw_cap=20.0)
        self.assertGreater(e_hard[0, 0, 0], 1.0e6)
        self.assertAlmostEqual(e_cap[0, 0, 0], 20.0, places=4)
        self.assertEqual(float(np.linalg.norm(g_cap[0, 0, 0])), 0.0)
        e_well_hard, _ = compute_field([atom], well, probes, vdw_cap=0.0)
        e_well_cap, _ = compute_field([atom], well, probes, vdw_cap=20.0)
        self.assertAlmostEqual(e_well_hard[0, 0, 0], e_well_cap[0, 0, 0], places=9)

    def test_grow_outputs_rdkit_candidates_when_rdkit_available(self) -> None:
        try:
            import rdkit  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp) / "build"
            grow_dir = Path(tmp) / "grow"
            build_rc = main(
                [
                    "build",
                    "--protein",
                    str(ROOT / "examples" / "tiny_receptor.pdb"),
                    "--ligand",
                    str(ROOT / "examples" / "tiny_ligand.pdb"),
                    "--out-dir",
                    str(build_dir),
                    "--samples",
                    "64",
                    "--sectors",
                    "12",
                    "--shells",
                    "2.5,3.5",
                    "--top-k",
                    "4",
                ]
            )
            self.assertEqual(build_rc, 0)

            grow_rc = main(
                [
                    "grow",
                    "--field",
                    str(build_dir / "field.npz"),
                    "--plan",
                    str(build_dir / "growth_plan.json"),
                    "--metadata",
                    str(build_dir / "metadata.json"),
                    "--out-dir",
                    str(grow_dir),
                    "--max-candidates",
                    "5",
                    "--top-sectors",
                    "3",
                    "--fragments-per-sector",
                    "2",
                    "--max-clash-score",
                    "1000",
                    "--max-clash-atom",
                    "1000",
                    "--max-field-score",
                    "10000",
                ]
            )
            self.assertEqual(grow_rc, 0)

            candidates = json.loads((grow_dir / "candidates.json").read_text())
            self.assertGreater(candidates["candidate_count"], 0)
            self.assertGreater(candidates["attempted_requests"], 0)
            self.assertTrue((grow_dir / "candidates.sdf").exists())
            # --drop-2d (default) skips the 2D feature/ranking stack entirely.
            self.assertFalse((grow_dir / "sector_coefficients.json").exists())
            self.assertFalse((grow_dir / "fragment_features.json").exists())
            self.assertIn("sector_match_score", candidates["candidates"][0])
            # Conformer ensemble scoring records per-candidate stats.
            self.assertIn("n_conformers", candidates["candidates"][0])
            self.assertIn("best_conf_id", candidates["candidates"][0])
            self.assertIn("score_mean", candidates["candidates"][0])
            self.assertGreaterEqual(candidates["candidates"][0]["n_conformers"], 1)
            self.assertGreaterEqual(candidates["candidates"][0]["best_conf_id"], 0)
            # Reworked clash: top-k severity is reported and the hard per-atom
            # gate threshold is recorded.
            self.assertIn("clash_score_raw", candidates["candidates"][0])
            self.assertIn("clash_max_atom", candidates["candidates"][0])
            self.assertIn("max_clash_atom", candidates["filters"])
            # De-novo has no fixed anchor, so field fit is averaged over the
            # whole molecule: no grown subset, field_score == field_score_whole.
            cand = candidates["candidates"][0]
            self.assertIn("field_score_whole", cand)
            self.assertIsNone(cand["field_score_grown"])
            self.assertAlmostEqual(cand["field_score"], cand["field_score_whole"], places=9)
            self.assertEqual(candidates["filters"]["size_prior"], 0.05)

            inspect_rc = main(
                [
                    "inspect",
                    "--grow-dir",
                    str(grow_dir),
                    "--top",
                    "2",
                    "--json-out",
                    str(grow_dir / "inspection.json"),
                ]
            )
            self.assertEqual(inspect_rc, 0)
            inspection = json.loads((grow_dir / "inspection.json").read_text())
            self.assertEqual(inspection["schema"], "pocketfield.inspection_report.v1")
            # Without the 2D vector outputs, inspect degrades to the 3D summary.
            self.assertEqual(inspection["top_sectors"], [])
            self.assertNotIn("top_fragment_matches", inspection)
            self.assertNotIn("top_linker_matches", inspection)
            self.assertIn("candidate_summary", inspection)

    def test_grow_keeps_2d_vector_outputs_when_no_drop_2d(self) -> None:
        try:
            import rdkit  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp) / "build"
            grow_dir = Path(tmp) / "grow"
            build_rc = main(
                [
                    "build",
                    "--protein",
                    str(ROOT / "examples" / "tiny_receptor.pdb"),
                    "--ligand",
                    str(ROOT / "examples" / "tiny_ligand.pdb"),
                    "--out-dir",
                    str(build_dir),
                    "--samples",
                    "64",
                    "--sectors",
                    "12",
                    "--shells",
                    "2.5,3.5",
                    "--top-k",
                    "4",
                ]
            )
            self.assertEqual(build_rc, 0)

            grow_rc = main(
                [
                    "grow",
                    "--field",
                    str(build_dir / "field.npz"),
                    "--plan",
                    str(build_dir / "growth_plan.json"),
                    "--metadata",
                    str(build_dir / "metadata.json"),
                    "--out-dir",
                    str(grow_dir),
                    "--max-candidates",
                    "5",
                    "--top-sectors",
                    "3",
                    "--fragments-per-sector",
                    "2",
                    "--max-clash-score",
                    "1000",
                    "--max-clash-atom",
                    "1000",
                    "--max-field-score",
                    "10000",
                    "--no-drop-2d",
                ]
            )
            self.assertEqual(grow_rc, 0)

            candidates = json.loads((grow_dir / "candidates.json").read_text())
            self.assertGreater(candidates["candidate_count"], 0)
            self.assertTrue((grow_dir / "sector_coefficients.json").exists())
            self.assertTrue((grow_dir / "fragment_features.json").exists())

            sector_coefficients = json.loads((grow_dir / "sector_coefficients.json").read_text())
            self.assertIn("water_displacement", sector_coefficients["vector_keys"])
            self.assertIn("buried_polar_support", sector_coefficients["vector_keys"])
            self.assertIn("desolvation_risk", sector_coefficients["items"][0]["features"])

            fragment_features = json.loads((grow_dir / "fragment_features.json").read_text())
            self.assertIn("water_displacement", fragment_features["vector_keys"])
            self.assertIn("polar_desolvation_cost", fragment_features["items"][0]["features"])

            inspect_rc = main(
                [
                    "inspect",
                    "--grow-dir",
                    str(grow_dir),
                    "--top",
                    "2",
                    "--json-out",
                    str(grow_dir / "inspection.json"),
                ]
            )
            self.assertEqual(inspect_rc, 0)
            inspection = json.loads((grow_dir / "inspection.json").read_text())
            self.assertEqual(inspection["schema"], "pocketfield.inspection_report.v1")
            self.assertEqual(len(inspection["top_sectors"]), 2)
            self.assertIn("top_fragment_matches", inspection)
            self.assertIn("candidate_summary", inspection)

    def test_design_accepts_custom_fragment_library_when_rdkit_available(self) -> None:
        try:
            import rdkit  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        with tempfile.TemporaryDirectory() as tmp:
            rc = main(
                [
                    "design",
                    "--protein",
                    str(ROOT / "examples" / "tiny_receptor.pdb"),
                    "--ligand",
                    str(ROOT / "examples" / "tiny_ligand.pdb"),
                    "--out-dir",
                    tmp,
                    "--samples",
                    "64",
                    "--sectors",
                    "12",
                    "--shells",
                    "2.5,3.5",
                    "--top-k",
                    "4",
                    "--max-candidates",
                    "5",
                    "--top-sectors",
                    "3",
                    "--fragments-per-sector",
                    "2",
                    "--growth-depth",
                    "3",
                    "--request-limit",
                    "80",
                    "--max-clash-score",
                    "1000",
                    "--max-clash-atom",
                    "1000",
                    "--max-field-score",
                    "10000",
                    "--fragment-library",
                    str(ROOT / "examples" / "fragments.csv"),
                ]
            )
            self.assertEqual(rc, 0)

            candidates = json.loads((Path(tmp) / "grow" / "candidates.json").read_text())
            self.assertEqual(candidates["fragment_library"], str(ROOT / "examples" / "fragments.csv"))
            self.assertGreater(candidates["candidate_count"], 0)
            self.assertFalse((Path(tmp) / "grow" / "sector_coefficients.json").exists())

    def test_design_accepts_smiles_only_vendor_csv_when_rdkit_available(self) -> None:
        try:
            import rdkit  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        with tempfile.TemporaryDirectory() as tmp:
            rc = main(
                [
                    "design",
                    "--protein",
                    str(ROOT / "examples" / "tiny_receptor.pdb"),
                    "--ligand",
                    str(ROOT / "examples" / "tiny_ligand.pdb"),
                    "--out-dir",
                    tmp,
                    "--samples",
                    "64",
                    "--sectors",
                    "12",
                    "--shells",
                    "2.5,3.5",
                    "--top-k",
                    "4",
                    "--max-candidates",
                    "5",
                    "--top-sectors",
                    "3",
                    "--fragments-per-sector",
                    "2",
                    "--max-clash-score",
                    "1000",
                    "--max-clash-atom",
                    "1000",
                    "--max-field-score",
                    "10000",
                    "--fragment-library",
                    str(ROOT / "examples" / "fragments_smiles_only.csv"),
                ]
            )
            self.assertEqual(rc, 0)

            candidates = json.loads((Path(tmp) / "grow" / "candidates.json").read_text())
            self.assertEqual(
                candidates["fragment_library"],
                str(ROOT / "examples" / "fragments_smiles_only.csv"),
            )
            self.assertGreater(candidates["candidate_count"], 0)

    def test_grow_uses_anchor_structure_dummy_sector_assignments_when_rdkit_available(self) -> None:
        try:
            import rdkit  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp) / "build"
            grow_dir = Path(tmp) / "grow"
            build_rc = main(
                [
                    "build",
                    "--protein",
                    str(ROOT / "examples" / "tiny_receptor.pdb"),
                    "--ligand",
                    str(ROOT / "examples" / "tiny_ligand.pdb"),
                    "--out-dir",
                    str(build_dir),
                    "--samples",
                    "64",
                    "--sectors",
                    "12",
                    "--shells",
                    "2.5,3.5",
                    "--top-k",
                    "6",
                ]
            )
            self.assertEqual(build_rc, 0)

            grow_rc = main(
                [
                    "grow",
                    "--field",
                    str(build_dir / "field.npz"),
                    "--plan",
                    str(build_dir / "growth_plan.json"),
                    "--metadata",
                    str(build_dir / "metadata.json"),
                    "--out-dir",
                    str(grow_dir),
                    "--anchor-structure",
                    str(ROOT / "examples" / "anchor_dummy.sdf"),
                    "--sectors-per-dummy",
                    "2",
                    "--max-candidates",
                    "5",
                    "--top-sectors",
                    "4",
                    "--fragments-per-sector",
                    "2",
                    "--max-clash-score",
                    "1000",
                    "--max-clash-atom",
                    "1000",
                    "--max-field-score",
                    "10000",
                ]
            )
            self.assertEqual(grow_rc, 0)

            assignments = json.loads((grow_dir / "dummy_sector_assignments.json").read_text())
            self.assertEqual(assignments["schema"], "pocketfield.dummy_sector_assignments.v1")
            self.assertGreaterEqual(len(assignments["assignments"]), 4)
            candidates = json.loads((grow_dir / "candidates.json").read_text())
            self.assertGreater(candidates["candidate_count"], 0)
            self.assertIn("dummy_sector_angles", candidates["candidates"][0])
            # Anchored growth: field fit is averaged over the grown atoms only
            # and ranked with the 0.05 size prior.
            cand = candidates["candidates"][0]
            self.assertIsNotNone(cand["field_score_grown"])
            self.assertAlmostEqual(cand["field_score"], cand["field_score_grown"], places=9)
            expected = (
                0.35 * cand["field_score"]
                + 0.30 * cand["clash_score"]
                + 0.05 * (cand["heavy_atoms"] / 70.0)
            )
            self.assertAlmostEqual(cand["score"], expected, places=6)

    def test_grow_accepts_disconnected_mapped_anchor_when_rdkit_available(self) -> None:
        try:
            import rdkit  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp) / "build"
            grow_dir = Path(tmp) / "grow"
            self.assertEqual(
                main(
                    [
                        "build",
                        "--protein",
                        str(ROOT / "examples" / "tiny_receptor.pdb"),
                        "--ligand",
                        str(ROOT / "examples" / "tiny_ligand.pdb"),
                        "--out-dir",
                        str(build_dir),
                        "--samples",
                        "64",
                        "--sectors",
                        "12",
                        "--shells",
                        "2.5,3.5",
                        "--top-k",
                        "4",
                    ]
                ),
                0,
            )
            self.assertEqual(
                main(
                    [
                        "grow",
                        "--field",
                        str(build_dir / "field.npz"),
                        "--plan",
                        str(build_dir / "growth_plan.json"),
                        "--metadata",
                        str(build_dir / "metadata.json"),
                        "--out-dir",
                        str(grow_dir),
                        "--anchor-smiles",
                        "[*:1]c1ccccc1.[*:2]CC",
                        "--max-candidates",
                        "4",
                        "--top-sectors",
                        "3",
                        "--fragments-per-sector",
                        "2",
                        "--max-clash-score",
                        "1000",
                        "--max-clash-atom",
                        "1000",
                        "--max-field-score",
                        "10000",
                    ]
                ),
                0,
            )

            candidates = json.loads((grow_dir / "candidates.json").read_text())
            self.assertGreater(candidates["candidate_count"], 0)
            self.assertIn(".", candidates["anchor_smiles"])

    def test_bridge_mode_connects_disconnected_mapped_anchor_when_rdkit_available(self) -> None:
        try:
            import rdkit  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp) / "build"
            grow_dir = Path(tmp) / "grow"
            self.assertEqual(
                main(
                    [
                        "build",
                        "--protein",
                        str(ROOT / "examples" / "tiny_receptor.pdb"),
                        "--ligand",
                        str(ROOT / "examples" / "tiny_ligand.pdb"),
                        "--out-dir",
                        str(build_dir),
                        "--samples",
                        "64",
                        "--sectors",
                        "12",
                        "--shells",
                        "2.5,3.5",
                        "--top-k",
                        "4",
                    ]
                ),
                0,
            )
            self.assertEqual(
                main(
                    [
                        "grow",
                        "--field",
                        str(build_dir / "field.npz"),
                        "--plan",
                        str(build_dir / "growth_plan.json"),
                        "--metadata",
                        str(build_dir / "metadata.json"),
                        "--out-dir",
                        str(grow_dir),
                        "--anchor-smiles",
                        "[*:1]c1ccccc1.[*:2]CC",
                        "--bridge-anchor-dummies",
                        "--linker-library",
                        str(ROOT / "examples" / "linkers_smiles_only.csv"),
                        "--max-candidates",
                        "4",
                        "--top-sectors",
                        "3",
                        "--fragments-per-sector",
                        "2",
                        "--max-clash-score",
                        "1000",
                        "--max-clash-atom",
                        "1000",
                        "--max-field-score",
                        "10000",
                    ]
                ),
                0,
            )

            candidates = json.loads((grow_dir / "candidates.json").read_text())
            self.assertGreater(candidates["candidate_count"], 0)
            self.assertEqual(candidates["candidates"][0]["mode"], "bridge")
            self.assertNotIn(".", candidates["candidates"][0]["smiles"])
            self.assertGreater(len(candidates["candidates"][0]["linkers"]), 0)

    def test_bridge_mode_records_linker_fit_rmsd_when_rdkit_available(self) -> None:
        try:
            import rdkit  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        # Two disconnected one-heavy-atom anchors ([*:1]C.[*:2]C) with their
        # dummies pointing inward, so the dummy tips (where the linker's
        # attachment atoms land after assembly) sit ~2.8 A apart — spanable by
        # the para-phenylene example linker — and the closure fit is measurable
        # against the anchored dummy coordinates.
        anchor_sdf = (
            "  bridge_anchor\n"
            "     RDKit          3D\n\n"
            "  4  2  0  0  0  0  0  0  0  0999 V2000\n"
            "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
            "    1.4000    0.0000    0.0000 R   0  0  0  0  0  0  0  0  0  0  0  0\n"
            "    5.6000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
            "    4.2000    0.0000    0.0000 R   0  0  0  0  0  0  0  0  0  0  0  0\n"
            "  1  2  1  0\n"
            "  3  4  1  0\n"
            "M  ISO  2   2   1   4   2\n"
            "M  END\n"
            "$$$$\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp) / "build"
            grow_dir = Path(tmp) / "grow"
            anchor_sdf_path = Path(tmp) / "bridge_anchor.sdf"
            anchor_sdf_path.write_text(anchor_sdf)
            self.assertEqual(
                main(
                    [
                        "build",
                        "--protein",
                        str(ROOT / "examples" / "tiny_receptor.pdb"),
                        "--ligand",
                        str(ROOT / "examples" / "tiny_ligand.pdb"),
                        "--out-dir",
                        str(build_dir),
                        "--samples",
                        "64",
                        "--sectors",
                        "12",
                        "--shells",
                        "2.5,3.5",
                        "--top-k",
                        "4",
                    ]
                ),
                0,
            )
            self.assertEqual(
                main(
                    [
                        "grow",
                        "--field",
                        str(build_dir / "field.npz"),
                        "--plan",
                        str(build_dir / "growth_plan.json"),
                        "--metadata",
                        str(build_dir / "metadata.json"),
                        "--out-dir",
                        str(grow_dir),
                        "--anchor-smiles",
                        "[*:1]C.[*:2]C",
                        "--anchor-structure",
                        str(anchor_sdf_path),
                        "--bridge-anchor-dummies",
                        "--linker-library",
                        str(ROOT / "examples" / "linkers.csv"),
                        "--max-candidates",
                        "4",
                        "--top-sectors",
                        "3",
                        "--fragments-per-sector",
                        "2",
                        "--max-clash-score",
                        "1000",
                        "--max-clash-atom",
                        "1000",
                        "--max-field-score",
                        "10000",
                    ]
                ),
                0,
            )

            candidates = json.loads((grow_dir / "candidates.json").read_text())
            self.assertGreater(candidates["candidate_count"], 0)
            self.assertEqual(candidates["candidates"][0]["mode"], "bridge")
            linker_geometry = candidates["candidates"][0]["linker_geometry"]
            self.assertIsNotNone(linker_geometry)
            self.assertIn("fit_rmsd", linker_geometry)
            self.assertIsInstance(linker_geometry["fit_rmsd"], (int, float))

    def test_bridge_mode_max_linker_atoms_filters_large_linkers_when_rdkit_available(self) -> None:
        try:
            import rdkit  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        # Same inward-dummy synthetic anchor as the bridge fit test: the dummy
        # tips sit ~2.8 A apart, so the only linker that closes the gap cleanly
        # is para-phenylene (6 heavy atoms); the smaller example linkers are
        # too short/rigid to bridge it.
        anchor_sdf = (
            "  bridge_anchor\n"
            "     RDKit          3D\n\n"
            "  4  2  0  0  0  0  0  0  0  0999 V2000\n"
            "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
            "    1.4000    0.0000    0.0000 R   0  0  0  0  0  0  0  0  0  0  0  0\n"
            "    5.6000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
            "    4.2000    0.0000    0.0000 R   0  0  0  0  0  0  0  0  0  0  0  0\n"
            "  1  2  1  0\n"
            "  3  4  1  0\n"
            "M  ISO  2   2   1   4   2\n"
            "M  END\n"
            "$$$$\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp) / "build"
            grow_dir = Path(tmp) / "grow"
            anchor_sdf_path = Path(tmp) / "bridge_anchor.sdf"
            anchor_sdf_path.write_text(anchor_sdf)
            self.assertEqual(
                main(
                    [
                        "build",
                        "--protein",
                        str(ROOT / "examples" / "tiny_receptor.pdb"),
                        "--ligand",
                        str(ROOT / "examples" / "tiny_ligand.pdb"),
                        "--out-dir",
                        str(build_dir),
                        "--samples",
                        "64",
                        "--sectors",
                        "12",
                        "--shells",
                        "2.5,3.5",
                        "--top-k",
                        "4",
                    ]
                ),
                0,
            )
            self.assertEqual(
                main(
                    [
                        "grow",
                        "--field",
                        str(build_dir / "field.npz"),
                        "--plan",
                        str(build_dir / "growth_plan.json"),
                        "--metadata",
                        str(build_dir / "metadata.json"),
                        "--out-dir",
                        str(grow_dir),
                        "--anchor-smiles",
                        "[*:1]C.[*:2]C",
                        "--anchor-structure",
                        str(anchor_sdf_path),
                        "--bridge-anchor-dummies",
                        "--linker-library",
                        str(ROOT / "examples" / "linkers.csv"),
                        "--max-candidates",
                        "4",
                        "--top-sectors",
                        "3",
                        "--fragments-per-sector",
                        "2",
                        "--max-clash-score",
                        "1000",
                        "--max-clash-atom",
                        "1000",
                        "--max-field-score",
                        "10000",
                        "--max-linker-atoms",
                        "5",
                    ]
                ),
                0,
            )

            candidates = json.loads((grow_dir / "candidates.json").read_text())
            self.assertEqual(candidates["filters"]["max_linker_atoms"], 5)
            linker_names = {
                name
                for candidate in candidates["candidates"]
                for name in candidate["linkers"]
            }
            # para-phenylene has 6 heavy atoms, above the cap, so it must be
            # dropped before 3D embedding even though it spans the gap.
            self.assertNotIn("phenylene", linker_names)

    def test_formed_bond_disallowed_rejects_oo_and_no_when_rdkit_available(self) -> None:
        try:
            from rdkit import Chem
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        from pocketfield.assembly import _assemble_molecule, _formed_bond_disallowed

        class _Linker:
            def __init__(self, smiles: str) -> None:
                self.smiles = smiles
                self.name = "linker"

        # map1 connection atom is an ether oxygen, so a linker whose [*:1]
        # neighbour is O (peroxide) or N (hydroxylamine) forms a disallowed bond.
        anchor_smiles = "O[*:1].C[*:2]"

        def _assembled(linker_smiles: str):
            return _assemble_molecule(
                Chem,
                anchor_smiles,
                [
                    {"map": 1, "linker": _Linker(linker_smiles)},
                    {"map": 2, "linker": _Linker(linker_smiles)},
                ],
                connect_anchor_dummies=True,
            )

        self.assertTrue(_formed_bond_disallowed(_assembled("[*:1]O[*:2]")))
        self.assertTrue(_formed_bond_disallowed(_assembled("[*:1]N[*:2]")))
        self.assertFalse(_formed_bond_disallowed(_assembled("[*:1]C[*:2]")))

    def test_anchor_frozen_indices_relaxes_connection_neighborhood_when_rdkit_available(self) -> None:
        try:
            from rdkit import Chem
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        from pocketfield.assembly import _assemble_molecule
        from pocketfield.geometry import _anchor_frozen_indices

        class _Linker:
            def __init__(self, smiles: str) -> None:
                self.smiles = smiles
                self.name = "linker"

        # A propyl-O chain (map1) plus a phenyl (map2): the phenyl ring at the
        # connection must relax as a whole, while the far end of the propyl
        # chain stays frozen.
        anchor_smiles = "CCCO[*:1].c1ccccc1[*:2]"
        mol = _assemble_molecule(
            Chem,
            anchor_smiles,
            [
                {"map": 1, "linker": _Linker("[*:1]C[*:2]")},
                {"map": 2, "linker": _Linker("[*:1]C[*:2]")},
            ],
            connect_anchor_dummies=True,
        )
        frozen = set(_anchor_frozen_indices(mol, relax_radius=1))
        anchor_atoms = {
            atom.GetIdx()
            for atom in mol.GetAtoms()
            if atom.HasProp("pocketfield_anchor") and atom.GetAtomicNum() > 1
        }
        connection = {
            atom.GetIdx()
            for atom in mol.GetAtoms()
            if atom.HasProp("pocketfield_anchor_map") and atom.GetAtomicNum() > 1
        }
        relaxed = anchor_atoms - frozen
        # Connection atoms stay free so the junction can relax.
        self.assertTrue(connection.isdisjoint(frozen))
        # The aromatic ring at the map2 connection is relaxed in full (moves
        # as a rigid unit) rather than only its connection + two neighbours.
        aromatic_ring = next(
            set(ring)
            for ring in mol.GetRingInfo().AtomRings()
            if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
        )
        self.assertTrue(aromatic_ring.isdisjoint(frozen))
        # The far end of the propyl chain stays frozen to preserve the pose.
        self.assertGreater(len(frozen), 0)
        self.assertTrue(frozen <= anchor_atoms - aromatic_ring)

    def test_grow_pose_refine_completes_when_rdkit_available(self) -> None:
        try:
            import rdkit  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp) / "build"
            grow_dir = Path(tmp) / "grow"
            build_rc = main(
                [
                    "build",
                    "--protein",
                    str(ROOT / "examples" / "tiny_receptor.pdb"),
                    "--ligand",
                    str(ROOT / "examples" / "tiny_ligand.pdb"),
                    "--out-dir",
                    str(build_dir),
                    "--samples",
                    "64",
                    "--sectors",
                    "12",
                    "--shells",
                    "2.5,3.5",
                    "--top-k",
                    "4",
                ]
            )
            self.assertEqual(build_rc, 0)

            grow_rc = main(
                [
                    "grow",
                    "--field",
                    str(build_dir / "field.npz"),
                    "--plan",
                    str(build_dir / "growth_plan.json"),
                    "--metadata",
                    str(build_dir / "metadata.json"),
                    "--out-dir",
                    str(grow_dir),
                    "--max-candidates",
                    "5",
                    "--top-sectors",
                    "3",
                    "--fragments-per-sector",
                    "2",
                    "--max-clash-score",
                    "1000",
                    "--max-clash-atom",
                    "1000",
                    "--max-field-score",
                    "10000",
                    "--pose-refine",
                ]
            )
            self.assertEqual(grow_rc, 0)

            candidates = json.loads((grow_dir / "candidates.json").read_text())
            self.assertGreater(candidates["candidate_count"], 0)
            scores = [c["score"] for c in candidates["candidates"]]
            self.assertEqual(scores, sorted(scores))

    def test_grow_diversity_filter_when_rdkit_available(self) -> None:
        try:
            import rdkit  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp) / "build"
            grow_dir = Path(tmp) / "grow"
            build_rc = main(
                [
                    "build",
                    "--protein",
                    str(ROOT / "examples" / "tiny_receptor.pdb"),
                    "--ligand",
                    str(ROOT / "examples" / "tiny_ligand.pdb"),
                    "--out-dir",
                    str(build_dir),
                    "--samples",
                    "64",
                    "--sectors",
                    "12",
                    "--shells",
                    "2.5,3.5",
                    "--top-k",
                    "4",
                ]
            )
            self.assertEqual(build_rc, 0)

            grow_rc = main(
                [
                    "grow",
                    "--field",
                    str(build_dir / "field.npz"),
                    "--plan",
                    str(build_dir / "growth_plan.json"),
                    "--metadata",
                    str(build_dir / "metadata.json"),
                    "--out-dir",
                    str(grow_dir),
                    "--max-candidates",
                    "5",
                    "--top-sectors",
                    "3",
                    "--fragments-per-sector",
                    "2",
                    "--max-clash-score",
                    "1000",
                    "--max-clash-atom",
                    "1000",
                    "--max-field-score",
                    "10000",
                    "--diversity-threshold",
                    "0.7",
                ]
            )
            self.assertEqual(grow_rc, 0)

            candidates = json.loads((grow_dir / "candidates.json").read_text())
            self.assertGreater(candidates["candidate_count"], 0)
            self.assertEqual(candidates["filters"]["diversity_threshold"], 0.7)

    def test_grow_rejects_unmapped_disconnected_anchor_when_rdkit_available(self) -> None:
        try:
            import rdkit  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp) / "build"
            grow_dir = Path(tmp) / "grow"
            self.assertEqual(
                main(
                    [
                        "build",
                        "--protein",
                        str(ROOT / "examples" / "tiny_receptor.pdb"),
                        "--ligand",
                        str(ROOT / "examples" / "tiny_ligand.pdb"),
                        "--out-dir",
                        str(build_dir),
                        "--samples",
                        "32",
                        "--sectors",
                        "8",
                        "--shells",
                        "2.5",
                        "--top-k",
                        "3",
                    ]
                ),
                0,
            )
            self.assertEqual(
                main(
                    [
                        "grow",
                        "--field",
                        str(build_dir / "field.npz"),
                        "--plan",
                        str(build_dir / "growth_plan.json"),
                        "--metadata",
                        str(build_dir / "metadata.json"),
                        "--out-dir",
                        str(grow_dir),
                        "--anchor-smiles",
                        "*C.*N",
                    ]
                ),
                2,
            )


if __name__ == "__main__":
    unittest.main()
