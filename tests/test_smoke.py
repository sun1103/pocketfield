from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pocketfield.cli import main


ROOT = Path(__file__).resolve().parents[1]


def _pdb_line(
    serial: int, name: str, residue: str, residue_id: int, coord, element: str
) -> str:
    x, y, z = coord
    base = (
        f"ATOM  {serial:5d} {name:<4s} {residue:>3s} A{residue_id:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
    )
    return base.ljust(76) + f"{element:>2s}" + "\n"


def _make_atom(
    name: str,
    residue: str,
    element: str,
    coord,
    residue_id: int = 1,
    chain: str = "A",
):
    from pocketfield.atoms import ATOM_EPSILON, VDW_RADII, Atom

    return Atom(
        serial=0,
        name=name,
        residue=residue,
        chain=chain,
        residue_id=residue_id,
        element=element,
        coord=np.asarray(coord, dtype=np.float64),
        radius=VDW_RADII.get(element, 1.70),
        epsilon=ATOM_EPSILON.get(element, 0.10),
        charge=0.0,
        donor=True,
        acceptor=True,
        hydrophobic=False,
        aromatic=False,
    )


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

    def test_build_directional_hbond_records_directions_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            protein = Path(tmp) / "hbond_sites.pdb"
            protein.write_text(
                "".join(
                    _pdb_line(serial, name, residue, residue_id, coord, element)
                    for serial, (name, residue, residue_id, coord, element) in enumerate(
                        [
                            ("CE", "LYS", 1, (0.0, 0.0, 0.0), "C"),
                            ("NZ", "LYS", 1, (1.49, 0.0, 0.0), "N"),
                            ("CG", "ASP", 2, (5.0, 0.0, 0.0), "C"),
                            ("OD1", "ASP", 2, (6.25, 0.0, 0.0), "O"),
                            ("OD2", "ASP", 2, (4.375, 1.0825, 0.0), "O"),
                        ],
                        start=1,
                    )
                )
            )
            default_dir = Path(tmp) / "default"
            directional_dir = Path(tmp) / "directional"
            common = [
                "build",
                "--protein",
                str(protein),
                "--center",
                "2.5,0,0",
                "--samples",
                "64",
                "--sectors",
                "12",
                "--shells",
                "2.5,3.5",
                "--top-k",
                "3",
            ]
            self.assertEqual(main([*common, "--out-dir", str(default_dir)]), 0)
            self.assertEqual(
                main(
                    [
                        *common,
                        "--out-dir",
                        str(directional_dir),
                        "--hbond-directional",
                        "--hbond-angle-cutoff",
                        "55",
                    ]
                ),
                0,
            )

            default_meta = json.loads((default_dir / "metadata.json").read_text())
            self.assertFalse(default_meta["hbond_directional"])
            self.assertEqual(default_meta["hbond_angle_cutoff"], 60.0)
            self.assertFalse(
                any(
                    "donor_dirs" in atom or "acceptor_dirs" in atom
                    for atom in default_meta["pocket_atoms"]
                )
            )

            directional_meta = json.loads((directional_dir / "metadata.json").read_text())
            self.assertTrue(directional_meta["hbond_directional"])
            self.assertEqual(directional_meta["hbond_angle_cutoff"], 55.0)
            by_name = {atom["name"]: atom for atom in directional_meta["pocket_atoms"]}
            self.assertIn("donor_dirs", by_name["NZ"])
            self.assertIn("acceptor_dirs", by_name["OD1"])
            self.assertIn("acceptor_dirs", by_name["OD2"])
            # The two carboxylate lone pairs are in the OD1-CG-OD2 plane (z=0).
            self.assertTrue(
                all(abs(direction[2]) < 1e-6 for direction in by_name["OD1"]["acceptor_dirs"])
            )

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

    def test_directional_hbond_gates_well_by_probe_angle(self) -> None:
        from dataclasses import replace

        from pocketfield.field import compute_field
        from pocketfield.probes import get_probes

        distance = 1.52 + 1.55 + 0.15  # Gaussian well centre for a donor N
        atom = replace(
            _make_atom("N", "ALA", "N", [0.0, 0.0, 0.0]),
            donor_dirs=np.array([[0.0, 0.0, 1.0]]),
        )
        probe = get_probes("hbond_acceptor")[0]
        points = np.array([[[0.0, 0.0, distance], [distance, 0.0, 0.0], [0.0, 0.0, -distance]]])
        isotropic, _ = compute_field([atom], points, [probe])
        directional, _ = compute_field([atom], points, [probe], directional=True)
        # Aligned with the donor H: the well is fully open, identical to isotropic.
        self.assertAlmostEqual(directional[0, 0, 0], isotropic[0, 0, 0], places=9)
        # Perpendicular and opposite: the H-bond well is closed; only the
        # direction-independent LJ remains, so both equal each other and exceed
        # the aligned (more negative) isotropic energy.
        self.assertGreater(directional[0, 0, 1], isotropic[0, 0, 1])
        self.assertGreater(directional[0, 0, 2], isotropic[0, 0, 2])
        self.assertAlmostEqual(directional[0, 0, 1], directional[0, 0, 2], places=9)

    def test_directional_hbond_uses_best_rotamer_direction(self) -> None:
        from dataclasses import replace

        from pocketfield.field import compute_field
        from pocketfield.probes import get_probes

        distance = 1.52 + 1.55 + 0.15
        atom = replace(
            _make_atom("N", "ALA", "N", [0.0, 0.0, 0.0]),
            donor_dirs=np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        )
        probe = get_probes("hbond_acceptor")[0]
        points = np.array([[[0.0, 0.0, distance], [distance, 0.0, 0.0]]])
        isotropic, _ = compute_field([atom], points, [probe])
        directional, _ = compute_field([atom], points, [probe], directional=True)
        # Each probe sits on one of the two candidate directions, so the best
        # alignment opens the well fully in both cases.
        self.assertAlmostEqual(directional[0, 0, 0], isotropic[0, 0, 0], places=9)
        self.assertAlmostEqual(directional[0, 0, 1], isotropic[0, 0, 1], places=9)

    def test_directional_hbond_flag_is_inert_without_directions(self) -> None:
        from pocketfield.atoms import Atom
        from pocketfield.field import compute_field
        from pocketfield.probes import get_probes

        atom = Atom(1, "CA", "ALA", "A", 1, "C", np.zeros(3), 1.70, 0.08, 0.0,
                    False, False, True, False)
        points = np.array([[[2.0, 0.0, 0.0], [0.0, 3.2, 0.0]]])
        probes = get_probes("hbond_donor,hbond_acceptor,hydrophobic")
        plain_e, plain_g = compute_field([atom], points, probes)
        flag_e, flag_g = compute_field([atom], points, probes, directional=True)
        np.testing.assert_array_equal(plain_e, flag_e)
        np.testing.assert_array_equal(plain_g, flag_g)

    def test_atom_json_round_trip_preserves_directions(self) -> None:
        from dataclasses import replace

        atom = _make_atom("OG", "SER", "O", [0.0, 0.0, 0.0])
        filled = replace(
            atom,
            donor_dirs=np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
            acceptor_dirs=np.array([[-1.0, 0.0, 0.0]]),
        )
        self.assertNotIn("donor_dirs", atom.to_json())
        payload = filled.to_json()
        self.assertIn("donor_dirs", payload)
        restored = atom.__class__.from_json(payload)
        np.testing.assert_allclose(restored.donor_dirs, filled.donor_dirs)
        np.testing.assert_allclose(restored.acceptor_dirs, filled.acceptor_dirs)
        self.assertAlmostEqual(restored.epsilon, filled.epsilon)

    def test_estimate_hbond_directions_for_synthetic_sites(self) -> None:
        from pocketfield.atoms import estimate_hbond_directions

        # Backbone: residue 1 carbonyl C, residue 2 N/CA/C=O.
        atoms = [
            _make_atom("C", "ALA", "C", [0.0, 0.0, 0.0], residue_id=1),
            _make_atom("N", "ALA", "N", [1.33, 0.0, 0.0], residue_id=2),
            _make_atom("CA", "ALA", "C", [1.33, 1.45, 0.0], residue_id=2),
            _make_atom("C", "ALA", "C", [2.76, 1.45, 0.0], residue_id=2),
            _make_atom("O", "ALA", "O", [2.76, 1.45, -1.23], residue_id=2),
        ]
        estimated = estimate_hbond_directions(atoms)
        n_dirs = estimated[1].donor_dirs
        self.assertIsNotNone(n_dirs)
        np.testing.assert_allclose(
            n_dirs[0], np.array([0.7071, -0.7071, 0.0]), atol=1e-3
        )
        o_dirs = estimated[4].acceptor_dirs
        self.assertIsNotNone(o_dirs)
        np.testing.assert_allclose(o_dirs[0], np.array([0.0, 0.0, -1.0]), atol=1e-6)

        # Serine hydroxyl: six H positions at 109.5 degrees from O->C.
        ser = estimate_hbond_directions(
            [
                _make_atom("CB", "SER", "C", [1.43, 0.0, 0.0]),
                _make_atom("OG", "SER", "O", [0.0, 0.0, 0.0]),
            ]
        )
        hydroxyl = ser[1].donor_dirs
        self.assertEqual(hydroxyl.shape, (6, 3))
        axis = np.array([1.0, 0.0, 0.0])
        cosines = hydroxyl @ axis
        np.testing.assert_allclose(cosines, np.full(6, np.cos(np.radians(109.5))), atol=1e-6)

        # Tyrosine restricts the hydroxyl to near the ring plane.
        ring = [
            ("CZ", [1.4, 0.0, 0.0]),
            ("CG", [0.7, 1.212, 0.0]),
            ("CE1", [-0.7, 1.212, 0.0]),
            ("CD1", [-1.4, 0.0, 0.0]),
            ("CD2", [-0.7, -1.212, 0.0]),
            ("CE2", [0.7, -1.212, 0.0]),
        ]
        tyr_atoms = [_make_atom(name, "TYR", "C", coord) for name, coord in ring]
        tyr_atoms.append(_make_atom("OH", "TYR", "O", [2.76, 0.0, 0.0]))
        tyr = estimate_hbond_directions(tyr_atoms)
        tyr_dirs = tyr[-1].donor_dirs
        self.assertIsNotNone(tyr_dirs)
        self.assertLessEqual(tyr_dirs.shape[0], 6)
        # The ring lies in the xy plane, so every kept direction stays near z=0.
        self.assertLessEqual(float(np.abs(tyr_dirs[:, 2]).max()), np.sin(np.radians(30.0)) + 1e-6)

        # Carboxylate: two in-plane lone pairs at +/-60 degrees from the
        # outward C->O axis (they point away from the carbon).
        asp = [
            _make_atom("CG", "ASP", "C", [0.0, 0.0, 0.0]),
            _make_atom("OD1", "ASP", "O", [1.25, 0.0, 0.0]),
            _make_atom("OD2", "ASP", "O", [-0.625, 1.0825, 0.0]),
        ]
        asp_estimated = estimate_hbond_directions(asp)
        lone_pairs = asp_estimated[1].acceptor_dirs
        self.assertEqual(lone_pairs.shape, (2, 3))
        np.testing.assert_allclose(lone_pairs[:, 0], np.full(2, 0.5), atol=1e-6)
        np.testing.assert_allclose(lone_pairs[:, 2], np.zeros(2), atol=1e-9)

        # Generic HIS and methionine sulfur stay isotropic.
        his = estimate_hbond_directions(
            [
                _make_atom("CG", "HIS", "C", [0.0, 1.4, 0.0]),
                _make_atom("ND1", "HIS", "N", [0.0, 0.0, 0.0]),
                _make_atom("CE1", "HIS", "C", [1.3, -0.4, 0.0]),
            ]
        )
        self.assertIsNone(his[1].donor_dirs)
        met = estimate_hbond_directions(
            [
                _make_atom("CG", "MET", "C", [1.8, 0.0, 0.0]),
                _make_atom("SD", "MET", "S", [0.0, 0.0, 0.0]),
            ]
        )
        self.assertIsNone(met[1].donor_dirs)
        self.assertIsNone(met[1].acceptor_dirs)

        # A HETATM ligand using the generic names O/C is not a backbone carbonyl.
        ligand = estimate_hbond_directions(
            [
                _make_atom("C", "LIG", "C", [1.23, 0.0, 0.0]),
                _make_atom("O", "LIG", "O", [0.0, 0.0, 0.0]),
            ]
        )
        self.assertIsNone(ligand[1].acceptor_dirs)

        # HID protonates ND1; HIE does not (it protonates NE2).
        hid = estimate_hbond_directions(
            [
                _make_atom("CG", "HID", "C", [0.0, 1.4, 0.0]),
                _make_atom("ND1", "HID", "N", [0.0, 0.0, 0.0]),
                _make_atom("CE1", "HID", "C", [1.3, -0.4, 0.0]),
            ]
        )
        self.assertIsNotNone(hid[1].donor_dirs)
        hie = estimate_hbond_directions(
            [
                _make_atom("CG", "HIE", "C", [0.0, 1.4, 0.0]),
                _make_atom("ND1", "HIE", "N", [0.0, 0.0, 0.0]),
                _make_atom("CE1", "HIE", "C", [1.3, -0.4, 0.0]),
            ]
        )
        self.assertIsNone(hie[1].donor_dirs)

    def test_linker_exit_angles_classify_attachment_geometry(self) -> None:
        try:
            from rdkit import Chem  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        from types import SimpleNamespace

        from pocketfield.growth import _sample_linker_geometry, _sample_linker_spans

        previous = getattr(_sample_linker_spans, "_cache", None)
        try:
            cases = {
                "[*:1]c1ccc([*:2])cc1": (170.0, 180.0),  # para: linear
                "[*:1]c1cccc([*:2])c1": (100.0, 140.0),  # meta: bent
                "[*:1]c1ccccc1[*:2]": (40.0, 80.0),      # ortho: sharp
            }
            for smiles, (low, high) in cases.items():
                setattr(_sample_linker_spans, "_cache", {})
                spans, angles = _sample_linker_geometry(
                    Chem, SimpleNamespace(smiles=smiles), 4
                )
                self.assertTrue(spans)
                self.assertIsNotNone(angles)
                self.assertTrue(angles)
                mean_angle = float(np.mean(angles))
                self.assertGreaterEqual(mean_angle, low)
                self.assertLessEqual(mean_angle, high)
        finally:
            if previous is None:
                if hasattr(_sample_linker_spans, "_cache"):
                    delattr(_sample_linker_spans, "_cache")
            else:
                setattr(_sample_linker_spans, "_cache", previous)

    def test_linker_geometry_cache_hit_skips_embedding(self) -> None:
        from types import SimpleNamespace

        from pocketfield.growth import _sample_linker_geometry, _sample_linker_spans

        previous = getattr(_sample_linker_spans, "_cache", None)
        try:
            # A cache entry keyed (smiles, conformers) must be served without
            # touching RDKit (Chem=None would fail if it tried to embed).
            setattr(
                _sample_linker_spans,
                "_cache",
                {("CC", 1): {"spans": [3.5], "exit_angles": None}},
            )
            spans, angles = _sample_linker_geometry(None, SimpleNamespace(smiles="CC"), 1)
            self.assertEqual(spans, [3.5])
            self.assertIsNone(angles)
        finally:
            if previous is None:
                if hasattr(_sample_linker_spans, "_cache"):
                    delattr(_sample_linker_spans, "_cache")
            else:
                setattr(_sample_linker_spans, "_cache", previous)

    def test_cone_directions_stay_within_cutoff_and_are_deterministic(self) -> None:
        from pocketfield.sphere import cone_directions

        axis = np.array([0.0, 0.0, 1.0])
        cutoff = 35.0
        first = cone_directions(axis, cutoff, 24)
        second = cone_directions(axis, cutoff, 24)
        np.testing.assert_allclose(first, second)
        self.assertEqual(first.shape, (24, 3))
        np.testing.assert_allclose(np.linalg.norm(first, axis=1), np.ones(24), atol=1e-9)
        angles = np.degrees(np.arccos(np.clip(first @ axis, -1.0, 1.0)))
        self.assertLessEqual(float(angles.max()), cutoff + 1e-6)
        self.assertAlmostEqual(float(angles.min()), 0.0, places=6)

    def test_local_sector_assignments_pseudo_ids_when_rdkit_available(self) -> None:
        try:
            from rdkit import Chem  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        from pocketfield.geometry import LOCAL_SECTOR_ID_BASE, _local_sector_assignments

        def evaluate(points: np.ndarray) -> np.ndarray:
            return np.zeros((2, points.shape[0]), dtype=np.float64)

        assignments = _local_sector_assignments(
            Chem=Chem,
            anchor_structure=ROOT / "examples" / "anchor_dummy.sdf",
            anchor_maps=[1, 2, 3, 4],
            center=np.zeros(3),
            evaluate=evaluate,
            radii=[1.5, 2.5],
            directions_per_dummy=8,
            angle_cutoff=30.0,
            sectors_per_dummy=3,
        )
        self.assertEqual(sorted(assignments), [1, 2, 3, 4])
        ids: list[int] = []
        for anchor_map, sectors in assignments.items():
            self.assertEqual(len(sectors), 3)
            for rank, sector in enumerate(sectors):
                self.assertTrue(sector["local"])
                self.assertLessEqual(sector["angle_deg"], 30.0 + 1e-6)
                self.assertEqual(
                    sector["sector_id"],
                    LOCAL_SECTOR_ID_BASE + anchor_map * 1000 + rank,
                )
                ids.append(sector["sector_id"])
        self.assertEqual(len(ids), len(set(ids)))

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
            # Ensemble + relaxation metadata is always recorded; relaxation is
            # refused (off) in de-novo mode, which has no fixed anchor.
            self.assertEqual(
                len(candidates["candidates"][0]["conformer_scores"]),
                candidates["candidates"][0]["n_conformers"],
            )
            self.assertEqual(candidates["candidates"][0]["score_ensemble"], "best")
            self.assertFalse(candidates["candidates"][0]["relax_in_pocket"])
            self.assertIn("conformer_torsion_delta_deg", candidates["candidates"][0])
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

    def test_grow_local_sectors_emit_pseudo_assignments_when_rdkit_available(self) -> None:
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
                        "6",
                    ]
                ),
                0,
            )
            common = [
                "--field",
                str(build_dir / "field.npz"),
                "--plan",
                str(build_dir / "growth_plan.json"),
                "--metadata",
                str(build_dir / "metadata.json"),
                "--out-dir",
                str(grow_dir),
                "--sectors-per-dummy",
                "2",
                "--max-candidates",
                "4",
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
            # Missing --anchor-structure is rejected.
            self.assertEqual(main(["grow", *common, "--local-sectors"]), 2)
            self.assertEqual(
                main(
                    [
                        "grow",
                        *common,
                        "--anchor-structure",
                        str(ROOT / "examples" / "anchor_dummy.sdf"),
                        "--local-sectors",
                        "--local-directions",
                        "8",
                    ]
                ),
                0,
            )
            assignments = json.loads(
                (grow_dir / "dummy_sector_assignments.json").read_text()
            )
            self.assertGreaterEqual(len(assignments["assignments"]), 4)
            for assignment in assignments["assignments"]:
                for sector in assignment["sectors"]:
                    self.assertTrue(sector["local"])
                    self.assertGreaterEqual(sector["sector_id"], 1_000_000)
            candidates = json.loads((grow_dir / "candidates.json").read_text())
            self.assertGreater(candidates["candidate_count"], 0)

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
            self.assertIn("exit_angle_mean", linker_geometry)
            self.assertTrue(
                linker_geometry["exit_angle_mean"] is None
                or isinstance(linker_geometry["exit_angle_mean"], (int, float))
            )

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

    def test_clear_attachment_double_bond_stereo_when_rdkit_available(self) -> None:
        try:
            from rdkit import Chem
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        from pocketfield.assembly import (
            _assemble_molecule,
            _clear_attachment_double_bond_stereo,
        )

        class _Fragment:
            def __init__(self, smiles: str) -> None:
                self.smiles = smiles
                self.name = "frag"

        def _assembled(fragment_smiles: str):
            mol = _assemble_molecule(
                Chem,
                "c1ccccc1[*:1]",
                [{"map": 1, "fragment": _Fragment(fragment_smiles)}],
            )
            return Chem.AddHs(mol)

        def _double_bond_stereo(mol):
            return [
                b.GetStereo()
                for b in mol.GetBonds()
                if b.GetBondType() == Chem.BondType.DOUBLE
            ]

        # Stereo on the double bond touching the attachment must be cleared;
        # leaving it makes RDKit's coordinate-map embedding segfault.
        tied = _assembled("[*:1]/C=C/C")
        self.assertIn(Chem.BondStereo.STEREOE, _double_bond_stereo(tied))
        _clear_attachment_double_bond_stereo(Chem, tied)
        self.assertEqual(_double_bond_stereo(tied), [Chem.BondStereo.STEREONONE])

        # Stereo away from the attachment is preserved.
        remote = _assembled("[*:1]CC/N=C/C")
        _clear_attachment_double_bond_stereo(Chem, remote)
        self.assertIn(Chem.BondStereo.STEREOE, _double_bond_stereo(remote))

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

    def test_per_branch_fragment_libraries_restrict_each_dummy(self) -> None:
        from pocketfield.growth import _growth_requests
        from pocketfield.library import Fragment

        aryl = [Fragment("aryl_phenyl", "[*:1]c1ccccc1", ())]
        amide = [Fragment("amide_thiazole", "[*:1]C(=O)Nc1nccs1", ())]
        shared = [Fragment("shared_methyl", "[*:1]C", ())]
        dummy_sectors = {
            1: [{"sector_id": 10, "direction": [1.0, 0.0, 0.0], "angle_deg": 0.0}],
            2: [{"sector_id": 11, "direction": [-1.0, 0.0, 0.0], "angle_deg": 0.0}],
        }

        def run(fragments_by_map):
            return _growth_requests(
                plan={},
                fragment_rankings={},
                linker_rankings={},
                dummy_sectors=dummy_sectors,
                top_sectors=1,
                fragments_per_sector=4,
                growth_depth=1,
                request_limit=50,
                include_pairs=False,
                connect_anchor_dummies=False,
                anchor_pose=None,
                linker_distance_tolerance=1.0,
                linker_conformers=1,
                Chem=None,
                anchor_maps=[1, 2],
                sector_stats={},
                random_seed=0,
                fragments=shared,
                linkers=[],
                drop_2d=True,
                fragments_by_map=fragments_by_map,
            )

        def map_to_names(requests):
            names: dict[int, set[str]] = {}
            for req in requests:
                self.assertEqual(req["mode"], "single")
                (attachment,) = req["attachments"]
                names.setdefault(attachment["map"], set()).add(
                    attachment["fragment"].name
                )
            return names

        branched = map_to_names(run({1: aryl, 2: amide}))
        self.assertEqual(branched[1], {"aryl_phenyl"})
        self.assertEqual(branched[2], {"amide_thiazole"})

        # A dummy without an override falls back to the shared library.
        fallback = map_to_names(run({1: aryl}))
        self.assertEqual(fallback[1], {"aryl_phenyl"})
        self.assertEqual(fallback[2], {"shared_methyl"})

    def test_aggregate_conformer_components_modes(self) -> None:
        from pocketfield.scoring import (
            DEFAULT_ENSEMBLE_KT,
            _softmin,
            aggregate_conformer_components,
        )

        def comp(field: float, clash: float) -> dict:
            return {
                "field_score": field,
                "field_score_whole": field,
                "field_score_grown": field,
                "size_prior": 0.05,
                "clash_score": clash,
                "clash_score_raw": clash,
                "clash_max_atom": clash,
                "clash_score_bb": 0.0,
                "clash_score_sc": 0.0,
                "score": 0.35 * field + 0.30 * clash,
            }

        components = [comp(0.1, 0.1), comp(0.9, 0.05), comp(0.2, 0.8)]

        best = aggregate_conformer_components(components, mode="best")
        self.assertEqual(best["score"], components[0]["score"])
        self.assertEqual(best["score_ensemble"], "best")

        mean = aggregate_conformer_components(components, mode="mean")
        self.assertAlmostEqual(mean["field_score"], 0.4)
        self.assertAlmostEqual(mean["score"], float(np.mean([c["score"] for c in components])))

        robust = aggregate_conformer_components(components, mode="robust")
        field_lo = min(c["field_score"] for c in components)
        self.assertLessEqual(robust["field_score"], field_lo + 1e-12)
        self.assertGreater(robust["field_score"], field_lo - 0.05)
        self.assertAlmostEqual(
            robust["clash_score"],
            float(np.percentile([0.1, 0.05, 0.8], 90.0)),
        )
        self.assertAlmostEqual(robust["clash_max_atom"], 0.8)
        self.assertAlmostEqual(
            robust["score"],
            0.35 * robust["field_score"] + 0.30 * robust["clash_score"],
        )

        self.assertAlmostEqual(_softmin(np.array([0.2, 0.5]), kt=0.0), 0.2)
        self.assertLessEqual(_softmin(np.array([0.2, 0.5]), kt=DEFAULT_ENSEMBLE_KT), 0.2 + 1e-12)
        with self.assertRaises(ValueError):
            aggregate_conformer_components(components, mode="nonsense")

    def test_nelder_mead_converges_and_does_not_mutate_start(self) -> None:
        from pocketfield.rdkit_grow import _nelder_mead

        def f(x):
            return float(((x - 1.0) ** 2).sum())

        x0 = np.array([5.0, -3.0])
        best_x, best_f = _nelder_mead(f, x0, np.array([1.0, 1.0]), 200)
        self.assertAlmostEqual(best_f, 0.0, places=4)
        np.testing.assert_allclose(best_x, [1.0, 1.0], atol=1e-2)
        # Regression: np.asarray aliased x0, so simplex construction mutated the
        # caller's start point and collapsed every vertex onto one array.
        np.testing.assert_allclose(x0, [5.0, -3.0])

    def test_pocket_torsion_relaxation_keeps_anchor_fixed_when_rdkit_available(self) -> None:
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem, rdMolTransforms
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        from pocketfield.assembly import _assemble_molecule
        from pocketfield.rdkit_grow import (
            _grown_rotatable_quartets,
            _relax_torsions_in_pocket,
        )

        class _Frag:
            name = "chain"
            smiles = "[*:1]CCCCO"

        mol = _assemble_molecule(
            Chem, "O=C1c2ccccc2CN1[*:1]", [{"map": 1, "fragment": _Frag()}]
        )
        mol = Chem.AddHs(mol)
        self.assertGreaterEqual(AllChem.EmbedMolecule(mol, randomSeed=17), 0)

        quartets = _grown_rotatable_quartets(Chem, mol)
        self.assertGreater(len(quartets), 0)

        anchor_idx = [a.GetIdx() for a in mol.GetAtoms() if a.HasProp("pocketfield_anchor")]
        conf = mol.GetConformer()
        anchor_before = np.array(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
             for i in anchor_idx]
        )

        def objective() -> float:
            c = mol.GetConformer()
            return float(
                sum(
                    (abs(np.degrees(rdMolTransforms.GetDihedralRad(c, *q))) - 180.0) ** 2
                    for q in quartets
                )
            )

        before = objective()
        delta = _relax_torsions_in_pocket(Chem, mol, quartets, objective, iters=200)
        self.assertIsNotNone(delta)
        self.assertGreater(delta, 10.0)
        self.assertLess(objective(), before * 1e-3)

        anchor_after = np.array(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
             for i in anchor_idx]
        )
        np.testing.assert_allclose(anchor_after, anchor_before, atol=1e-6)


class AnchorJitterTest(unittest.TestCase):
    def test_transform_is_rigid_deterministic_and_bounded(self) -> None:
        from pocketfield.rdkit_grow import _anchor_jitter_transform

        rotation_a, shift_a = _anchor_jitter_transform(np.random.default_rng(7), 0.3, 5.0)
        rotation_b, shift_b = _anchor_jitter_transform(np.random.default_rng(7), 0.3, 5.0)
        np.testing.assert_array_equal(rotation_a, rotation_b)
        np.testing.assert_array_equal(shift_a, shift_b)

        np.testing.assert_allclose(rotation_a @ rotation_a.T, np.eye(3), atol=1e-10)
        self.assertAlmostEqual(float(np.linalg.det(rotation_a)), 1.0, places=10)
        angle = np.degrees(np.arccos(np.clip((np.trace(rotation_a) - 1.0) / 2.0, -1.0, 1.0)))
        self.assertLessEqual(angle, 5.0 + 1e-9)
        self.assertLessEqual(float(np.linalg.norm(shift_a)), 0.3 + 1e-12)

        rotation_zero, shift_zero = _anchor_jitter_transform(np.random.default_rng(1), 0.0, 0.0)
        np.testing.assert_allclose(rotation_zero, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(shift_zero, 0.0, atol=1e-12)

    def test_apply_rigid_transform_preserves_pairwise_distances(self) -> None:
        from pocketfield.rdkit_grow import _anchor_jitter_transform, _apply_rigid_transform

        class FakeConformer:
            def __init__(self, positions):
                self.positions = np.array(positions, dtype=np.float64)

            def GetPositions(self):
                return self.positions.copy()

            def SetPositions(self, positions):
                self.positions = np.array(positions, dtype=np.float64)

        rng = np.random.default_rng(3)
        coords = rng.normal(size=(6, 3)) * 2.0
        conformer = FakeConformer(coords)
        rotation, shift = _anchor_jitter_transform(rng, 0.3, 5.0)
        _apply_rigid_transform(conformer, coords[:2].mean(axis=0), rotation, shift)

        before = np.linalg.norm(coords[:, None] - coords[None, :], axis=2)
        after = np.linalg.norm(
            conformer.positions[:, None] - conformer.positions[None, :], axis=2
        )
        np.testing.assert_allclose(after, before, atol=1e-10)

    def test_grow_anchor_jitter_records_robust_scores_when_rdkit_available(self) -> None:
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

            common = [
                "grow",
                "--field",
                str(build_dir / "field.npz"),
                "--plan",
                str(build_dir / "growth_plan.json"),
                "--metadata",
                str(build_dir / "metadata.json"),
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
                "--conformers",
                "3",
            ]
            grow_rc = main(
                common
                + [
                    "--out-dir",
                    str(grow_dir),
                    "--anchor-jitter",
                    "3",
                    "--anchor-jitter-translation",
                    "0.2",
                    "--anchor-jitter-rotation",
                    "3",
                ]
            )
            self.assertEqual(grow_rc, 0)

            candidates = json.loads((grow_dir / "candidates.json").read_text())
            self.assertGreater(candidates["candidate_count"], 0)
            self.assertEqual(candidates["filters"]["max_candidates"], 5)
            candidate = candidates["candidates"][0]
            self.assertEqual(candidate["anchor_jitter"], 3)
            self.assertEqual(candidate["n_jitter_poses"], 4)
            self.assertAlmostEqual(candidate["anchor_jitter_translation"], 0.2)
            self.assertAlmostEqual(candidate["anchor_jitter_rotation_deg"], 3.0)
            self.assertAlmostEqual(candidate["jitter_lambda"], 1.0)
            self.assertEqual(len(candidate["conformer_jitter_scores"]), candidate["n_conformers"])
            for scores, identity_score in zip(
                candidate["conformer_jitter_scores"], candidate["conformer_scores"]
            ):
                self.assertEqual(len(scores), 4)
                self.assertAlmostEqual(scores[0], identity_score, places=12)

            robust = [
                float(np.mean(values) + np.std(values))
                for values in candidate["conformer_jitter_scores"]
            ]
            self.assertAlmostEqual(candidate["score"], min(robust), places=9)
            self.assertAlmostEqual(
                candidate["score_no_jitter"], min(candidate["conformer_scores"]), places=9
            )
            self.assertTrue(
                any(np.std(values) > 1e-12 for values in candidate["conformer_jitter_scores"])
            )

            # Validation: jitter needs an anchored run and composes with 'best' only.
            missing_anchor_rc = main(
                [
                    "grow",
                    "--field",
                    str(build_dir / "field.npz"),
                    "--plan",
                    str(build_dir / "growth_plan.json"),
                    "--metadata",
                    str(build_dir / "metadata.json"),
                    "--out-dir",
                    str(Path(tmp) / "grow_no_anchor"),
                    "--anchor-jitter",
                    "2",
                ]
            )
            self.assertEqual(missing_anchor_rc, 2)
            incompatible_rc = main(
                common
                + ["--out-dir", str(Path(tmp) / "grow_robust"), "--anchor-jitter", "2",
                   "--score-ensemble", "robust"]
            )
            self.assertEqual(incompatible_rc, 2)


class FunnelTest(unittest.TestCase):
    def test_clash_only_matches_full_score_when_rdkit_available(self) -> None:
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
            from pocketfield.scoring import _clash_only, _score_candidate
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        mol = Chem.AddHs(Chem.MolFromSmiles("CC(=O)Nc1ccccc1"))
        AllChem.EmbedMolecule(mol, randomSeed=1)
        pocket = [
            {"coord": [0.5, 0.0, 0.0], "radius": 1.7, "name": "CA"},
            {"coord": [1.5, 0.5, 0.2], "radius": 1.8, "name": "CB"},
        ]
        indices = list(range(mol.GetNumAtoms()))
        full = _score_candidate(
            mol,
            np.zeros(3),
            np.array([1.0, 2.5, 4.0]),
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            np.zeros((1, 3, 3)),
            ["hydrophobic"],
            pocket,
            np.zeros((1, 3)),
            np.ones((1, 3)),
            clash_atom_indices=indices,
        )
        cheap = _clash_only(mol, pocket, clash_atom_indices=indices)
        for key in (
            "clash_score",
            "clash_score_raw",
            "clash_max_atom",
            "clash_score_bb",
            "clash_score_sc",
        ):
            self.assertAlmostEqual(full[key], cheap[key], places=12)

    def test_grow_funnel_keeps_cheapest_clash_conformers_when_rdkit_available(self) -> None:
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

            common = [
                "grow",
                "--field",
                str(build_dir / "field.npz"),
                "--plan",
                str(build_dir / "growth_plan.json"),
                "--metadata",
                str(build_dir / "metadata.json"),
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
                "--conformers",
                "4",
            ]
            grow_rc = main(
                common
                + [
                    "--out-dir",
                    str(grow_dir),
                    "--funnel-keep",
                    "2",
                ]
            )
            self.assertEqual(grow_rc, 0)

            candidates = json.loads((grow_dir / "candidates.json").read_text())
            self.assertEqual(candidates["filters"]["funnel_keep"], 2)
            self.assertGreater(candidates["candidate_count"], 0)
            candidate = candidates["candidates"][0]
            screened = candidate["conformer_funnel_clash_scores"]
            screened_ids = candidate["conformer_funnel_screened_ids"]
            kept = candidate["conformer_funnel_kept_ids"]
            self.assertIsNotNone(screened)
            self.assertIsNotNone(screened_ids)
            self.assertEqual(len(screened), len(screened_ids))
            # Funnel keeps exactly the cheapest-clash subset that was screened.
            by_id = dict(zip(screened_ids, screened))
            self.assertEqual(len(kept), min(2, len(screened)))
            cheapest_ids = sorted(by_id, key=by_id.get)[:2]
            self.assertEqual(sorted(kept), sorted(cheapest_ids))
            self.assertEqual(candidate["n_conformers"], len(kept))
            if candidate["score_ensemble"] == "best":
                self.assertAlmostEqual(
                    candidate["score"], min(candidate["conformer_scores"]), places=12
                )

            negative_rc = main(
                common
                + ["--out-dir", str(Path(tmp) / "grow_negative"), "--funnel-keep", "-1"]
            )
            self.assertEqual(negative_rc, 2)


class EvaluatePoolTest(unittest.TestCase):
    @staticmethod
    def _synthetic():
        from pocketfield.evaluate import canonical_smiles

        names = ["CCO", "CCC", "CCN", "CCCl", "CCBr", "CCF"]
        pf_score = {name: 0.1 * (index + 1) for index, name in enumerate(names)}
        # Oracle order A,B,C,E,D,F: matches PF everywhere except swapping D and E.
        oracle_order = ["CCO", "CCC", "CCN", "CCBr", "CCCl", "CCF"]
        oracle = {canonical_smiles(name): float(index) for index, name in enumerate(oracle_order)}
        candidates = [{"smiles": name, "score": pf_score[name]} for name in names]
        return candidates, oracle

    def test_evaluate_pool_metrics(self) -> None:
        from pocketfield.evaluate import evaluate_pool

        candidates, oracle = self._synthetic()
        report = evaluate_pool(candidates, oracle, k_values=(3, 5, 6), scaffolds=False)
        self.assertEqual(report["n_matched"], 6)
        # One adjacent swap in six items: 1 - 6*2/(6*35).
        self.assertAlmostEqual(report["spearman"], 0.942857, places=5)

        by_k = {row["k"]: row for row in report["metrics"]}
        self.assertEqual(by_k[3]["overlap"], 3)
        self.assertAlmostEqual(by_k[3]["recall"], 1.0)
        self.assertAlmostEqual(by_k[3]["enrichment_factor"], 2.0)
        self.assertAlmostEqual(by_k[3]["ndcg"], 1.0)
        # D and E swap positions but both stay in the top 5, so the set overlap is full.
        self.assertEqual(by_k[5]["overlap"], 5)
        self.assertAlmostEqual(by_k[5]["enrichment_factor"], 1.0 / (5.0 / 6.0))
        self.assertLess(by_k[5]["ndcg"], 1.0)
        self.assertEqual(by_k[6]["overlap"], 6)
        self.assertAlmostEqual(by_k[6]["enrichment_factor"], 1.0)
        self.assertLess(by_k[6]["ndcg"], 1.0)

    def test_oracle_higher_is_better_flips_orientation(self) -> None:
        from pocketfield.evaluate import canonical_smiles, evaluate_pool

        names = ["CCO", "CCC", "CCN", "CCCl"]
        candidates = [
            {"smiles": name, "score": 0.1 * (index + 1)} for index, name in enumerate(names)
        ]
        # Higher is better: the first name gets the largest score and is the oracle's best.
        oracle = {
            canonical_smiles(name): float(len(names) - index)
            for index, name in enumerate(names)
        }
        agreeing = evaluate_pool(
            candidates, oracle, k_values=(2,), scaffolds=False, oracle_higher_is_better=True
        )
        self.assertAlmostEqual(agreeing["spearman"], 1.0)
        self.assertEqual(agreeing["metrics"][0]["overlap"], 2)

        reversed_report = evaluate_pool(
            candidates, oracle, k_values=(2,), scaffolds=False, oracle_higher_is_better=False
        )
        self.assertAlmostEqual(reversed_report["spearman"], -1.0)

    def test_spearman_edge_cases(self) -> None:
        from pocketfield.evaluate import spearman

        self.assertAlmostEqual(spearman([1, 2, 3, 4], [1, 2, 3, 4]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertEqual(spearman([1, 1, 1], [1, 2, 3]), 0.0)

    def test_evaluate_cli_writes_report_when_rdkit_available(self) -> None:
        try:
            import rdkit  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")

        import io
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            smiles = [
                "c1ccccc1",
                "Cc1ccccc1",
                "Oc1ccccc1",
                "CCc1ccccc1",
                "c1ccncc1",
                "C1CCCCC1",
            ]
            payload = {
                "schema": "pocketfield.candidates.v1",
                "candidates": [
                    {"smiles": smiles[index], "score": 0.1 * (index + 1)}
                    for index in range(len(smiles))
                ],
                "filters": {"max_candidates": len(smiles)},
            }
            candidates_path = tmp_path / "candidates.json"
            candidates_path.write_text(json.dumps(payload))

            oracle_order = [smiles[4], smiles[0], smiles[1], smiles[2], smiles[3], smiles[5]]
            oracle_lines = ["smiles,score"] + [
                f"{name},{index}" for index, name in enumerate(oracle_order)
            ]
            oracle_path = tmp_path / "oracle.csv"
            oracle_path.write_text("\n".join(oracle_lines) + "\n")

            report_path = tmp_path / "report.json"
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                rc = main(
                    [
                        "evaluate",
                        "--candidates",
                        str(candidates_path),
                        "--oracle",
                        str(oracle_path),
                        "--k",
                        "3,6",
                        "--min-scaffold-size",
                        "1",
                        "--json-out",
                        str(report_path),
                    ]
                )
            self.assertEqual(rc, 0)
            report = json.loads(report_path.read_text())
            self.assertEqual(report["schema"], "pocketfield.evaluate.v1")
            self.assertEqual(report["n_matched"], 6)
            self.assertTrue(report["pool_truncated"])
            self.assertIsNotNone(report["scaffolds"])
            murcko = report["scaffolds"]["murcko"]
            self.assertEqual(murcko["n_scaffolds"], 3)
            groups = {group["scaffold"]: group for group in murcko["groups"]}
            self.assertEqual(groups["c1ccccc1"]["n"], 4)

            output = buffer.getvalue()
            self.assertIn("WARNING", output)
            self.assertIn("Scaffolds", output)


class HotspotTest(unittest.TestCase):
    @staticmethod
    def _pocket_atoms():
        return [
            {"chain": "A", "residue_id": 10, "residue": "ALA", "coord": [0.0, 0.0, 0.0]},
            {"chain": "A", "residue_id": 20, "residue": "GLY", "coord": [100.0, 0.0, 0.0]},
        ]

    @staticmethod
    def _points_and_energies():
        # One shell, four placements around residue A; residue B is far away.
        points = np.asarray(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]],
            dtype=np.float64,
        )
        # Probe 0 is uniformly weak; probe 1 makes the first two placements favorable.
        energies = np.asarray(
            [
                [[[1.0, 1.0, 1.0, 1.0]]],
                [[[-5.0, -5.0, 1.0, 1.0]]],
            ],
            dtype=np.float64,
        )
        return points, energies

    def test_residue_classification(self) -> None:
        from pocketfield.hotspots import residue_hotspots

        points, energies = self._points_and_energies()
        report = residue_hotspots(
            self._pocket_atoms(),
            points,
            energies,
            contact_distance=4.0,
            favorable_energy=0.0,
            strong_energy=-4.0,
            min_contacts=2,
        )
        by_id = {entry["residue_id"]: entry for entry in report["residues"]}
        anchor = by_id[10]
        self.assertEqual(anchor["n_contacts"], 4)
        self.assertEqual(anchor["n_favorable"], 2)
        self.assertAlmostEqual(anchor["pi_percent"], 50.0)
        self.assertAlmostEqual(anchor["mean_energy"], -5.0)
        self.assertEqual(anchor["category"], "Anchor")
        buried = by_id[20]
        self.assertEqual(buried["n_contacts"], 0)
        self.assertEqual(buried["pi_percent"], 0.0)
        self.assertEqual(buried["category"], "Non-hotspot")
        self.assertAlmostEqual(report["mean_pi"], 25.0)
        self.assertEqual(report["summary"]["Anchor"], 1)
        self.assertEqual(report["summary"]["Non-hotspot"], 1)
        self.assertEqual(report["residues"][0]["residue_id"], 10)

    def test_min_contacts_zeroes_sparse_residues(self) -> None:
        from pocketfield.hotspots import residue_hotspots

        points, energies = self._points_and_energies()
        report = residue_hotspots(
            self._pocket_atoms(), points, energies, min_contacts=5
        )
        by_id = {entry["residue_id"]: entry for entry in report["residues"]}
        self.assertEqual(by_id[10]["n_contacts"], 4)
        self.assertEqual(by_id[20]["n_contacts"], 0)
        for entry in report["residues"]:
            self.assertEqual(entry["n_favorable"], 0)
            self.assertEqual(entry["pi_percent"], 0.0)
            self.assertEqual(entry["mean_energy"], 0.0)
            self.assertEqual(entry["category"], "Non-hotspot")

    def test_ligand_contact_residues(self) -> None:
        from pocketfield.hotspots import ligand_contact_residues

        residue_atoms = {
            ("A", 10, "ALA"): np.asarray([[0.0, 0.0, 0.0]]),
            ("A", 20, "GLY"): np.asarray([[10.0, 0.0, 0.0]]),
        }
        ligand = np.asarray([[1.0, 0.0, 0.0]])
        contacted = ligand_contact_residues(residue_atoms, ligand, 4.0)
        self.assertEqual(contacted, [("A", 10, "ALA")])

    def test_hotspots_cli_writes_report(self) -> None:
        import io
        from contextlib import redirect_stdout

        points, energies = self._points_and_energies()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            field_path = tmp_path / "field.npz"
            np.savez(field_path, points=points, energies=energies)
            metadata_path = tmp_path / "metadata.json"
            metadata_path.write_text(
                json.dumps(
                    {
                        "schema": "pocketfield.build.v1",
                        "pocket_atoms": self._pocket_atoms(),
                    }
                )
            )
            report_path = tmp_path / "hotspots.json"
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                rc = main(
                    [
                        "hotspots",
                        "--field",
                        str(field_path),
                        "--metadata",
                        str(metadata_path),
                        "--min-contacts",
                        "2",
                        "--json-out",
                        str(report_path),
                    ]
                )
            self.assertEqual(rc, 0)
            report = json.loads(report_path.read_text())
            self.assertEqual(report["schema"], "pocketfield.hotspots.v1")
            self.assertEqual(report["summary"]["Anchor"], 1)
            self.assertIn("Anchor", buffer.getvalue())

    def test_hotspots_cli_requires_pocket_atoms(self) -> None:
        points, energies = self._points_and_energies()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            field_path = tmp_path / "field.npz"
            np.savez(field_path, points=points, energies=energies)
            metadata_path = tmp_path / "metadata.json"
            metadata_path.write_text(json.dumps({"schema": "pocketfield.build.v1"}))
            rc = main(
                [
                    "hotspots",
                    "--field",
                    str(field_path),
                    "--metadata",
                    str(metadata_path),
                ]
            )
            self.assertEqual(rc, 2)


class MixedBankSelectTest(unittest.TestCase):
    def _module(self):
        try:
            import rdkit  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")
        import sys

        root = str(ROOT)
        if root not in sys.path:
            sys.path.insert(0, root)
        import mixed_bank_select

        return mixed_bank_select

    def test_derives_fragment_from_ligand_minus_anchor(self) -> None:
        from rdkit import Chem

        module = self._module()
        ligand = Chem.MolFromSmiles("c1ccccc1CCC(=O)O")
        anchor = Chem.MolFromSmiles("c1ccccc1[*:1]")
        frag = module._derive_fragment_from_ligand(ligand, anchor)
        self.assertEqual(frag["n_heavy"], 5)
        self.assertEqual(frag["attach_element"], "C")
        self.assertEqual(frag["attach_idx"], 0)
        self.assertEqual(Chem.MolToSmiles(frag["mol"]), "CCC(=O)O")

    def test_attachment_resolution_from_parent(self) -> None:
        module = self._module()
        resolved = module._attach_index_from_parent(
            "O=CNc1nccs1",
            "O=C(Nc1nccs1)C(c1cc(F)ccc1O)N1Cc2ccccc2C1=O",
            {"C"},
        )
        self.assertEqual(resolved, (1, "C"))
        self.assertIsNone(
            module._attach_index_from_parent(
                "O=CNc1nccs1",
                "O=C(Nc1nccs1)C(c1cc(F)ccc1O)N1Cc2ccccc2C1=O",
                {"N"},
            )
        )

    def test_reference_fragment_argument_maps_dummy(self) -> None:
        module = self._module()
        frag = module._fragment_from_argument("[*:1]CC(=O)O", None, None)
        self.assertEqual(frag["attach_idx"], 0)
        self.assertEqual(frag["attach_element"], "C")
        self.assertEqual(frag["n_heavy"], 4)

    def test_dummy_marked_smiles_maps_attachment(self) -> None:
        from rdkit import Chem

        module = self._module()
        marked = module._with_dummy_marks(Chem.MolFromSmiles("CCC(=O)O"), 0)
        smiles = module._mapped_smiles(marked)
        self.assertIsNotNone(smiles)
        parsed = Chem.MolFromSmiles(smiles)
        dummies = [a for a in parsed.GetAtoms() if a.GetAtomicNum() == 0]
        self.assertEqual(len(dummies), 1)
        self.assertEqual(dummies[0].GetAtomMapNum(), 1)
        self.assertEqual(len(dummies[0].GetNeighbors()), 1)

    def test_mix_balances_arms_and_deduplicates(self) -> None:
        module = self._module()

        def record(name, arm, canonical):
            return {"name": name, "arm": arm, "_canonical": canonical}

        reference = [record(f"r{i}", "reference", f"r{i}") for i in range(3)]
        novel = [
            record("n0", "novel", "r0"),
            record("n1", "novel", "n1"),
            record("n2", "novel", "n2"),
        ]
        chosen = module._mix(reference, novel, 4, 0.5)
        self.assertEqual(len(chosen), 4)
        self.assertEqual(sum(1 for row in chosen if row["arm"] == "reference"), 2)
        self.assertEqual(sum(1 for row in chosen if row["arm"] == "novel"), 2)
        self.assertNotIn("n0", {row["name"] for row in chosen})

    def test_expand_unassigned_attachment_stereo_only(self) -> None:
        from rdkit import Chem

        module = self._module()
        rows = [
            {"name": "native", "smiles": "O=C(Nc1nccs1)C(c1cc(F)ccc1O)[*:1]", "arm": "reference"},
            {"name": "linear", "smiles": "O=C(CC[*:1])Nc1nccs1", "arm": "reference"},
            {"name": "ring", "smiles": "c1ccc([*:1])cn1", "arm": "reference"},
            {"name": "specified", "smiles": "O=C(Nc1nccs1)[C@@H](c1cc(F)ccc1O)[*:1]", "arm": "reference"},
        ]
        expanded = module._expand_attachment_stereo(rows)
        names = {row["name"] for row in expanded}
        self.assertEqual(names, {"native_cw", "native_ccw", "linear", "ring", "specified"})
        variants = [row for row in expanded if row["name"].startswith("native_")]
        self.assertEqual(len({row["smiles"] for row in variants}), 2)
        for row in variants:
            parsed = Chem.MolFromSmiles(row["smiles"])
            dummies = [a for a in parsed.GetAtoms() if a.GetAtomicNum() == 0]
            self.assertEqual(len(dummies), 1)
            self.assertTrue(any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
                                for a in parsed.GetAtoms()))


class LibraryFragmentStereoTest(unittest.TestCase):
    def test_expand_attachment_stereo_is_opt_in(self) -> None:
        try:
            from rdkit import Chem
        except ImportError:
            self.skipTest("RDKit is not available in this Python environment.")
        import csv
        import tempfile
        from pathlib import Path

        from pocketfield.library import load_fragments

        rows = [
            {"name": "native", "smiles": "O=C(Nc1nccs1)C(c1cc(F)ccc1O)[*:1]", "probes": ""},
            {"name": "linear", "smiles": "O=C(CC[*:1])Nc1nccs1", "probes": ""},
            {"name": "ring", "smiles": "c1ccc([*:1])cn1", "probes": ""},
            {"name": "specified", "smiles": "O=C(Nc1nccs1)[C@@H](c1cc(F)ccc1O)[*:1]", "probes": ""},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fragments.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["name", "smiles", "probes"])
                writer.writeheader()
                writer.writerows(rows)

            default = load_fragments(path)
            self.assertEqual([f.name for f in default],
                             ["native", "linear", "ring", "specified"])

            expanded = load_fragments(path, expand_attachment_stereo=True)
            names = [f.name for f in expanded]
            self.assertEqual(sorted(names),
                             ["linear", "native_ccw", "native_cw", "ring", "specified"])
            variants = [f for f in expanded if f.name.startswith("native_")]
            self.assertEqual(len({f.smiles for f in variants}), 2)
            for fragment in variants:
                mol = Chem.MolFromSmiles(fragment.smiles)
                self.assertTrue(any(
                    atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
                    for atom in mol.GetAtoms()
                ))

        self.assertEqual(
            load_fragments(expand_attachment_stereo=True), list(load_fragments())
        )


if __name__ == "__main__":
    unittest.main()
