from dataclasses import replace
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial import cKDTree

from entropy.compare import compare, summarize
from entropy.tensor3d import (TensorParameters, TensorState, association_volumes, crowding_force,
                              crowding_tensors, flow, initial_state, interactions, neighbor_pairs,
                              local_mobility, receptor_access, run, site_contacts)


class TensorTests(unittest.TestCase):
    def setUp(self):
        self.p = TensorParameters(vhhs=3, steps=20, box=30)

    def state(self, positions, normals, charges, crowders=()):
        return TensorState(np.array(positions, dtype=float), np.array(normals, dtype=float),
                           np.array(charges, dtype=float), np.array(crowders, dtype=float).reshape(-1, 3))

    def test_3d_force_and_torque_are_energy_gradients(self):
        p = replace(self.p, receptor_charge=1.5)
        state = self.state([[17.3, 16.1, 15.3]], [[-0.6, 0.8, 0]], [-1])
        terms = interactions(state, p)
        h = 1e-5
        for axis in range(3):
            plus, minus = state.positions.copy(), state.positions.copy()
            plus[0, axis] += h
            minus[0, axis] -= h
            ep = interactions(replace(state, positions=plus), p)
            em = interactions(replace(state, positions=minus), p)
            derivative = ((ep.electrostatic + ep.hydrophobic + ep.core)
                          - (em.electrostatic + em.hydrophobic + em.core)) / (2 * h)
            self.assertAlmostEqual(terms.force[0, axis], -derivative[0] * p.kbt, places=7)
        axis = np.array([0.0, 0.0, 1.0])
        plus_n = np.cos(h) * state.orientations + np.sin(h) * np.cross(axis, state.orientations)
        minus_n = np.cos(h) * state.orientations - np.sin(h) * np.cross(axis, state.orientations)
        ep = interactions(replace(state, orientations=plus_n), p)
        em = interactions(replace(state, orientations=minus_n), p)
        derivative = ((ep.electrostatic + ep.hydrophobic + ep.core)
                      - (em.electrostatic + em.hydrophobic + em.core)) / (2 * h)
        self.assertAlmostEqual(terms.torque[0, 2], -derivative[0] * p.kbt, places=7)
        self.assertAlmostEqual(np.dot(terms.torque[0], state.orientations[0]), 0)

    def test_screened_charge_and_patch_gate(self):
        state = self.state([[18, 15, 15]] * 3, [[-1, 0, 0]] * 3, [-1, 0, 1])
        p = replace(self.p, hydrophobic=0)
        terms = interactions(state, p)
        self.assertLess(terms.force[0, 0], 0)
        self.assertEqual(terms.force[1, 0], 0)
        self.assertGreater(terms.force[2, 0], 0)
        self.assertLess(abs(interactions(state, replace(p, ionic_strength=1)).electrostatic[0]),
                        abs(terms.electrostatic[0]))
        state = self.state([[16.6, 15, 15], [16.6, 15, 15]], [[-1, 0, 0], [1, 0, 0]], [0, 0])
        terms = interactions(state, self.p)
        self.assertAlmostEqual(terms.hydrophobic[0], -self.p.hydrophobic)
        self.assertEqual(terms.hydrophobic[1], 0)
        contacts, bound = site_contacts(state, self.p, terms)
        self.assertEqual(contacts.tolist(), [True, False])
        self.assertEqual(bound.tolist(), [True, False])

    def test_crowding_force_is_equal_and_opposite_and_excludes_fixed_obstacles(self):
        p = replace(self.p, vhhs=2)
        state = self.state([[10, 10, 10], [12, 10, 10]], [[1, 0, 0]] * 2, [0, 0])
        pairs, distance, direction = neighbor_pairs(state, p)
        force = crowding_force(state, p, pairs, distance, direction)
        self.assertLess(force[0, 0], 0)
        self.assertTrue(np.allclose(force.sum(axis=0), 0))
        self.assertTrue(np.allclose(force[0], -force[1]))
        state = self.state([[10, 10, 10]], [[1, 0, 0]], [0], [[12, 10, 10]])
        pairs, distance, direction = neighbor_pairs(state, p)
        force = crowding_force(state, p, pairs, distance, direction)
        self.assertLess(force[0, 0], 0)

    def test_tensor_symmetry_trace_dyadic_and_wire_cost(self):
        p = replace(self.p, vhhs=2, tensor_bits=3)
        state = self.state([[10, 10, 10], [12, 10, 10]], [[1, 0, 0]] * 2, [0, 0])
        pairs, distance, direction = neighbor_pairs(state, p)
        tensors, quantized, neighbors, trace, anisotropy, wire_cost = crowding_tensors(
            state, p, pairs, distance, direction)
        self.assertTrue(np.allclose(tensors, tensors.transpose(0, 2, 1)))
        self.assertTrue(np.allclose(tensors[0], tensors[1]))
        self.assertTrue(np.all(np.linalg.eigvalsh(tensors) >= -1e-12))
        self.assertAlmostEqual(trace[0], (1 - 2 / p.crowding_radius) ** 2)
        self.assertTrue(np.allclose(anisotropy, 1))
        self.assertEqual(neighbors.tolist(), [1, 1])
        self.assertEqual(wire_cost, 2)
        self.assertTrue(np.allclose(quantized * 8, np.rint(quantized * 8)))
        self.assertLessEqual(np.max(abs(tensors - quantized)), 2 ** (-4))

    def test_crowder_placement_and_global_drag(self):
        p = replace(self.p, vhhs=20, crowders=15)
        state, _ = initial_state(p)
        self.assertEqual(len(state.crowders), 15)
        self.assertEqual(len(cKDTree(state.crowders, boxsize=p.box).query_pairs(2 * p.crowder_radius)), 0)
        self.assertTrue(np.all(cKDTree(state.crowders, boxsize=p.box).query(state.positions)[0]
                                >= p.vhh_radius + p.crowder_radius))
        self.assertLess(p.mobility_scale, replace(p, crowders=0).mobility_scale)
        self.assertEqual(replace(p, crowding_drag=0).mobility_scale, 1)
        baseline, _ = initial_state(replace(p, crowders=0))
        self.assertTrue(np.array_equal(baseline.orientations, state.orientations))
        self.assertTrue(np.array_equal(baseline.charges, state.charges))

    def test_receptor_access_diagnostics_and_clearance(self):
        p = replace(self.p, vhhs=1, crowders=1)
        empty = self.state([[10, 10, 10]], [[1, 0, 0]], [0])
        self.assertEqual(receptor_access(empty, p), (None, 1.0, 1.0))
        blocked = self.state([[10, 10, 10]], [[1, 0, 0]], [0], [[18, 15, 15]])
        nearest, preferred, outer = receptor_access(blocked, p)
        self.assertEqual(nearest, 3)
        self.assertTrue(0 < preferred < 1)
        self.assertTrue(0 < outer < 1)
        cleared = replace(p, crowders=15, receptor_clearance=6)
        state, _ = initial_state(cleared)
        self.assertGreaterEqual(receptor_access(state, cleared)[0], 6)
        self.assertEqual(receptor_access(state, cleared)[1:], (1.0, 1.0))

    def test_flow_is_3d_incompressible_periodic_and_beltrami(self):
        p = replace(self.p, flow_speed=0.5)
        positions = np.array([[12.1, 13.3, 17.2], [15, 15, 15]])
        h = 1e-4
        derivative = []
        for axis in range(3):
            shift = np.eye(3)[axis] * h
            derivative.append((flow(positions + shift, p) - flow(positions - shift, p)) / (2 * h))
        self.assertTrue(np.allclose(derivative[0][:, 0] + derivative[1][:, 1] + derivative[2][:, 2], 0))
        curl = np.column_stack((derivative[1][:, 2] - derivative[2][:, 1],
                                derivative[2][:, 0] - derivative[0][:, 2],
                                derivative[0][:, 1] - derivative[1][:, 0]))
        self.assertTrue(np.allclose(curl, 2 * math.pi / p.box * flow(positions, p), atol=1e-8))
        self.assertTrue(np.allclose(flow(positions, p), flow(positions + p.box, p)))

    def test_geometric_association_volume_and_reproducibility(self):
        p = replace(self.p, vhhs=30, steps=20, charges=(0.0,), sample_every=3)
        geometric = replace(p, hydrophobic=0, binding_energy=0)
        expected = geometric.binding_volume * geometric.orientation_fraction
        self.assertAlmostEqual(association_volumes(geometric)[0], expected, places=10)
        self.assertEqual(association_volumes(replace(p, hydrophobic=0))[0], 0)
        state1, stats1, tensor1 = run(p)
        state2, stats2, tensor2 = run(p)
        self.assertEqual(stats1, stats2)
        self.assertTrue(np.array_equal(state1.positions, state2.positions))
        self.assertTrue(np.allclose(np.linalg.norm(state1.orientations, axis=1), 1))
        self.assertTrue(np.all((state1.positions >= 0) & (state1.positions < p.box)))
        self.assertTrue(np.allclose(tensor1[0], tensor2[0]))
        self.assertLessEqual(stats1["max_dyadic_tensor_error"], stats1["dyadic_error_bound"])
        self.assertEqual(stats1["dimension"], 3)
        self.assertEqual(stats1["receptor_preferred_shell_clear_fraction"], 1)
        self.assertIsNone(stats1["nearest_crowder_to_receptor_nm"])
        self.assertEqual(stats1["radial_samples"], sum(stats1["radial_samples_by_charge"].values()))

    def test_paired_controls_and_summary(self):
        p = replace(self.p, vhhs=20, steps=3, receptor_clearance=0)
        result = compare(p, [1, 2])
        self.assertEqual(result["conditions"], ["charge_off", "charge_on"])
        self.assertEqual(result["paired_effects"]["charge_on_minus_off"]["occupancy"]["n"], 2)
        self.assertEqual(len(result["raw"]), 2)
        self.assertEqual(summarize([1, 2, 3])["mean"], 2)
        self.assertEqual(summarize([1])["ci95"], None)
        self.assertEqual(summarize([None])["n"], 0)
        self.assertEqual(summarize([0, 1, 1], (0, 1))["ci95"], [0, 1])

    def test_static_radial_guidance_is_zero(self):
        p = replace(self.p, vhhs=1000, steps=1, diffusion=0, rotational_diffusion=0)
        _, stats, _ = run(p)
        self.assertGreater(stats["radial_samples"], 0)
        self.assertEqual(stats["radial_displacement_nm"], 0)

    def test_tensor_mobility_is_positive_and_drift_is_divergence(self):
        p = replace(self.p, vhhs=1, tensor_coupling="anisotropic", tensor_mobility=0.7)
        positions = np.array([[10.0, 10.0, 10.0]])
        crowders = np.array([[12.0, 10.0, 10.0], [10.0, 13.0, 10.0]])
        root, drift = local_mobility(positions, crowders, p)
        matrix = root[0] @ root[0].T
        self.assertTrue(np.all(np.linalg.eigvalsh(matrix) >= 1 - p.tensor_mobility - 1e-12))
        self.assertLess(matrix[0, 0], matrix[2, 2])
        h = 1e-5
        numerical = np.zeros(3)
        base = p.diffusion * p.mobility_scale
        for axis in range(3):
            shift = np.eye(3)[axis] * h
            rp, _ = local_mobility(positions + shift, crowders, p)
            rm, _ = local_mobility(positions - shift, crowders, p)
            numerical += (rp[0] @ rp[0].T - rm[0] @ rm[0].T)[:, axis] * base / (2 * h)
        self.assertTrue(np.allclose(drift[0], numerical, atol=1e-8))
        scalar = replace(p, tensor_coupling="scalar")
        _, scalar_drift = local_mobility(positions, crowders, scalar)
        numerical = np.zeros(3)
        for axis in range(3):
            shift = np.eye(3)[axis] * h
            rp, _ = local_mobility(positions + shift, crowders, scalar)
            rm, _ = local_mobility(positions - shift, crowders, scalar)
            numerical += (rp[0] @ rp[0].T - rm[0] @ rm[0].T)[:, axis] * base / (2 * h)
        self.assertTrue(np.allclose(scalar_drift[0], numerical, atol=1e-8))

    def test_scalar_and_tensor_coupling_controls(self):
        p = replace(self.p, vhhs=20, steps=3, tensor_mobility=0.5)
        scalar = replace(p, tensor_coupling="scalar")
        anisotropic = replace(p, tensor_coupling="anisotropic")
        _, scalar_stats, _ = run(scalar)
        _, tensor_stats, _ = run(anisotropic)
        self.assertEqual(scalar_stats["mean_local_mobility_fraction"], 1)
        self.assertEqual(tensor_stats["mean_local_mobility_fraction"], 1)
        p = replace(p, crowders=15, box=60, steps=20)
        _, tensor_stats, _ = run(replace(p, tensor_coupling="anisotropic"))
        self.assertTrue(0 < tensor_stats["mean_local_mobility_fraction"] <= 1)
        result = compare(p, [1, 2], tensor_control=True)
        self.assertEqual(result["conditions"], ["off", "scalar", "anisotropic"])
        self.assertIn("anisotropic_minus_scalar", result["paired_effects"])
        self.assertEqual(result["paired_effects"]["anisotropic_minus_scalar"]["occupancy"]["n"], 2)

    def test_compare_cli(self):
        command = [sys.executable, "-m", "entropy.compare", "--vhhs", "20", "--crowders", "0",
                   "--box", "30", "--steps", "3", "--seeds", "1,2", "--receptor-clearance", "0"]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        stats = json.loads(result.stdout)
        self.assertEqual(stats["seeds"], [1, 2])
        self.assertIn("charge_on_minus_off", stats["paired_effects"])

    def test_cli_writes_3d_csv_svg_and_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "trajectory.csv"
            svg_path = Path(tmp) / "snapshot.svg"
            tensor_path = Path(tmp) / "tensors.npz"
            command = [sys.executable, "-m", "entropy", "--dimensions", "3", "--vhhs", "4",
                       "--steps", "2", "--sample-every", "1", "--trajectory", str(csv_path),
                       "--snapshot", str(svg_path), "--tensor-output", str(tensor_path)]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)["dimension"], 3)
            self.assertIn("3D XY projection", svg_path.read_text())
            with csv_path.open() as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
                self.assertIn("z_nm", reader.fieldnames)
                self.assertIn("crowding_trace", reader.fieldnames)
            self.assertEqual(len(rows), 12)
            with np.load(tensor_path) as tensors:
                self.assertEqual(tensors["tensors"].shape, (4, 3, 3))
                self.assertTrue(np.allclose(tensors["quantized"] * 256, np.rint(tensors["quantized"] * 256)))


class LeanTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("lean"), "Lean 4 is not installed")
    def test_exact_geometry_proofs(self):
        path = Path(__file__).resolve().parents[1] / "proofs" / "Geometry.lean"
        subprocess.run(["lean", str(path)], capture_output=True, text=True, check=True)


if __name__ == "__main__":
    unittest.main()
