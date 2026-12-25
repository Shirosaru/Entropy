import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from entropy.model import (Parameters, State, association_areas, binary_entropy, flow,
                           interactions, minimum_image, run, site_contacts, update_occupancy)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.p = Parameters(vhhs=3, steps=20)

    def state(self, positions, orientations, charges):
        return State(np.array(positions, dtype=float), np.array(orientations, dtype=float),
                     np.array(charges, dtype=float))

    def test_force_and_torque_are_negative_energy_gradients(self):
        p = replace(self.p, receptor_charge=1.5)
        state = self.state([[52.3, 51.1]], [0.4], [-1])
        terms = interactions(state, p)
        self.assertTrue(np.all(np.isfinite(terms.force)))
        h = 1e-5
        for axis in range(2):
            plus, minus = state.positions.copy(), state.positions.copy()
            plus[0, axis] += h
            minus[0, axis] -= h
            e_plus = interactions(replace(state, positions=plus), p)
            e_minus = interactions(replace(state, positions=minus), p)
            derivative = ((e_plus.electrostatic + e_plus.hydrophobic + e_plus.core)
                          - (e_minus.electrostatic + e_minus.hydrophobic + e_minus.core)) / (2 * h)
            self.assertAlmostEqual(terms.force[0, axis], -derivative[0] * p.kbt, places=7)
        plus = interactions(replace(state, orientations=state.orientations + h), p)
        minus = interactions(replace(state, orientations=state.orientations - h), p)
        derivative = ((plus.electrostatic + plus.hydrophobic + plus.core)
                      - (minus.electrostatic + minus.hydrophobic + minus.core)) / (2 * h)
        self.assertAlmostEqual(terms.torque[0], -derivative[0] * p.kbt, places=7)

    def test_opposite_charge_attracts_and_screening_reduces_interaction(self):
        state = self.state([[53, 50], [53, 50], [53, 50]], [math.pi] * 3, [-1, 0, 1])
        p = replace(self.p, hydrophobic=0)
        terms = interactions(state, p)
        self.assertLess(terms.force[0, 0], 0)
        self.assertEqual(terms.force[1, 0], 0)
        self.assertGreater(terms.force[2, 0], 0)
        self.assertLess(terms.electrostatic[0], 0)
        self.assertGreater(terms.electrostatic[2], 0)
        screened = interactions(state, replace(p, ionic_strength=1.0))
        self.assertLess(abs(screened.electrostatic[0]), abs(terms.electrostatic[0]))

    def test_patch_orientation_core_and_contact_gate(self):
        state = self.state([[51.6, 50], [51.6, 50], [50.5, 50], [54, 50]],
                           [math.pi, 0, math.pi, math.pi], [0] * 4)
        terms = interactions(state, self.p)
        self.assertAlmostEqual(terms.hydrophobic[0], -self.p.hydrophobic)
        self.assertEqual(terms.hydrophobic[1], 0)
        self.assertGreater(terms.core[2], 0)
        self.assertGreater(terms.force[2, 0], 0)
        contacts, bound = site_contacts(state, self.p, terms)
        self.assertEqual(contacts.tolist(), [True, False, False, False])
        self.assertEqual(bound.tolist(), [True, False, False, False])
        p = replace(self.p, hydrophobic=0)
        _, bound = site_contacts(state, p, interactions(state, p))
        self.assertFalse(bound.any())

    def test_flow_is_divergence_free_periodic_and_zero_at_receptor(self):
        p = replace(self.p, flow_speed=0.5)
        positions = np.array([[12.1, 31.3], [50, 50]])
        velocity = flow(positions, p)
        self.assertTrue(np.allclose(velocity[1], 0))
        h = 1e-4
        dx = (flow(positions + [h, 0], p) - flow(positions - [h, 0], p)) / (2 * h)
        dy = (flow(positions + [0, h], p) - flow(positions - [0, h], p)) / (2 * h)
        self.assertTrue(np.allclose(dx[:, 0] + dy[:, 1], 0, atol=1e-8))
        self.assertTrue(np.allclose(velocity, flow(positions + p.box, p)))

    def test_periodic_minimum_image(self):
        self.assertTrue(np.allclose(minimum_image(np.array([[98.0, -97.0]]), 100), [[-2, 3]]))

    def test_single_receptor_occupancy(self):
        state = self.state([[0, 0], [0, 0]], [0, 0], [0, 0])
        candidates = np.array([True, True])
        distance = np.array([2.0, 1.5])
        self.assertTrue(update_occupancy(state, candidates, distance))
        self.assertEqual(state.occupant, 1)
        self.assertFalse(update_occupancy(state, candidates, distance))
        self.assertTrue(update_occupancy(state, np.array([True, False]), distance))
        self.assertEqual(state.occupant, 0)
        self.assertFalse(update_occupancy(state, np.array([False, False]), distance))
        self.assertIsNone(state.occupant)

    def test_reproducible_run_and_entropy(self):
        p = replace(self.p, vhhs=100, steps=100, sample_every=3)
        state1, stats1 = run(p)
        state2, stats2 = run(p)
        self.assertTrue(np.array_equal(state1.positions, state2.positions))
        self.assertEqual(stats1, stats2)
        self.assertTrue(np.all((state1.positions >= 0) & (state1.positions < p.box)))
        self.assertTrue(0 <= stats1["occupancy"] <= 1)
        self.assertTrue(0 <= stats1["spatial_entropy_kb"] <= stats1["spatial_entropy_max_kb"])
        self.assertEqual(binary_entropy(0), 0)
        self.assertEqual(binary_entropy(1), 0)
        self.assertAlmostEqual(binary_entropy(0.5), math.log(2))

    def test_flow_advects_even_when_diffusion_is_zero(self):
        p = replace(self.p, vhhs=1, steps=1, diffusion=0, rotational_diffusion=0,
                    flow_speed=2, sample_every=1)
        observations = []
        _, _ = run(p, lambda step, state: observations.append(state.positions.copy()))
        self.assertGreater(abs(observations[1][0, 1] - observations[0][0, 1]), 0)

    def test_association_area_depends_on_charge_and_binding(self):
        p = replace(self.p, vhhs=1, charges=(0.0,))
        self.assertGreater(association_areas(p)[0], 0)
        self.assertEqual(association_areas(replace(p, hydrophobic=0))[0], 0)
        geometric = replace(p, hydrophobic=0, binding_energy=0)
        expected = geometric.binding_area * geometric.orientation_fraction
        self.assertAlmostEqual(association_areas(geometric)[0], expected, places=10)
        areas = association_areas(replace(p, charges=(-1.0, 0.0, 1.0)))
        self.assertGreater(areas[-1], areas[0])
        self.assertGreater(areas[0], areas[1])
        _, stats = run(replace(p, hydrophobic=0))
        self.assertEqual(stats["occupancy"], 0)
        self.assertEqual(stats["ideal_equilibrium_occupancy_estimate"], 0)

    def test_cli_writes_json_csv_and_svg(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "trajectory.csv"
            svg_path = Path(tmp) / "snapshot.svg"
            result = subprocess.run([sys.executable, "-m", "entropy", "--vhhs", "4", "--steps", "2",
                                     "--sample-every", "1", "--trajectory", str(csv_path),
                                     "--snapshot", str(svg_path)], capture_output=True, text=True,
                                    check=True)
            stats = json.loads(result.stdout)
            self.assertEqual(stats["vhhs"], 4)
            self.assertTrue(svg_path.read_text().startswith("<svg"))
            with csv_path.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 12)
            self.assertEqual(rows[-1]["step"], "2")


if __name__ == "__main__":
    unittest.main()
