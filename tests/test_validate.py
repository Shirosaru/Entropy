import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from entropy.tensor3d import TensorParameters
from entropy.validate import benchmark, replicate, synthetic_tracks, validate


class ValidationTests(unittest.TestCase):
    def test_benchmark_direction_and_scalar_control(self):
        result = benchmark(samples=100_000, seed=42, strength=0.5)
        scalar = np.array(result["modes"]["scalar"]["expected"])
        tensor = np.array(result["modes"]["anisotropic"]["expected"])
        self.assertAlmostEqual(np.trace(scalar), np.trace(tensor))
        self.assertLess(tensor[0, 0], scalar[0, 0])
        self.assertGreater(tensor[1, 1], scalar[1, 1])
        empirical = np.array(result["modes"]["anisotropic"]["empirical"])
        self.assertTrue(np.allclose(empirical, tensor, atol=0.002))

    def test_tracking_splits_and_fits_without_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tracks.csv"
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("track_id", "time_ns", "x_nm", "y_nm", "z_nm"))
                for i in range(4):
                    writer.writerow((str(i), 0, 10 + i, 10, 10))
                    writer.writerow((str(i), 1, 10 + i + 0.5, 10.5, 10.5))
            p = TensorParameters(box=30)
            result = validate(path, p, fraction=0.5, seed=42, fit=True)
            self.assertEqual(result["training_tracks"], 2)
            self.assertEqual(result["heldout_tracks"], 2)
            self.assertEqual(result["tracks_without_transitions"], 0)
            self.assertEqual(result["heldout_track_ids"], ["2", "3"])
            self.assertAlmostEqual(result["modes"]["off"]["diffusion_nm2_per_ns"], 0.125)
            self.assertAlmostEqual(result["modes"]["off"]["heldout_component_rmse"],
                                   (6 * 0.125 ** 2 / 9) ** 0.5)
            self.assertAlmostEqual(result["modes"]["off"]["heldout_trace_rmse"], 0)
            changed = validate(path, replace(p, diffusion=0.2), fraction=0.5, seed=42, fit=False)
            self.assertEqual(changed["modes"]["off"]["diffusion_nm2_per_ns"], 0.2)

    def test_nonperiodic_tracking_accepts_negative_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tracks.csv"
            path.write_text("track_id,time_ns,x_nm,y_nm,z_nm\nA,0,-1,0,0\nA,1,0,0,0\n"
                            "B,0,0,0,0\nB,1,1,0,0\n")
            result = validate(path, TensorParameters(box=30), fraction=0.5, periodic=False)
            self.assertFalse(result["periodic"])
            self.assertEqual(result["heldout_tracks"], 1)

    def test_benchmark_cli(self):
        command = [sys.executable, "-m", "entropy.validate", "benchmark", "--samples", "100"]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout)["kind"], "synthetic")

    def test_synthetic_tracks_are_labeled_and_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tracks.csv"
            obstacles = Path(tmp) / "crowders.csv"
            result = synthetic_tracks(path, obstacles, tracks=4, steps=3)
            self.assertEqual(result["source"], "synthetic")
            self.assertEqual(path.read_text().splitlines()[1].split(",")[-1], "synthetic")
            self.assertEqual(len(path.read_text().splitlines()), 17)
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "already exists"):
                synthetic_tracks(path, obstacles, tracks=4, steps=3)
            synthetic_tracks(path, obstacles, tracks=4, steps=3, overwrite=True)
            self.assertEqual(original, path.read_bytes())
            p = TensorParameters(box=60, crowding_radius=6, tensor_mobility=0.5)
            validation = validate(path, p, obstacles, fraction=0.5, fit=True)
            self.assertEqual(validation["data_sources"], ["synthetic"])
            self.assertEqual(set(validation["modes"]), {"off", "scalar", "anisotropic"})

    def test_replication_reports_direction_and_paired_rmse(self):
        result = replicate(seeds=(1, 2), tracks=8, steps=5)
        self.assertEqual(result["anisotropic_minus_scalar_rmse"]["n"], 2)
        self.assertEqual(result["anisotropic_minus_scalar_directional_gap"]["n"], 2)
        self.assertLess(result["anisotropic_minus_scalar_directional_gap"]["mean"], 0)


if __name__ == "__main__":
    unittest.main()
