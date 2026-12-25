import unittest
from pathlib import Path
import tempfile
import numpy as np

from entropy.academic import DEFAULT, bcr, fret, tracking
from entropy.validate import read_tracks


class AcademicTests(unittest.TestCase):
    def test_real_tracking_archive_has_no_z_or_calibration(self):
        path = DEFAULT / "CCL5_Net1_mutant_trajectories.zip"
        result = tracking(path)
        self.assertGreater(result["rows"], 0)
        self.assertNotIn("z", result["columns"])
        self.assertIsNone(result["z_coordinate"])

    def test_fret_flags_duplicate_trace_files(self):
        result = fret(DEFAULT / "MreC_MreD_smFRET.zip")
        self.assertIn(["MreC-L39E-MreD", "MreC-F36R-MreD"], result["identical_trace_files"])
        self.assertIn("A29C-T201C", result["conditions"])

    def test_real_bcr_3d_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "bcr.csv"
            result = bcr(DEFAULT / "BCR_3D_tracking.zip", output)
            self.assertEqual(result["tracks"], 471)
            self.assertEqual(result["frame_ms"], 20)
            self.assertEqual(len(result["coordinate_min_um"]), 3)
            sources = set()
            tracks = read_tracks(output, sources)
            self.assertEqual(len(tracks), 471)
            self.assertTrue(np.allclose(tracks["bcr-1"][0][1],
                                        [240000000, 5558.686311, 4958.063119, 744.682802]))
            self.assertIn("Daly et al. 2023; DOI:10.5281/zenodo.8190164", sources)


if __name__ == "__main__":
    unittest.main()
