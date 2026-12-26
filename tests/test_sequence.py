import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from entropy.sequence import features, load_sequence, net_charge, parse_fasta


class SequenceTests(unittest.TestCase):
    def test_fasta_and_inline_sequences(self):
        self.assertEqual(parse_fasta(">vhh\nACD\nEF\n>other\nKK"), [("vhh", "ACDEF"), ("other", "KK")])
        self.assertEqual(load_sequence("ACDEF"), "ACDEF")
        self.assertEqual(load_sequence("A" * 1000), "A" * 1000)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "one.fasta"
            path.write_text(">vhh\nACDEF\n")
            self.assertEqual(load_sequence(str(path)), "ACDEF")
            path.write_text(">one\nA\n>two\nK\n")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                load_sequence(str(path))

    def test_charge_is_ph_dependent_and_features_are_explicit(self):
        self.assertGreater(net_charge("KKKK"), 3)
        self.assertLess(net_charge("DDDD"), -3)
        self.assertGreater(net_charge("HHHH", 5), net_charge("HHHH", 9))
        self.assertEqual(features([("vhh", "ACDEF")])[0]["hydrophobic_fraction"], 3 / 5)
        with self.assertRaisesRegex(ValueError, "canonical"):
            load_sequence("AXZ")

    def test_missing_fasta_path_has_clear_error(self):
        with self.assertRaisesRegex(ValueError, "sequence file not found: missing/sequence.fasta"):
            load_sequence("missing/sequence.fasta")
        with self.assertRaisesRegex(ValueError, "sequence file not found: missing.fasta"):
            load_sequence("missing.fasta")

    def test_real_pdb_example_sequences(self):
        root = Path(__file__).resolve().parents[1] / "data" / "examples"
        combined = parse_fasta((root / "1mel.fasta").read_text())
        self.assertEqual([len(sequence) for _, sequence in combined], [148, 129])
        self.assertEqual(load_sequence(str(root / "1mel_vhh.fasta")), combined[0][1])
        self.assertEqual(load_sequence(str(root / "1mel_lysozyme.fasta")), combined[1][1])
        self.assertIn("Camelus dromedarius", combined[0][0])
        self.assertIn("Gallus gallus", combined[1][0])

    def test_sequence_cli_and_simulation_integration(self):
        command = [sys.executable, "-m", "entropy.sequence", "KKK"]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout)["records"][0]["length"], 3)
        command = [sys.executable, "-m", "entropy", "--dimensions", "3", "--vhhs", "4",
                   "--steps", "2", "--vhh-sequence", "KKK", "--receptor-sequence", "DDD"]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        stats = json.loads(result.stdout)
        self.assertEqual(stats["sequence_ph"], 7.4)
        self.assertTrue(stats["sequence_vhh_applied"])
        self.assertTrue(stats["sequence_receptor_applied"])
        self.assertLess(stats["receptor_charge"], 0)
        self.assertEqual(len(stats["charge_counts"]), 1)
        self.assertGreater(float(next(iter(stats["charge_counts"]))), 0)

    @unittest.skipUnless(os.environ.get("ENTROPY_TEST_ESM") == "1", "optional ESM2 download/inference")
    def test_real_esm2_embeddings(self):
        from entropy.sequence import embeddings
        result = embeddings([("sample", "ACDEFGHIKLMNPQRSTVWY")])
        self.assertEqual(result["residue_0"].shape, (20, 320))
        self.assertEqual(result["pooled_0"].shape, (320,))
        self.assertTrue((result["residue_0"] == result["residue_0"]).all())


if __name__ == "__main__":
    unittest.main()
