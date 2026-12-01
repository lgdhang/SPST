import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image
import torch

from spst.data import PairDataset, set_seed, sha256


ROOT = Path(__file__).resolve().parents[1]


class ManifestTests(unittest.TestCase):
    def _images(self, directory: Path, count: int, offset: int):
        directory.mkdir(parents=True)
        for index in range(count):
            image = Image.new("RGB", (320, 288), (offset + index, 20, 30))
            image.save(directory / f"image_{index:03d}.jpg")

    def test_manifest_is_seeded_and_train_test_disjoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, offset in (("train_content", 0), ("train_style", 50), ("test_content", 100), ("test_style", 150)):
                self._images(root / name, 4, offset)
            output = root / "manifest.json"
            command = [
                sys.executable, str(ROOT / "prepare_data.py"),
                "--train-content-dir", str(root / "train_content"),
                "--train-style-dir", str(root / "train_style"),
                "--test-content-dir", str(root / "test_content"),
                "--test-style-dir", str(root / "test_style"),
                "--train-content-count", "2", "--train-style-count", "2",
                "--test-pairs", "1", "--output", str(output),
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            first = json.loads(output.read_text(encoding="utf-8"))
            subprocess.run(command, check=True, capture_output=True, text=True)
            second = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(first, second)
            self.assertEqual(len(first["train_content"]), 2)
            self.assertEqual(len(first["train_style"]), 2)
            self.assertEqual(len(first["test_pairs"]), 1)
            training_hashes = {sha256(Path(item)) for item in first["train_content"] + first["train_style"]}
            test_hashes = {
                sha256(Path(item[role]))
                for item in first["test_pairs"]
                for role in ("content", "style")
            }
            self.assertFalse(training_hashes & test_hashes)
            dataset = PairDataset(first["test_pairs"])
            pair_id, content, style = dataset[0]
            self.assertEqual(pair_id, "pair_000")
            self.assertEqual(content.shape, (3, 256, 256))
            self.assertEqual(style.shape, (3, 256, 256))

    def test_seed_function_is_reproducible(self):
        set_seed(42)
        first = torch.randn(4)
        set_seed(42)
        second = torch.randn(4)
        self.assertTrue(torch.equal(first, second))

    def test_experiment_configuration(self):
        config = json.loads((ROOT / "configs" / "experiment.json").read_text(encoding="utf-8"))
        expected = {
            "seed": 42, "iterations": 160000, "batch_size": 4,
            "image_size": 256, "dino_input_size": 224, "dino_patch_size": 14,
            "dino_num_heads": 1, "dino_projection_dim": 256,
            "lambda_c": 1.0, "lambda_s": 10.0, "lambda_d": 0.1,
            "expected_test_pairs": 100,
        }
        self.assertEqual(config["dgsa"]["heads"], expected.pop("dino_num_heads"))
        self.assertEqual(config["dgsa"]["projection_dim"], expected.pop("dino_projection_dim"))
        for key, value in expected.items():
            self.assertEqual(config[key], value)
        self.assertEqual(config["style_layers"], ["relu1_1", "relu2_1", "relu3_1", "relu4_1"])


if __name__ == "__main__":
    unittest.main()
