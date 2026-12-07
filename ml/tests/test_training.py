"""Neural/ONNX software checks. All tensors are fixtures, not real signs."""

import json
import unittest
import zipfile

import numpy as np
import torch

from ml.data import UNKNOWN, cache_path, lock
from ml.landmarks import CONFIG, DIM, STEPS
from ml.models import ARCHITECTURES, MultilingualModel
from ml.packs import CandidateRuntime, export, read_candidate
from ml.metrics import decisions, metrics
from ml.training import read_checkpoint, seed_everything, train
from tests.test_sequence_data import fixture_directory, fixture_manifest


class TrainingChecks(unittest.TestCase):
    def test_threshold_unknown_and_metrics(self):
        labels = [UNKNOWN, "fixture_a", "fixture_b"]
        logits = np.array([[0, 5, 0], [0, 0, 5], [5, 0, 0], [0, 0.01, 0]])
        selected, _ = decisions(logits, labels, 0.8)
        self.assertEqual(selected.tolist(), [1, 2, 0, 0])
        report = metrics(logits, [1, 1, 0, 0], labels, 0.8)
        self.assertEqual(report["top1"], 0.5)
        self.assertEqual(report["top5_effective_k"], 2)
        self.assertEqual(report["unknown_false_accept_rate"], 0.0)
        self.assertEqual(report["confusion_matrix"], [[2, 0, 0], [0, 1, 1], [0, 0, 0]])
        self.assertEqual(
            decisions(logits, labels, 0.8, [False] * 4)[0].tolist(), [0] * 4
        )

    def test_padding_independence_and_frozen_encoder(self):
        seed_everything(7)
        for architecture in ARCHITECTURES:
            with self.subTest(architecture=architecture):
                model = MultilingualModel(
                    architecture,
                    {"isl": [UNKNOWN, "fixture_a"], "asl": [UNKNOWN, "fixture_b"]},
                )
                frames = torch.randn(2, STEPS, DIM)
                lengths = torch.tensor([10, 31])
                altered = frames.clone()
                altered[0, 10:] = 100
                altered[1, 31:] = -100
                model.eval()
                with torch.no_grad():
                    torch.testing.assert_close(
                        model(frames, lengths, "isl"), model(altered, lengths, "isl")
                    )
                model.freeze_for_language("isl")
                self.assertFalse(
                    any(p.requires_grad for p in model.encoder.parameters())
                )
                self.assertFalse(
                    any(p.requires_grad for p in model.heads["asl"].parameters())
                )
                self.assertTrue(
                    all(p.requires_grad for p in model.heads["isl"].parameters())
                )

    def test_training_and_onnx_for_all_architectures(self):
        folder = fixture_directory()
        manifest, doc = fixture_manifest(folder)
        lock_path = folder / "lock.json"
        lock(manifest, lock_path)
        cache = folder / "cache"
        cache.mkdir()
        rng = np.random.default_rng(13)
        for row in doc["samples"]:
            if row["split"] == "test":
                continue  # There is deliberately no final-test cache.
            points = rng.normal(0, 0.1, (8, 543, 3)).astype(np.float32)
            points[:, :, 2] = 1
            np.savez_compressed(
                cache_path(cache, row),
                frames=points.reshape(8, DIM),
                source_hash=row["sha256"],
                schema=CONFIG["schema"],
            )
        checks = []
        for architecture in ARCHITECTURES:
            base = folder / f"{architecture}-base"
            result = train(
                lock_path,
                cache,
                base,
                architecture=architecture,
                epochs=1,
                batch_size=3,
            )
            self.assertFalse(result["test_read_for_prediction"])
            base_model, _ = read_checkpoint(base / "candidate.pt")
            for language in ("isl", "asl"):
                tuned = folder / f"{architecture}-{language}"
                train(
                    lock_path,
                    cache,
                    tuned,
                    base=base / "candidate.pt",
                    language=language,
                    epochs=1,
                    batch_size=3,
                )
                tuned_model, _ = read_checkpoint(tuned / "candidate.pt")
                for key, value in base_model.encoder.state_dict().items():
                    torch.testing.assert_close(
                        value, tuned_model.encoder.state_dict()[key], rtol=0, atol=0
                    )
                target = folder / f"{architecture}-{language}.gvseq"
                registry = export(tuned / "candidate.pt", language, target)
                self.assertEqual(registry["status"], "NOT TESTED")
                self.assertEqual(registry["supported_signs"], [])
                self.assertFalse(registry["enabled"])
                self.assertEqual(read_candidate(target)[0], registry)
                prediction = CandidateRuntime(target).predict(
                    np.zeros((8, DIM), np.float32)
                )
                self.assertEqual(prediction["label"], UNKNOWN)
                checks.append(
                    {
                        "architecture": architecture,
                        "language": language,
                        "fixture_only": True,
                        "export_max_error": registry["export_numerics"][
                            "max_absolute_error"
                        ],
                        "pack_bytes": target.stat().st_size,
                    }
                )
                with self.assertRaises(FileExistsError):
                    train(lock_path, cache, tuned, epochs=1)
        # Flipping metadata cannot activate a candidate or bypass checksums.
        source = folder / "gru-isl.gvseq"
        with zipfile.ZipFile(source) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        registry = json.loads(files["registry.json"])
        registry.update(status="PASSED", enabled=True)
        files["registry.json"] = json.dumps(registry).encode()
        changed = folder / "tampered.gvseq"
        with zipfile.ZipFile(changed, "x") as archive:
            for name, data in files.items():
                archive.writestr(name, data)
        with self.assertRaisesRegex(ValueError, "disabled candidates"):
            read_candidate(changed)
        (folder / "software-checks.json").write_text(
            json.dumps(
                {"fixture_only": True, "recognition_accuracy": None, "checks": checks},
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Software fixture evidence: {folder / 'software-checks.json'}")


if __name__ == "__main__":
    unittest.main()
