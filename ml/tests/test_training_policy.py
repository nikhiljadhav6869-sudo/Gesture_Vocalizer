"""New-policy tests use numerical fixtures only, never real sign evidence."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from ml.data import UNKNOWN, cache_path, lock
from ml.landmarks import CONFIG, DIM
from ml.training import balanced_weights, epoch_rank, raw_validation_metrics, train
from tests.test_sequence_data import fixture_directory, fixture_manifest


class PolicyTests(unittest.TestCase):
    def test_changed_policy_cannot_resume_an_existing_experiment(self):
        from ml import experiment

        folder = fixture_directory()
        with patch(
            "ml.experiment.verify",
            return_value=({"training_policy": {"version": "old"}}, {}),
        ):
            with self.assertRaisesRegex(ValueError, "policy differs"):
                experiment.run(folder)
        self.assertFalse(list(folder.glob("round-*")))

    def test_majority_and_minority_have_equal_total_weight(self):
        examples = [
            (None, label, str(i))
            for i, label in enumerate([0] * 80 + [1] * 10 + [2] * 10)
        ]
        weights, counts = balanced_weights(examples, [UNKNOWN, "a", "b"], {})
        np.testing.assert_allclose(weights.numpy() * counts, [100 / 3] * 3, rtol=1e-6)
        self.assertAlmostEqual(
            float(np.dot(weights.numpy(), counts) / 100), 1, places=6
        )
        adjusted, _ = balanced_weights(examples, [UNKNOWN, "a", "b"], {"a": 2})
        self.assertAlmostEqual(
            float(adjusted[1] * 10 / (adjusted[0] * 80)), 2, places=5
        )
        with self.assertRaisesRegex(ValueError, "Every class"):
            balanced_weights(examples, [UNKNOWN, "a", "b", "missing"], {})

    def test_raw_metrics_detect_always_unknown_despite_majority_accuracy(self):
        result = raw_validation_metrics(
            [[3, 0, 0]] * 6, [0, 0, 0, 0, 1, 2], [UNKNOWN, "a", "b"]
        )
        self.assertEqual(result["raw_known_top1"], 0)
        self.assertAlmostEqual(result["raw_macro_recall"], 1 / 3)
        self.assertGreater(result["balanced_cross_entropy"], result["cross_entropy"])

    def test_tie_break_never_overrides_primary_safety_score(self):
        def rank(top1, recall, loss):
            return epoch_rank(
                {
                    "isl": {
                        "top1": top1,
                        "unknown_false_accept_rate": 0,
                        "raw_macro_recall": recall,
                        "balanced_cross_entropy": loss,
                    }
                }
            )

        self.assertGreater(rank(0.5, 0.1, 10), rank(0.4, 1, 0.01))
        self.assertGreater(rank(0, 0.5, 2), rank(0, 0.3, 1))
        self.assertGreater(rank(0, 0.5, 1), rank(0, 0.5, 2))

    def test_tied_primary_score_saves_later_better_epoch(self):
        folder = fixture_directory()
        manifest, doc = fixture_manifest(folder)
        locked, cache = folder / "lock.json", folder / "cache"
        lock(manifest, locked)
        cache.mkdir()
        for row in doc["samples"]:
            if row["split"] == "test":
                continue
            points = np.zeros((4, 543, 3), np.float32)
            points[:, :, 2] = 1
            np.savez_compressed(
                cache_path(cache, row),
                frames=points.reshape(4, DIM),
                source_hash=row["sha256"],
                schema=CONFIG["schema"],
            )

        def report(loss):
            return {
                lang: {
                    "top1": 0.0,
                    "unknown_false_accept_rate": 0.0,
                    "raw_macro_recall": 1 / 3,
                    "balanced_cross_entropy": loss,
                }
                for lang in ("isl", "asl")
            }

        with patch("ml.training.validate", side_effect=[report(2), report(1)]):
            result = train(locked, cache, folder / "run", epochs=2, batch_size=3)
        self.assertEqual(result["selected_epoch"], 2)
        self.assertEqual(result["selection_rank"], [0.0, 1 / 3, -1.0])
        self.assertEqual(
            result["training_class_counts"], {"isl": [1, 1, 1], "asl": [1, 1, 1]}
        )
        saved = torch.load(folder / "run/candidate.pt", weights_only=True)
        self.assertEqual(saved["selected_epoch"], 2)


if __name__ == "__main__":
    unittest.main()
