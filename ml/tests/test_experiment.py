"""Protocol tests, with synthetic fixtures never treated as sign evidence."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from ml import experiment
from ml.data import cache_path, lock, sha256, write_new
from ml.landmarks import CONFIG, DIM
from ml.training import train
from tests.test_sequence_data import fixture_directory, fixture_manifest


def experiment_fixture(languages=None):
    folder = fixture_directory()
    manifest, doc = fixture_manifest(folder)
    if languages is not None:
        doc["samples"] = [row for row in doc["samples"] if row["language"] in languages]
        manifest.write_text(json.dumps(doc), encoding="utf-8")
    locked = folder / "lock.json"
    lock(manifest, locked)
    cache = folder / "cache"
    cache.mkdir()
    for row in doc["samples"]:
        if row["split"] == "test":
            continue
        frames = np.zeros((8, DIM), np.float32)
        frames.reshape(8, 543, 3)[..., 2] = 1
        np.savez_compressed(
            cache_path(cache, row),
            frames=frames,
            source_hash=row["sha256"],
            schema=CONFIG["schema"],
        )
    output = folder / "experiment"
    experiment.start(locked, cache, output, epochs=1, batch_size=3)
    return folder, output, locked, cache, doc


class ExperimentChecks(unittest.TestCase):
    def test_asl_only_study_trains_and_scores_without_isl(self):
        _, output, _, _, _ = experiment_fixture({"asl"})
        progress = experiment.run(output)
        self.assertEqual(set(progress["languages"]), {"asl"})
        self.assertTrue(progress["loop_finished"])
        frames = np.zeros((8, DIM), np.float32)
        frames.reshape(8, 543, 3)[..., 2] = 1
        with (
            patch("ml.experiment.Extractor"),
            patch("ml.experiment.read_clip", return_value=frames),
        ):
            result = experiment.final_score(output)
        self.assertEqual(set(result["languages"]), {"asl"})
        self.assertEqual(result["languages"]["asl"]["status"], "NOT TESTED")
        self.assertFalse((output / "final-isl.gvseq").exists())

    def test_exact_stopping_and_pass_boundaries(self):
        self.assertFalse(experiment.gain_stops(None, 0.2))
        self.assertFalse(experiment.gain_stops(0.50, 0.51))
        self.assertTrue(experiment.gain_stops(0.50, 0.5099))
        self.assertTrue(experiment.gain_stops(0.50, 0.49))
        self.assertEqual(experiment.grade(0.84999, "real_recordings"), "FAILED")
        self.assertEqual(experiment.grade(0.85, "real_recordings"), "PASSED")
        self.assertEqual(experiment.grade(1.0, "software_fixture"), "NOT TESTED")
        with self.assertRaises(ValueError):
            experiment.grade(float("nan"), "real_recordings")

    def test_budget_cannot_be_reset_or_policy_changed(self):
        folder, output, locked, cache, doc = experiment_fixture()
        from ml.protocol import reserve

        with self.assertRaisesRegex(ValueError, "Previously exposed"):
            reserve(
                {"samples": [{**doc["samples"][0], "split": "test"}]},
                folder / "reused-development",
            )
        with self.assertRaises(FileExistsError):
            experiment.start(locked, cache, folder / "another-experiment")
        with self.assertRaisesRegex(ValueError, "Reserved test|controlled by"):
            train(locked, cache, folder / "untracked", epochs=1)
        second_lock = folder / "second-lock.json"
        lock(folder / "manifest.json", second_lock)
        with self.assertRaisesRegex(ValueError, "already reserved"):
            experiment.start(second_lock, cache, folder / "budget-reset-attempt")
        with self.assertRaisesRegex(ValueError, "Reserved test"):
            train(second_lock, cache, folder / "bypassed-owner", epochs=1)
        config = output / "experiment.json"
        data = json.loads(config.read_text())
        data["pass_top1"] = 0.5
        config.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            experiment.verify(output)

    def test_feature_changes_and_early_test_access_fail(self):
        _, output, _, cache, doc = experiment_fixture()
        with patch("ml.experiment.read_clip") as reader:
            with self.assertRaisesRegex(ValueError, "Finish validation loop"):
                experiment.final_score(output)
            reader.assert_not_called()
        target = cache_path(cache, doc["samples"][0])
        with target.open("ab") as stream:
            stream.write(b"changed-fixture")
        with self.assertRaisesRegex(ValueError, "prepared features changed"):
            experiment.verify(output)

    def test_os_lock_excludes_concurrent_operations(self):
        _, output, _, _, _ = experiment_fixture()
        with experiment.exclusive(output):
            with self.assertRaisesRegex(ValueError, "Another process"):
                with experiment.exclusive(output):
                    self.fail("Concurrent experiment operation was admitted")

    def test_each_language_stops_independently_at_five_or_small_gain(self):
        _, output, locked, _, _ = experiment_fixture()
        saved = {}
        for index in range(1, 6):
            languages = ["isl", "asl"] if index <= 2 else ["asl"]
            directory = output / f"round-{index:03d}"
            experiment.write_evidence(
                directory / "started.json", {"round": index, "languages": languages}
            )
            for lang in languages:
                checkpoint = directory / f"{lang}.pt"
                checkpoint.write_bytes(f"fixture-{lang}-{index}".encode())
                score = 0.5 if lang == "isl" else 0.4 + index * 0.02
                validation = {"top1": score, "unknown_false_accept_rate": 0.0}
                row = {
                    "round": index,
                    "language": lang,
                    "architecture": "gru",
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha256": sha256(checkpoint),
                    "validation": validation,
                }
                experiment.write_evidence(directory / f"{lang}.json", row)
                saved[str(checkpoint)] = {
                    "lock_sha256": sha256(locked),
                    "language": lang,
                    "architecture": "gru",
                    "validation": {lang: validation},
                }
            write_new(directory / "finished.json", {"status": "COMPLETED"})
        with patch(
            "ml.training.read_checkpoint", side_effect=lambda p: (None, saved[str(p)])
        ):
            state = experiment.status(output)
            self.assertEqual(state["languages"]["isl"]["rounds"], 2)
            self.assertEqual(state["languages"]["asl"]["rounds"], 5)
            self.assertTrue(state["loop_finished"])
            experiment.write_evidence(
                output / "round-006/started.json", {"round": 6, "languages": ["asl"]}
            )
            with self.assertRaisesRegex(ValueError, "exceeds"):
                experiment.status(output)

    def test_real_training_code_and_resumable_final_scoring_on_fixtures(self):
        folder, output, locked, cache, doc = experiment_fixture()
        with patch("ml.experiment.read_clip") as reader:
            progress = experiment.run(output)
            reader.assert_not_called()
        self.assertTrue(progress["loop_finished"])
        self.assertTrue(
            all(state["rounds"] <= 5 for state in progress["languages"].values())
        )
        self.assertEqual(experiment.run(output), progress)
        points = np.zeros((8, DIM), np.float32)
        calls = []

        def interrupt_third(video, _graph):
            self.assertTrue((output / "final-selection.json").exists())
            self.assertIn("-test-", video.name)
            calls.append(video.name)
            if len(calls) == 3:
                raise ValueError("simulated decoder interruption")
            return points

        with (
            patch("ml.experiment.Extractor"),
            patch("ml.experiment.read_clip", side_effect=interrupt_third),
        ):
            with self.assertRaisesRegex(ValueError, "simulated decoder interruption"):
                experiment.final_score(output)
        self.assertEqual(len(list((output / "final-predictions").glob("*.json"))), 2)
        with self.assertRaisesRegex(ValueError, "frozen"):
            experiment.run(output)
        with self.assertRaisesRegex(ValueError, "closed"):
            train(locked, cache, folder / "after-test", epochs=1, experiment=output)
        with (
            patch("ml.experiment.Extractor"),
            patch("ml.experiment.read_clip", return_value=points) as reader,
        ):
            report = experiment.final_score(output)
            self.assertEqual(reader.call_count, 4)
        self.assertTrue(report["fixture_only"])
        for lang in ("isl", "asl"):
            result = report["languages"][lang]
            self.assertEqual(result["status"], "NOT TESTED")
            self.assertEqual(result["samples"], 3)
            self.assertEqual(result["known_samples"], 2)
            self.assertEqual(result["top1"], 0)
            self.assertEqual(result["supported_signs"], [])
            self.assertFalse(result["app_enabled"])
            self.assertTrue(result["all_test_samples_retained"])
        with patch("ml.experiment.read_clip") as reader:
            self.assertEqual(experiment.final_score(output), report)
            reader.assert_not_called()
        record = next((output / "final-predictions").glob("*.json"))
        data = json.loads(record.read_text())
        data["logits"][0] += 1
        record.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "prediction changed"):
            experiment.final_score(output)
        print(f"Protocol fixture results (not sign accuracy): {output}")


if __name__ == "__main__":
    unittest.main()
