"""Data safety and normalization tests; no recognition-accuracy evidence."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ml.data import UNKNOWN, audit, lock, locked_data, read_manifest, sha256
from ml.landmarks import DIM, POINTS, augment, normalize, window

ROOT = Path(__file__).resolve().parents[1]


def fixture_directory():
    root = ROOT / ".local/ml-checks"
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="fixture-", dir=root))


def fixture_manifest(folder):
    """Intentionally fake bytes for contract tests, never a dataset or sign evidence."""
    doc = {
        "evidence_kind": "software_fixture",
        "version": 1,
        "purpose": "research",
        "identity_audit_complete": True,
        "identity_evidence": "SOFTWARE FIXTURE ONLY: fabricated identities for validation tests",
        "sources": {
            "fixture": {
                "url": "https://example.invalid/software-fixture",
                "license": "TEST ONLY",
                "license_evidence": "SOFTWARE FIXTURE ONLY",
                "license_reviewed": True,
                "training_allowed": True,
                "commercial_allowed": False,
            }
        },
        "samples": [],
    }
    for language in ("isl", "asl"):
        for split in ("train", "validation", "test"):
            for label in (UNKNOWN, "fixture_a", "fixture_b"):
                identity = f"{language}-{split}-{label}"
                video = folder / f"{identity}.fixture"
                video.write_text(f"{folder.name}/{identity}", encoding="utf-8")
                doc["samples"].append(
                    {
                        "id": identity,
                        "language": language,
                        "split": split,
                        "label": label,
                        "signer": f"fixture-{language}-{split}",
                        "signer_verified": True,
                        "recording_group": f"fixture-group-{language}-{split}",
                        "video": video.name,
                        "sha256": sha256(video),
                        "source": "fixture",
                        "never_used_for_development": True,
                    }
                )
    path = folder / "manifest.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path, doc


class SequenceDataChecks(unittest.TestCase):
    def test_splitter_preserves_all_rows_and_assigns_whole_people(self):
        from ml.data import split_inventory

        folder = fixture_directory()
        inventory, doc = fixture_manifest(folder)
        exposed = doc["samples"][0]["signer"]
        for row in doc["samples"]:
            row.pop("split")
            if row["signer"] == exposed:
                row["never_used_for_development"] = False
        inventory.write_text(json.dumps(doc), encoding="utf-8")
        output = folder / "split-manifest.json"
        split_inventory(inventory, output)
        saved = read_manifest(output)
        self.assertEqual(len(saved["samples"]), len(doc["samples"]))
        self.assertEqual(
            {r["id"] for r in saved["samples"]}, {r["id"] for r in doc["samples"]}
        )
        self.assertFalse(
            any(
                r["signer"] == exposed and r["split"] == "test"
                for r in saved["samples"]
            )
        )
        for signer in {r["signer"] for r in saved["samples"]}:
            self.assertEqual(
                len({r["split"] for r in saved["samples"] if r["signer"] == signer}), 1
            )
        with self.assertRaisesRegex(ValueError, "existing test assignments"):
            split_inventory(output, folder / "resplit.json")

    def test_normalization_position_scale_and_aspect(self):
        points = np.zeros((POINTS, 3), np.float32)
        points[11] = [0.3, 0.3, 1]
        points[12] = [0.7, 0.3, 1]
        points[33] = [0.4, 0.2, 1]
        expected = normalize(points, 1.5)
        shifted = points.copy()
        shifted[:, :2] = shifted[:, :2] * 0.7 + 0.1
        np.testing.assert_allclose(normalize(shifted, 1.5), expected, atol=1e-6)
        wider_image = points.copy()
        wider_image[:, 0] /= 2
        np.testing.assert_allclose(normalize(wider_image, 3), expected, atol=1e-6)
        self.assertTrue(np.all(expected.reshape(-1, 3)[0] == 0))

    def test_augmentation_preserves_missing_and_window_length(self):
        frames = np.zeros((10, DIM), np.float32)
        frames[:, :3] = [0.3, 0.2, 1]
        transformed = augment(frames, np.random.default_rng(7))
        self.assertTrue(np.all(transformed[:, 3:] == 0))
        data, length = window(transformed)
        self.assertEqual(length, len(transformed))
        self.assertTrue(np.all(data[length:] == 0))
        self.assertEqual(window(np.tile(frames, (9, 1)))[1], 64)

    def test_manifest_rejects_signer_and_recording_leaks(self):
        folder = fixture_directory()
        path, original = fixture_manifest(folder)
        for field in ("signer", "recording_group"):
            doc = copy.deepcopy(original)
            doc["samples"][3][field] = doc["samples"][0][field]
            path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "across splits"):
                read_manifest(path)

    def test_license_identity_and_fresh_test_gates(self):
        folder = fixture_directory()
        path, original = fixture_manifest(folder)
        for mutation, message in (
            (lambda d: d.update(purpose="commercial"), "Commercial"),
            (lambda d: d["sources"]["fixture"].update(license_reviewed=False), "terms"),
            (
                lambda d: d["samples"][0].update(signer_verified=False),
                "Unverified signer",
            ),
            (
                lambda d: d["samples"][6].update(never_used_for_development=False),
                "fresh",
            ),
            (lambda d: d.update(identity_audit_complete=False), "identity audit"),
        ):
            doc = copy.deepcopy(original)
            mutation(doc)
            path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                read_manifest(path)

    def test_lock_detects_manifest_source_and_policy_changes(self):
        folder = fixture_directory()
        path, doc = fixture_manifest(folder)
        lock_path = folder / "lock.json"
        lock(path, lock_path)
        locked_data(lock_path)
        with self.assertRaises(FileExistsError):
            lock(path, lock_path)
        path.write_text(json.dumps(doc) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest was changed"):
            locked_data(lock_path)
        path.write_text(json.dumps(doc), encoding="utf-8")
        video = folder / doc["samples"][0]["video"]
        video.write_text("changed fixture", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            locked_data(lock_path)
        saved = json.loads(lock_path.read_text())
        saved["policy"]["pass_top1"] = 0.5
        lock_path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "policy"):
            locked_data(lock_path)

    def test_duplicate_content_and_missing_classes_fail(self):
        folder = fixture_directory()
        path, original = fixture_manifest(folder)
        doc = copy.deepcopy(original)
        doc["samples"][1]["sha256"] = doc["samples"][0]["sha256"]
        path.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_manifest(path)
        doc = copy.deepcopy(original)
        doc["samples"].pop()
        path.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Every label"):
            read_manifest(path)

    def test_prepare_never_extracts_test_and_keeps_failed_detections(self):
        from ml.data import load_frames, prepare

        folder = fixture_directory()
        path, doc = fixture_manifest(folder)
        locked = folder / "lock.json"
        lock(path, locked)
        with (
            patch("ml.data.Extractor"),
            patch(
                "ml.data.read_clip", return_value=np.zeros((4, DIM), np.float32)
            ) as reader,
        ):
            result = prepare(locked, folder / "cache")
        self.assertEqual(result["prepared"], 12)
        self.assertFalse(
            any("-test-" in str(call.args[0]) for call in reader.call_args_list)
        )
        self.assertEqual(
            load_frames(folder / "cache", doc["samples"][0]).shape, (4, DIM)
        )
        with self.assertRaisesRegex(ValueError, "Final test access"):
            load_frames(folder / "cache", doc["samples"][6])
        self.assertEqual(audit(path)["status"], "DATA_CHECKS_PASSED")

    def test_parallel_preparation_is_disjoint_resumable_and_excludes_test(self):
        from concurrent.futures import ThreadPoolExecutor
        from ml.data import prepare, prepare_rows

        folder = fixture_directory()
        path, doc = fixture_manifest(folder)
        locked = folder / "lock.json"
        lock(path, locked)
        with (
            patch("concurrent.futures.ProcessPoolExecutor", ThreadPoolExecutor),
            patch("ml.data.Extractor"),
            patch(
                "ml.data.read_clip", return_value=np.zeros((4, DIM), np.float32)
            ) as reader,
        ):
            self.assertEqual(
                prepare(locked, folder / "cache", workers=4)["prepared"], 12
            )
            self.assertEqual(
                prepare(locked, folder / "cache", workers=4)["prepared"], 0
            )
        videos = [str(call.args[0]) for call in reader.call_args_list]
        self.assertEqual(len(videos), len(set(videos)))
        self.assertFalse(any("-test-" in video for video in videos))
        test = next(row for row in doc["samples"] if row["split"] == "test")
        with self.assertRaisesRegex(ValueError, "never enter"):
            prepare_rows(path, [test], folder / "cache")


if __name__ == "__main__":
    unittest.main()
