import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import cv2
import numpy as np
from fastapi.testclient import TestClient
from backend.app import app
from backend.features import DIM, HAND, STEPS, index_handshape, matches_index, reflect
from backend.model import (
    CONTRAST,
    ROOT,
    classify,
    distances,
    finger_geometry,
    limit_hand_scale,
    load,
    ranked,
    read_bundle,
)
from scripts.pipeline import add_rejection_examples, first_event


class AppChecks(unittest.TestCase):
    def test_upright_shhh_needs_same_centered_hand_and_separated_tip(self):
        frames = np.zeros((4, DIM), dtype=np.float32)
        frames[:, :3] = [2, 0.2, 0.5]
        points = frames[:, 3:HAND].reshape(4, 21, 2)
        points[:, 5:9, 1] = [-0.9, -1.2, -1.5, -1.8]
        points[:, 12::4, 1] = -0.7
        limits = [0.96, 0.65, 0.45]
        self.assertFalse(matches_index(frames, limits))
        self.assertTrue(matches_index(frames, limits, upright=True))
        self.assertTrue(matches_index(reflect(frames), limits, upright=True))
        frames[:2, 1] = 0.55
        frames[2] = reflect(frames[2])
        self.assertFalse(matches_index(frames, limits, upright=True))
        frames[2] = reflect(frames[2])
        points[-1, 20, 1] = -1.6
        self.assertFalse(matches_index(frames, limits, upright=True))
        self.assertFalse(matches_index(np.zeros_like(frames), limits, upright=True))

    def test_sustained_drink_requires_two_agreeing_recent_rankings(self):
        frames = np.zeros((6, DIM))
        frames[:, :3] = [2, 0.3, 0.4]
        meta = {"threshold": 0.2, "margin": 0.025, "index_minimum": [0.9, 0.5, 0.4]}
        model = (meta, frames[None], None)
        close = ("drink", 0.09, 0.01)
        clear = ("drink", 0.09, 0.04)
        for second, expected in [
            (clear, "drink"),
            (close, None),
            (("book", 0.09, 0.04), None),
            ((None, 0.09, 0.04), None),
            (("drink", 0.21, 0.04), None),
        ]:
            with patch(
                "backend.model.ranked", side_effect=[close, clear, second]
            ) as scorer:
                self.assertEqual(classify(frames, model)["label"], expected)
                self.assertEqual(len(scorer.call_args.args[0]), 4)
                self.assertTrue(scorer.call_args.kwargs["fingers"])
        with patch("backend.model.ranked", side_effect=[close, close]):
            self.assertIsNone(classify(frames, model)["label"])
        frames[-2:] = reflect(frames[-2:])
        with patch("backend.model.ranked", return_value=close) as scorer:
            self.assertIsNone(classify(frames, model)["label"])
            scorer.assert_called_once()

    def test_drink_retry_needs_curl_at_mouth_and_a_clear_second_lead(self):
        frames = np.zeros((4, DIM))
        frames[:, :3] = [2, 0.3, 0.4]
        points = frames[:, 3:HAND].reshape(4, 21, 2)
        points[:, 9, 1] = -1
        points[:, 12, 1] = -1.2
        meta = {"threshold": 0.2, "margin": 0.025, "index_minimum": [0.9, 0.5, 0.4]}
        model = (meta, frames[None], None)
        close = ("drink", 0.09, 0.01)
        for second, expected in [
            (("drink", 0.13, 0.04), "drink"),
            (("drink", 0.13, 0.02), None),
            (("drink", 0.21, 0.04), None),
            (("book", 0.13, 0.04), None),
            ((None, 0.13, 0.04), None),
        ]:
            with patch("backend.model.ranked", side_effect=[close, second]) as scorer:
                self.assertEqual(classify(reflect(frames), model)["label"], expected)
                self.assertTrue(scorer.call_args.kwargs["fingers"])
                self.assertEqual(len(scorer.call_args.args[0]), 4)
        with patch("backend.model.ranked", return_value=close) as scorer:
            self.assertIsNone(classify(frames[:3], model)["label"])
            scorer.assert_called_once()
        points[:, 20, 1] = -1.2
        with patch("backend.model.ranked", return_value=close) as scorer:
            self.assertIsNone(classify(frames, model)["label"])
            scorer.assert_called_once()

    def test_open_hand_retry_requires_sustained_centered_evidence(self):
        frames = np.zeros((4, DIM))
        frames[:, :3] = [2, 0.3, 0.45]
        points = frames[:, 3:HAND].reshape(4, 21, 2)
        points[:, [8, 12, 16], 1] = -1.6
        meta = {
            "threshold": 0.5,
            "margin": {"book": 0.01, "drink": 0.025},
            "index_minimum": [0.9, 0.5, 0.4],
        }
        model = (meta, frames[None], None)
        close = ("drink", 0.09, 0.015)
        ambiguous = ("book", 0.09, 0.005)
        second = ("book", 0.13, 0.02)
        with patch(
            "backend.model.ranked", side_effect=[close, ambiguous, second]
        ) as scorer:
            self.assertEqual(classify(frames, model)["label"], "book")
            self.assertTrue(scorer.call_args.kwargs["fingers"])
            self.assertEqual(len(scorer.call_args.args[0]), 3)
        with patch(
            "backend.model.ranked", return_value=("drink", 0.09, 0.04)
        ) as scorer:
            self.assertEqual(classify(frames, model)["label"], "drink")
            scorer.assert_called_once()
        points[-1, 16, 1] = 0
        with patch("backend.model.ranked", side_effect=[close, ambiguous]):
            self.assertIsNone(classify(frames, model)["label"])
        points[-1, 16, 1] = -1.6
        frames[:, 1] = 0.8
        with patch("backend.model.ranked", side_effect=[ambiguous, ambiguous]):
            self.assertIsNone(classify(frames, model)["label"])

    def test_hand_scale_preserves_wrist_face_and_original_landmarks(self):
        frames = np.zeros((3, DIM), dtype=np.float32)
        frames[:, :3] = [2, 0.2, 0.3]
        frames[:, 3 + 12 * 2 + 1] = -3
        frames[:, -5] = 0.1
        expected = frames.copy()
        expected[:, 3 + 12 * 2 + 1] = -2
        np.testing.assert_allclose(limit_hand_scale(frames), expected)
        np.testing.assert_allclose(limit_hand_scale(reflect(frames)), reflect(expected))
        np.testing.assert_allclose(limit_hand_scale(expected), expected)
        self.assertEqual(frames[0, 3 + 12 * 2 + 1], -3)

    def test_book_retry_needs_repeated_open_hand_and_strong_match(self):
        frames = np.zeros((3, DIM))
        frames[:, :3] = [2, 0.2, 0.6]
        points = frames[:, 3:HAND].reshape(3, 21, 2)
        points[:, [8, 12, 16], 1] = -2.5
        meta = {"threshold": 0.5, "margin": 0.01, "index_minimum": [0.9, 0.5, 0.4]}
        model = (meta, frames[None], None)
        early = ("book", 0.12, 0.08)
        for second, expected in [
            (("book", 0.09, 0.03), "book"),
            (("book", 0.11, 0.03), None),
            (("book", 0.09, 0.005), None),
            (("drink", 0.09, 0.03), None),
            ((None, 0.09, 0.03), None),
        ]:
            with patch("backend.model.ranked", side_effect=[early, second]):
                self.assertEqual(classify(frames, model)["label"], expected)
        with patch("backend.model.ranked", return_value=(None, 0.1, 0.1)) as scorer:
            self.assertIsNone(classify(frames, model)["label"])
            scorer.assert_called_once()
        frames[1] = reflect(frames[1])
        frames[2, 3:HAND] = 0
        with patch("backend.model.ranked", return_value=early) as scorer:
            self.assertIsNone(classify(frames, model)["label"])
            scorer.assert_called_once()

    def test_reject_repeated_airplane_shapes_and_stale_drink(self):
        frames = np.zeros((4, DIM))
        frames[:, :3] = [2, 0.3, 0.4]
        points = frames[:, 3:HAND].reshape(4, 21, 2)
        points[:, [8, 20], 1] = -1.5
        points[:, [9, 13], 1] = -1
        meta = {"threshold": 0.5, "margin": 0.01, "index_minimum": [0.9, 0.5, 0.4]}
        model = (meta, frames[None], None)
        with patch("backend.model.ranked", return_value=("drink", 0.08, 0.05)):
            self.assertIsNone(classify(frames, model)["label"])
            points[:, 20, 1] = 0
            self.assertEqual(classify(frames, model)["label"], "drink")
            frames[-2:, 2] = -0.3
            self.assertIsNone(classify(frames, model)["label"])
        frames[:, :3] = [2, -0.6, 0.4]
        with patch("backend.model.ranked", return_value=("shhh", 0.08, 0.05)):
            self.assertEqual(classify(frames, model)["label"], "shhh")
            points[-2:, 20, 1] = -1.5
            self.assertIsNone(classify(reflect(frames), model)["label"])

    def test_finger_geometry_and_mirrored_distance(self):
        sample = np.zeros((STEPS, DIM), dtype=np.float32)
        sample[:, 0] = 2
        hand = sample[:, 3:HAND].reshape(-1, 21, 2)
        hand[:, 5] = [0, 0.4]
        hand[:, 8] = [0, 1.4]
        hand[:, 12] = [0.3, 1.4]
        reach, spread = finger_geometry(sample)
        np.testing.assert_allclose(reach[:, 0, 1], 1.0)
        np.testing.assert_allclose(spread[:, 0, 1], 0.3)
        self.assertFalse(reach[:, 1].any())
        alternate = sample.copy()
        alternate[:, 3 + 8 * 2 + 1] = 0.5
        examples = np.stack([sample, alternate])
        cost = distances(sample, examples, fingers=True)
        self.assertEqual(cost[0], 0)
        self.assertGreater(cost[1], distances(sample, examples)[1])
        np.testing.assert_allclose(
            distances(reflect(sample), examples, fingers=True), cost
        )

    def test_second_check_only_confirms_the_same_ambiguous_shhh(self):
        frames = np.zeros((4, DIM))
        frames[:, 0] = 2
        meta = {"threshold": 0.14, "margin": 0.025, "index_minimum": [0.9, 0.5, 0.4]}
        model = (meta, None, None)
        close = ("shhh", 0.07, 0.015)
        for second, expected in [
            (("shhh", 0.10, 0.04), "shhh"),
            (("shhh", 0.16, 0.04), None),  # outside the original radius
            (("shhh", 0.08, 0.02), None),  # still ambiguous
            (("book", 0.08, 0.04), None),
            ((None, 0.08, 0.04), None),  # veto
        ]:
            with patch("backend.model.ranked", side_effect=[close, second]) as scorer:
                self.assertEqual(classify(frames, model)["label"], expected)
                self.assertTrue(scorer.call_args.kwargs["fingers"])
        for label, gap in [
            (None, 0.01),
            ("book", 0.01),
            ("drink", 0.01),
            ("shhh", 0.03),
        ]:
            with patch(
                "backend.model.ranked", return_value=(label, 0.08, gap)
            ) as scorer:
                classify(frames, model)
                scorer.assert_called_once()

    def test_short_prefix_requires_a_close_match_and_normal_margin(self):
        frames = np.zeros((4, DIM))
        frames[:, 0] = 2
        model = ({"threshold": 0.5, "margin": 0.025}, None, None)
        with patch("backend.model.ranked", return_value=("book", 0.11, 0.09)):
            self.assertIsNone(classify(frames[:3], model)["label"])
            self.assertEqual(classify(frames, model)["label"], "book")
        with patch("backend.model.ranked", return_value=("book", 0.09, 0.01)):
            self.assertIsNone(classify(frames[:3], model)["label"])
        with patch("backend.model.ranked", return_value=("book", 0.09, 0.03)):
            self.assertEqual(classify(frames[:3], model)["label"], "book")

    def test_drink_requires_repeated_near_face_wrist_on_the_same_hand(self):
        frames = np.zeros((6, DIM))
        frames[:, 0] = 2
        frames[:, -4] = -0.6
        frames[:, 2] = [-0.2, -0.3, -0.8, -0.9, 0.5, -0.3]
        frames[-2, HAND] = 2
        frames[-2, HAND + 2] = -0.3
        model = ({"threshold": 0.5, "margin": 0.025}, None, None)
        with patch("backend.model.ranked", return_value=("drink", 0.09, 0.03)):
            self.assertIsNone(classify(frames, model)["label"])
            frames[-2, 2] = -0.2
            self.assertEqual(classify(frames, model)["label"], "drink")
            self.assertEqual(classify(reflect(frames), model)["label"], "drink")

    def test_drink_needs_one_centered_observation_of_the_repeated_wrist(self):
        frames = np.zeros((4, DIM))
        frames[:, :3] = [2, 0.65, 0.25]
        frames[-1, HAND : HAND + 3] = [2, 0.1, 0.25]
        model = ({"threshold": 0.5, "margin": 0.025}, None, None)
        with patch("backend.model.ranked", return_value=("drink", 0.09, 0.03)):
            self.assertIsNone(classify(frames, model)["label"])
            frames[-2, 1] = 0.45
            self.assertEqual(classify(frames, model)["label"], "drink")
            self.assertEqual(classify(reflect(frames), model)["label"], "drink")

    def test_tracker_warmup_reuses_and_closes_one_tracker(self):
        with (
            patch("backend.app.graph", None),
            patch("backend.app.Extractor") as extractor,
        ):
            from backend.app import get_tracker

            with TestClient(app):
                self.assertIs(get_tracker(), extractor.return_value)
            extractor.assert_called_once_with()
            extractor.return_value.frame.assert_not_called()
            extractor.return_value.close.assert_called_once_with()

    def test_shhh_requires_sustained_index_extension(self):
        frames = np.zeros((STEPS, DIM), dtype=np.float32)
        frames[:, 0] = 2
        points = frames[:, 3:HAND].reshape(STEPS, 21, 2)
        points[:, 5:9, 1] = [0.4, 0.7, 1.0, 1.3]
        limits = [0.96, 0.6, 0.4]
        np.testing.assert_allclose(
            index_handshape(frames), index_handshape(reflect(frames))
        )
        examples = np.stack([frames.copy()])
        labels = np.array(["shhh"])
        self.assertEqual(
            ranked(frames, examples, labels, index_minimum=limits)[0], "shhh"
        )
        # Only one recent frame still has a straight index finger.
        points[-3:, 8, 1] = 0.45
        self.assertIsNone(ranked(frames, examples, labels, index_minimum=limits)[0])
        self.assertEqual(ranked(frames, examples, labels)[0], "shhh")
        self.assertEqual(
            ranked(frames, examples, np.array(["drink"]), index_minimum=limits)[0],
            "drink",
        )

    def test_resting_hand_cannot_supply_the_shhh_handshape(self):
        frames = np.zeros((4, DIM), dtype=np.float32)
        frames[:, 0] = frames[:, HAND] = 2
        frames[:, HAND + 2] = 1.2
        far_hand = frames[:, HAND + 3 : 2 * HAND].reshape(4, 21, 2)
        far_hand[:, 5:9, 1] = [0.4, 0.7, 1.0, 1.3]
        self.assertTrue(np.all(index_handshape(frames) == 0))

    def test_background_can_only_veto_a_native_match(self):
        frames = np.zeros((STEPS, DIM), dtype=np.float32)
        frames[:, 0] = 2
        examples = np.stack([frames, frames, frames])
        ids = np.array(["hello", "thank-you", CONTRAST])
        # A moderately close background example must not reduce the native gap.
        with patch(
            "backend.model.distances", return_value=np.array([0.20, 0.65, 0.16])
        ):
            label, _, gap = ranked(frames, examples, ids, veto_ratio=0.5)
            self.assertEqual(label, "hello")
            self.assertAlmostEqual(gap, 0.45)
            self.assertIsNone(ranked(frames, examples, ids, veto_ratio=1)[0])

    def test_rejection_templates_require_training_clips(self):
        for split in ("test", "validation"):
            with self.assertRaisesRegex(ValueError, "training clips"):
                add_rejection_examples(None, None, [{"split": split, "label": "drink"}])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.env = patch.dict(os.environ, {"GESTURE_DATA_DIR": self.temp.name})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client = TestClient(app)

    def test_language_catalogs(self):
        langs = self.client.get("/api/languages").json()
        self.assertEqual({x["id"] for x in langs}, {"asl", "isl"})
        for lang in langs:
            entries = self.client.get(f"/api/{lang['id']}/vocabulary").json()
            self.assertTrue(set(lang["supported"]) <= {x["id"] for x in entries})

    def test_missing_model_fails_closed(self):
        with patch(
            "backend.app.load", return_value=(None, "Missing models/isl/model.gv")
        ):
            state = self.client.get("/api/isl/model").json()
            self.assertFalse(state["ready"])
            self.assertEqual(state["supported"], [])
            answer = self.client.post(
                "/api/isl/predict", json={"frames": [[0] * DIM] * 5}
            )
            self.assertEqual(answer.status_code, 503)
            self.assertIn("isl/model.gv", answer.json()["detail"])

    def test_corrupt_bundle(self):
        original = ROOT / "models/asl/model.gv"
        with zipfile.ZipFile(original) as z:
            files = {k: z.read(k) for k in z.namelist()}
        files["labels.json"] = b'["corrupted-label"]'
        dest = Path(self.temp.name) / "bad.gv"
        with zipfile.ZipFile(dest, "w") as z:
            for k, v in files.items():
                z.writestr(k, v)
        with self.assertRaises(ValueError):
            read_bundle(dest, "asl")
        with self.assertRaises(ValueError):
            read_bundle(original, "isl")

    def test_idle_and_bad_frames(self):
        for lang in ("asl", "isl"):
            if load(lang)[0]:
                result = self.client.post(
                    f"/api/{lang}/predict", json={"frames": [[0] * DIM] * 10}
                )
                self.assertEqual(result.status_code, 200)
                self.assertIsNone(result.json()["label"])
                version = self.client.get(f"/api/{lang}/model").json()["model_id"]
                self.assertRegex(version, r"^[0-9a-f]{64}$")
                self.assertEqual(result.json()["model_id"], version)
        self.assertEqual(
            self.client.post("/api/asl/frame", content=b"invalid").status_code, 422
        )
        self.assertEqual(
            self.client.post(
                "/api/asl/predict", json={"frames": [[0] * DIM] * 37}
            ).status_code,
            422,
        )

    def test_dark_no_signer(self):
        _, jpeg = cv2.imencode(".jpg", np.zeros((160, 240, 3), np.uint8))
        res = self.client.post("/api/asl/frame", content=jpeg.tobytes())
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json()["low_light"])
        self.assertFalse(res.json()["signer"])
        self.assertEqual(res.json()["hands"], 0)

    def test_tracker_backpressure(self):
        from backend.app import slot

        with slot:
            self.assertEqual(
                self.client.post("/api/asl/frame", content=b"busy").status_code, 429
            )

    def test_personal_verification_scoping_and_crud(self):
        def example(shift):
            f = np.zeros((9, DIM))
            f[:, 0] = 2
            f[:, 1] = np.linspace(0.3, 0.6, 9) + shift
            return f.tolist()

        body = {
            "phrase": "Water please",
            "hindi": "पानी",
            "examples": [example(0.01), example(0.02), example(0.03)],
            "test": example(0.04),
        }
        self.assertTrue(
            self.client.post("/api/isl/gestures", json=body).json()["verified"]
        )
        self.assertEqual(self.client.get("/api/isl/gestures").json(), [])
        duplicate = {**body, "test": body["examples"][0], "activate": True}
        self.assertEqual(
            self.client.post("/api/isl/gestures", json=duplicate).status_code, 422
        )
        key = self.client.post(
            "/api/isl/gestures", json={**body, "activate": True}
        ).json()["id"]
        payload = {"mode": "personal", "frames": example(0.05)}
        self.assertEqual(
            self.client.post("/api/isl/predict", json=payload).json()["label"], key
        )
        self.assertIsNone(
            self.client.post("/api/asl/predict", json=payload).json()["label"]
        )
        self.assertEqual(
            self.client.put(
                "/api/asl/gestures/" + key, json={"phrase": "X"}
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.put(
                "/api/isl/gestures/" + key, json={"phrase": "Hello"}
            ).status_code,
            200,
        )
        self.assertEqual(
            self.client.delete("/api/isl/gestures/" + key).status_code, 200
        )
        self.assertEqual(self.client.get("/api/isl/gestures").json(), [])

    def test_concurrent_similar_shortcuts_preserve_existing_matches(self):
        def recording(offset):
            frames = np.zeros((12, DIM))
            frames[:, 0] = 2
            frames[:, 1] = np.linspace(0.3, 0.6, 12) + offset
            return frames.tolist()

        def gesture(name, offset):
            return {
                "phrase": name,
                "activate": True,
                "examples": [recording(offset + d) for d in (0, 0.01, 0.02)],
                "test": recording(offset + 0.03),
            }

        barrier = Barrier(2)

        def post(body):
            barrier.wait(timeout=5)
            return self.client.post("/api/isl/gestures", json=body)

        near = [gesture("Water", 0), gesture("Tea", 0.015)]
        with ThreadPoolExecutor(2) as pool:
            answers = list(pool.map(post, near))
        self.assertEqual(sorted(r.status_code for r in answers), [200, 409])
        winner = next(i for i, r in enumerate(answers) if r.status_code == 200)
        original = answers[winner].json()["id"]
        duplicate = near[1 - winner]
        self.assertIn(near[winner]["phrase"], answers[1 - winner].json()["detail"])
        preview = self.client.post(
            "/api/isl/gestures", json={**duplicate, "activate": False}
        )
        self.assertEqual(preview.status_code, 409)
        self.assertEqual(len(self.client.get("/api/isl/gestures").json()), 1)
        self.assertEqual(
            self.client.post("/api/asl/gestures", json=duplicate).status_code, 200
        )

        distinct = gesture("Finish", 1.3)
        other = self.client.post("/api/isl/gestures", json=distinct).json()["id"]
        for body, expected in [(near[winner], original), (distinct, other)]:
            live = self.client.post(
                "/api/isl/predict", json={"frames": body["test"], "mode": "personal"}
            )
            self.assertEqual(live.json()["label"], expected)

    def test_mirroring_and_confirmation(self):
        f = np.arange(3 * DIM).reshape(3, DIM)
        np.testing.assert_array_equal(reflect(reflect(f)), f)
        trace = [("yes", 0.1, 0.1), (None, 99, 0), ("yes", 0.1, 0.1), ("yes", 0.1, 0.1)]
        self.assertEqual(first_event(trace, 0.2, 0.05, 2), ("yes", 3))

    def test_local_origin(self):
        res = self.client.post(
            "/api/asl/frame",
            content=b"",
            headers={"origin": "https://elsewhere.example"},
        )
        self.assertEqual(res.status_code, 403)
