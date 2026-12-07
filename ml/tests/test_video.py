"""Playback-timeline safety checks; numerical fixtures, not sign evidence."""

from fractions import Fraction
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from ml.landmarks import DIM, sample_video


def video(timestamps, duration=1000, corrupt=False):
    stream = SimpleNamespace(
        duration=duration,
        time_base=Fraction(1, 1000),
        average_rate=30,
        start_time=0,
        frames=999,
    )
    frames = [
        SimpleNamespace(
            pts=t,
            time_base=Fraction(1, 1000),
            duration=34,
            is_corrupt=corrupt,
            to_ndarray=lambda **_: np.zeros((2, 2, 3), np.uint8),
        )
        for t in timestamps
    ]
    return SimpleNamespace(
        streams=SimpleNamespace(video=[stream]), decode=lambda **_: iter(frames)
    )


class VideoTests(unittest.TestCase):
    def test_edit_list_count_and_timestamp_sampling(self):
        extractor = Mock()
        extractor.frame.return_value = np.zeros(DIM, np.float32)
        frames = sample_video(video(range(0, 1000, 34)), extractor, "fixture")
        self.assertEqual(len(frames), 16)
        # Encoded sample count is deliberately unrelated to presentation count.

    def test_incomplete_timeline_rejected(self):
        extractor = Mock()
        extractor.frame.return_value = np.zeros(DIM, np.float32)
        for stamps in (range(0, 500, 34), range(200, 1000, 34)):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                sample_video(video(stamps), extractor, "fixture")

    def test_corruption_and_reordered_time_rejected(self):
        extractor = Mock()
        extractor.frame.return_value = np.zeros(DIM, np.float32)
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            sample_video(video([0], corrupt=True), extractor, "fixture")
        with self.assertRaisesRegex(ValueError, "timestamps"):
            sample_video(video([0, 34, 20]), extractor, "fixture")

    def test_decoder_error_is_not_converted_to_partial_features(self):
        def fail(**_):
            raise OSError("Broken packet")

        container = video([0])
        container.decode = fail
        with self.assertRaisesRegex(OSError, "Broken packet"):
            sample_video(container, Mock(), "fixture")


if __name__ == "__main__":
    unittest.main()
