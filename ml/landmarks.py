"""Versioned, aspect-correct XY landmarks shared by preparation and inference."""

import cv2
import numpy as np

POINTS = 543
DIM = POINTS * 3
STEPS = 64
HZ = 16
SCHEMA = "holistic543-xy-visibility-shoulder-pts-v2"
CONFIG = {
    "schema": SCHEMA,
    "dimensions": DIM,
    "steps": STEPS,
    "sample_hz": HZ,
    "video_decoder": "PyAV 16.0.1, publisher edit lists respected, presentation timestamps",
    "order": ["pose:33", "left_hand:21", "right_hand:21", "face:468"],
    "channels": ["shoulder_relative_x", "shoulder_relative_y", "visibility"],
    "aspect_correction": "x *= image_width / image_height before normalization",
    "origin": "shoulder midpoint",
    "scale": "shoulder distance",
    "mirrored_input": False,
    "mediapipe_version": "0.10.21",
    "static_image_mode": True,
    "model_complexity": 1,
    "refine_face_landmarks": False,
    "min_detection_confidence": 0.5,
    "minimum_shoulder_width": 0.02,
    "minimum_shoulder_visibility": 0.5,
    "long_sequences": "resample entire sequence; no temporal cropping",
    "short_sequences": "zero pad; pass actual length separately",
}


def normalize(points, aspect):
    """Input [543,3] is normalized image x,y and visibility, not depth.

    MediaPipe hand/face presence uses 1; pose uses reported visibility.
    Missing landmarks stay zero. Different MediaPipe depth origins are not mixed.
    """
    arr = np.asarray(points, dtype=np.float32).copy()
    if arr.shape != (POINTS, 3) or not np.isfinite(arr).all():
        raise ValueError("Expected finite [543,3] landmarks")
    if (
        not np.isfinite(aspect)
        or aspect <= 0
        or np.any((arr[:, 2] < 0) | (arr[:, 2] > 1))
    ):
        raise ValueError("Invalid aspect or visibility")
    arr[:, 0] *= aspect
    width = float(np.linalg.norm(arr[11, :2] - arr[12, :2]))
    if min(arr[11, 2], arr[12, 2]) < 0.5 or width < 0.02:
        return np.zeros(DIM, np.float32)
    center = arr[[11, 12], :2].mean(axis=0)
    arr[:, :2] = (arr[:, :2] - center) / width
    arr[arr[:, 2] == 0] = 0
    return arr.ravel()


def validate_frames(frames):
    arr = np.asarray(frames, dtype=np.float32)
    if (
        arr.ndim != 2
        or arr.shape[1] != DIM
        or not len(arr)
        or not np.isfinite(arr).all()
    ):
        raise ValueError("Empty or invalid landmark sequence")
    visibility = arr.reshape(-1, POINTS, 3)[..., 2]
    if np.any((visibility < 0) | (visibility > 1)):
        raise ValueError("Invalid visibility")
    return arr


def resample(frames, count):
    arr = validate_frames(frames).reshape(-1, POINTS, 3)
    pos = np.linspace(0, len(arr) - 1, count)
    low = pos.astype(int)
    high = np.minimum(low + 1, len(arr) - 1)
    weight = (pos - low).astype(np.float32)[:, None, None]
    result = arr[low] * (1 - weight) + arr[high] * weight
    # Never interpolate a visible landmark towards a missing origin.
    both = (arr[low, :, 2] > 0) & ((arr[high, :, 2] > 0) | (weight[:, :, 0] == 0))
    result[~both] = 0
    return result.reshape(count, DIM)


def augment(frames, rng):
    """Training-only speed, small camera roll and observation noise. No mirroring."""
    arr = validate_frames(frames)
    count = max(2, round(len(arr) / rng.uniform(0.8, 1.25)))
    arr = resample(arr, count).reshape(-1, POINTS, 3)
    angle = rng.uniform(-8, 8) * np.pi / 180
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    arr[..., :2] = arr[..., :2] @ rotation.T
    arr[..., :2] += rng.normal(0, 0.005, arr[..., :2].shape)
    arr[arr[..., 2] == 0] = 0
    return arr.reshape(-1, DIM)


def window(frames):
    arr = validate_frames(frames)
    if len(arr) > STEPS:
        arr = resample(arr, STEPS)
    out = np.zeros((STEPS, DIM), np.float32)
    out[: len(arr)] = arr
    return out, len(arr)


class Extractor:
    def __init__(self):
        import mediapipe as mp

        if mp.__version__ != CONFIG["mediapipe_version"]:
            raise ValueError("MediaPipe version differs from the feature contract")
        self.graph = mp.solutions.holistic.Holistic(
            static_image_mode=True,
            model_complexity=1,
            refine_face_landmarks=False,
            enable_segmentation=False,
            min_detection_confidence=0.5,
        )

    def close(self):
        self.graph.close()

    def frame(self, bgr):
        height, width = bgr.shape[:2]
        result = self.graph.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        points = np.zeros((POINTS, 3), np.float32)
        for group, offset, count, pose in (
            (result.pose_landmarks, 0, 33, True),
            (result.left_hand_landmarks, 33, 21, False),
            (result.right_hand_landmarks, 54, 21, False),
            (result.face_landmarks, 75, 468, False),
        ):
            if group is not None:
                if len(group.landmark) != count:
                    raise ValueError("MediaPipe landmark count changed")
                points[offset : offset + count] = [
                    (p.x, p.y, p.visibility if pose else 1.0) for p in group.landmark
                ]
        return normalize(points, width / height)


def read_clip(path, extractor):
    import av

    if av.__version__ != "16.0.1":
        raise ValueError("Video decoder version differs from the feature contract")
    with av.open(str(path)) as container:
        return sample_video(container, extractor, path)


def sample_video(container, extractor, path):
    """Read the complete presentation timeline, including decoder buffer flush.

    MP4 sample counts can include frames excluded by publisher edit lists. They
    are not a count of displayed frames. Decoder failures are never swallowed.
    """
    if len(container.streams.video) != 1:
        raise ValueError(f"Expected one video stream: {path}")
    stream = container.streams.video[0]
    if not stream.duration or not stream.time_base or not stream.average_rate:
        raise ValueError(f"Missing playback timing metadata: {path}")
    fps = float(stream.average_rate)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid video rate: {path}")
    start = float((stream.start_time or 0) * stream.time_base)
    end = start + float(stream.duration * stream.time_base)
    tolerance = max(0.1, 2 / fps)
    frames, first, previous, last_end = [], None, None, None
    next_sample = 0.0
    for frame in container.decode(video=0):
        if frame.is_corrupt or frame.pts is None or frame.time_base is None:
            raise ValueError(f"Corrupt frame or missing timestamp: {path}")
        timestamp = float(frame.pts * frame.time_base)
        if not np.isfinite(timestamp) or (
            previous is not None and timestamp <= previous
        ):
            raise ValueError(f"Invalid or non-increasing timestamps: {path}")
        if first is None:
            first = timestamp
            if abs(first - start) > tolerance:
                raise ValueError(f"Incomplete video beginning: {path}")
        relative = timestamp - first
        if relative + 1e-5 >= next_sample:
            frames.append(extractor.frame(frame.to_ndarray(format="bgr24")))
            # Do not repeatedly sample adjacent frames to catch up after a gap.
            next_sample = (np.floor((relative + 1e-5) * HZ) + 1) / HZ
        last_end = timestamp + (
            float(frame.duration * frame.time_base) if frame.duration else 1 / fps
        )
        previous = timestamp
    if last_end is None or last_end < end - tolerance:
        raise ValueError(f"Incomplete video ending: {path}")
    return validate_frames(np.asarray(frames))
