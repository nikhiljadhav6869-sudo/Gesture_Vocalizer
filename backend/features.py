"""Shared video preprocessing for training, evaluation, and the live camera."""

import cv2
import numpy as np

FPS = 8
STEPS = 12
# Each hand contributes presence, shoulder-relative wrist XY and 21 palm-relative XY.
HAND = 45
DIM = HAND * 2 + 5
SCHEMA = "holistic-xy-shoulder-palm-face-v1"
SIGNING_HEIGHT = 1.55
CONFIG = {
    "schema": SCHEMA,
    "dimensions": DIM,
    "sample_hz": FPS,
    "resample_steps": STEPS,
    "holistic_complexity": 1,
    "mirrored_input": False,
    "window_seconds": 2.2,
}


def pack(left, right, pose, face):
    """Arrays use MediaPipe anatomical left/right order and normalized image XY."""
    out = np.zeros(DIM, dtype=np.float32)
    if pose is None or not np.isfinite(pose[[0, 11, 12], :2]).all():
        return out
    center = pose[[11, 12], :2].mean(axis=0)
    width = max(float(np.linalg.norm(pose[11, :2] - pose[12, :2])), 0.08)
    for i, hand in enumerate((left, right)):
        if hand is None or not np.isfinite(hand[:, :2]).all():
            continue
        xy = hand[:, :2]
        size = max(float(np.linalg.norm(xy[9] - xy[0])), 0.018)
        base = HAND * i
        out[base] = 2
        out[base + 1 : base + 3] = np.clip((xy[0] - center) / width, -3, 3)
        out[base + 3 : base + HAND] = np.clip((xy - xy[0]) / size, -3, 3).ravel()
    out[-5:-3] = np.clip((pose[0, :2] - center) / width, -3, 3)
    if face is not None:
        for i, (a, b) in enumerate(((13, 14), (159, 145), (386, 374))):
            value = np.linalg.norm(face[a, :2] - face[b, :2]) / width
            out[-3 + i] = np.clip(value, 0, 1) if np.isfinite(value) else 0
    return out


def reflect(frames):
    result = frames.copy()
    for dest, src in ((0, HAND), (HAND, 0)):
        block = frames[..., src : src + HAND].copy()
        block[..., 1] *= -1
        block[..., 3::2] *= -1
        result[..., dest : dest + HAND] = block
    result[..., -5] *= -1
    result[..., [-2, -1]] = result[..., [-1, -2]]
    return result


def signing_space(frames):
    """Ignore hands lowered to the hips for the standard upper-body vocabulary."""
    result = np.asarray(frames, dtype=np.float32).copy()
    for base in (0, HAND):
        block = result[..., base : base + HAND]
        block[block[..., 2] > SIGNING_HEIGHT] = 0
    return result


def _index_measurements(frames):
    """Measure the visible hand closest to the nose in each active frame."""
    arr = np.asarray(frames, dtype=np.float32)
    hands = arr[:, : 2 * HAND].reshape(-1, 2, HAND)
    visible = hands[:, :, 0] > 0
    # The Shhh hand is near the face. A second resting hand may also be visible.
    offset = hands[:, :, 1:3] - arr[:, None, -5:-3]
    wrist_to_nose = np.linalg.norm(offset, axis=-1)
    closest = np.where(visible, wrist_to_nose, np.inf).argmin(axis=1)
    points = hands[np.arange(len(arr)), closest, 3:].reshape(-1, 21, 2)
    fingers = points[:, 5:].reshape(-1, 4, 4, 2)
    reach = np.linalg.norm(fingers[:, :, -1], axis=-1) - np.linalg.norm(
        fingers[:, :, 0], axis=-1
    )
    index = fingers[:, 0]
    chord = np.linalg.norm(index[:, -1] - index[:, 0], axis=-1)
    arc = np.linalg.norm(np.diff(index, axis=1), axis=-1).sum(axis=1)
    result = np.column_stack(
        (
            chord / np.maximum(arc, 1e-6),
            reach[:, 0],
            reach[:, 0] - np.median(reach[:, 1:], axis=1),
        )
    )
    valid = visible.any(axis=1)
    return (
        result[valid],
        closest[valid],
        fingers[valid],
        offset[np.arange(len(arr)), closest][valid],
    )


def index_handshape(frames):
    """Index straightness, reach, and extension relative to the other fingers."""
    return _index_measurements(frames)[0]


def matches_index(frames, minimum, *, upright=False):
    """Require repeated evidence for Shhh, including a centered upright variant."""
    shape, side, fingers, offset = _index_measurements(frames)
    if np.count_nonzero((shape >= minimum).all(axis=1)) >= 2:
        return True
    if not upright:
        return False

    # In a frontal view, curled fingertips can project far from the wrist
    # while remaining well below the extended index. Image Y increases down.
    index = fingers[:, 0]
    direction = index[:, 0] - index[:, -1]
    separation = fingers[:, 1:, -1, 1].min(axis=1) - index[:, -1, 1]
    raised = (
        (shape[:, :2] >= minimum[:2]).all(axis=1)
        & (offset[:, 1] > 0)
        & (np.abs(offset[:, 0]) <= 1 / 3)
        & (np.linalg.norm(offset, axis=1) <= 0.85)
        & (direction[:, 1] >= np.abs(direction[:, 0]))
        & (separation >= minimum[2])
    )
    return any(np.count_nonzero(raised & (side == hand)) >= 2 for hand in (0, 1))


def sequence(frames):
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != DIM or not np.isfinite(arr).all():
        raise ValueError("Invalid landmark sequence")
    valid = np.flatnonzero((arr[:, 0] > 0) | (arr[:, HAND] > 0))
    if len(valid) < 3:
        return None
    arr = arr[valid[0] : valid[-1] + 1]
    pos = np.linspace(0, len(arr) - 1, STEPS)
    lo = pos.astype(int)
    frac = (pos - lo).astype(np.float32)[:, None]
    return arr[lo] * (1 - frac) + arr[np.minimum(lo + 1, len(arr) - 1)] * frac


class Extractor:
    def __init__(self):
        import mediapipe as mp

        # Independent frames prevent tracking history leaking between camera sessions.
        self.graph = mp.solutions.holistic.Holistic(
            static_image_mode=True,
            model_complexity=1,
            enable_segmentation=False,
            refine_face_landmarks=False,
            min_detection_confidence=0.5,
        )

    def close(self):
        self.graph.close()

    def frame(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        low_light = float(rgb.mean()) < 34
        result = self.graph.process(rgb)

        def coords(group):
            return (
                None
                if group is None
                else np.asarray([(p.x, p.y) for p in group.landmark], np.float32)
            )

        pose = coords(result.pose_landmarks)
        framed = pose is not None and all(
            result.pose_landmarks.landmark[i].visibility > 0.45
            and np.all((pose[i] >= 0) & (pose[i] <= 1))
            for i in (0, 11, 12)
        )
        vec = pack(
            coords(result.left_hand_landmarks),
            coords(result.right_hand_landmarks),
            pose if framed and not low_light else None,
            coords(result.face_landmarks),
        )
        return vec, {
            "signer": pose is not None,
            "framed": bool(framed),
            "low_light": low_light,
            "hands": int(vec[0] > 0) + int(vec[HAND] > 0),
        }


def read_clip(path, extractor):
    cap = cv2.VideoCapture(str(path))
    frames = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        cap.release()
        raise ValueError(f"Cannot decode video {path}")
    index, next_sample = 0, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index / fps + 0.00001 >= next_sample:
                height, width = frame.shape[:2]
                if width > 640:
                    frame = cv2.resize(
                        frame,
                        (640, round(height * 640 / width)),
                        interpolation=cv2.INTER_AREA,
                    )
                frames.append(extractor.frame(frame)[0])
                next_sample += 1 / FPS
            index += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"Empty video {path}")
    return np.stack(frames)
