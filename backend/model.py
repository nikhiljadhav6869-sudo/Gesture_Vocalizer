"""Language-scoped temporal nearest-example classifier and validated model bundles."""

from functools import lru_cache
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np
from .features import (
    CONFIG,
    DIM,
    HAND,
    STEPS,
    SIGNING_HEIGHT,
    matches_index,
    reflect,
    sequence,
    signing_space,
)

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = {"isl": "Indian Sign Language", "asl": "American Sign Language"}
NEGATIVES = {"__unknown__", "__idle__"}
CONTRAST = "__contrast__"
EARLY_DISTANCE = 0.10


def catalog(lang):
    path = ROOT / "models" / lang / "catalog.json"
    return json.loads(path.read_text(encoding="utf-8-sig"))


def finger_geometry(frames):
    """Return finger reach and adjacent fingertip spacing in palm units."""
    hands = frames[..., : 2 * HAND].reshape(*frames.shape[:-1], 2, HAND)
    points = hands[..., 3:].reshape(*hands.shape[:-1], 21, 2)
    tips = points[..., 4::4, :]
    bases = points[..., 1::4, :]
    reach = np.linalg.norm(tips - bases, axis=-1)
    spread = np.linalg.norm(np.diff(tips, axis=-2), axis=-1)
    return reach, spread


def distances(query, examples, *, fingers=False):
    geometry = finger_geometry(examples) if fingers else None

    def compare(candidate):
        delta = np.abs(examples - candidate)
        shape = (
            delta[:, :, 3:HAND].mean(axis=2)
            + delta[:, :, HAND + 3 : HAND * 2].mean(axis=2)
        ) / 2
        wrist = delta[:, :, [1, 2, HAND + 1, HAND + 2]].mean(axis=2)
        presence = delta[:, :, [0, HAND]].mean(axis=2)
        face = delta[:, :, -5:].mean(axis=2)
        motion = np.abs(
            np.diff(examples[:, :, [1, 2, HAND + 1, HAND + 2]], axis=1)
            - np.diff(candidate[:, [1, 2, HAND + 1, HAND + 2]], axis=0)
        ).mean(axis=(1, 2))
        score = (0.44 * shape + 0.29 * wrist + 0.24 * presence + 0.03 * face).mean(
            axis=1
        ) + 0.12 * motion
        if geometry is not None:
            for reference, observed in zip(geometry, finger_geometry(candidate)):
                score = score + 0.12 * np.abs(reference - observed).mean(axis=(1, 2, 3))
        return score

    return np.minimum(compare(query), compare(reflect(query)))


def ranked(
    frames,
    examples,
    ids,
    veto_ratio=0.0,
    index_minimum=None,
    *,
    fingers=False,
    upright=False,
):
    query = sequence(frames)
    if query is None:
        return None, 99.0, 0.0
    scores = distances(query, examples, fingers=fingers)
    order = sorted(
        (float(scores[ids == label].min()), str(label))
        for label in np.unique(ids)
        if label != CONTRAST
    )
    best, label = order[0]
    margin = order[1][0] - best if len(order) > 1 else 9.0
    if veto_ratio and scores[ids == CONTRAST].min(initial=np.inf) < best * veto_ratio:
        return None, best, margin
    if label == "shhh" and index_minimum is not None:
        if not matches_index(frames[-4:], index_minimum, upright=upright):
            return None, best, margin
    return None if label in NEGATIVES else label, best, margin


def cutoff(value, label):
    return value.get(label, 0.0) if isinstance(value, dict) else value


def limit_hand_scale(frames):
    """Cap the longest wrist-to-landmark distance at two palm lengths."""
    result = np.array(frames, copy=True)
    hands = result[..., : 2 * HAND].reshape(*result.shape[:-1], 2, HAND)
    points = hands[..., 3:].reshape(*hands.shape[:-1], 21, 2)
    span = np.linalg.norm(points, axis=-1).max(axis=-1)
    points /= np.maximum(1, span / 2)[..., None, None]
    return result


def recent_hand_checks(
    frames, examples, ids, veto_ratio, index_minimum, margins, result, *, separate=True
):
    """Check recent hand positions without replacing a confident caption."""
    label, distance, gap = result
    if label == "book" and gap >= cutoff(margins, label):
        return result
    recent = np.asarray(frames[-3:])
    hands = recent[:, : 2 * HAND].reshape(-1, 2, HAND)
    visible = hands[:, :, 0] > 0
    offset = hands[:, :, 1:3] - recent[:, None, -5:-3]
    points = hands[:, :, 3:].reshape(-1, 2, 21, 2)
    radius = np.linalg.norm(points, axis=-1)
    extension = radius[:, :, 8::4] - radius[:, :, 5::4]
    if label == "shhh":
        # A lateral hand with an extended little finger also occurs in Airplane.
        lateral = (
            visible & (np.abs(offset[:, :, 0]) > 0.5) & (extension[:, :, 3] > 0.25)
        )
        if (lateral.sum(axis=0) >= 2).any():
            return None, distance, gap
    if label == "drink":
        # Reject a raised index and little finger with both middle fingers folded.
        spread = (
            visible
            & (extension[:, :, 0] > 0.5)
            & (extension[:, :, 3] > 0.5)
            & (extension[:, :, 1:3] < 0).all(axis=-1)
        )
        near = (
            visible & (offset[:, :, 1] > 0) & (np.linalg.norm(offset, axis=-1) <= 0.85)
        )
        if (spread.sum(axis=0) >= 2).any() or not near[-2:].any():
            return None, distance, gap
    if label is not None and gap >= cutoff(margins, label):
        return result

    # The overlapping palms in Book can leave only one track. Require the
    # same hand to show three extended fingers twice before retrying.
    opened = (
        visible
        & (offset[:, :, 1] > 0.25)
        & (extension[:, :, :3] > 0.65).all(axis=-1)
        & (points[:, :, 12, 1] < -1)
    )
    if (opened.sum(axis=0) >= 2).any():
        second, cost, lead = ranked(
            limit_hand_scale(recent),
            limit_hand_scale(examples),
            ids,
            veto_ratio,
            index_minimum,
        )
        if (
            second == "book"
            and cost <= EARLY_DISTANCE
            and lead >= cutoff(margins, second)
        ):
            return second, cost, lead
    # Only reconsider a narrow lead after the original safety checks. Never
    # retry a rejected sign, an early three-frame prefix or a confident result.
    if not separate or len(frames) < 4 or label not in ("book", "drink"):
        return result

    # A consistently open hand near the center distinguishes Book from a
    # lateral open palm. Drink needs curled fingers at the mouth, including
    # the little finger to avoid a common Airplane confusion.
    centered = (np.abs(offset[:, :, 0]) <= 0.5).any(axis=0)
    if (opened.all(axis=0) & centered).any():
        expected, window = "book", recent
    elif label == "drink":
        curled = (extension[:, :, 1:] < 0.65).all(axis=-1) & (
            points[:, :, 12, 1] < -0.5
        )
        if not (near & curled).any():
            return result
        expected, window = "drink", frames
    else:
        return result
    second, cost, lead = ranked(
        window, examples, ids, veto_ratio, index_minimum, fingers=True
    )
    if second == expected and lead >= cutoff(margins, expected):
        return second, cost, lead
    return result


def live_ranked(
    frames,
    examples,
    ids,
    veto_ratio=0.0,
    index_minimum=None,
    *,
    margins=None,
    book_checks=True,
    separate=True,
    focused=True,
):
    """Score raised-hand frames. A short prefix may start a confirmation streak."""
    label, distance, gap = ranked(
        frames, examples, ids, veto_ratio, index_minimum, upright=focused
    )
    if label is None:
        return label, distance, gap
    # Only reconsider a narrow lead after the original index and background
    # checks passed. Both rankings must agree. Never replace a confident result.
    if (
        label == "shhh"
        and index_minimum is not None
        and margins is not None
        and gap < cutoff(margins, label)
    ):
        second, cost, lead = ranked(
            frames,
            examples,
            ids,
            veto_ratio,
            index_minimum,
            fingers=True,
            upright=focused,
        )
        if second == label and lead >= cutoff(margins, label):
            distance, gap = cost, lead
    if len(frames) == 3 and distance > EARLY_DISTANCE:
        label = None
    sustained = False
    if label == "drink":
        # Shoulder-width units. Require two observations of the same hand
        # below the nose and near the face. Image Y increases downwards.
        recent = np.asarray(frames[-4:])
        hands = recent[:, : 2 * HAND].reshape(-1, 2, HAND)
        offset = hands[:, :, 1:3] - recent[:, None, -5:-3]
        near_mouth = (
            (hands[:, :, 0] > 0)
            & (offset[:, :, 1] > 0)
            & (np.linalg.norm(offset, axis=2) <= 0.85)
        )
        repeated = near_mouth.sum(axis=0) >= 2
        # Replay of the previous live rules omits margins. In the current
        # rules, require that same wrist to come within half a shoulder
        # width of the nose horizontally at least once.
        if margins is not None:
            centered = near_mouth & (np.abs(offset[:, :, 0]) <= 0.5)
            repeated &= centered.any(axis=0)
            sustained = (centered.sum(axis=0) >= 3).any()
        if not repeated.any():
            label = None
    if book_checks and index_minimum is not None and margins is not None:
        label, distance, gap = recent_hand_checks(
            frames,
            examples,
            ids,
            veto_ratio,
            index_minimum,
            margins,
            (label, distance, gap),
            separate=separate,
        )
        # The approach to the face can obscure a sustained Drink. Only retry
        # an ambiguous Drink when the same wrist is centered in 3 of 4 frames.
        if (
            focused
            and sustained
            and label == "drink"
            and len(frames) > 4
            and gap < cutoff(margins, label)
        ):
            for fingers in (False, True):
                second, cost, lead = ranked(
                    recent, examples, ids, veto_ratio, index_minimum, fingers=fingers
                )
                if second != label or lead < cutoff(margins, label):
                    return label, distance, gap
            return second, cost, lead
    return label, distance, gap


def classify(frames, model):
    meta, examples, ids = model
    label, distance, gap = live_ranked(
        signing_space(frames),
        examples,
        ids,
        meta.get("veto_ratio", 0),
        meta.get("index_minimum"),
        margins=meta["margin"],
    )
    accepted = (
        label is not None
        and distance <= cutoff(meta["threshold"], label)
        and gap >= cutoff(meta["margin"], label)
    )
    return {"label": label if accepted else None, "distance": round(distance, 4)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_bundle(path, lang):
    with zipfile.ZipFile(path) as archive:
        registry = archive.read("registry.json")
        meta = json.loads(registry)
        weights = archive.read("weights.npz")
        labels_blob = archive.read("labels.json")
        evaluation = archive.read("evaluation.json")
    labels = json.loads(labels_blob)
    if (
        meta["language"] != lang
        or meta["version"] not in (1, 2)
        or meta["preprocessing"] != CONFIG
        or meta.get("max_wrist_height_below_shoulders") != SIGNING_HEIGHT
        or any(
            digest(data) != meta["sha256"][key]
            for key, data in (
                ("weights.npz", weights),
                ("labels.json", labels_blob),
                ("evaluation.json", evaluation),
            )
        )
        or labels != meta["supported_signs"]
        or not labels
        or len(set(labels)) != len(labels)
        or not set(labels) <= {entry["id"] for entry in catalog(lang)["entries"]}
    ):
        raise ValueError(
            "Bundle language, preprocessing, labels, or file hashes do not match"
        )
    with np.load(io.BytesIO(weights), allow_pickle=False) as packed:
        examples, ids = packed["examples"], packed["ids"]
    if meta["version"] == 2:
        minimum = np.asarray(meta.get("index_minimum"), dtype=float)
        if (
            lang != "asl"
            or "shhh" not in labels
            or minimum.shape != (3,)
            or not np.isfinite(minimum).all()
            or not 0 <= minimum[0] <= 1
            or np.any(np.abs(minimum[1:]) > 8)
        ):
            raise ValueError("Invalid Shhh handshape calibration")
    elif "index_minimum" in meta:
        raise ValueError("Handshape calibration requires model version 2")
    for key in ("threshold", "margin"):
        limits = meta[key]
        if isinstance(limits, dict) and set(limits) != set(labels):
            raise ValueError("Calibration label map does not match weights")
        if any(not (0 <= cutoff(limits, label) < 10) for label in labels):
            raise ValueError("Invalid rejection threshold")
    rejection = set(meta.get("rejection_labels", []))
    if CONTRAST in rejection:
        ratio = meta.get("veto_ratio")
        if type(ratio) not in (int, float) or not 0 < ratio <= 1.5:
            raise ValueError("Invalid rejection ratio")
        source = meta.get("rejection_corpus")
        if (
            not isinstance(source, dict)
            or source.get("split") != "train"
            or source.get("language") not in LANGUAGES
            or source["language"] == lang
            or not all(
                isinstance(source.get(key), str) and source[key]
                for key in ("source", "terms")
            )
            or source.get("templates") != np.count_nonzero(ids == CONTRAST)
        ):
            raise ValueError("Rejection exemplars do not match the source registry")
    elif meta.get("veto_ratio", 0) != 0:
        raise ValueError("Rejection ratio requires matching background weights")
    if (
        not rejection <= NEGATIVES | {CONTRAST}
        or examples.shape != (len(ids), STEPS, DIM)
        or set(ids.tolist()) != set(labels) | rejection
        or not np.isfinite(examples).all()
        or not (1 <= meta["confirmations"] <= 8)
    ):
        raise ValueError("Weights do not match the label map or configuration")
    meta["evaluation"] = json.loads(evaluation)
    meta["model_id"] = digest(registry)
    return meta, examples, ids


@lru_cache(maxsize=4)
def cached_bundle(lang, stamp):
    return read_bundle(ROOT / "models" / lang / "model.gv", lang)


def load(lang):
    path = ROOT / "models" / lang / "model.gv"
    if not path.exists():
        return (
            None,
            f"Missing models/{lang}/model.gv. Train or install the {lang.upper()} bundle using the README.",
        )
    try:
        return cached_bundle(lang, path.stat().st_mtime_ns), None
    except (ValueError, KeyError, OSError, TypeError, zipfile.BadZipFile) as exc:
        return None, f"Model validation failed: {exc}"
