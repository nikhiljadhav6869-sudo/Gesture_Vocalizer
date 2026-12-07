"""Language-scoped local shortcuts. Only landmark templates and phrases are stored."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import uuid
import numpy as np
from .features import sequence
from .model import distances


MATCH_MARGIN = 0.03


class ShortcutConflict(ValueError):
    pass


@contextmanager
def db():
    default = (
        Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share"))
        / "GestureVocalizer"
    )
    folder = Path(os.environ.get("GESTURE_DATA_DIR", default))
    folder.mkdir(exist_ok=True, parents=True)
    con = sqlite3.connect(folder / "shortcuts.sqlite3")
    con.row_factory = sqlite3.Row
    try:
        with con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS gestures (id TEXT PRIMARY KEY, lang TEXT, phrase TEXT, hindi TEXT, samples TEXT, threshold REAL, UNIQUE(lang,phrase))"
            )
            yield con
    finally:
        con.close()


def list_items(lang):
    with db() as con:
        return [
            dict(r)
            for r in con.execute(
                "SELECT id,phrase,hindi FROM gestures WHERE lang=? ORDER BY phrase",
                (lang,),
            )
        ]


def verify(examples, fresh):
    samples = [sequence(s) for s in examples]
    check = sequence(fresh)
    if check is None or any(s is None for s in samples):
        raise ValueError(
            "Keep both shoulders and your signing hand visible throughout the recording."
        )
    data = np.stack(samples)
    if len({s.tobytes() for s in [*samples, check]}) != len(samples) + 1:
        raise ValueError("Record separate examples and a fresh test.")
    spread = max(
        float(distances(s, np.delete(data, i, axis=0)).min())
        for i, s in enumerate(data)
    )
    limit = float(np.clip(spread * 1.25, 0.07, 0.26))
    if spread > 0.30 or float(distances(check, data).min()) > limit:
        raise ValueError(
            "The examples did not match consistently. Repeat the gesture at a similar pace."
        )
    return data, limit, check


def teach(lang, phrase, hindi, examples, fresh, activate):
    data, limit, check = verify(examples, fresh)
    own_distance = float(distances(check, data).min())
    with db() as con:
        if activate:
            # Keep competing activations from passing against the same old profile.
            con.execute("BEGIN IMMEDIATE")
        for row in con.execute("SELECT phrase,samples FROM gestures WHERE lang=?", (lang,)):
            if row["phrase"] == phrase:
                raise ShortcutConflict("A shortcut with that phrase already exists in this profile.")
            saved = np.asarray(json.loads(row["samples"]), np.float32)
            # Each stored example matches itself at distance zero. A new template
            # inside the live margin would make that example ambiguous in either direction.
            if (float(distances(check, saved).min()) - own_distance < MATCH_MARGIN
                    or any(distances(sample, saved).min() < MATCH_MARGIN for sample in data)):
                raise ShortcutConflict(
                    f'This movement is too similar to your shortcut “{row["phrase"]}”. '
                    'Select Start over and record a more distinct movement.'
                )
        if not activate:
            return {"verified": True}
        key = str(uuid.uuid4())
        con.execute(
            "INSERT INTO gestures VALUES (?,?,?,?,?,?)",
            (key, lang, phrase, hindi, json.dumps(data.tolist()), limit),
        )
    return {"verified": True, "id": key}


def predict(lang, frames):
    sample = sequence(frames)
    if sample is None:
        return {"label": None}
    with db() as con:
        rows = list(
            con.execute(
                "SELECT id,samples,threshold FROM gestures WHERE lang=?", (lang,)
            )
        )
    matches = sorted(
        (
            float(
                distances(
                    sample, np.asarray(json.loads(r["samples"]), np.float32)
                ).min()
            ),
            r["id"],
            r["threshold"],
        )
        for r in rows
    )
    if (
        matches
        and matches[0][0] <= matches[0][2]
        and (len(matches) == 1 or matches[1][0] - matches[0][0] >= MATCH_MARGIN)
    ):
        return {"label": matches[0][1]}
    return {"label": None}
