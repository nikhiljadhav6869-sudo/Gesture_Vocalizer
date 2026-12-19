"""Compare live confirmation rules on cached development clips only."""

import json
from collections import Counter

import numpy as np

from backend.features import sequence, signing_space
from backend.model import CONTRAST, NEGATIVES, ROOT, load
from scripts.pipeline import first_event, materialize, rows_for, traces


def development(name):
    lang = "asl" if name == "handshape" else name
    manifest = ROOT / "datasets" / name / "manifest.csv"
    rows = [r for r in rows_for(manifest, lang) if r["split"] in {"train", "validation"}]
    materialize(rows)
    return rows


def compare(rows, model):
    meta, examples, labels = model
    if any(r["split"] not in {"train", "validation"} for r in rows):
        raise ValueError("Only development clips are allowed")
    if meta["confirmations"] < 2:
        raise ValueError("This comparison requires consecutive confirmations")
    outcomes = {}
    for live in (False, True):
        trials = traces(rows, examples, labels, meta.get("veto_ratio", 0),
                        meta.get("index_minimum"), live=live)
        events = []
        for row, trace, _ in trials:
            guess, _ = first_event(trace, meta["threshold"], meta["margin"], meta["confirmations"])
            events.append(guess)
        outcomes["live" if live else "original"] = events
    return list(zip(rows, outcomes["original"], outcomes["live"], strict=True))


def training_folds(rows, model):
    # Remove all templates belonging to the current signer. Bundle calibration
    # is shared, so these checks are development diagnostics, never test scores.
    meta, examples, labels = model
    training = [r for r in rows if r["split"] == "train"]
    owners = []
    for row in training:
        sample = sequence(signing_space(row["frames"]))
        if sample is None:
            continue
        i = len(owners)
        if labels[i] != row["label"] or not np.allclose(sample, examples[i]):
            raise ValueError("Training examples differ from the installed model")
        owners.append(row["signer"])
    if not np.all(labels[len(owners):] == CONTRAST):
        raise ValueError("Unaccounted native training examples")
    for signer in sorted(set(owners)):
        held = [r for r in training if r["signer"] == signer]
        keep = np.ones(len(labels), dtype=bool)
        keep[:len(owners)] = np.array(owners) != signer
        yield from compare(held, (meta, examples[keep], labels[keep]))


def summarize(events, signs):
    totals = {"original": Counter(), "live": Counter()}
    per_sign = {s: Counter() for s in signs}
    regressions = []
    for row, before, after in events:
        actual = row["label"] if row["label"] in signs else None
        if actual:
            per_sign[actual]["clips"] += 1
        for key, guess in (("original", before), ("live", after)):
            score = totals[key]
            score["known"] += int(bool(actual))
            score["controls"] += int(not actual)
            score["correct_known"] += int(bool(actual) and guess == actual)
            score["wrong_known"] += int(bool(actual and guess) and guess != actual)
            score["false_controls"] += int(not actual and bool(guess))
            if actual:
                per_sign[actual][key] += int(guess == actual)
        if (before == actual and after != actual) or (after and after != actual and before != after):
            regressions.append(row["path"])
    return {**totals, "correct_by_sign": per_sign, "regressions": regressions}


def main():
    data = {name: development(name) for name in ("asl", "isl", "handshape")}
    report = {"scope": "Development only. No independent accuracy or release claim."}
    for lang, other in (("asl", "isl"), ("isl", "asl")):
        model, reason = load(lang)
        if model is None:
            raise ValueError(reason)
        meta = model[0]
        signs = meta["supported_signs"]
        native = [r for r in data[lang] if r["split"] == "validation"]
        foreign = [r for r in data[other] if r["split"] == "validation" and r["label"] not in NEGATIVES]
        controls = [r for r in data["handshape"] if r["split"] == "validation"]
        report[lang] = {
            "bundle_id": meta["model_id"],
            "validation": summarize(compare(native + foreign + controls, model), signs),
            "training_signer_excluded": summarize(training_folds(data[lang], model), signs),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
