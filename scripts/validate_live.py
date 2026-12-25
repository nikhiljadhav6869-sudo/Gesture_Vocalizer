"""Compare live confirmation rules on cached development clips only."""

import argparse
import json
from collections import Counter

import numpy as np

from backend.features import sequence, signing_space
from backend.model import CONTRAST, NEGATIVES, ROOT, load
from scripts.pipeline import first_event, materialize, rows_for, traces


def development(name):
    lang = "asl" if name == "handshape" else name
    manifest = ROOT / "datasets" / name / "manifest.csv"
    rows = [
        r for r in rows_for(manifest, lang) if r["split"] in {"train", "validation"}
    ]
    materialize(rows)
    return rows


def compare(rows, model, *, refined=False, book=False, separate=False, focused=False):
    meta, examples, labels = model
    if any(r["split"] not in {"train", "validation"} for r in rows):
        raise ValueError("Only development clips are allowed")
    if meta["confirmations"] < 2:
        raise ValueError("This comparison requires consecutive confirmations")
    outcomes = {}
    # Each historical comparison enables exactly one additional set of checks.
    steps = [True, refined, book, separate, focused]
    baseline = max(i for i, enabled in enumerate(steps) if enabled)
    for version, stage in (("original", baseline), ("live", baseline + 1)):
        trials = traces(
            rows,
            examples,
            labels,
            meta.get("veto_ratio", 0),
            meta.get("index_minimum"),
            live=stage >= 1,
            margins=meta["margin"] if stage >= 2 else None,
            book_checks=stage >= 3,
            separate=stage >= 4,
            focused=stage >= 5,
        )
        events = []
        for row, trace, _ in trials:
            guess, _ = first_event(
                trace, meta["threshold"], meta["margin"], meta["confirmations"]
            )
            events.append(guess)
        outcomes[version] = events
    return list(zip(rows, outcomes["original"], outcomes["live"], strict=True))


def training_folds(rows, model, **options):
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
    if not np.all(labels[len(owners) :] == CONTRAST):
        raise ValueError("Unaccounted native training examples")
    for signer in sorted(set(owners)):
        held = [r for r in training if r["signer"] == signer]
        keep = np.ones(len(labels), dtype=bool)
        keep[: len(owners)] = np.array(owners) != signer
        yield from compare(
            held,
            (meta, examples[keep], labels[keep]),
            **options,
        )


def summarize(events, signs, *, matrix=False):
    totals = {"original": Counter(), "live": Counter()}
    per_sign = {s: Counter() for s in signs}
    classes = [*signs, "unknown"]
    tables = {
        version: {actual: dict.fromkeys(classes, 0) for actual in classes}
        for version in totals
    }
    regressions = []
    for row, before, after in events:
        actual = row["label"] if row["label"] in signs else None
        if actual:
            per_sign[actual]["clips"] += 1
        for key, guess in (("original", before), ("live", after)):
            score = totals[key]
            tables[key][actual or "unknown"][guess or "unknown"] += 1
            score["known"] += int(bool(actual))
            score["controls"] += int(not actual)
            score["correct_known"] += int(bool(actual) and guess == actual)
            score["wrong_known"] += int(bool(actual and guess) and guess != actual)
            score["false_controls"] += int(not actual and bool(guess))
            if actual:
                per_sign[actual][key] += int(guess == actual)
        if (before == actual and after != actual) or (
            after and after != actual and before != after
        ):
            regressions.append(row["path"])
    summary = {**totals, "correct_by_sign": per_sign, "regressions": regressions}
    if matrix:
        summary["actual_by_prediction"] = tables
    return summary


def evaluate(*, refined=False, probe=False, book=False, separate=False, focused=False):
    options = {
        "refined": refined,
        "book": book,
        "separate": separate,
        "focused": focused,
    }
    matrix = any(options.values())
    data = {name: development(name) for name in ("asl", "isl", "handshape")}
    report = {"scope": "Development only. No independent accuracy or release claim."}
    if focused:
        report["comparison"] = {
            "original": "Live rules at e50b91f",
            "live": "Centered upright Shhh and sustained near-mouth Drink checks",
        }
    elif separate:
        report["comparison"] = {
            "original": "Live rules at 0880a68",
            "live": "Recheck ambiguous Book and Drink leads with finger geometry",
        }
    elif book:
        report["comparison"] = {
            "original": "Live rules at 3b1e1ec",
            "live": "Short Book retry and additional Drink and Shhh rejection checks",
        }
    elif refined:
        report["comparison"] = {
            "original": "Live rules at 962feaa",
            "live": "Finger reach and spacing on ambiguous Shhh leads and a centered wrist check on Drink",
        }
    for lang, other in (("asl", "isl"), ("isl", "asl")):
        model, reason = load(lang)
        if model is None:
            raise ValueError(reason)
        meta = model[0]
        signs = meta["supported_signs"]
        native = [r for r in data[lang] if r["split"] == "validation"]
        foreign = [
            r
            for r in data[other]
            if r["split"] == "validation" and r["label"] not in NEGATIVES
        ]
        controls = [r for r in data["handshape"] if r["split"] == "validation"]
        report[lang] = {
            "bundle_id": meta["model_id"],
            "validation": summarize(
                compare(native + foreign + controls, model, **options),
                signs,
                matrix=matrix,
            ),
            "training_signer_excluded": summarize(
                training_folds(data[lang], model, **options), signs
            ),
        }
        if not probe or lang != "asl":
            continue
        from scripts.live_probe import probe_rows

        samples = [("additional_training_clips", "First", {})]
        if book or separate or focused:
            samples.append(("followup_training_clips", "Second", {"followup": True}))
        if separate or focused:
            samples.append(
                ("remaining_training_clips", "Third and later", {"remaining": True})
            )
        if focused:
            samples.append(("earlier_training_controls", None, {"controls": True}))
        seen = set()
        for key, ordinal, sample in samples:
            rows = probe_rows(**sample)
            for row in rows:
                if row["sha256"] in seen:
                    raise ValueError("Duplicate recording in training samples")
                seen.add(row["sha256"])
            events = compare(rows, model, **options)
            report[lang][key] = {
                "selection": f"{ordinal} added training ID by participant and source word. Signers can overlap training."
                if ordinal
                else "All earlier training controls in the development inventory. Signers can overlap training.",
                "participants": len({r["signer"] for r in rows}),
                "by_source_word": {
                    word: {
                        version: Counter(
                            event[index] or "unknown"
                            for event in events
                            if event[0]["word"] == word
                        )
                        for index, version in ((1, "original"), (2, "live"))
                    }
                    for word in sorted({r["word"] for r in rows})
                },
                "changes": [
                    {"id": r["id"], "label": r["label"], "original": a, "live": b}
                    for r, a, b in events
                    if a != b
                ],
                **summarize(events, signs, matrix=matrix),
            }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument(
        "--focused",
        action="store_true",
        help="Compare the latest Shhh and Drink checks against e50b91f",
    )
    versions.add_argument(
        "--separate",
        action="store_true",
        help="Compare Book and Drink checks against 0880a68",
    )
    versions.add_argument(
        "--book", action="store_true", help="Compare the Book retry against 3b1e1ec"
    )
    versions.add_argument(
        "--refined",
        action="store_true",
        help="Compare the Shhh and Drink checks against 962feaa",
    )
    parser.add_argument(
        "--probe", action="store_true", help="Include the additional training sample"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(
                refined=args.refined,
                probe=args.probe,
                book=args.book,
                separate=args.separate,
                focused=args.focused,
            ),
            indent=2,
        )
    )
