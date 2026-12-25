"""Prepare labeled videos, train, evaluate, and atomically install a local model."""

import argparse
import csv
import io
import itertools
import json
import os
import platform
import shutil
import tempfile
import time
import zipfile
from collections import Counter, deque
from pathlib import Path

import numpy as np
from backend.features import (
    CONFIG,
    FPS,
    HAND,
    SIGNING_HEIGHT,
    Extractor,
    read_clip,
    sequence,
    signing_space,
    index_handshape,
)
from backend.model import (
    LANGUAGES,
    CONTRAST,
    NEGATIVES,
    ROOT,
    catalog,
    cutoff,
    digest,
    live_ranked,
    ranked,
    read_bundle,
)


def rows_for(manifest, lang):
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(
            "Manifest is empty. Add labeled recordings with signer and split."
        )
    signs = {entry["id"] for entry in catalog(lang)["entries"]}
    owners, paths = {}, set()
    for row in rows:
        path = (manifest.parent / row["path"]).resolve()
        if path in paths or not row["signer"].strip() or not path.is_file():
            raise ValueError(f"Missing clip/signer or repeated clip: {row}")
        paths.add(path)
        if (
            row["split"] not in ("train", "validation", "test")
            or row["label"] not in signs | NEGATIVES
        ):
            raise ValueError(f"Unknown split or label: {row}")
        if owners.setdefault(row["signer"], row["split"]) != row["split"]:
            raise ValueError(f"Signer appears across splits: {row['signer']}")
        row["file"] = path
        row["cache"] = (
            manifest.parent
            / "features"
            / (digest((str(row["path"]) + str(CONFIG)).encode())[:24] + ".npz")
        )
    return rows


def prepare(rows):
    graph = None
    try:
        for index, row in enumerate(rows):
            checksum = digest(row["file"].read_bytes())
            cache = row["cache"]
            if cache.exists():
                with np.load(cache, allow_pickle=False) as saved:
                    if str(saved["source_hash"]) == checksum:
                        continue
            if graph is None:
                graph = Extractor()
            frames = read_clip(row["file"], graph)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, frames=frames, source_hash=checksum)
            print(
                f"{index + 1}/{len(rows)} {row['path']}: {len(frames)} frames",
                flush=True,
            )
    finally:
        if graph is not None:
            graph.close()


def materialize(rows):
    for row in rows:
        with np.load(row["cache"], allow_pickle=False) as saved:
            if str(saved["source_hash"]) != digest(row["file"].read_bytes()):
                raise ValueError("Source changed. Run prepare again.")
            row["frames"] = saved["frames"]


def traces(
    rows,
    examples,
    ids,
    veto_ratio=0.0,
    index_minimum=None,
    *,
    live=False,
    margins=None,
    book_checks=False,
    separate=False,
    focused=False,
):
    # Keep the original bundle calibration and historical evaluations reproducible.
    scorer = live_ranked if live else ranked
    options = (
        {
            "margins": margins,
            "book_checks": book_checks,
            "separate": separate,
            "focused": focused,
        }
        if live
        else {}
    )
    first_window = 3 if live else 4
    for row in rows:
        trace, delays = [], []
        arr = signing_space(row["frames"])
        active_frames = deque(maxlen=18)
        rest_start = None
        for end in range(1, len(arr) + 1):
            tick = time.perf_counter()
            frame = arr[end - 1]
            if frame[0] or frame[HAND]:
                rest_start = None
                active_frames.append((end, frame))
                while (end - active_frames[0][0]) / FPS > CONFIG["window_seconds"]:
                    active_frames.popleft()
            else:
                if rest_start is None:
                    rest_start = end
                if (end - rest_start) / FPS >= 0.45:
                    active_frames.clear()
            if rest_start is None and len(active_frames) >= first_window:
                trace.append(
                    scorer(
                        [f for _, f in active_frames],
                        examples,
                        ids,
                        veto_ratio,
                        index_minimum,
                        **options,
                    )
                )
                delays.append((time.perf_counter() - tick) * 1000)
            else:
                trace.append((None, 99, 0))
        yield row, trace, delays


def first_event(trace, threshold, margin, repeats):
    candidate, count = None, 0
    for frame, (label, distance, gap) in enumerate(trace):
        match = (
            label
            if label
            and distance <= cutoff(threshold, label)
            and gap >= cutoff(margin, label)
            else None
        )
        count = count + 1 if candidate == match else 1
        candidate = match
        if match and count >= repeats:
            return match, frame
    return None, None


def report(trials, labels, params):
    counts, confusions = Counter(), Counter()
    elapsed, delays = [], []
    for row, trace, timings in trials:
        label = row["label"]
        guess, frame = first_event(trace, *params)
        counts["total", label] += 1
        if guess:
            elapsed.append(round(1000 * (frame + 1) / FPS))
            counts["pred", guess] += 1
            if label == guess:
                counts["ok", label] += 1
            else:
                confusions[label, guess] += 1
        delays.extend(timings)
    data = {}
    for label in labels:
        correct = counts["ok", label]
        data[label] = {
            "clips": counts["total", label],
            "correct": correct,
            "precision": correct / counts["pred", label]
            if counts["pred", label]
            else None,
            "recall": correct / counts["total", label]
            if counts["total", label]
            else None,
        }
    return {
        "clips": len(trials),
        "signers": sorted({r["signer"] for r, _, _ in trials}),
        "vocabulary_size": len(labels),
        "per_sign": data,
        "confusions": [
            {"actual": a, "predicted": b, "clips": n}
            for (a, b), n in confusions.most_common()
        ],
        "negative_clips": {
            key: {
                "clips": counts["total", key],
                "activated": sum(n for (a, b), n in confusions.items() if a == key),
            }
            for key in sorted(NEGATIVES)
        },
        "classifier_ms_median": round(float(np.median(delays)), 2) if delays else None,
        "clip_start_to_first_confirmation_ms_median": float(np.median(elapsed))
        if elapsed
        else None,
        "physical_camera_end_to_end_ms": None,
        "hardware": platform.processor() or platform.machine(),
        "method": "First confirmed event per prerecorded isolated clip at 8 Hz; classifier time excludes extraction, browser and speech.",
    }


def add_rejection_examples(examples, ids, rows):
    """Other-corpus training clips can veto a match, but cannot emit a label."""
    negatives = []
    for row in rows:
        if row["split"] != "train" or row["label"] in NEGATIVES:
            raise ValueError("Rejection examples must be labeled training clips")
        sample = sequence(signing_space(row["frames"]))
        if sample is not None:
            negatives.append(sample)
    if not negatives:
        raise ValueError("No usable rejection examples")
    return (
        np.concatenate((examples, np.stack(negatives))),
        np.concatenate((ids, np.repeat(CONTRAST, len(negatives)))),
    )


def train(lang, rows, out, rejection_source=None, check_index=False):
    labels = sorted(
        {
            r["label"]
            for r in rows
            if r["split"] == "train" and r["label"] not in NEGATIVES
        }
    )
    if not labels:
        raise ValueError("Training requires labeled positive clips")
    data, targets, owners = [], [], []
    for row in rows:
        if row["split"] == "train":
            sample = sequence(signing_space(row["frames"]))
            if sample is not None:
                data.append(sample)
                targets.append(row["label"])
                owners.append(row["signer"])
    if set(targets) - NEGATIVES != set(labels):
        raise ValueError("Training requires visible hands for every label")
    examples, ids = np.stack(data), np.asarray(targets)
    for split in ("validation", "test"):
        observed = {r["label"] for r in rows if r["split"] == split}
        if not set(labels) <= observed or not observed & NEGATIVES:
            raise ValueError(
                f"{split} needs independent signers, each supported label and negative clips"
            )
    validation = list(
        traces([r for r in rows if r["split"] == "validation"], examples, ids)
    )
    calibration = list(validation)
    # Small validation splits can represent a single signing style. Add
    # out-of-fold training predictions, always removing the person's templates.
    owners = np.asarray(owners)
    for signer in np.unique(owners):
        keep = owners != signer
        if set(ids[keep]) - NEGATIVES == set(labels):
            held = [r for r in rows if r["split"] == "train" and r["signer"] == signer]
            calibration.extend(traces(held, examples[keep], ids[keep]))
    # Different handshapes have different within-class variation. Fit decision
    # radii on validation only, with a two-event cost for an incorrect utterance.
    candidates = []
    for repeats in (2, 3, 4):
        radii, margins = {}, {}
        for label in labels:
            trials = [
                (r["label"], [(p if p == label else None, d, g) for p, d, g in tr])
                for r, tr, _ in calibration
            ]

            def score_option(option):
                radius, margin = option
                hits = wrong = 0
                for actual, trace in trials:
                    event, _ = first_event(trace, radius, margin, repeats)
                    if event:
                        hits += int(actual == event)
                        wrong += int(actual != event)
                return hits - 2 * wrong, -wrong

            options = list(
                itertools.product(
                    np.linspace(0.04, 0.8, 39), [0.0, 0.01, 0.025, 0.045, 0.065]
                )
            )
            scores = [score_option(option) for option in options]
            best = max(scores)
            winners = [opt for opt, s in zip(options, scores) if s == best]
            # Choose an interior radius when several thresholds have identical
            # measured cost, avoiding a threshold on the closest decision edge.
            radii[label], margins[label] = winners[(len(winners) - 1) // 2]
        params = (radii, margins, repeats)
        metrics = report(calibration, labels, params)
        hits = sum(m["correct"] for m in metrics["per_sign"].values())
        wrong = sum(item["clips"] for item in metrics["confusions"])
        candidates.append(
            (
                (
                    hits - 2 * wrong,
                    -wrong,
                    min(m["correct"] for m in metrics["per_sign"].values()),
                    repeats,
                ),
                params,
            )
        )
    params = max(candidates, key=lambda item: item[0])[1]
    extra_source = {}
    veto_ratio = 0.0
    if rejection_source:
        if rejection_source == lang:
            raise ValueError(
                "Choose a different corpus for additional rejection examples"
            )
        manifest = ROOT / "datasets" / rejection_source / "manifest.csv"
        source_rows = rows_for(manifest, rejection_source)
        foreign = [
            r
            for r in source_rows
            if r["split"] == "train" and r["label"] not in NEGATIVES
        ]
        controls = [
            r
            for r in source_rows
            if r["split"] == "validation" and r["label"] not in NEGATIVES
        ]
        materialize(foreign)
        materialize(controls)
        reference = catalog(rejection_source)
        native_count = len(ids)
        examples, ids = add_rejection_examples(examples, ids, foreign)
        native_val = [r for r in rows if r["split"] == "validation"]
        reference_events = [first_event(tr, *params)[0] for _, tr, _ in validation]
        fewest_false = sum(
            first_event(tr, *params)[0] is not None
            for _, tr, _ in traces(controls, examples, ids)
        )
        # Compare the auxiliary distance independently of the native class margin.
        # Choose on validation, protecting every previously correct native event.
        for ratio in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
            trial = list(traces(native_val, examples, ids, ratio))
            events = [first_event(tr, *params)[0] for _, tr, _ in trial]
            if any(
                (before == r["label"] and after != before)
                or (after and after != r["label"] and before != after)
                for r, before, after in zip(native_val, reference_events, events)
            ):
                continue
            false = sum(
                first_event(tr, *params)[0] is not None
                for _, tr, _ in traces(controls, examples, ids, ratio)
            )
            if false < fewest_false:
                fewest_false, veto_ratio, validation = false, ratio, trial
        if veto_ratio == 0:
            raise ValueError(
                "No improvement on validation without a native regression; retain the existing model."
            )
        extra_source = {
            "veto_ratio": veto_ratio,
            "rejection_corpus": {
                "language": rejection_source,
                "source": reference["source"],
                "terms": reference["terms"],
                "split": "train",
                "manifest_sha256": digest(manifest.read_bytes()),
                "templates": len(ids) - native_count,
            },
        }
    index_minimum = None
    if check_index:
        if lang != "asl" or "shhh" not in labels:
            raise ValueError(
                "Index handshape calibration requires labeled ASL Shhh recordings"
            )
        controls = [
            r
            for r in rows_for(ROOT / "datasets/handshape/manifest.csv", "asl")
            if r["split"] == "validation" and r["label"] in NEGATIVES
        ]
        if not controls:
            raise ValueError("Handshape calibration requires validation control clips")
        train_signers = {r["signer"] for r in rows if r["split"] == "train"}
        if train_signers & {r["signer"] for r in controls}:
            raise ValueError(
                "Handshape calibration controls overlap ASL training signers"
            )
        materialize(controls)
        medians = []
        for row in rows:
            if row["split"] == "train" and row["label"] == "shhh":
                shape = index_handshape(signing_space(row["frames"]))
                if len(shape):
                    medians.append(np.median(shape, axis=0))
        if not medians:
            raise ValueError("No visible Shhh handshapes for calibration")
        native_val = [r for r in rows if r["split"] == "validation"]
        reference_events = [first_event(tr, *params)[0] for _, tr, _ in validation]
        previous_errors = sum(
            first_event(tr, *params)[0] is not None
            for _, tr, _ in traces(controls, examples, ids, veto_ratio)
        )
        for q in (0, 0.1, 0.25, 0.5):
            # A slack allowance handles projection changes when a finger tilts.
            threshold = (np.quantile(medians, q, axis=0) - [0.025, 0.08, 0.08]).tolist()
            trial = list(traces(native_val, examples, ids, veto_ratio, threshold))
            events = [first_event(tr, *params)[0] for _, tr, _ in trial]
            if any(
                (before == r["label"] and before != after)
                or (after and after != r["label"] and before != after)
                for r, before, after in zip(native_val, reference_events, events)
            ):
                continue
            errors = sum(
                first_event(tr, *params)[0] is not None
                for _, tr, _ in traces(controls, examples, ids, veto_ratio, threshold)
            )
            if errors < previous_errors:
                index_minimum, previous_errors, validation = threshold, errors, trial
        if index_minimum is None:
            raise ValueError(
                "Handshape check did not improve validation while preserving native matches"
            )
    evaluation = report(
        list(
            traces(
                [r for r in rows if r["split"] == "test"],
                examples,
                ids,
                veto_ratio,
                index_minimum,
            )
        ),
        labels,
        params,
    )
    evaluation["validation"] = report(validation, labels, params)
    weights = io.BytesIO()
    np.savez_compressed(weights, examples=examples, ids=ids)
    files = {
        "weights.npz": weights.getvalue(),
        "labels.json": json.dumps(labels).encode(),
        "evaluation.json": json.dumps(evaluation, indent=2).encode(),
    }
    source = catalog(lang)
    registry = {
        "language": lang,
        "version": 2 if check_index else 1,
        **(
            {
                "index_minimum": index_minimum,
                "index_validation_sha256": digest(
                    (ROOT / "datasets/handshape/manifest.csv").read_bytes()
                ),
            }
            if check_index
            else {}
        ),
        "architecture": "temporal mirrored nearest exemplar v1",
        "supported_signs": labels,
        "source": source["source"],
        "terms": source["terms"],
        "preprocessing": CONFIG,
        "max_wrist_height_below_shoulders": SIGNING_HEIGHT,
        "rejection_labels": sorted(set(ids) & (NEGATIVES | {CONTRAST})),
        **extra_source,
        "threshold": params[0],
        "margin": params[1],
        "confirmations": params[2],
        "sha256": {k: digest(v) for k, v in files.items()},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, value in files.items():
            z.writestr(name, value)
        z.writestr("registry.json", json.dumps(registry, indent=2))
    print(json.dumps(evaluation, indent=2))
    print(f"Trained {out}")


def install(lang, source):
    dest = ROOT / "models" / lang / "model.gv"
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        shutil.copyfile(source, path)
        read_bundle(path, lang)
        os.replace(path, dest)
    finally:
        path.unlink(missing_ok=True)
    print(f"Installed validated {lang.upper()} bundle at {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "train", "evaluate", "install"])
    p.add_argument("language", choices=LANGUAGES)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--bundle", type=Path)
    p.add_argument(
        "--check-index-handshape",
        action="store_true",
        help="Calibrate the ASL Shhh finger shape check",
    )
    p.add_argument(
        "--rejection-corpus",
        choices=LANGUAGES,
        help="Add only training examples from this corpus as rejection templates",
    )
    args = p.parse_args()
    lang = args.language
    bundle = args.bundle or ROOT / ".local" / f"{lang}.gv"
    if args.action == "install":
        install(lang, bundle)
        return
    rows = rows_for(args.manifest or ROOT / "datasets" / lang / "manifest.csv", lang)
    if args.action == "prepare":
        prepare(rows)
        return
    materialize(rows)
    if args.action == "train":
        train(lang, rows, bundle, args.rejection_corpus, args.check_index_handshape)
    else:
        meta, x, y = read_bundle(bundle, lang)
        test = [r for r in rows if r["split"] == "test"]
        print(
            json.dumps(
                report(
                    list(
                        traces(
                            test,
                            x,
                            y,
                            meta.get("veto_ratio", 0),
                            meta.get("index_minimum"),
                        )
                    ),
                    meta["supported_signs"],
                    (meta["threshold"], meta["margin"], meta["confirmations"]),
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
