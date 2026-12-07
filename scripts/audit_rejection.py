"""Score held-out native signs, other-language signs, and two independent control words."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from backend.model import LANGUAGES, NEGATIVES, ROOT, digest, read_bundle
from scripts.fetch_asl import read_range
from scripts.pipeline import first_event, materialize, prepare, rows_for, traces


def audit_rows(download=False, dataset="audit"):
    if dataset not in {"audit", "handshape"}:
        raise ValueError("Unknown audit collection")
    folder = ROOT / "datasets" / dataset
    with (folder / "sources.csv").open(encoding="utf-8", newline="") as file:
        sources = list(csv.DictReader(file))
    manifest = folder / "manifest.csv"
    if download:
        for row in sources:
            path = (folder / row["path"]).resolve()
            if not path.is_relative_to((folder / "clips").resolve()):
                raise ValueError("Unexpected control clip path")
            if path.is_file() and digest(path.read_bytes()) == row["sha256"]:
                continue
            data = read_range(row["archive"], int(row["offset"]), int(row["size"]))
            if digest(data) != row["sha256"]:
                raise ValueError(f"Source checksum changed for {path.name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            staged = path.with_suffix(".part")
            staged.write_bytes(data)
            staged.replace(path)
    rows = rows_for(manifest, "asl")
    by_path = {r["path"]: r for r in sources}
    if set(by_path) != {r["path"] for r in rows}:
        raise ValueError("Control manifest and source list differ")
    for row in rows:
        source = by_path[row["path"]]
        if (
            row["split"] != source.get("split", "test")
            or row["signer"] != source["signer"]
            or digest(row["file"].read_bytes()) != source["sha256"]
        ):
            raise ValueError("Invalid control recording or assignment")
        row["word"] = source["word"]
    return rows


def summarize(rows, model, protect_labels):
    meta, examples, ids = model
    counts = Counter()
    confusions = Counter()
    for row, trace, _ in traces(
        rows, examples, ids, meta.get("veto_ratio", 0), meta.get("index_minimum")
    ):
        label = row.get("word", row["label"])
        guess, _ = first_event(
            trace, meta["threshold"], meta["margin"], meta["confirmations"]
        )
        counts[label, "clips"] += 1
        if guess and protect_labels and guess == label:
            counts[label, "correct"] += 1
        elif guess:
            counts[label, "false"] += 1
            confusions[f"{label} -> {guess}"] += 1
    return {
        "per_label": {
            label: {
                metric: counts[label, metric]
                for metric in ("clips", "correct", "false")
            }
            for label in sorted({r.get("word", r["label"]) for r in rows})
        },
        "false_captions": sum(confusions.values()),
        "confusions": dict(confusions),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("language", choices=LANGUAGES)
    p.add_argument("--bundle", type=Path)
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Download and extract the selected audit collection without loading a model",
    )
    p.add_argument(
        "--handshape-audit",
        action="store_true",
        help="Include fresh Nose/Duck controls and additional target-sign recordings",
    )
    p.add_argument(
        "--prepare",
        action="store_true",
        help="Fetch pinned audit clips and prepare their features",
    )
    args = p.parse_args()
    if args.prepare_only:
        dataset = "handshape" if args.handshape_audit else "audit"
        prepare(audit_rows(True, dataset))
        return
    other = "asl" if args.language == "isl" else "isl"
    native = [
        r
        for r in rows_for(
            ROOT / "datasets" / args.language / "manifest.csv", args.language
        )
        if r["split"] == "test"
    ]
    foreign = [
        r
        for r in rows_for(ROOT / "datasets" / other / "manifest.csv", other)
        if r["split"] == "test" and r["label"] not in NEGATIVES
    ]
    independent = audit_rows(args.prepare)
    followup = audit_rows(args.prepare, "handshape") if args.handshape_audit else []
    if args.prepare:
        prepare(independent)
        prepare(followup)
    bundle = args.bundle or ROOT / "models" / args.language / "model.gv"
    model = read_bundle(bundle, args.language)
    results = {"language": args.language, "bundle_sha256": digest(bundle.read_bytes())}
    groups = [
        ("native", native),
        ("other_language", foreign),
        ("new_words", independent),
    ]
    if followup:
        train_ids = {
            r["signer"]
            for r in rows_for(ROOT / "datasets/asl/manifest.csv", "asl")
            if r["split"] == "train"
        }
        if train_ids & {r["signer"] for r in followup}:
            raise ValueError("Follow-up recordings contain an ASL training signer")
        groups.append(
            (
                "followup_words",
                [
                    r
                    for r in followup
                    if r["split"] == "test" and r["label"] in NEGATIVES
                ],
            )
        )
        groups.append(
            (
                "followup_target_signs",
                [
                    r
                    for r in followup
                    if r["split"] == "test" and r["label"] not in NEGATIVES
                ],
            )
        )
    for group, rows in groups:
        materialize(rows)
        results[group] = summarize(
            rows,
            model,
            group == "native"
            or (group == "followup_target_signs" and args.language == "asl"),
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
