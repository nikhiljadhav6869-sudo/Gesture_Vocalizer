"""Step 2 data preparation, shared training, language fine-tuning and ONNX candidates."""

import argparse
import csv
import json
from pathlib import Path

from .data import audit, lock, prepare, split_inventory, write_new

ROOT = Path(__file__).resolve().parents[1]


def inventory():
    """Report actual local files without converting old test data into fresh evidence."""
    result = {
        "status": "DATA_REVIEW_REQUIRED",
        "scope": "Legacy app corpus; public research pilot is reported separately below",
        "ready_for_new_training": False,
        "languages": {},
    }
    for language in ("isl", "asl"):
        path = ROOT / "datasets" / language / "manifest.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        result["languages"][language] = {
            "status": "NOT TESTED",
            "manifest": str(path),
            "samples": len(rows),
            "missing_files": sum(
                not (path.parent / row["path"]).is_file() for row in rows
            ),
            "labels": sorted({r["label"] for r in rows}),
            "split_counts": {
                split: sum(r["split"] == split for r in rows)
                for split in ("train", "validation", "test")
            },
            "blockers": [
                "Existing held-out clips have informed development; acquire a fresh locked test set"
            ]
            + (
                [
                    "Recording groups are not independently verified signer identities",
                    "Legacy INCLUDE data lacks verified person IDs; public ISL500 research subset is audited separately",
                ]
                if language == "isl"
                else []
            ),
            "license_review": "CC BY 4.0 confirmed from original publisher; see datasets/multilingual/data-review-step3.json",
        }
    pilot = ROOT / ".local/public-pilot-v1/manifest.json"
    if pilot.exists():
        result["public_pilot"] = {
            "manifest": str(pilot),
            "audit": audit(pilot),
            "commercial_use": "Prohibited by ISL500 terms for this shared research model",
            "progress": str(ROOT / "upgrade-progress.json"),
            "qualification": "Pilot only; see manifest limitations, including prior ASL test-person exposure",
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    local = commands.add_parser(
        "inventory", help="Read-only audit of existing data limitations"
    )
    local.add_argument("--output", type=Path)
    command = commands.add_parser(
        "split", help="Assign whole signers from a reviewed unsplit inventory"
    )
    command.add_argument("--inventory", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--seed", type=int, default=42)
    for name in ("audit", "lock"):
        command = commands.add_parser(name)
        command.add_argument("--manifest", type=Path, required=True)
        if name == "lock":
            command.add_argument("--output", type=Path, required=True)
    command = commands.add_parser("prepare", help="Extract training/validation only")
    command.add_argument("--lock", type=Path, required=True)
    command.add_argument("--cache", type=Path, required=True)
    command.add_argument("--workers", type=int, default=1)
    for name in ("train-shared", "finetune"):
        command = commands.add_parser(name)
        command.add_argument("--lock", type=Path, required=True)
        command.add_argument("--cache", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--epochs", type=int, default=10)
        command.add_argument("--batch-size", type=int, default=16)
        command.add_argument("--seed", type=int, default=42)
        if name == "train-shared":
            command.add_argument(
                "--architecture", choices=("gru", "tcn", "transformer"), default="gru"
            )
        else:
            command.add_argument("--base", type=Path, required=True)
            command.add_argument("--language", choices=("isl", "asl"), required=True)
    command = commands.add_parser(
        "export", help="Export a disabled, NOT TESTED ONNX pack"
    )
    command.add_argument("--checkpoint", type=Path, required=True)
    command.add_argument("--language", choices=("isl", "asl"), required=True)
    command.add_argument("--output", type=Path, required=True)
    command = commands.add_parser("inspect-pack")
    command.add_argument("path", type=Path)
    command = commands.add_parser(
        "experiment-start", help="Claim a locked dataset and freeze the five-round plan"
    )
    command.add_argument("--lock", type=Path, required=True)
    command.add_argument("--cache", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--epochs", type=int, default=10)
    command.add_argument("--batch-size", type=int, default=16)
    command.add_argument("--seed", type=int, default=42)
    for name in ("experiment-run", "experiment-status", "experiment-final"):
        command = commands.add_parser(name)
        command.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "inventory":
            result = inventory()
            if args.output:
                write_new(args.output, result)
        elif args.command == "split":
            result = split_inventory(args.inventory, args.output, args.seed)
        elif args.command == "audit":
            result = audit(args.manifest)
        elif args.command == "lock":
            lock(args.manifest, args.output)
            result = {"locked": str(args.output), "test_predictions": 0}
        elif args.command == "prepare":
            result = prepare(args.lock, args.cache, workers=args.workers)
        elif args.command in ("train-shared", "finetune"):
            from .training import train

            result = train(
                args.lock,
                args.cache,
                args.output,
                epochs=args.epochs,
                batch_size=args.batch_size,
                seed=args.seed,
                architecture=getattr(args, "architecture", "gru"),
                base=getattr(args, "base", None),
                language=getattr(args, "language", None),
            )
        elif args.command == "export":
            from .packs import export

            result = export(args.checkpoint, args.language, args.output)
        elif args.command.startswith("experiment-"):
            from . import experiment

            if args.command == "experiment-start":
                result = experiment.start(
                    args.lock,
                    args.cache,
                    args.output,
                    args.epochs,
                    args.batch_size,
                    args.seed,
                )
            elif args.command == "experiment-run":
                result = experiment.run(args.path)
            elif args.command == "experiment-final":
                result = experiment.final_score(args.path)
            else:
                experiment.verify(args.path)
                result = experiment.status(args.path)
        else:
            from .packs import read_candidate

            result = read_candidate(args.path)[0]
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, FileNotFoundError, FileExistsError, KeyError) as error:
        parser.exit(2, f"Pipeline stopped: {error}\n")


if __name__ == "__main__":
    main()
