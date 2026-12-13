"""Acquire additional ASL development clips without reopening either final test."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sqlite3

from ml.data import sha256, write_new
from ml.protocol import LEDGER, record_development
from scripts import acquire_asl_public as download

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".local/asl-development-v3"
BASELINE = ROOT / ".local/asl-only-v2/manifest.json"
METADATA = ROOT / ".local/public-asl-v1"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_identical(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Existing evidence differs: {path}")
    else:
        write_new(path, value)


def protected_snapshot():
    paths = []
    for name in ("public-pilot-v1", "asl-only-v2"):
        folder = ROOT / ".local" / name
        paths += [folder / "manifest.json", folder / "lock.json"]
        paths += [
            p
            for p in (folder / "rounds").rglob("*")
            if p.is_file() and p.suffix in (".json", ".pt", ".gvseq")
        ]
    paths += [ROOT / "ml/public-pilot-report.json", ROOT / "ml/asl-only-v2-report.json"]
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(paths)}


def select_additions(metadata, training_people, excluded_people, used_names):
    """Deterministic pre-download selection; no scores or video inspection."""
    if training_people & excluded_people:
        raise ValueError("Training people overlap protected validation/test people")
    selected = []
    for word in download.WORDS:
        seen = set()
        names = []
        for name in metadata[word]["train"]["orig_name"].values():
            if name in seen or Path(name).name != name or "/" in name or "\\" in name:
                raise ValueError("Duplicate or unsafe publisher filename")
            seen.add(name)
            person = download.signer(name, word)
            if person in training_people and name not in used_names:
                names.append((person, name))
        for person in sorted(training_people):
            limit = 4 if word in download.KNOWN else 2
            available = sorted(name for owner, name in names if owner == person)
            for name in available[:limit]:
                selected.append(
                    {
                        "word": word,
                        "signer": person,
                        "filename": name,
                        "archive": f"https://signdata.cc.gatech.edu/data/popsign_v1_0/game/train/{word}.tar",
                    }
                )
    if not selected:
        raise ValueError("No eligible additional development recordings")
    return selected


def plan():
    path = DEST / "acquisition-plan.json"
    if path.exists():
        result = read(path)
        verify_inputs(result)
        return result
    baseline = read(BASELINE)
    training = {
        r["signer"].removeprefix("popsign:")
        for r in baseline["samples"]
        if r["split"] == "train"
    }
    excluded = set()
    used = set()
    for name in ("public-asl-v1", "public-pilot-v1", "asl-only-v2"):
        for row in read(ROOT / ".local" / name / "manifest.json")["samples"]:
            if row["language"] != "asl":
                continue
            used.add(Path(row["video"]).name)
            if row["split"] != "train":
                excluded.add(row["signer"].removeprefix("popsign:"))
    history = []
    for corpus in ("asl", "audit", "handshape"):
        file = ROOT / "datasets" / corpus / "manifest.csv"
        history.append(file)
        with file.open(encoding="utf-8-sig", newline="") as stream:
            used.update(Path(row["path"]).name for row in csv.DictReader(stream))
    metadata = {
        word: read(METADATA / f"metadata-{word}.json") for word in download.WORDS
    }
    selected = select_additions(metadata, training, excluded, used)
    inputs = [
        BASELINE,
        *history,
        ROOT / ".local/public-asl-v1/manifest.json",
        *(METADATA / f"metadata-{word}.json" for word in download.WORDS),
    ]
    result = {
        "date": "2026-12-11",
        "status": "DEVELOPMENT_ONLY_NO_FINAL_COHORT",
        "source": download.SOURCE,
        "license": "CC BY 4.0",
        "selection": "First up to four unused publisher filenames per known word per existing training person; up to two per unknown word; fixed before download, no model scores",
        "known_labels": sorted(download.KNOWN),
        "unknown_words": ["airplane", "hat"],
        "training_people": sorted(training),
        "excluded_people": sorted(excluded),
        "clips": selected,
        "selected_counts": dict(Counter(r["word"] for r in selected)),
        "baseline_development_clips": sum(
            r["split"] != "test" for r in baseline["samples"]
        ),
        "input_hashes": {str(p.relative_to(ROOT)): sha256(p) for p in inputs},
        "protected_hashes": protected_snapshot(),
        "test_samples": 0,
        "new_test_group_verified": False,
        "experiment_ready": False,
    }
    write_new(path, result)
    return result


def verify_inputs(chosen):
    for name, digest in chosen["input_hashes"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Acquisition input changed: {name}")
    if protected_snapshot() != chosen["protected_hashes"]:
        raise ValueError("Closed study evidence changed")


def validate_development(rows, chosen, reserved_hashes):
    allowed = {"popsign:" + person for person in chosen["training_people"]}
    protected = {"popsign:" + person for person in chosen["excluded_people"]}
    ids, digests, people, groups = set(), set(), {}, {}
    for row in rows:
        if row["split"] not in ("train", "validation"):
            raise ValueError("Development acquisition must not include final test rows")
        if row["sha256"] in reserved_hashes:
            raise ValueError("Reserved final-test bytes cannot enter development")
        if row["split"] == "train" and (
            row["signer"] not in allowed or row["signer"] in protected
        ):
            raise ValueError("Ineligible training person")
        if row["id"] in ids or row["sha256"] in digests:
            raise ValueError(
                "Duplicate development recording; retain evidence for review"
            )
        ids.add(row["id"])
        digests.add(row["sha256"])
        for owners, key in ((people, "signer"), (groups, "recording_group")):
            if owners.setdefault(row[key], row["split"]) != row["split"]:
                raise ValueError("Development signer or recording group crosses splits")


def validate_receipts(acquired, chosen):
    expected = {r["filename"]: r for r in chosen["clips"]}
    if len(acquired) != len(expected) or {r["filename"] for r in acquired} != set(
        expected
    ):
        raise ValueError("Downloaded receipts do not match the fixed selection")
    for receipt in acquired:
        planned = expected[receipt["filename"]]
        if any(receipt.get(key) != value for key, value in planned.items()):
            raise ValueError("Downloaded receipt metadata differs from the fixed plan")
        destination = DEST / "clips/train" / planned["word"] / planned["filename"]
        if Path(receipt["video"]).resolve() != destination.resolve():
            raise ValueError("Downloaded receipt points outside its planned location")


def acquire():
    chosen = plan()
    download.DEST = DEST
    with ThreadPoolExecutor(max_workers=5) as pool:
        groups = list(
            pool.map(
                lambda word: download.fetch_word(word, chosen["clips"], "train"),
                download.WORDS,
            )
        )
    acquired = [r for group in groups for r in group]
    validate_receipts(acquired, chosen)
    rows = [r for r in read(BASELINE)["samples"] if r["split"] != "test"]
    for index, item in enumerate(
        sorted((r for g in groups for r in g), key=lambda r: r["filename"])
    ):
        rows.append(
            {
                "id": f"asl-dev-v3-{index:04d}",
                "language": "asl",
                "label": item["word"]
                if item["word"] in download.KNOWN
                else "__unknown__",
                "signer": "popsign:" + item["signer"],
                "signer_verified": True,
                "recording_group": "popsign:" + Path(item["filename"]).stem,
                "split": "train",
                "video": item["video"],
                "sha256": item["sha256"],
                "source": "popsign-v1",
                "never_used_for_development": False,
            }
        )
    with sqlite3.connect(LEDGER.as_uri() + "?mode=ro", uri=True) as connection:
        reserved = {
            row[0] for row in connection.execute("SELECT sha256 FROM reserved_test")
        }
    validate_development(rows, chosen, reserved)
    for row in rows:
        if sha256(Path(row["video"])) != row["sha256"]:
            raise ValueError(f"Development bytes changed: {row['id']}")
    verify_inputs(chosen)
    record_development(row["sha256"] for row in rows)
    doc = {
        "version": 1,
        "purpose": "research",
        "evidence_kind": "real_recordings",
        "status": "DEVELOPMENT_ONLY_NO_FINAL_COHORT",
        "experiment_ready": False,
        "identity_audit_complete": True,
        "identity_evidence": "Only publisher-identified PopSign v1 people; retain original development split; exclude all historical test people from new training selection",
        "sources": read(BASELINE)["sources"],
        "samples": rows,
        "acquisition_plan_sha256": sha256(DEST / "acquisition-plan.json"),
        "limitations": [
            "No fresh independent final cohort verified",
            "Three candidate signs only; no accuracy claim",
            "Development-only inventory intentionally cannot pass the three-split training audit",
        ],
    }
    save_identical(DEST / "development-inventory.json", doc)
    report = {
        "date": "2026-12-11",
        "status": doc["status"],
        "experiment_ready": False,
        "additional_clips": len(chosen["clips"]),
        "additional_counts": chosen["selected_counts"],
        "total_development_clips": len(rows),
        "split_counts": dict(Counter(r["split"] for r in rows)),
        "training_label_counts": dict(
            Counter(r["label"] for r in rows if r["split"] == "train")
        ),
        "train_people": len({r["signer"] for r in rows if r["split"] == "train"}),
        "validation_people": len(
            {r["signer"] for r in rows if r["split"] == "validation"}
        ),
        "new_final_clips": 0,
        "new_training_runs": 0,
        "video_decodes": 0,
        "closed_evidence_unchanged": True,
        "reserved_test_hash_overlap": 0,
        "inventory_sha256": sha256(DEST / "development-inventory.json"),
        "acquisition_plan_sha256": sha256(DEST / "acquisition-plan.json"),
        "download_bytes": sum(r["bytes"] for g in groups for r in g),
        "enabled_signs": [],
    }
    save_identical(DEST / "acquisition-report.json", report)
    save_identical(ROOT / "ml/asl-development-v3-acquisition.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "acquire"))
    args = parser.parse_args()
    if args.action == "plan":
        chosen = plan()
        print(
            json.dumps({"counts": chosen["selected_counts"], "test_clips": 0}, indent=2)
        )
    else:
        acquire()
