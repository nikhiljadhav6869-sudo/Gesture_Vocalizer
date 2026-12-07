"""Auditable identities, content hashes and an immutable experiment manifest."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .landmarks import CONFIG, Extractor, read_clip, validate_frames

UNKNOWN = "__unknown__"
LANGUAGES = {"isl", "asl"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_manifest(path, document=None):
    path = Path(path).resolve()
    doc = (
        document
        if document is not None
        else json.loads(path.read_text(encoding="utf-8-sig"))
    )
    if doc.get("version") != 1 or doc.get("purpose") not in ("research", "commercial"):
        raise ValueError("Manifest requires version 1 and research/commercial purpose")
    if doc.get("evidence_kind", "real_recordings") not in (
        "real_recordings",
        "software_fixture",
    ):
        raise ValueError("Unknown evidence kind")
    rows = doc.get("samples", [])
    if not rows:
        raise ValueError(
            "No real samples in manifest; data acquisition/review is required"
        )
    if doc.get("identity_audit_complete") is not True or not doc.get(
        "identity_evidence"
    ):
        raise ValueError("Cross-source signer identity audit and evidence are required")
    ids, hashes, signers, groups, labels = set(), set(), {}, {}, {}
    for row in rows:
        for key in (
            "id",
            "language",
            "label",
            "signer",
            "recording_group",
            "split",
            "video",
            "sha256",
            "source",
        ):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Sample requires nonempty {key}")
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", row["id"]):
            raise ValueError("Sample IDs must be safe filenames")
        if row["language"] not in LANGUAGES:
            raise ValueError("Only ISL and ASL are allowed until both pass")
        if row["label"].startswith("__") and row["label"] != UNKNOWN:
            raise ValueError(
                "Map idle/negative controls to the explicit __unknown__ class"
            )
        if row["split"] not in ("train", "validation", "test"):
            raise ValueError("Unknown split")
        if row.get("signer_verified") is not True:
            raise ValueError(f"Unverified signer for {row['id']}")
        if row["split"] == "test" and row.get("never_used_for_development") is not True:
            raise ValueError(
                "Test samples must be fresh and never used for development"
            )
        if row["id"] in ids or row["sha256"] in hashes:
            raise ValueError("Duplicate sample or identical video across manifest")
        ids.add(row["id"])
        hashes.add(row["sha256"])
        for owners, key in ((signers, "signer"), (groups, "recording_group")):
            if owners.setdefault(row[key], row["split"]) != row["split"]:
                raise ValueError(f"{key} occurs across splits: {row[key]}")
        source = doc.get("sources", {}).get(row["source"], {})
        if (
            source.get("license_reviewed") is not True
            or source.get("training_allowed") is not True
            or not all(source.get(k) for k in ("url", "license", "license_evidence"))
        ):
            raise ValueError(f"Source terms need review: {row['source']}")
        if (
            doc["purpose"] == "commercial"
            and source.get("commercial_allowed") is not True
        ):
            raise ValueError(f"Commercial training not authorized: {row['source']}")
        file = (path.parent / row["video"]).resolve()
        if not file.is_file() or sha256(file) != row["sha256"]:
            raise ValueError(f"Video missing or changed: {row['id']}")
        labels.setdefault(row["language"], {}).setdefault(row["split"], set()).add(
            row["label"]
        )
    for language, splits in labels.items():
        if set(splits) != {"train", "validation", "test"}:
            raise ValueError(f"Three signer-disjoint splits required for {language}")
        if not (splits["train"] == splits["validation"] == splits["test"]):
            raise ValueError(
                f"Every label must occur in each split for {language}; do not drop hard samples"
            )
        if UNKNOWN not in splits["train"] or len(splits["train"]) < 2:
            raise ValueError(
                f"Real unknown controls and known signs required for {language}"
            )
    return doc


def split_inventory(inventory, output, seed=42):
    """Assign whole verified people once, before training, retaining every sample."""
    inventory, output = Path(inventory).resolve(), Path(output).resolve()
    doc = json.loads(inventory.read_text(encoding="utf-8-sig"))
    rows = doc.get("samples", [])
    if not rows or any(r.get("split") not in (None, "") for r in rows):
        raise ValueError(
            "Splitter requires an unsplit inventory; existing test assignments cannot be changed"
        )
    signers = sorted({r["signer"] for r in rows})
    if len(signers) < 3:
        raise ValueError(
            "At least three verified people are needed for disjoint splits"
        )
    rng = np.random.default_rng(seed)
    # Do not assign people with development-exposed recordings to the final test.
    fresh = [
        s
        for s in signers
        if all(
            r.get("never_used_for_development") is True
            for r in rows
            if r["signer"] == s
        )
    ]
    people = {
        lang: {r["signer"] for r in rows if r["language"] == lang}
        for lang in sorted({r["language"] for r in rows})
    }
    test, validation = set(), set()
    for lang, members in people.items():
        holdout = max(1, round(len(members) * 0.2))
        needed = max(0, holdout - len(test & members))
        choices = sorted(set(fresh) & members - test)
        if len(choices) < needed:
            raise ValueError(f"Insufficient fresh signers for {lang} final test")
        test.update(rng.permutation(choices)[:needed])
    for members in people.values():
        holdout = max(1, round(len(members) * 0.2))
        needed = max(0, holdout - len(validation & members))
        choices = sorted(members - test - validation)
        validation.update(rng.permutation(choices)[:needed])
    for row in rows:
        row["split"] = (
            "test"
            if row["signer"] in test
            else "validation"
            if row["signer"] in validation
            else "train"
        )
        row["video"] = str((inventory.parent / row["video"]).resolve())
    doc["split_procedure"] = {
        "seed": seed,
        "method": "whole-person 60/20/20 approximately; fresh test signers only",
        "input_sha256": sha256(inventory),
        "samples_retained": len(rows),
    }
    # Coverage must be met without removing labels or recordings. Do not search based on model scores.
    read_manifest(output, document=doc)
    write_new(output, doc)
    return audit(output)


def audit(path):
    doc = read_manifest(path)
    result = {
        "manifest_sha256": sha256(path),
        "languages": {},
        "status": "DATA_CHECKS_PASSED",
    }
    for language in sorted({r["language"] for r in doc["samples"]}):
        result["languages"][language] = {}
        for split in ("train", "validation", "test"):
            rows = [
                r
                for r in doc["samples"]
                if r["language"] == language and r["split"] == split
            ]
            result["languages"][language][split] = {
                "samples": len(rows),
                "signers": len({r["signer"] for r in rows}),
                "labels": sorted({r["label"] for r in rows}),
            }
    return result


def lock(manifest, output):
    read_manifest(manifest)
    write_new(
        output,
        {
            "version": 1,
            "manifest": str(Path(manifest).resolve()),
            "manifest_sha256": sha256(manifest),
            "preprocessing": CONFIG,
            "policy": {
                "pass_top1": 0.85,
                "max_rounds": 5,
                "minimum_improvement_percentage_points": 1.0,
                "test_use": "final_scoring_only",
                "deaf_verification_required": True,
            },
        },
    )


def locked_data(lock_path):
    locked = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    if locked.get("version") != 1 or locked.get("preprocessing") != CONFIG:
        raise ValueError("Incompatible lock/preprocessing")
    if sha256(locked["manifest"]) != locked["manifest_sha256"]:
        raise ValueError("Locked manifest was changed")
    if locked.get("policy") != {
        "pass_top1": 0.85,
        "max_rounds": 5,
        "minimum_improvement_percentage_points": 1.0,
        "test_use": "final_scoring_only",
        "deaf_verification_required": True,
    }:
        raise ValueError("Locked policy was changed")
    return locked, read_manifest(locked["manifest"])


def cache_path(cache, row):
    return Path(cache) / (
        fingerprint({"video": row["sha256"], "features": CONFIG}) + ".npz"
    )


def prepare(lock_path, cache, workers=1):
    locked, doc = locked_data(lock_path)
    if not 1 <= workers <= 4:
        raise ValueError("Preparation supports one to four CPU workers")
    rows = [row for row in doc["samples"] if row["split"] != "test"]
    if workers == 1:
        count = prepare_rows(locked["manifest"], rows, cache)
    else:
        from concurrent.futures import ProcessPoolExecutor

        # Each hash belongs to exactly one worker; final videos are never queued.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [
                pool.submit(prepare_rows, locked["manifest"], rows[i::workers], cache)
                for i in range(workers)
            ]
            count = sum(job.result() for job in jobs)
    return {"prepared": count, "test_extraction": False}


def prepare_rows(manifest, rows, cache):
    graph = None
    count = 0
    try:
        # The final test videos are only content-hashed. No extraction or prediction here.
        for row in rows:
            if row["split"] == "test":
                raise ValueError("Test clips must never enter feature preparation")
            target = cache_path(cache, row)
            if target.exists():
                load_frames(cache, row)
                continue
            if graph is None:
                graph = Extractor()
            frames = read_clip(Path(manifest).parent / row["video"], graph)
            # Keep failed detections as zero frames. Never quietly discard difficult clips.
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                np.savez_compressed(
                    stream,
                    frames=frames,
                    source_hash=row["sha256"],
                    schema=CONFIG["schema"],
                )
            count += 1
            print(f"Prepared {row['id']}: {len(frames)} frames", flush=True)
    finally:
        if graph is not None:
            graph.close()
    return count


def load_frames(cache, row):
    if row["split"] == "test":
        raise ValueError("Final test access is unavailable in Step 2")
    with np.load(cache_path(cache, row), allow_pickle=False) as saved:
        if (
            str(saved["source_hash"]) != row["sha256"]
            or str(saved["schema"]) != CONFIG["schema"]
        ):
            raise ValueError("Stale feature cache")
        return validate_frames(saved["frames"])
