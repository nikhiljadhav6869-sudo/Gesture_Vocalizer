"""Acquire a preselected PopSign holdout without decoding or scoring test videos.

Existing training/validation recordings are retained. Every new test selection is
fixed from publisher metadata before any bytes are downloaded. This is a small
isolated-word research subset, not evidence of ASL-wide support.
"""

import csv
import json
from pathlib import Path
import re
import tarfile
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

from ml.data import audit, read_manifest, sha256, write_new
from scripts.fetch_asl import read_range

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".local/public-asl-v1"
WORDS = ("book", "drink", "shhh", "airplane", "hat")
KNOWN = {"book", "drink", "shhh"}
SOURCE = "https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/index.html"


def signer(filename, word):
    match = re.fullmatch(
        r"(?:gtsignstudy)?([\w.]+)-" + re.escape(word) + r"-[\d_.-]+\.mp4", filename
    )
    if not match:
        raise ValueError(f"Unexpected publisher filename: {filename}")
    return match[1]


def plan():
    plan_path = DEST / "acquisition-plan.json"
    if plan_path.exists():
        return json.loads(plan_path.read_text(encoding="utf-8"))
    used, training_people = set(), set()
    previous = []
    for corpus in ("asl", "audit", "handshape"):
        path = ROOT / "datasets" / corpus / "manifest.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        used.update(Path(r["path"]).name for r in rows)
        if corpus == "asl":
            previous = [r for r in rows if r["split"] in ("train", "validation")]
            training_people.update(r["signer"] for r in previous)
    selected = []
    for word in WORDS:
        url = f"https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/game/{word}/index.html"
        snapshot = DEST / f"metadata-{word}.json"
        if snapshot.exists():
            metadata = json.loads(snapshot.read_text(encoding="utf-8"))
        else:
            with urlopen(url, timeout=30) as response:
                html = response.read().decode("utf-8")
            match = re.search(r"sourceMap=JSON.parse\('(.+?)'\)", html)
            if not match:
                raise ValueError("Publisher metadata format changed")
            metadata = json.loads(match[1])
            write_new(snapshot, metadata)
        people = {}
        for name in sorted(metadata["test"]["orig_name"].values()):
            person = signer(name, word)
            if person in training_people:
                raise ValueError(
                    "Publisher test signer overlaps local training/validation"
                )
            if name not in used:
                people.setdefault(person, []).append(name)
        if len(people) < 3 or any(len(names) < 2 for names in people.values()):
            raise ValueError(f"Insufficient unused test recordings for {word}")
        for person, names in sorted(people.items()):
            for name in names[:2]:
                selected.append(
                    {
                        "word": word,
                        "signer": person,
                        "filename": name,
                        "archive": f"https://signdata.cc.gatech.edu/data/popsign_v1_0/game/test/{word}.tar",
                    }
                )
    result = {
        "purpose": "Research acquisition, no recognition results",
        "selection": "First two previously unused filenames per publisher test signer per word, sorted lexically",
        "source": SOURCE,
        "license": "CC BY 4.0",
        "test_clips": selected,
        "development_clips": previous,
        "caveat": "Other recordings of the publisher test signers were used in earlier app development. These new recordings are untouched; this is not a wholly new participant cohort.",
    }
    write_new(plan_path, result)
    return result


def unknown_training_plan(chosen):
    """Add missing unknown training examples without altering the test selection."""
    output = DEST / "unknown-training-plan.json"
    if output.exists():
        return json.loads(output.read_text(encoding="utf-8"))
    people = {r["signer"] for r in chosen["development_clips"] if r["split"] == "train"}
    selected = []
    for word in ("airplane", "hat"):
        metadata = json.loads(
            (DEST / f"metadata-{word}.json").read_text(encoding="utf-8")
        )
        for person in sorted(people):
            names = sorted(
                n
                for n in metadata["train"]["orig_name"].values()
                if signer(n, word) == person
            )
            for name in names[:2]:
                selected.append(
                    {
                        "word": word,
                        "signer": person,
                        "filename": name,
                        "archive": f"https://signdata.cc.gatech.edu/data/popsign_v1_0/game/train/{word}.tar",
                    }
                )
    if len({row["signer"] for row in selected}) < 3:
        raise ValueError(
            "Unknown training examples require at least three training people"
        )
    write_new(output, selected)
    return selected


def fetch_word(word, selected, split="test"):
    targets = {r["filename"]: r for r in selected if r["word"] == word}
    folder = DEST / "clips" / word if split == "test" else DEST / "clips" / split / word
    completed = {}
    for name in targets:
        receipt = folder / (name + ".json")
        if receipt.exists():
            row = json.loads(receipt.read_text(encoding="utf-8"))
            if sha256(folder / name) != row["sha256"]:
                raise ValueError("Previously downloaded video changed")
            completed[name] = row
    if len(completed) == len(targets):
        return list(completed.values())
    offset, headers = 0, 0
    url = next(iter(targets.values()))["archive"]
    while len(completed) < len(targets):
        raw = read_range(url, offset, 512)
        if not any(raw):
            break
        entry = tarfile.TarInfo.frombuf(raw, "utf-8", "strict")
        start = offset + 512
        offset = start + (entry.size + 511) // 512 * 512
        headers += 1
        if headers > 5000:
            raise ValueError("Archive header limit exceeded")
        name = Path(entry.name).name
        if not entry.isfile() or name not in targets or name in completed:
            continue
        if entry.size > 40_000_000:
            raise ValueError("Unexpectedly large video; inspect before download")
        content = read_range(url, start, entry.size)
        if content[4:8] != b"ftyp":
            raise ValueError("Downloaded content is not an MP4")
        destination = folder / name
        folder.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if destination.read_bytes() != content:
                raise ValueError(
                    "Incomplete prior download retained; inspect it before resuming"
                )
        else:
            with destination.open("xb") as stream:
                stream.write(content)
        row = {
            **targets[name],
            "video": str(destination),
            "sha256": sha256(destination),
            "offset": start,
            "bytes": len(content),
        }
        write_new(folder / (name + ".json"), row)
        completed[name] = row
        print(
            f"Acquired {word}: {len(completed)}/{len(targets)} {split} recordings",
            flush=True,
        )
    if len(completed) != len(targets):
        raise ValueError(
            "Some preselected recordings are missing; do not discard or substitute them"
        )
    return list(completed.values())


def main():
    chosen = plan()
    print(
        f"Plan fixed: {len(chosen['test_clips'])} test recordings; no test decoding",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=5) as pool:
        acquired = list(
            pool.map(lambda word: fetch_word(word, chosen["test_clips"]), WORDS)
        )
    negative_plan = unknown_training_plan(chosen)
    with ThreadPoolExecutor(max_workers=2) as pool:
        negatives = list(
            pool.map(
                lambda word: fetch_word(word, negative_plan, "train"),
                ("airplane", "hat"),
            )
        )
    rows = []
    for index, item in enumerate(chosen["development_clips"]):
        video = ROOT / "datasets/asl" / item["path"]
        rows.append(
            {
                "id": f"asl-dev-{index:04d}",
                "language": "asl",
                "label": item["label"] if item["label"] in KNOWN else "__unknown__",
                "signer": "popsign:" + item["signer"],
                "signer_verified": True,
                "recording_group": "popsign:" + video.stem.removesuffix("-rest"),
                "split": item["split"],
                "video": str(video),
                "sha256": sha256(video),
                "source": "popsign-v1",
                "never_used_for_development": False,
            }
        )
    downloaded = [(r, "test") for group in acquired for r in group]
    downloaded += [(r, "train") for group in negatives for r in group]
    for index, (item, split) in enumerate(
        sorted(downloaded, key=lambda pair: pair[0]["filename"])
    ):
        rows.append(
            {
                "id": f"asl-fresh-{index:04d}",
                "language": "asl",
                "label": item["word"] if item["word"] in KNOWN else "__unknown__",
                "signer": "popsign:" + item["signer"],
                "signer_verified": True,
                "recording_group": "popsign:" + Path(item["filename"]).stem,
                "split": split,
                "video": item["video"],
                "sha256": item["sha256"],
                "source": "popsign-v1",
                "never_used_for_development": split == "test",
            }
        )
    doc = {
        "version": 1,
        "purpose": "research",
        "evidence_kind": "real_recordings",
        "identity_audit_complete": True,
        "identity_evidence": SOURCE
        + " documents publisher participant IDs; only PopSign is used in this manifest",
        "sources": {
            "popsign-v1": {
                "url": SOURCE,
                "license": "CC BY 4.0",
                "license_evidence": SOURCE,
                "license_reviewed": True,
                "training_allowed": True,
                "commercial_allowed": True,
            }
        },
        "samples": rows,
        "cohort_caveat": chosen["caveat"],
        "acquisition_plan_sha256": sha256(DEST / "acquisition-plan.json"),
    }
    output = DEST / "manifest.json"
    read_manifest(output, document=doc)
    if not output.exists():
        write_new(output, doc)
    elif json.loads(output.read_text(encoding="utf-8")) != doc:
        raise ValueError("Existing manifest differs; refusing to overwrite")
    report = audit(output)
    report["test_videos_decoded"] = False
    report["cohort_caveat"] = chosen["caveat"]
    if not (DEST / "acquisition-report.json").exists():
        write_new(DEST / "acquisition-report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
