"""Acquire a fixed, research-only ISL500 pilot using publisher signer folders.

No test videos are decoded. This does not certify sign labels or model accuracy.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from ml.data import audit, read_manifest, sha256, write_new

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".local/public-isl-v1"
REPOSITORY = "https://huggingface.co/datasets/ISL500/ISL-DATA"
REVISION = "bf1fc5a65ce5ccccdd25eba01f55558db2ccbf32"
LABELS = {
    "Hello": "hello",
    "Thankyou": "thank_you",
    "Book": "__unknown__",
    "Water": "__unknown__",
}


def metadata(person):
    path = DEST / "metadata" / f"{person}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    url = f"https://huggingface.co/api/datasets/ISL500/ISL-DATA/tree/{REVISION}/Videos/{person}?limit=1000"
    with urlopen(url, timeout=60) as response:
        if response.headers.get("Link"):
            raise ValueError("Listing is paginated; do not silently omit files")
        value = json.load(response)
    write_new(path, value)
    return value


def plan():
    path = DEST / "acquisition-plan.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    people = [f"User{i:03d}" for i in range(1, 16)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        listings = list(pool.map(metadata, people))
    selected = []
    for index, (person, files) in enumerate(zip(people, listings)):
        split = "train" if index < 9 else "validation" if index < 12 else "test"
        for word, label in LABELS.items():
            matches = [
                f
                for f in files
                if Path(f["path"]).name.startswith(word + "__")
                and f["path"].endswith(".mp4")
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one publisher video for {word}/{person}; review metadata"
                )
            item = matches[0]
            if not item.get("lfs", {}).get("oid") or item["size"] > 100_000_000:
                raise ValueError("Missing source hash or unexpectedly large file")
            selected.append(
                {
                    "path": item["path"],
                    "bytes": item["size"],
                    "sha256": item["lfs"]["oid"],
                    "signer": person,
                    "split": split,
                    "word": word,
                    "label": label,
                }
            )
    value = {
        "source": REPOSITORY,
        "revision": REVISION,
        "license": "Research and academic use only; commercial permission required",
        "selection": "All published videos for Hello/Thankyou and Book/Water unknown controls, across all 15 publisher signer folders",
        "split_policy": "User001-009 train; User010-012 validation; User013-015 test, fixed before decoding any videos",
        "limitations": [
            "One video per selected word per signer is a small pilot, not evidence of broad ISL support",
            "Publisher person-dependent mapping files are not used as our split",
            "Label quality and signing variants have not been reviewed by Deaf signers",
        ],
        "clips": selected,
    }
    write_new(path, value)
    return value


def fetch(item):
    output = DEST / item["path"]
    if output.exists():
        if sha256(output) != item["sha256"]:
            raise ValueError(f"Existing file differs from publisher hash: {output}")
        return
    url = REPOSITORY + "/resolve/" + REVISION + "/" + quote(item["path"], safe="/")
    with urlopen(url, timeout=90) as response:
        content = response.read(item["bytes"] + 1)
    import hashlib

    if (
        len(content) != item["bytes"]
        or hashlib.sha256(content).hexdigest() != item["sha256"]
    ):
        raise ValueError(
            "Download does not match publisher size/hash; no sample substitution"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(content)
    print(f"Acquired {item['signer']} {item['word']} ({item['split']})", flush=True)


def main():
    chosen = plan()
    print(
        f"Fixed ISL plan: {len(chosen['clips'])} videos, {sum(r['bytes'] for r in chosen['clips'])} bytes; research only",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, chosen["clips"]))
    doc = {
        "version": 1,
        "purpose": "research",
        "evidence_kind": "real_recordings",
        "identity_audit_complete": True,
        "identity_evidence": REPOSITORY
        + "/blob/"
        + REVISION
        + "/README.md documents 15 distinct users; source folder names retained, no other ISL source mixed",
        "sources": {
            "isl500": {
                "url": REPOSITORY,
                "license": chosen["license"],
                "license_evidence": REPOSITORY + "/blob/" + REVISION + "/README.md",
                "license_reviewed": True,
                "training_allowed": True,
                "commercial_allowed": False,
            }
        },
        "samples": [
            {
                "id": f"isl-public-{i:04d}",
                "language": "isl",
                "label": r["label"],
                "signer": "isl500:" + r["signer"],
                "signer_verified": True,
                "recording_group": "isl500:" + r["path"],
                "split": r["split"],
                "video": str(DEST / r["path"]),
                "sha256": r["sha256"],
                "source": "isl500",
                "never_used_for_development": r["split"] == "test",
            }
            for i, r in enumerate(chosen["clips"])
        ],
        "limitations": chosen["limitations"],
        "acquisition_plan_sha256": sha256(DEST / "acquisition-plan.json"),
    }
    output = DEST / "manifest.json"
    read_manifest(output, document=doc)
    if not output.exists():
        write_new(output, doc)
    elif json.loads(output.read_text(encoding="utf-8")) != doc:
        raise ValueError("Manifest already exists with different content")
    report = audit(output)
    report.update(
        {
            "test_videos_decoded": False,
            "commercial_allowed": False,
            "limitations": chosen["limitations"],
        }
    )
    if not (DEST / "acquisition-report.json").exists():
        write_new(DEST / "acquisition-report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
