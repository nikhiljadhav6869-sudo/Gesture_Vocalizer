"""Sample original training videos for a separate live-rule transfer check."""

import argparse
from collections import Counter
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from backend.features import CONFIG, Extractor, read_clip
from backend.model import ROOT, digest


DATA = ROOT / ".local" / "asl-development-v3"
CACHE = ROOT / ".local" / "live-probe"


def selection(*, followup=False, remaining=False, controls=False):
    """Group training recordings by signer and word, in ID order."""
    if sum((followup, remaining, controls)) > 1:
        raise ValueError("Choose one sample")
    raw = (DATA / "development-inventory.json").read_bytes()
    evidence = json.loads((ROOT / "ml/asl-development-v3-acquisition.json").read_text())
    if digest(raw) != evidence["inventory_sha256"]:
        raise ValueError("Development inventory hash changed")
    chosen = {}
    folder = (ROOT / ".local/public-asl-v1" if controls else DATA) / "clips/train"
    for item in sorted(json.loads(raw)["samples"], key=lambda s: s["id"]):
        if controls:
            if not (
                item["id"].startswith("asl-fresh-")
                and item["split"] == "train"
                and item["label"] == "__unknown__"
            ):
                continue
        elif not item["id"].startswith("asl-dev-v3-"):
            continue
        path = Path(item["video"]).resolve()
        if (
            item["split"] != "train"
            or item["language"] != "asl"
            or not item["signer_verified"]
            or not path.is_relative_to(folder.resolve())
        ):
            raise ValueError("Only verified ASL training recordings allowed")
        word = path.parent.name
        if word not in {"book", "drink", "shhh", "airplane", "hat"}:
            raise ValueError("Unexpected word")
        if item["label"] != ("__unknown__" if word in {"hat", "airplane"} else word):
            raise ValueError("Word and label disagree")
        chosen.setdefault((item["signer"], word), []).append(item)
    if controls:
        return [item for group in chosen.values() for item in group]
    if remaining:
        return [item for group in chosen.values() for item in group[2:]]
    index = int(followup)
    return [group[index] for group in chosen.values() if len(group) > index]


def probe_rows(
    prepare=False,
    start=0,
    *,
    followup=False,
    remaining=False,
    controls=False,
    stop=None,
):
    tracker = None
    rows = []
    try:
        items = selection(followup=followup, remaining=remaining, controls=controls)[
            start:stop
        ]
        for i, item in enumerate(items, 1):
            path = Path(item["video"])
            checksum = digest(path.read_bytes())
            if checksum != item["sha256"]:
                raise ValueError("Source mismatch for " + item["id"])
            key = digest((checksum + json.dumps(CONFIG, sort_keys=True)).encode())
            cache = CACHE / (key + ".npz")
            if not cache.exists() and prepare:
                if tracker is None:
                    tracker = Extractor()
                frames = read_clip(path, tracker)
                CACHE.mkdir(parents=True, exist_ok=True)
                temp = cache.with_suffix(f".{uuid4().hex}.partial.npz")
                np.savez_compressed(temp, frames=frames, source_hash=checksum)
                temp.replace(cache)
            with np.load(cache, allow_pickle=False) as stored:
                if str(stored["source_hash"]) != checksum:
                    raise ValueError("Cache source mismatch")
                rows.append(
                    dict(
                        item,
                        path=item["id"],
                        word=path.parent.name,
                        frames=stored["frames"],
                    )
                )
            if prepare and (i == 1 or i % 10 == 0 or i == len(items)):
                print(f"Prepared {i}/{len(items)}", flush=True)
    finally:
        if tracker is not None:
            tracker.close()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--followup", action="store_true", help="Use second recordings")
    group.add_argument(
        "--remaining", action="store_true", help="Use recordings after the first two"
    )
    group.add_argument(
        "--controls", action="store_true", help="Use earlier training controls"
    )
    args = parser.parse_args()
    sample = {
        "followup": args.followup,
        "remaining": args.remaining,
        "controls": args.controls,
    }
    print(
        Counter(Path(s["video"]).parent.name for s in selection(**sample)),
        flush=True,
    )
    if args.prepare:
        probe_rows(prepare=True, **sample)
