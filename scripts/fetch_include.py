"""Download the CC BY INCLUDE subset of a versioned, normalized ISL collection."""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import os
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import urlopen
import cv2

ROOT = Path(__file__).resolve().parents[1]
REVISION = "7bdd9f3664fda0290009c5e75a9339607325b958"
BASE = f"https://huggingface.co/datasets/Angirekula/isl-isolated-40words/resolve/{REVISION}/"
TARGET = ROOT / "datasets" / "isl" / "clips"
GROUPS = {
    "hello": ("AAAA", "BBB", "CCC", "DDDD", "EEEE", "FFF"),
    "okay": ("AAAA", "BBB", "CCC", "DDDD", "EEEE", "FFF"),
    "thank_you": ("FFF", "BBB", "AAAA", "CCC", "DDDD", "EEEE"),
}
SPLIT = {
    "A": "train",
    "B": "validation",
    "C": "test",
    "D": "train",
    "E": "train",
    "F": "test",
}
REST = {
    570: (1.46, 1.95),
    611: (1.85, 2.38),
    573: (2.00, 2.70),
    584: (1.58, 1.98),
    618: (1.82, 2.37),
}


def transcode(src, dest, start=0, end=None):
    dest.parent.mkdir(exist_ok=True, parents=True)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(5)
    width = 480
    size = (width, 2 * round(width * cap.get(4) / cap.get(3) / 2))
    codec = "VP80" if dest.suffix == ".webm" else "MJPG"
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*codec), fps, size)
    if not writer.isOpened():
        raise OSError("Missing video encoder: " + codec)
    i = 0
    try:
        while end is None or i / fps < end:
            ok, frame = cap.read()
            if not ok:
                break
            if i / fps >= start:
                writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
            i += 1
    finally:
        cap.release()
        writer.release()


def prepare_manifest(paths):
    rows = []
    for folder, groups in GROUPS.items():
        clips = sorted(p for p in paths if p.parent.name == folder)
        label = {"hello": "hello", "thank_you": "thank-you", "okay": "__unknown__"}[
            folder
        ]
        training_ref = None
        for p, g in zip(clips, "".join(groups), strict=True):
            idx = int(p.name.split("__")[2])
            group = "include-session-" + g
            split = SPLIT[g]
            rows.append([p.relative_to(TARGET.parent).as_posix(), label, group, split])
            if label != "__unknown__" and split == "train" and training_ref is None:
                training_ref = p
            if idx in REST:
                dest = TARGET / "idle" / (p.stem + ".avi")
                transcode(p, dest, *REST[idx])
                rows.append(
                    [
                        dest.relative_to(TARGET.parent).as_posix(),
                        "__idle__",
                        group,
                        split,
                    ]
                )
        if training_ref:
            transcode(
                training_ref,
                ROOT / "frontend/public/references/isl" / (label + ".webm"),
            )
    with (TARGET.parent / "manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(("path", "label", "signer", "split"))
        writer.writerows(rows)


def download(row):
    target = TARGET / row["video_path"]
    target.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(3):
        try:
            if (
                not target.is_file()
                or hashlib.sha256(target.read_bytes()).hexdigest() != row["expected"]
            ):
                with urlopen(BASE + quote(row["video_path"]), timeout=40) as response:
                    data = response.read()
                if (
                    data[4:8] != b"ftyp"
                    or hashlib.sha256(data).hexdigest() != row["expected"]
                ):
                    raise ValueError(
                        "Invalid recording or checksum for " + row["video_path"]
                    )
                temporary = target.with_suffix(".part")
                temporary.write_bytes(data)
                os.replace(temporary, target)
            return target
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def main():
    with urlopen(BASE + "metadata.csv", timeout=30) as response:
        manifest = list(
            csv.DictReader(io.StringIO(response.read().decode("utf-8-sig")))
        )
    rows = [
        r
        for r in manifest
        if r["dataset"] == "INCLUDE"
        and r["license"] == "CC-BY-4.0"
        and r["normalized_word"] in {"hello", "thank you", "okay"}
    ]
    with (TARGET.parent / "sources.csv").open(encoding="utf-8", newline="") as file:
        digests = {r["video_path"]: r["sha256"] for r in csv.DictReader(file)}
    if {r["video_path"] for r in rows} != set(digests):
        raise ValueError("Release file list does not match the pinned subset")
    for row in rows:
        row["expected"] = digests[row["video_path"]]
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(download, rows))
    prepare_manifest(paths)
    print(
        f"Retrieved {len(paths)} INCLUDE recordings from revision {REVISION}",
        flush=True,
    )


if __name__ == "__main__":
    main()
