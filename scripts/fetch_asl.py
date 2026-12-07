"""Fetch a small signer-disjoint PopSign v1.0 subset via HTTP tar byte ranges."""

import csv
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1] / "datasets" / "asl"


def read_range(url, offset, length):
    for attempt in range(3):
        try:
            req = Request(
                url,
                headers={
                    "Range": f"bytes={offset}-{offset + length - 1}",
                    "User-Agent": "Gesture-Vocalizer/1.0",
                },
            )
            with urlopen(req, timeout=55) as response:
                if response.status != 206 or not response.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {offset}-{offset + length - 1}/"):
                    raise ValueError(f"Server did not honor byte range for {url}")
                data = response.read(length + 1)
                if len(data) != length:
                    raise OSError("Incomplete range")
                return data
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def fetch(row):
    path, label, signer, split, archive, offset, size, expected_digest = row
    destination = (ROOT / path).resolve()
    if not destination.is_relative_to((ROOT / "clips").resolve()):
        raise ValueError(f"Invalid clip path: {path}")
    if (
        destination.exists()
        and hashlib.sha256(destination.read_bytes()).hexdigest() == expected_digest
    ):
        return
    data = read_range(archive, int(offset), int(size))
    if hashlib.sha256(data).hexdigest() != expected_digest:
        raise ValueError(f"Source digest changed for {path}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".part")
    tmp.write_bytes(data)
    os.replace(tmp, destination)
    print(f"Downloaded {split} {label} for {signer}", flush=True)


def make_references(rows):
    import cv2

    directory = ROOT.parents[1] / "frontend" / "public" / "references" / "asl"
    directory.mkdir(parents=True, exist_ok=True)
    for label in sorted(
        {r[1] for r in rows if r[3] == "train" and not r[1].startswith("__")}
    ):
        path = next(r[0] for r in rows if r[1] == label and r[3] == "train")
        cap = cv2.VideoCapture(str(ROOT / path))
        width = 360
        height = 2 * round(
            width
            * cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            / cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            / 2
        )
        out = cv2.VideoWriter(
            str(directory / f"{label}.webm"),
            cv2.VideoWriter_fourcc(*"VP80"),
            cap.get(cv2.CAP_PROP_FPS),
            (width, height),
        )
        try:
            if not out.isOpened():
                raise OSError("OpenCV's VP8 encoder is unavailable")
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                out.write(
                    cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                )
        finally:
            cap.release()
            out.release()


def add_idle(rows):
    """Manually reviewed resting intervals, retaining signer and split of the source."""
    import cv2

    segments = {
        "gtsignstudy4a.8047-book-2023_01_30_16_30_10.065-0.mp4": (1.55, 2.04),
        "4a.8051-book-2023_01_28_19_20_27.722-0.mp4": (0.72, 1.68),
        "4a.8015-airplane-2023_01_28_03_13_12.312-0.mp4": (0, 0.84),
        "4a.7002-hat-2022_12_18_23_10_52.579-0.mp4": (1.70, 2.80),
        "gtsignstudy4a.8036-book-2023_01_23_20_33_47.255-0.mp4": (1.68, 2.52),
        "gtsignstudy4a.8037-drink-2023_01_26_23_25_40.371-0.mp4": (1.30, 2.18),
        "gtsignstudy4a.8037-book-2023_01_28_15_26_36.746-0.mp4": (1.10, 1.64),
    }
    extra = []
    for row in rows:
        original = ROOT / row[0]
        if original.name not in segments:
            continue
        begin, end = segments[original.name]
        path = ROOT / "clips" / "idle" / (original.stem + "-rest.avi")
        path.parent.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(original))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = 480
        height = 2 * round(
            width
            * cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            / cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            / 2
        )
        out = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
        )
        if not out.isOpened():
            cap.release()
            raise OSError("MJPEG encoder unavailable")
        try:
            frame_index = 0
            while frame_index / fps < end:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_index / fps >= begin:
                    out.write(
                        cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                    )
                frame_index += 1
        finally:
            cap.release()
            out.release()
        extra.append((path.relative_to(ROOT).as_posix(), "__idle__", row[2], row[3]))
    return extra


def main():
    with (ROOT / "sources.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        rows = list(reader)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, rows))
    signers = {}
    for _, _, signer, split, *_ in rows:
        if signer in signers and signers[signer] != split:
            raise ValueError(f"Signer {signer} occurs in multiple splits")
        signers[signer] = split
    idle = add_idle(rows)
    path = ROOT / "manifest.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label", "signer", "split"])
        writer.writerows(row[:4] for row in rows)
        writer.writerows(idle)
    tmp.replace(path)
    make_references(rows)
    print(f"Wrote {len(rows)} original clips across {len(signers)} signers.")


if __name__ == "__main__":
    main()
