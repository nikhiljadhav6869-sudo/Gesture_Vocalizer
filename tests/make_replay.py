"""Build disposable browser fixtures from correctly classified held-out recordings."""

import argparse
import json
import cv2
from scripts.pipeline import first_event, materialize, rows_for, traces
from backend.model import ROOT, load


def transcode(source, path):
    cap = cv2.VideoCapture(str(source))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if not cap.isOpened() or w <= 0 or h <= 0:
        cap.release()
        raise RuntimeError(f"Cannot decode {source}")
    size = (int(min(640, w)), 2 * round(min(640, w) * h / w / 2))
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"VP80"), cap.get(cv2.CAP_PROP_FPS), size
    )
    try:
        if not writer.isOpened():
            raise RuntimeError("OpenCV VP8 encoder required")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    finally:
        writer.release()
        cap.release()


def build(lang, apple_controls=False):
    model, reason = load(lang)
    if not model:
        raise SystemExit(reason)
    meta, x, y = model
    rows = rows_for(ROOT / "datasets" / lang / "manifest.csv", lang)
    rows = [
        r
        for r in rows
        if r["split"] == "test" and r["label"] in meta["supported_signs"]
    ]
    materialize(rows)
    folder = ROOT / ".local" / "replays"
    folder.mkdir(parents=True, exist_ok=True)
    chosen = set()
    items = []
    for row, trace, _ in traces(
        rows, x, y, meta.get("veto_ratio", 0), meta.get("index_minimum")
    ):
        found, _ = first_event(
            trace, meta["threshold"], meta["margin"], meta["confirmations"]
        )
        if found != row["label"] or found in chosen:
            continue
        path = folder / f"{lang}-{found}.webm"
        transcode(row["file"], path)
        items.append(
            {
                "path": str(path),
                "label": found,
                "signer": row["signer"],
                "source": row["path"],
            }
        )
        chosen.add(found)
    missing = set(meta["supported_signs"]) - chosen
    if missing:
        raise RuntimeError(
            "No correctly classified held-out replay for: " + ", ".join(sorted(missing))
        )
    (folder / f"{lang}.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
    if apple_controls:
        from scripts.audit_rejection import audit_rows

        controls = []
        for row in audit_rows():
            if row["word"] == "apple":
                path = folder / (row["file"].stem + ".webm")
                transcode(row["file"], path)
                controls.append(
                    {"path": str(path), "label": None, "source": row["path"]}
                )
        if len(controls) != 5:
            raise ValueError("Expected the five pinned Apple test recordings")
        (folder / "apple-controls.json").write_text(
            json.dumps(controls, indent=2), encoding="utf-8"
        )
    print(items)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("lang", choices=["asl", "isl"])
    p.add_argument("--apple-controls", action="store_true")
    args = p.parse_args()
    build(args.lang, args.apple_controls)
