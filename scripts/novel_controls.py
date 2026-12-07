"""Exercise each installed recognizer on the other corpus's held-out vocabulary."""

import json
from collections import Counter
from backend.model import ROOT, load
from scripts.pipeline import first_event, materialize, rows_for, traces

for target, source in (("isl", "asl"), ("asl", "isl")):
    model, reason = load(target)
    if model is None:
        raise SystemExit(reason)
    meta, x, y = model
    rows = [
        row
        for row in rows_for(ROOT / "datasets" / source / "manifest.csv", source)
        if row["split"] == "test" and not row["label"].startswith("__")
    ]
    materialize(rows)
    detections = Counter()
    for row, trace, _ in traces(
        rows, x, y, meta.get("veto_ratio", 0), meta.get("index_minimum")
    ):
        prediction, _ = first_event(
            trace, meta["threshold"], meta["margin"], meta["confirmations"]
        )
        if prediction:
            detections[f"{row['label']} → {prediction}"] += 1
    print(
        json.dumps(
            {
                "model": target,
                "source": source,
                "clips": len(rows),
                "activations": sum(detections.values()),
                "confusions": dict(detections),
            },
            ensure_ascii=True,
        )
    )
