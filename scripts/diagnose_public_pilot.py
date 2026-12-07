"""Read-only train/validation diagnosis; no training or final-test inference."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ml.data import UNKNOWN, load_frames, sha256, write_new
from ml.metrics import metrics
from ml.training import batch, prepare_arrays, read_checkpoint

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / ".local/public-pilot-v1"


def snapshot():
    paths = [
        PILOT / "manifest.json",
        PILOT / "lock.json",
        ROOT / "ml/public-pilot-report.json",
    ]
    paths += list((PILOT / "rounds").rglob("*.json"))
    paths += list((PILOT / "rounds").rglob("*.pt"))
    paths += list((PILOT / "rounds").glob("*.gvseq"))
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}


def main():
    torch.set_num_threads(2)
    before = snapshot()
    doc = json.loads((PILOT / "manifest.json").read_text())
    # Remove test rows before building any batch or accessing a feature file.
    dev = {
        **doc,
        "samples": [r for r in doc["samples"] if r["split"] in ("train", "validation")],
    }
    report = {
        "scope": "Training and validation only; diagnostic scores cannot certify a pass",
        "training_runs": 0,
        "test_inference_calls": 0,
        "data": {},
        "models": {},
    }
    for language in ("isl", "asl"):
        report["data"][language] = {}
        for split in ("train", "validation"):
            rows = [
                r
                for r in dev["samples"]
                if r["language"] == language and r["split"] == split
            ]
            groups = {}
            for row in rows:
                frames = load_frames(PILOT / "features", row).reshape(-1, 543, 3)
                present = np.any(frames[:, 33:75, 2] > 0, axis=1)
                group = groups.setdefault(
                    row["label"],
                    {
                        "clips": 0,
                        "frames": 0,
                        "frames_with_hands": 0,
                        "clips_with_fewer_than_three_hand_frames": 0,
                    },
                )
                group["clips"] += 1
                group["frames"] += len(frames)
                group["frames_with_hands"] += int(present.sum())
                group["clips_with_fewer_than_three_hand_frames"] += int(
                    present.sum() < 3
                )
            report["data"][language][split] = groups
    for checkpoint in sorted((PILOT / "rounds").glob("round-*/*-fit/candidate.pt")):
        model, saved = read_checkpoint(checkpoint)
        model.eval()
        language = saved["language"]
        labels = saved["labels"][language]
        arrays = prepare_arrays(dev, PILOT / "features", {language: labels})
        result = {
            "architecture": saved["architecture"],
            "language": language,
            "checkpoint_sha256": sha256(checkpoint),
            "splits": {},
        }
        for split, examples in arrays[language].items():
            logits, truth, usable = [], [], []
            with torch.no_grad():
                for offset in range(0, len(examples), 16):
                    frames, lengths, targets = batch(examples[offset : offset + 16])
                    logits.extend(model(frames, lengths, language).numpy())
                    truth.extend(targets.tolist())
                    points = frames.reshape(len(frames), 64, 543, 3)
                    usable.extend(
                        (points[:, :, 33:75, 2] > 0)
                        .any(dim=2)
                        .sum(dim=1)
                        .ge(3)
                        .tolist()
                    )
            logits = np.asarray(logits)
            probability = torch.from_numpy(logits).softmax(-1).numpy()
            truth = np.asarray(truth)
            raw = probability.argmax(-1)
            known = truth != labels.index(UNKNOWN)
            result["splits"][split] = {
                "samples": len(truth),
                "raw_known_top1_before_rejection": float(
                    (raw[known] == truth[known]).mean()
                ),
                "raw_predicted_counts": dict(Counter(labels[i] for i in raw)),
                "maximum_probability_min_median_max": np.quantile(
                    probability.max(-1), [0, 0.5, 1]
                ).tolist(),
                "known_clips_failing_hand_gate": int(
                    (known & ~np.asarray(usable)).sum()
                ),
                "threshold_sweep_diagnostic_only": [
                    {
                        "threshold": t,
                        "top1": m["top1"],
                        "unknown_false_accept_rate": m["unknown_false_accept_rate"],
                        "confusion_matrix": m["confusion_matrix"],
                    }
                    for t in (0, 0.3, 0.5, 0.7, 0.95)
                    for m in [metrics(logits, truth, labels, t, usable)]
                ],
                "labels": labels,
            }
        result["epochs"] = [
            {
                "epoch": d["epoch"],
                "loss": d["loss"],
                "selection_score": d["selection_score"],
            }
            for p in sorted(checkpoint.parent.glob("epoch-*.json"))
            for d in [json.loads(p.read_text())]
        ]
        report["models"][str(checkpoint.relative_to(PILOT))] = result
    report["base_histories"] = {
        p.name: [
            {
                "epoch": d["epoch"],
                "loss": d["loss"],
                "selection_score": d["selection_score"],
            }
            for f in sorted(p.glob("epoch-*.json"))
            for d in [json.loads(f.read_text())]
        ]
        for p in sorted((PILOT / "rounds").glob("base-*"))
    }
    if snapshot() != before:
        raise ValueError("Protected experiment artifacts changed during diagnosis")
    report["protected_artifacts_unchanged"] = True
    report["protected_artifact_hashes"] = before
    output = ROOT / "ml/public-pilot-diagnosis.json"
    if output.exists():
        if json.loads(output.read_text()) != report:
            raise ValueError("Diagnosis differs; refusing to overwrite")
    else:
        write_new(output, report)
    print(
        json.dumps(
            {
                "output": str(output),
                "models": {
                    k: {
                        s: {
                            f: v[f]
                            for f in (
                                "raw_known_top1_before_rejection",
                                "raw_predicted_counts",
                                "maximum_probability_min_median_max",
                                "known_clips_failing_hand_gate",
                            )
                        }
                        for s, v in r["splits"].items()
                    }
                    for k, r in report["models"].items()
                },
                "protected_artifacts_unchanged": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
