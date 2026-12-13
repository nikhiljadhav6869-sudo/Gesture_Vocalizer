"""CPU training on train/validation only. Final-test scoring belongs to Step 3."""

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import (
    UNKNOWN,
    cache_path,
    fingerprint,
    load_frames,
    locked_data,
    sha256,
    write_new,
)
from .landmarks import CONFIG, augment, window
from .models import MultilingualModel
from .metrics import metrics
from .training_policy import POLICY


def balanced_weights(examples, names, multipliers):
    counts = np.bincount([label for _, label, _ in examples], minlength=len(names))
    if len(counts) != len(names) or np.any(counts == 0):
        raise ValueError("Every class requires training examples")
    factors = np.asarray([multipliers.get(name, 1.0) for name in names])
    if not np.isfinite(factors).all() or np.any((factors < 1) | (factors > 2)):
        raise ValueError("Validation-derived class weights must be between 1 and 2")
    weights = len(examples) / (len(names) * counts) * factors
    weights /= np.dot(weights, counts) / len(examples)
    return torch.tensor(weights, dtype=torch.float32), counts.tolist()


def raw_validation_metrics(logits, targets, labels):
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=int)
    shifted = logits - logits.max(axis=1, keepdims=True)
    nll = (
        np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(targets)), targets]
    )
    predicted = logits.argmax(axis=1)
    groups = [targets == index for index in range(len(labels))]
    if not all(group.any() for group in groups):
        raise ValueError("Validation needs every class for balanced metrics")
    known = targets != labels.index(UNKNOWN)
    return {
        "raw_known_top1": float((predicted[known] == targets[known]).mean()),
        "raw_accuracy": float((predicted == targets).mean()),
        "raw_macro_recall": float(
            np.mean([(predicted[g] == targets[g]).mean() for g in groups])
        ),
        "cross_entropy": float(nll.mean()),
        "balanced_cross_entropy": float(np.mean([nll[g].mean() for g in groups])),
    }


def epoch_rank(reports):
    return (
        float(
            np.mean(
                [r["top1"] - r["unknown_false_accept_rate"] for r in reports.values()]
            )
        ),
        float(np.mean([r["raw_macro_recall"] for r in reports.values()])),
        -float(np.mean([r["balanced_cross_entropy"] for r in reports.values()])),
    )


def seed_everything(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def calibrate(logits, targets, labels, usable):
    """Choose confidence using validation only; penalize false speech twice."""
    options = []
    for threshold in np.linspace(0.5, 0.95, 10):
        report = metrics(logits, targets, labels, float(threshold), usable)
        matrix = np.asarray(report["confusion_matrix"])
        unknown = labels.index(UNKNOWN)
        hits = int(matrix.trace() - matrix[unknown, unknown])
        false_speech = int(matrix[:, np.arange(len(labels)) != unknown].sum() - hits)
        options.append(
            ((hits - 2 * false_speech, -false_speech, float(threshold)), report)
        )
    return max(options, key=lambda item: item[0])[1]


def prepare_arrays(doc, cache, labels):
    arrays = {language: {"train": [], "validation": []} for language in labels}
    for row in doc["samples"]:
        if row["split"] == "test" or row["language"] not in labels:
            continue
        arrays[row["language"]][row["split"]].append(
            (
                (cache, row),
                labels[row["language"]].index(row["label"]),
                row["id"],
            )
        )
    return arrays


def feature_fingerprint(arrays):
    return fingerprint(
        {
            lang: {
                split: [
                    (identity, sha256(cache_path(*source)))
                    for source, _, identity in values
                ]
                for split, values in splits.items()
            }
            for lang, splits in arrays.items()
        }
    )


def batch(examples, rng=None):
    windows, lengths, targets = [], [], []
    for source, label, _ in examples:
        frames = load_frames(*source)
        data, length = window(augment(frames, rng) if rng is not None else frames)
        windows.append(data)
        lengths.append(length)
        targets.append(label)
    return (
        torch.from_numpy(np.stack(windows)),
        torch.tensor(lengths),
        torch.tensor(targets),
    )


def validate(model, arrays, labels):
    reports = {}
    model.eval()
    with torch.no_grad():
        for language, names in labels.items():
            predictions, targets, usable = [], [], []
            examples = arrays[language]["validation"]
            for offset in range(0, len(examples), 16):
                frames, lengths, truth = batch(examples[offset : offset + 16])
                predictions.extend(model(frames, lengths, language).numpy())
                targets.extend(truth.tolist())
                # A missing hand track must never emit a known sign.
                points = frames.reshape(len(frames), CONFIG["steps"], 543, 3)
                usable.extend(
                    (points[:, :, 33:75, 2] > 0).any(dim=2).sum(dim=1).ge(3).tolist()
                )
            reports[language] = calibrate(
                np.asarray(predictions), targets, names, usable
            )
            reports[language].update(
                raw_validation_metrics(predictions, targets, names)
            )
    return reports


def read_checkpoint(path):
    # Checkpoints are local, weights-only structures; arbitrary pickle objects are rejected.
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("preprocessing") != CONFIG or saved.get("status") != "NOT TESTED":
        raise ValueError("Incompatible checkpoint")
    model = MultilingualModel(saved["architecture"], saved["labels"])
    model.load_state_dict(saved["state_dict"], strict=True)
    return model, saved


def train(
    lock_path,
    cache,
    output,
    architecture="gru",
    epochs=10,
    batch_size=16,
    seed=42,
    base=None,
    language=None,
    learning_rate=1e-3,
    class_weights=None,
    experiment=None,
    selection_languages=None,
):
    if not 1 <= epochs <= 100 or not 1 <= batch_size <= 128:
        raise ValueError("Epochs must be 1..100 and batch size 1..128")
    locked, doc = locked_data(lock_path)
    from .protocol import check_training, record_development

    check_training(doc, experiment)
    record_development(r["sha256"] for r in doc["samples"] if r["split"] != "test")
    owner_path = Path(lock_path).with_suffix(".experiment.json")
    if owner_path.exists():
        owner = json.loads(owner_path.read_text(encoding="utf-8"))
        if experiment is None or str(Path(experiment).resolve()) != owner["experiment"]:
            raise ValueError("This lock is controlled by the experiment loop")
        if (Path(experiment) / "final-selection.json").exists():
            raise ValueError("Training is closed after final model selection")
        spec = json.loads(
            (Path(experiment) / "experiment.json").read_text(encoding="utf-8")
        )
        if spec.get("training_policy") != POLICY:
            raise ValueError(
                "Training policy differs from the frozen experiment; cannot resume"
            )
    if not np.isfinite(learning_rate) or not 0 < learning_rate <= 0.01:
        raise ValueError("Invalid learning rate")
    labels = {
        lang: sorted({r["label"] for r in doc["samples"] if r["language"] == lang})
        for lang in sorted({r["language"] for r in doc["samples"]})
    }
    if set(labels) not in ({"asl"}, {"isl", "asl"}):
        raise ValueError("Supported study scopes are ASL-only or ISL plus ASL")
    seed_everything(seed)
    if base is not None:
        if language not in labels:
            raise ValueError("Fine-tuning requires ISL or ASL")
        model, parent = read_checkpoint(base)
        if (
            parent["labels"] != labels
            or parent["lock_sha256"] != sha256(lock_path)
            or parent["stage"] != "shared"
            or parent.get("training_policy") != POLICY
        ):
            raise ValueError("Base must use this experiment and label map")
        architecture = parent["architecture"]
        model.freeze_for_language(language)
        active = {language: labels[language]}
    else:
        if language is not None:
            raise ValueError(
                "Language-specific training requires a shared base checkpoint"
            )
        model = MultilingualModel(architecture, labels)
        active = labels
    arrays = prepare_arrays(doc, cache, active)
    selection_languages = selection_languages or list(active)
    if not set(selection_languages) <= set(active):
        raise ValueError("Unknown selection language")
    class_weights = class_weights or {}
    loss_weights, training_counts = {}, {}
    for lang, names in active.items():
        loss_weights[lang], training_counts[lang] = balanced_weights(
            arrays[lang]["train"], names, class_weights.get(lang, {})
        )
    # This also ties the checkpoint to the exact processed arrays used in this run.
    feature_hash = feature_fingerprint(arrays)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=1e-4,
    )
    rng = np.random.default_rng(seed)
    history, best_rank, best_state, best_reports = [], None, None, None
    selected_epoch = None
    try:
        for epoch in range(1, epochs + 1):
            model.train()
            # Equal loss weight per language prevents the larger corpus dominating the encoder.
            batches = {}
            for lang in active:
                examples = arrays[lang]["train"]
                order = rng.permutation(len(examples))
                batches[lang] = [
                    [examples[i] for i in order[start : start + batch_size]]
                    for start in range(0, len(order), batch_size)
                ]
            losses = []
            for index in range(max(map(len, batches.values()))):
                optimizer.zero_grad(set_to_none=True)
                loss = 0
                for lang, parts in batches.items():
                    frames, lengths, targets = batch(parts[index % len(parts)], rng)
                    loss = loss + nn.functional.cross_entropy(
                        model(frames, lengths, lang),
                        targets,
                        weight=loss_weights[lang],
                        reduction="none",
                    ).mean() / len(active)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach()))
            reports = validate(
                model, arrays, {lang: active[lang] for lang in selection_languages}
            )
            rank = epoch_rank(reports)
            score = rank[0]
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(np.mean(losses)),
                    "selection_score": score,
                    "selection_rank": list(rank),
                    "validation": reports,
                }
            )
            write_new(out / f"epoch-{epoch:03d}.json", history[-1])
            if best_rank is None or rank > best_rank:
                best_rank, best_state, best_reports = (
                    rank,
                    copy.deepcopy(model.state_dict()),
                    reports,
                )
                selected_epoch = epoch
            print(
                f"Epoch {epoch}/{epochs}: validation selection score {score:.4f}",
                flush=True,
            )
        # Detect source/manifest changes during training before saving a candidate.
        locked_data(lock_path)
        if feature_fingerprint(arrays) != feature_hash:
            raise ValueError("Feature files changed during training")
        checkpoint = {
            "version": 1,
            "stage": "finetune" if base else "shared",
            "language": language,
            "status": "NOT TESTED",
            "architecture": architecture,
            "labels": labels,
            "preprocessing": CONFIG,
            "state_dict": best_state,
            "validation": best_reports,
            "lock_sha256": sha256(lock_path),
            "manifest_sha256": locked["manifest_sha256"],
            "feature_sha256": feature_hash,
            "seed": seed,
            "base_sha256": sha256(base) if base else None,
            "data_purpose": doc["purpose"],
            "sources": doc["sources"],
            "evidence_kind": doc.get("evidence_kind", "real_recordings"),
            "learning_rate": learning_rate,
            "class_weights": class_weights,
            "selection_languages": selection_languages,
            "training_policy": POLICY,
            "training_class_counts": training_counts,
            "effective_loss_weights": {
                lang: weights.tolist() for lang, weights in loss_weights.items()
            },
            "selected_epoch": selected_epoch,
            "selection_rank": list(best_rank),
        }
        with (out / "candidate.pt").open("xb") as stream:
            torch.save(checkpoint, stream)
        result = {k: v for k, v in checkpoint.items() if k != "state_dict"}
        result.update(
            {
                "epochs": epochs,
                "batch_size": batch_size,
                "device": "cpu",
                "test_read_for_prediction": False,
                "passed_languages": [],
                "selection": POLICY["epoch_selection"],
                "checkpoint_sha256": sha256(out / "candidate.pt"),
            }
        )
        write_new(out / "result.json", result)
        return result
    except Exception as error:
        write_new(out / "failure.json", {"status": "FAILED_RUN", "reason": str(error)})
        raise
