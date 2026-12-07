"""NumPy-only decisions and validation metrics shared with offline inference."""

import numpy as np

from .data import UNKNOWN


def decisions(logits, labels, threshold, usable=None):
    logits = np.asarray(logits, dtype=np.float64)
    if (
        logits.ndim != 2
        or logits.shape[1] != len(labels)
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Invalid model logits")
    if not 0 <= threshold <= 1 or labels.count(UNKNOWN) != 1:
        raise ValueError("Invalid threshold or unknown class")
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probability = exp / exp.sum(axis=1, keepdims=True)
    predicted = probability.argmax(axis=1)
    confidence = probability.max(axis=1)
    unknown = labels.index(UNKNOWN)
    predicted[confidence < threshold] = unknown
    if usable is not None:
        predicted[~np.asarray(usable, dtype=bool)] = unknown
    return predicted, probability


def metrics(logits, targets, labels, threshold=0.0, usable=None):
    targets = np.asarray(targets, dtype=int)
    predicted, probability = decisions(logits, labels, threshold, usable)
    if len(targets) != len(predicted) or not len(targets):
        raise ValueError("Evaluation requires matching nonempty predictions/targets")
    unknown = labels.index(UNKNOWN)
    known = targets != unknown
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    np.add.at(matrix, (targets, predicted), 1)
    k = min(5, len(labels) - 1)
    # Rank only vocabulary signs for isolated-word top-k; unknown is measured separately.
    known_scores = probability.copy()
    known_scores[:, unknown] = -1
    top = np.argsort(-known_scores, axis=1, kind="stable")[:, :k]
    top5 = np.any(top == targets[:, None], axis=1)
    if usable is not None:
        top5 &= np.asarray(usable, dtype=bool)
    return {
        "split": "validation",
        "status": "NOT TESTED",
        "samples": len(targets),
        "known_samples": int(known.sum()),
        "unknown_samples": int((~known).sum()),
        "top1": float((predicted[known] == targets[known]).mean())
        if known.any()
        else None,
        "top5": float(top5[known].mean()) if known.any() else None,
        "top5_effective_k": k,
        "top5_note": "Raw ranking among known labels; when vocabulary <=5 this is not a useful accuracy measure",
        "unknown_false_accept_rate": float((predicted[~known] != unknown).mean())
        if (~known).any()
        else None,
        "threshold": threshold,
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
        "confusion_axes": "rows actual, columns predicted; includes unknown/rejected",
        "per_sign": {
            label: {
                "samples": int(matrix[i].sum()),
                "recall": float(matrix[i, i] / matrix[i].sum())
                if matrix[i].sum()
                else None,
            }
            for i, label in enumerate(labels)
            if label != UNKNOWN
        },
    }
