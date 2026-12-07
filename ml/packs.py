"""Portable candidate packs. Step 2 candidates cannot be activated in the app."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from .data import UNKNOWN, sha256
from .landmarks import CONFIG, DIM, STEPS, window

MAX_PACK_BYTES = 64 * 1024 * 1024


def export(checkpoint, language, output):
    import onnx
    import onnxruntime as ort
    import torch

    from .models import LanguageModel
    from .training import read_checkpoint

    model, saved = read_checkpoint(checkpoint)
    if saved["stage"] != "finetune" or saved["language"] != language:
        raise ValueError(
            "Export requires a fine-tuned checkpoint for the selected language"
        )
    wrapper = LanguageModel(model, language).eval()
    frames = torch.zeros((1, STEPS, DIM), dtype=torch.float32)
    lengths = torch.tensor([STEPS], dtype=torch.int64)
    buffer = io.BytesIO()
    torch.onnx.export(
        wrapper,
        (frames, lengths),
        buffer,
        input_names=["frames", "lengths"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    payload = buffer.getvalue()
    onnx.checker.check_model(onnx.load_model_from_string(payload))
    session = ort.InferenceSession(payload, providers=["CPUExecutionProvider"])
    maximum_error = 0.0
    generator = torch.Generator().manual_seed(72)
    # Numerical portability fixtures only; these are not recordings or accuracy evidence.
    for length in (1, 17, STEPS):
        frames = torch.randn((1, STEPS, DIM), generator=generator) * 0.1
        frames[:, length:] = 0
        lengths = torch.tensor([length], dtype=torch.int64)
        with torch.no_grad():
            expected = wrapper(frames, lengths).numpy()
        actual = session.run(
            None, {"frames": frames.numpy(), "lengths": lengths.numpy()}
        )[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        maximum_error = max(maximum_error, float(np.abs(actual - expected).max()))
    labels = saved["labels"][language]
    files = {"model.onnx": payload, "labels.json": json.dumps(labels).encode("utf-8")}
    registry = {
        "format": "gesture-sequence-pack-v1",
        "language": language,
        "status": "NOT TESTED",
        "enabled": False,
        "deaf_verified": False,
        "beta": True,
        "architecture": saved["architecture"],
        "preprocessing": CONFIG,
        "threshold": saved["validation"][language]["threshold"],
        "unknown_label": UNKNOWN,
        "input_shapes": {"frames": [1, STEPS, DIM], "lengths": [1]},
        "input_types": {"frames": "float32", "lengths": "int64"},
        "output": "logits in labels.json order",
        "checkpoint_sha256": sha256(checkpoint),
        "manifest_sha256": saved["manifest_sha256"],
        "lock_sha256": saved["lock_sha256"],
        "base_sha256": saved["base_sha256"],
        "validation": saved["validation"][language],
        "data_purpose": saved["data_purpose"],
        "sources": saved["sources"],
        "test": None,
        "supported_signs": [],
        "candidate_labels": [x for x in labels if x != UNKNOWN],
        "mobile_status": "ONNX export verified on desktop CPU; phone testing pending",
        "export_numerics": {"max_absolute_error": maximum_error, "fixture_only": True},
        "sha256": {
            name: hashlib.sha256(data).hexdigest() for name, data in files.items()
        },
    }
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr("registry.json", json.dumps(registry, indent=2))
    return registry


def read_candidate(path):
    if Path(path).stat().st_size > MAX_PACK_BYTES:
        raise ValueError("Pack too large")
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if (
            {item.filename for item in entries}
            != {"registry.json", "model.onnx", "labels.json"}
            or len(entries) != 3
            or sum(item.file_size for item in entries) > MAX_PACK_BYTES
        ):
            raise ValueError("Invalid pack entries or size")
        registry = json.loads(archive.read("registry.json"))
        if (
            registry.get("format") != "gesture-sequence-pack-v1"
            or registry.get("preprocessing") != CONFIG
            or registry.get("language") not in ("isl", "asl")
        ):
            raise ValueError("Incompatible language pack")
        # No editable status flag may turn an unscored Step 2 pack into a release.
        if (
            registry.get("status") != "NOT TESTED"
            or registry.get("enabled") is not False
        ):
            raise ValueError(
                "Step 2 accepts disabled candidates only; release verification is not implemented"
            )
        if registry.get("supported_signs") != [] or registry.get("test") is not None:
            raise ValueError("Candidate cannot claim tested support")
        if (
            not isinstance(registry.get("threshold"), (int, float))
            or not np.isfinite(registry["threshold"])
            or not 0 <= registry["threshold"] <= 1
        ):
            raise ValueError("Invalid threshold")
        payloads = {name: archive.read(name) for name in ("model.onnx", "labels.json")}
        if registry.get("sha256") != {
            name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()
        }:
            raise ValueError("Pack checksum mismatch")
        labels = json.loads(payloads["labels.json"])
        if (
            not isinstance(labels, list)
            or len(labels) < 2
            or not all(isinstance(x, str) and x for x in labels)
            or len(labels) != len(set(labels))
            or labels.count(UNKNOWN) != 1
            or registry.get("candidate_labels") != [x for x in labels if x != UNKNOWN]
        ):
            raise ValueError("Invalid label map")
    return registry, labels, payloads["model.onnx"]


class CandidateRuntime:
    """Developer-only offline inference; never used by the live app in Step 2."""

    def __init__(self, path):
        import onnxruntime as ort

        self.registry, self.labels, payload = read_candidate(path)
        self.session = ort.InferenceSession(payload, providers=["CPUExecutionProvider"])

    def predict(self, frames):
        from .metrics import decisions

        data, length = window(frames)
        usable = (data.reshape(STEPS, 543, 3)[:, 33:75, 2] > 0).any(axis=1).sum() >= 3
        logits = self.session.run(
            None, {"frames": data[None], "lengths": np.array([length], np.int64)}
        )[0]
        selected, probabilities = decisions(
            logits, self.labels, self.registry["threshold"], [usable]
        )
        return {
            "label": self.labels[int(selected[0])],
            "confidence": float(probabilities.max()),
            "status": "NOT TESTED",
            "experimental": True,
        }
