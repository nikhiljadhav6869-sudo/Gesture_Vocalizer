"""Bounded, resumable validation loop and once-selected final ONNX evaluation.

All journal files are append-only. Integrity checks prevent accidental drift, not
deliberate editing of the program or all evidence files by their filesystem owner.
"""

from contextlib import contextmanager
import json
import os
from pathlib import Path

import numpy as np

from .data import UNKNOWN, cache_path, fingerprint, locked_data, sha256, write_new
from .landmarks import Extractor, read_clip, window
from .metrics import decisions, metrics
from .training_policy import POLICY

PASS_TOP1 = 0.85
MAX_ROUNDS = 5
MIN_GAIN = 0.01
SCHEDULE = ["gru", "tcn", "transformer", "best", "best"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_evidence(path, value):
    write_new(path, {**value, "integrity_sha256": fingerprint(value)})


def read_evidence(path):
    data = read_json(path)
    checksum = data.pop("integrity_sha256", None)
    if checksum != fingerprint(data):
        raise ValueError(f"Evidence changed or incomplete: {path}")
    return data


@contextmanager
def exclusive(folder):
    """Cross-process OS lock; the harmless lock file is retained on disk."""
    with (Path(folder) / "operation.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(
                "Another process is operating on this experiment"
            ) from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def feature_snapshot(doc, cache):
    return {
        row["id"]: sha256(cache_path(cache, row))
        for row in doc["samples"]
        if row["split"] != "test"
    }


def start(lock_path, cache, output, epochs=10, batch_size=16, seed=42):
    if not 1 <= epochs <= 100 or not 1 <= batch_size <= 128:
        raise ValueError("Invalid epoch or batch budget")
    lock_path, cache, output = map(
        lambda p: Path(p).resolve(), (lock_path, cache, output)
    )
    locked, doc = locked_data(lock_path)
    study_languages = sorted({row["language"] for row in doc["samples"]})
    if set(study_languages) not in ({"asl"}, {"isl", "asl"}):
        raise ValueError("Supported study scopes are ASL-only or ISL plus ASL")
    features = feature_snapshot(doc, cache)
    # Claim the existing data lock before any training. A new output folder cannot reset its budget.
    owner = lock_path.with_suffix(".experiment.json")
    if output.exists():
        raise FileExistsError(output)
    if owner.exists():
        raise FileExistsError(owner)
    from .protocol import reserve

    reserve(doc, output)
    write_new(owner, {"experiment": str(output), "lock_sha256": sha256(lock_path)})
    output.mkdir(parents=True, exist_ok=False)
    spec = {
        "version": 1,
        "languages": study_languages,
        "lock": str(lock_path),
        "lock_sha256": sha256(lock_path),
        "manifest_sha256": locked["manifest_sha256"],
        "cache": str(cache),
        "feature_sha256": features,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "schedule": SCHEDULE,
        "pass_top1": PASS_TOP1,
        "max_rounds": MAX_ROUNDS,
        "minimum_gain": MIN_GAIN,
        "evidence_kind": doc.get("evidence_kind", "real_recordings"),
        "selection": "highest validation accepted top1, lower unknown false acceptance breaks ties",
        "test_policy": "freeze all selected ONNX packs before decoding any test video",
        "training_policy": POLICY,
    }
    write_new(output / "experiment.json", spec)
    write_new(
        output / "experiment-hash.json", {"sha256": sha256(output / "experiment.json")}
    )
    return status(output)


def verify(folder):
    folder = Path(folder).resolve()
    spec = read_json(folder / "experiment.json")
    if (
        sha256(folder / "experiment.json")
        != read_json(folder / "experiment-hash.json")["sha256"]
    ):
        raise ValueError("Experiment configuration changed")
    if (
        spec["schedule"] != SCHEDULE
        or spec["pass_top1"] != PASS_TOP1
        or spec["max_rounds"] != MAX_ROUNDS
        or spec["minimum_gain"] != MIN_GAIN
    ):
        raise ValueError("Experiment policy changed")
    if sha256(spec["lock"]) != spec["lock_sha256"]:
        raise ValueError("Experiment lock changed")
    if read_json(Path(spec["lock"]).with_suffix(".experiment.json"))[
        "experiment"
    ] != str(folder):
        raise ValueError("Experiment ownership changed")
    locked, doc = locked_data(spec["lock"])
    if (
        locked["manifest_sha256"] != spec["manifest_sha256"]
        or feature_snapshot(doc, spec["cache"]) != spec["feature_sha256"]
    ):
        raise ValueError("Experiment data or prepared features changed")
    return spec, doc


def gain_stops(previous_best, current):
    # Tolerance prevents binary float representation turning exactly 1 pp into <1 pp.
    return previous_best is not None and current - previous_best < MIN_GAIN - 1e-12


def grade(top1, evidence_kind):
    if not np.isfinite(top1) or not 0 <= top1 <= 1:
        raise ValueError("Invalid final accuracy")
    if evidence_kind != "real_recordings":
        return "NOT TESTED"
    return "PASSED" if top1 >= PASS_TOP1 else "FAILED"


def analyze(report):
    labels = report["labels"]
    matrix = report["confusion_matrix"]
    confused = [
        {"actual": labels[i], "predicted": labels[j], "samples": n}
        for i, row in enumerate(matrix)
        for j, n in enumerate(row)
        if i != j and n
    ]
    weights = {
        name: 1 + (1 - data["recall"]) for name, data in report["per_sign"].items()
    }
    weights[UNKNOWN] = 1 + report["unknown_false_accept_rate"]
    return {
        "confused_signs": sorted(confused, key=lambda x: -x["samples"]),
        "next_class_weights": weights,
        "action": "Increase training loss weight for confused classes, keep every sample and label",
    }


def status(folder):
    folder = Path(folder).resolve()
    spec = read_json(folder / "experiment.json")
    languages = {
        lang: {"rounds": 0, "best": None, "stopped": False, "stop_reason": None}
        for lang in spec.get("languages", ["isl", "asl"])
    }
    rounds = sorted(folder.glob("round-*/started.json"))
    for marker in rounds:
        started = read_evidence(marker)
        for lang in started["languages"]:
            state = languages[lang]
            if state["stopped"] or state["rounds"] >= MAX_ROUNDS:
                raise ValueError("Round history exceeds language stopping policy")
            state["rounds"] += 1
            record = marker.parent / f"{lang}.json"
            if record.exists():
                row = read_evidence(record)
                if sha256(row["checkpoint"]) != row["checkpoint_sha256"]:
                    raise ValueError("Round checkpoint changed")
                # Tie the serialized validation score to the actual training checkpoint.
                from .training import read_checkpoint

                _, saved = read_checkpoint(row["checkpoint"])
                if (
                    saved["lock_sha256"] != spec["lock_sha256"]
                    or saved["language"] != lang
                    or saved["architecture"] != row["architecture"]
                    or row["round"] != started["round"]
                ):
                    raise ValueError("Round provenance changed")
                if saved["validation"][lang] != row["validation"]:
                    raise ValueError("Round validation evidence changed")
                previous = (
                    state["best"]["validation"]["top1"] if state["best"] else None
                )
                if gain_stops(previous, row["validation"]["top1"]):
                    state.update(
                        stopped=True,
                        stop_reason="IMPROVEMENT_UNDER_ONE_PERCENTAGE_POINT",
                    )

                def rank(x):
                    return (
                        x["validation"]["top1"],
                        -x["validation"]["unknown_false_accept_rate"],
                    )

                if state["best"] is None or rank(row) > rank(state["best"]):
                    state["best"] = row
            if state["rounds"] == MAX_ROUNDS:
                state.update(stopped=True, stop_reason="FIVE_ROUND_LIMIT")
    return {
        "experiment": str(folder),
        "rounds_started": len(rounds),
        "languages": languages,
        "loop_finished": all(s["stopped"] for s in languages.values()),
        "final_selection_frozen": (folder / "final-selection.json").exists(),
        "final_report": str(folder / "final-report.json")
        if (folder / "final-report.json").exists()
        else None,
    }


def run(folder):
    from .training import train

    folder = Path(folder).resolve()
    with exclusive(folder):
        spec, _ = verify(folder)
        if (folder / "final-selection.json").exists():
            raise ValueError("Final selection is frozen; training cannot resume")
        if spec.get("training_policy") != POLICY:
            raise ValueError(
                "Training policy differs from the frozen experiment; cannot resume"
            )
        # Interrupted/incomplete runs consume their recorded budget. Never overwrite them.
        for marker in folder.glob("round-*/started.json"):
            end = marker.parent / "finished.json"
            if not end.exists():
                write_new(
                    end,
                    {
                        "status": "INTERRUPTED",
                        "note": "Consumes one round; completed language results retained",
                    },
                )
        while True:
            progress = status(folder)
            active = [
                lang
                for lang, state in progress["languages"].items()
                if not state["stopped"]
            ]
            if not active:
                return progress
            index = progress["rounds_started"] + 1
            if index > MAX_ROUNDS:
                raise ValueError("Global round budget exceeded")
            directory = folder / f"round-{index:03d}"
            write_evidence(
                directory / "started.json", {"round": index, "languages": active}
            )
            try:
                for language in active:
                    previous = progress["languages"][language]["best"]
                    architecture = SCHEDULE[index - 1]
                    if architecture == "best":
                        architecture = previous["architecture"] if previous else "gru"
                    base_dir = folder / f"base-{architecture}"
                    if not (base_dir / "result.json").exists():
                        train(
                            spec["lock"],
                            spec["cache"],
                            base_dir,
                            architecture=architecture,
                            epochs=spec["epochs"],
                            batch_size=spec["batch_size"],
                            seed=spec["seed"],
                            experiment=folder,
                            selection_languages=active,
                        )
                    base_result = read_json(base_dir / "result.json")
                    if (
                        sha256(base_dir / "candidate.pt")
                        != base_result["checkpoint_sha256"]
                    ):
                        raise ValueError("Shared base changed")
                    weights = (
                        analyze(previous["validation"])["next_class_weights"]
                        if previous
                        else {}
                    )
                    output = directory / f"{language}-fit"
                    result = train(
                        spec["lock"],
                        spec["cache"],
                        output,
                        base=base_dir / "candidate.pt",
                        language=language,
                        epochs=spec["epochs"],
                        batch_size=spec["batch_size"],
                        seed=spec["seed"] + index,
                        learning_rate=1e-3 if index <= 3 else 5e-4,
                        class_weights={language: weights},
                        experiment=folder,
                    )
                    record = {
                        "round": index,
                        "language": language,
                        "architecture": architecture,
                        "checkpoint": str(output / "candidate.pt"),
                        "checkpoint_sha256": result["checkpoint_sha256"],
                        "validation": result["validation"][language],
                        "analysis": analyze(result["validation"][language]),
                    }
                    write_evidence(directory / f"{language}.json", record)
                verify(folder)
                write_new(directory / "finished.json", {"status": "COMPLETED"})
            except Exception as error:
                write_new(
                    directory / "finished.json",
                    {"status": "FAILED_RUN", "reason": str(error)},
                )
                raise


def final_score(folder):
    """Freeze both models, then score all test clips with fixed ONNX thresholds."""
    from .packs import CandidateRuntime, export

    folder = Path(folder).resolve()
    with exclusive(folder):
        spec, doc = verify(folder)
        progress = status(folder)
        if not progress["loop_finished"] or any(
            s["best"] is None for s in progress["languages"].values()
        ):
            raise ValueError(
                "Finish validation loop with a candidate for each language before final scoring"
            )
        selection_path = folder / "final-selection.json"
        if not selection_path.exists():
            selection = {
                "experiment_sha256": sha256(folder / "experiment.json"),
                "models": {},
            }
            for lang, state in progress["languages"].items():
                candidate = state["best"]
                pack = folder / f"final-{lang}.gvseq"
                if not pack.exists():
                    export(candidate["checkpoint"], lang, pack)
                runtime = CandidateRuntime(pack)
                if (
                    runtime.registry["checkpoint_sha256"]
                    != candidate["checkpoint_sha256"]
                ):
                    raise ValueError("Final pack differs from selected model")
                selection["models"][lang] = {
                    "pack": str(pack),
                    "sha256": sha256(pack),
                    "checkpoint_sha256": candidate["checkpoint_sha256"],
                    "threshold": runtime.registry["threshold"],
                }
            # This file permanently closes all training entry points for this data lock.
            write_evidence(selection_path, selection)
        selection = read_evidence(selection_path)
        if selection["experiment_sha256"] != sha256(folder / "experiment.json"):
            raise ValueError("Final experiment selection changed")
        for lang, model in selection["models"].items():
            if (
                sha256(model["pack"]) != model["sha256"]
                or model["checkpoint_sha256"]
                != progress["languages"][lang]["best"]["checkpoint_sha256"]
            ):
                raise ValueError("Frozen final model changed")
        if (folder / "final-report.json").exists():
            cached = read_evidence(folder / "final-report.json")
            if cached["selection_sha256"] != sha256(selection_path):
                raise ValueError("Scored model selection changed")
            for name, digest in cached["prediction_sha256"].items():
                if sha256(folder / "final-predictions" / name) != digest:
                    raise ValueError("Scored prediction changed")
            return cached
        graph = None
        reports = {}
        try:
            for language, chosen in selection["models"].items():
                runtime = CandidateRuntime(chosen["pack"])
                if runtime.registry["threshold"] != chosen["threshold"]:
                    raise ValueError("Frozen threshold changed")
                predictions, targets, usable = [], [], []
                rows = [
                    r
                    for r in doc["samples"]
                    if r["language"] == language and r["split"] == "test"
                ]
                for row in rows:
                    record_path = folder / "final-predictions" / f"{row['id']}.json"
                    if record_path.exists():
                        record = read_evidence(record_path)
                    else:
                        if graph is None:
                            graph = Extractor()
                        video = (
                            Path(read_json(spec["lock"])["manifest"]).parent
                            / row["video"]
                        )
                        frames = read_clip(video, graph)
                        data, length = window(frames)
                        visible = bool(
                            (data.reshape(64, 543, 3)[:, 33:75, 2] > 0)
                            .any(axis=1)
                            .sum()
                            >= 3
                        )
                        logits = runtime.session.run(
                            None,
                            {
                                "frames": data[None],
                                "lengths": np.array([length], np.int64),
                            },
                        )[0]
                        record = {
                            "id": row["id"],
                            "source_sha256": row["sha256"],
                            "pack_sha256": chosen["sha256"],
                            "logits": logits[0].tolist(),
                            "usable": visible,
                            "label": row["label"],
                            "signer": row["signer"],
                        }
                        if sha256(video) != row["sha256"]:
                            raise ValueError("Test video changed while scoring")
                        write_evidence(record_path, record)
                    if (
                        record["source_sha256"] != row["sha256"]
                        or record["pack_sha256"] != chosen["sha256"]
                        or record["label"] != row["label"]
                        or record["signer"] != row["signer"]
                    ):
                        raise ValueError("Final prediction provenance changed")
                    predictions.append(record["logits"])
                    targets.append(runtime.labels.index(row["label"]))
                    usable.append(record["usable"])
                logits = np.asarray(predictions)
                report = metrics(
                    logits, targets, runtime.labels, chosen["threshold"], usable
                )
                predicted, _ = decisions(
                    logits, runtime.labels, chosen["threshold"], usable
                )
                report.update(
                    {
                        "split": "test",
                        "status": grade(report["top1"], spec["evidence_kind"]),
                        "fixture_only": spec["evidence_kind"] != "real_recordings",
                        "pass_mark": PASS_TOP1,
                        "pack_sha256": chosen["sha256"],
                        "signers": sorted({r["signer"] for r in rows}),
                        "all_test_samples_retained": True,
                        "deaf_verified": False,
                        "beta": True,
                        "app_enabled": False,
                        "supported_signs": [],
                        "signs_meeting_85_percent_recall": []
                        if spec["evidence_kind"] != "real_recordings"
                        else [
                            name
                            for name, data in report["per_sign"].items()
                            if data["recall"] >= PASS_TOP1
                        ],
                        "per_signer": {
                            signer: {
                                "known_samples": sum(
                                    r["signer"] == signer and r["label"] != UNKNOWN
                                    for r in rows
                                ),
                                "known_correct": sum(
                                    r["signer"] == signer
                                    and r["label"] != UNKNOWN
                                    and int(p) == t
                                    for r, p, t in zip(rows, predicted, targets)
                                ),
                            }
                            for signer in sorted({r["signer"] for r in rows})
                        },
                    }
                )
                reports[language] = report
            verify(folder)
            result = {
                "status": "FINAL_SCORING_COMPLETE",
                "languages": reports,
                "selection_sha256": sha256(selection_path),
                "manifest_sha256": spec["manifest_sha256"],
                "fixture_only": spec["evidence_kind"] != "real_recordings",
                "data_purpose": doc["purpose"],
                "sources": doc["sources"],
                "data_limitations": doc.get("limitations", []),
                "prediction_sha256": {
                    p.name: sha256(p)
                    for p in sorted((folder / "final-predictions").glob("*.json"))
                },
                "app_activation": "Requires Step 4 app tests and reviewed release; no models activated",
            }
            write_evidence(folder / "final-report.json", result)
            return result
        finally:
            if graph is not None:
                graph.close()
