"""Resume the bounded public research experiment and save its final evidence."""

import json
from pathlib import Path

from ml import experiment
from ml.data import write_new

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / ".local/public-pilot-v1"
ROUNDS = PILOT / "rounds"


def save_progress(status, result=None):
    path = ROOT / "upgrade-progress.json"
    progress = json.loads(path.read_text(encoding="utf-8"))
    progress.update(
        status="PUBLIC_PILOT_SCORED" if result else "PUBLIC_PILOT_TRAINING",
        real_training_started=True,
        step_3_real_training="FINAL_SCORING_COMPLETE" if result else "IN_PROGRESS",
        training_rounds_completed=sum(
            (ROUNDS / marker / "finished.json").exists()
            for marker in [f"round-{i:03d}" for i in range(1, 6)]
        ),
        public_pilot_experiment=str(ROUNDS),
        rounds_per_language={
            lang: row["rounds"] for lang, row in status["languages"].items()
        },
        passed_languages=[],
        next_action="Review the research pilot results and data limitations before Step 4"
        if result
        else "Resume the same experiment; do not reset its rounds or test set",
    )
    if result:
        progress["pilot_report"] = "ml/public-pilot-report.json"
        progress["pilot_passed_languages"] = [
            lang
            for lang, row in result["languages"].items()
            if row["status"] == "PASSED"
        ]
        progress["language_results"] = {
            lang: {
                key: row[key]
                for key in (
                    "status",
                    "top1",
                    "top5",
                    "confusion_matrix",
                    "supported_signs",
                )
            }
            | {
                "enabled": False,
                "scope": "Small research pilot; not release certification",
                "release_status": "NOT TESTED",
            }
            for lang, row in result["languages"].items()
        }
    path.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")


def main():
    if not ROUNDS.exists():
        experiment.start(PILOT / "lock.json", PILOT / "features", ROUNDS, epochs=10)
    experiment.verify(ROUNDS)
    state = experiment.status(ROUNDS)
    save_progress(state)
    if not state["loop_finished"]:
        try:
            state = experiment.run(ROUNDS)
        finally:
            save_progress(experiment.status(ROUNDS))
    result = experiment.final_score(ROUNDS)
    output = ROOT / "ml/public-pilot-report.json"
    if not output.exists():
        write_new(output, result)
    elif json.loads(output.read_text(encoding="utf-8")) != result:
        raise ValueError("Published pilot report differs; refusing to overwrite")
    save_progress(experiment.status(ROUNDS), result)
    print(
        json.dumps(
            {
                "report": str(output),
                "results": {
                    lang: {
                        key: row[key]
                        for key in (
                            "status",
                            "top1",
                            "top5",
                            "known_samples",
                            "unknown_false_accept_rate",
                        )
                    }
                    for lang, row in result["languages"].items()
                },
                "app_enabled": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
