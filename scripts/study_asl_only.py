"""Approved ASL-only learning gate; fresh people, closed historical pilot."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ml import experiment
from ml.data import audit, lock, read_manifest, sha256, write_new
from scripts import acquire_asl_public as download

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".local/asl-only-v2"
CACHE = ROOT / ".local/public-pilot-v1/features"


def acquire():
    candidates = json.loads(
        (ROOT / "datasets/multilingual/fresh-asl-candidates.json").read_text()
    )
    output = DEST / "acquisition-plan.json"
    if output.exists():
        plan = json.loads(output.read_text())
    else:
        selected = []
        for person in candidates["publisher_signers"]:
            for word in download.WORDS:
                rows = sorted(
                    [
                        r
                        for r in candidates["clips"]
                        if r["publisher_signer"] == person and r["word"] == word
                    ],
                    key=lambda r: r["filename"],
                )
                selected += [{**r, "signer": person} for r in rows[:3]]
        plan = {
            "selection": "First up to three filenames per word per previously unused person; fixed before download or scoring",
            "test_people": candidates["publisher_signers"],
            "clips": selected,
            "epochs": 40,
            "known_labels": sorted(download.KNOWN),
            "pass_top1": 0.85,
            "max_rounds": 5,
            "stop_gain_under": 0.01,
        }
        write_new(output, plan)
    download.DEST = DEST
    with ThreadPoolExecutor(max_workers=5) as pool:
        groups = list(
            pool.map(
                lambda word: download.fetch_word(word, plan["clips"], "final"),
                download.WORDS,
            )
        )
    old = read_manifest(ROOT / ".local/public-asl-v1/manifest.json")
    dev = [r for r in old["samples"] if r["split"] != "test"]
    if {r["signer"].removeprefix("popsign:") for r in dev} & set(plan["test_people"]):
        raise ValueError("New test people overlap development")
    rows = list(dev)
    for i, r in enumerate(
        sorted([r for g in groups for r in g], key=lambda r: r["filename"])
    ):
        rows.append(
            {
                "id": f"asl-v2-final-{i:04d}",
                "language": "asl",
                "label": r["word"] if r["word"] in download.KNOWN else "__unknown__",
                "signer": "popsign:" + r["signer"],
                "signer_verified": True,
                "recording_group": "popsign:" + Path(r["filename"]).stem,
                "split": "test",
                "video": r["video"],
                "sha256": r["sha256"],
                "source": "popsign-v1",
                "never_used_for_development": True,
            }
        )
    doc = {
        "version": 1,
        "purpose": "research",
        "evidence_kind": "real_recordings",
        "identity_audit_complete": True,
        "identity_evidence": "Publisher PopSign participant IDs; new test IDs absent from prior manifests and inspected named local videos. No other corpus mixed.",
        "sources": old["sources"],
        "samples": rows,
        "acquisition_plan_sha256": sha256(output),
        "limitations": [
            "Learning gate on three ASL signs; not an expanded or whole-language release",
            "Five new publisher signer IDs; a small cohort, no independent Deaf-signer review",
            "Existing development data has influenced earlier model design; final recordings remain untouched until final scoring",
        ],
    }
    manifest = DEST / "manifest.json"
    read_manifest(manifest, document=doc)
    if not manifest.exists():
        write_new(manifest, doc)
    elif json.loads(manifest.read_text()) != doc:
        raise ValueError("Existing manifest differs")
    if not (DEST / "audit.json").exists():
        write_new(DEST / "audit.json", audit(manifest))
    if not (DEST / "lock.json").exists():
        lock(manifest, DEST / "lock.json")
    print(json.dumps(audit(manifest), indent=2))


def run():
    folder = DEST / "rounds"
    plan = json.loads((DEST / "acquisition-plan.json").read_text())
    if not folder.exists():
        experiment.start(DEST / "lock.json", CACHE, folder, epochs=plan["epochs"])
    state = experiment.status(folder)
    if not state["loop_finished"]:
        experiment.run(folder)
    result = experiment.final_score(folder)
    output = ROOT / "ml/asl-only-v2-report.json"
    if not output.exists():
        write_new(output, result)
    elif json.loads(output.read_text()) != result:
        raise ValueError("Saved report differs")
    print(
        json.dumps({"report": str(output), "asl": result["languages"]["asl"]}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "run"))
    args = parser.parse_args()
    acquire() if args.action == "acquire" else run()
