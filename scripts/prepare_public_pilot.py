"""Join the audited public pilot subsets, lock splits, and prepare development clips."""

import json
from pathlib import Path

from ml.data import audit, lock, prepare, read_manifest, sha256, write_new

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".local/public-pilot-v1"


def main():
    paths = [
        ROOT / f".local/public-{language}-v1/manifest.json"
        for language in ("isl", "asl")
    ]
    docs = [read_manifest(path) for path in paths]
    doc = {
        "version": 1,
        "purpose": "research",
        "evidence_kind": "real_recordings",
        "identity_audit_complete": True,
        "identity_evidence": "Publisher person IDs from ISL500 and PopSign, separately namespaced. One source per language, no INCLUDE or Google-ASL data merged. See source manifests for publisher evidence. No identity inferred from appearance.",
        "sources": {name: value for d in docs for name, value in d["sources"].items()},
        "samples": [row for d in docs for row in d["samples"]],
        "source_manifests": {str(path): sha256(path) for path in paths},
        "limitations": [
            "Small research pilot: two ISL and three ASL candidate signs, not whole-language support",
            "ISL500 restricts use to research/academic purposes; this also restricts the shared base and ASL adapter trained with it",
            "ISL final test has only six known-sign examples from three people; results cannot establish broad reliability",
            docs[1]["cohort_caveat"],
            "Signer IDs are publisher assertions. Cross-publisher participant identity has not been independently verified; sources use separate language cohorts",
            "No Deaf-signer label review or phone testing has been performed",
        ],
    }
    manifest = DEST / "manifest.json"
    if not manifest.exists():
        read_manifest(manifest, document=doc)
        write_new(manifest, doc)
    elif json.loads(manifest.read_text(encoding="utf-8")) != doc:
        raise ValueError("Pilot manifest changed; refusing to overwrite")
    report = audit(manifest)
    if not (DEST / "audit.json").exists():
        write_new(DEST / "audit.json", report)
    print(json.dumps(report, indent=2), flush=True)
    locked = DEST / "lock.json"
    if not locked.exists():
        lock(manifest, locked)
    print(
        json.dumps(prepare(locked, DEST / "features", workers=4), indent=2), flush=True
    )


if __name__ == "__main__":
    main()
