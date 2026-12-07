"""Workspace-wide reservations prevent resetting a test set's experiment budget."""

from pathlib import Path
import sqlite3

LEDGER = Path(__file__).resolve().parents[1] / ".local/ml-protocol.sqlite3"


def schema(connection):
    connection.execute(
        "CREATE TABLE IF NOT EXISTS reserved_test (sha256 TEXT PRIMARY KEY, experiment TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS development (sha256 TEXT PRIMARY KEY)"
    )


def record_development(hashes):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(LEDGER, timeout=5)
    try:
        with connection:
            schema(connection)
            for digest in hashes:
                if connection.execute(
                    "SELECT 1 FROM reserved_test WHERE sha256=?", (digest,)
                ).fetchone():
                    raise ValueError(
                        "Reserved test recording cannot be marked as development"
                    )
                connection.execute(
                    "INSERT OR IGNORE INTO development VALUES (?)", (digest,)
                )
    finally:
        connection.close()


def reserve(doc, experiment):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    owner = str(Path(experiment).resolve())
    connection = sqlite3.connect(LEDGER, timeout=5)
    try:
        with connection:
            schema(connection)
            connection.execute("BEGIN IMMEDIATE")
            for row in doc["samples"]:
                existing = connection.execute(
                    "SELECT experiment FROM reserved_test WHERE sha256=?",
                    (row["sha256"],),
                ).fetchone()
                if existing:
                    raise ValueError(
                        "Test recordings are already reserved by another experiment; a new lock cannot reset the budget"
                    )
                if (
                    row["split"] == "test"
                    and connection.execute(
                        "SELECT 1 FROM development WHERE sha256=?", (row["sha256"],)
                    ).fetchone()
                ):
                    raise ValueError(
                        "Previously exposed development recording cannot become a fresh test"
                    )
            connection.executemany(
                "INSERT INTO reserved_test VALUES (?, ?)",
                [(r["sha256"], owner) for r in doc["samples"] if r["split"] == "test"],
            )
            connection.executemany(
                "INSERT OR IGNORE INTO development VALUES (?)",
                [(r["sha256"],) for r in doc["samples"] if r["split"] != "test"],
            )
    finally:
        connection.close()


def check_training(doc, experiment=None):
    if not LEDGER.exists():
        return
    owner = str(Path(experiment).resolve()) if experiment is not None else None
    connection = sqlite3.connect(LEDGER, timeout=5)
    try:
        for row in doc["samples"]:
            reserved = connection.execute(
                "SELECT experiment FROM reserved_test WHERE sha256=?", (row["sha256"],)
            ).fetchone()
            if reserved and (reserved[0] != owner or row["split"] != "test"):
                raise ValueError(
                    "Reserved test data cannot enter a different training experiment or split"
                )
    finally:
        connection.close()
