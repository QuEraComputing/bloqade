"""The web server and short-lived simulation workers share one SQLite file."""

import json
import sqlite3
from uuid import uuid4
from pathlib import Path
from contextlib import contextmanager


@contextmanager
def connect(path: Path):
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def initialize(path: Path, seeds: list[Path]) -> list[str]:
    """Seed each example once. Resume unfinished jobs after a server restart."""
    with connect(path) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS entries (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                snapshot TEXT NOT NULL,
                seed TEXT UNIQUE,
                stage TEXT NOT NULL DEFAULT 'Queued',
                error TEXT,
                results TEXT,
                visuals TEXT,
                published INTEGER NOT NULL DEFAULT 0
            )
            """)
        for file in seeds:
            db.execute(
                """INSERT INTO entries (id, name, snapshot, seed) VALUES (?, ?, ?, ?)
                   ON CONFLICT(seed) DO NOTHING""",
                (uuid4().hex, file.stem, file.read_text(), file.name),
            )
        return [
            row["id"]
            for row in db.execute(
                "UPDATE entries SET stage='Queued' WHERE stage NOT IN ('Ready','Failed') RETURNING id"
            )
        ]


def enqueue(path: Path, name: str, snapshot: str) -> str:
    key = uuid4().hex
    with connect(path) as db:
        db.execute(
            "INSERT INTO entries (id, name, snapshot) VALUES (?, ?, ?)",
            (key, name, snapshot),
        )
    return key


def progress(path: Path, key: str, stage: str, error: str | None = None):
    with connect(path) as db:
        db.execute(
            "UPDATE entries SET stage=?, error=? WHERE id=? AND stage != 'Ready'",
            (stage, error, key),
        )


def finish(path: Path, key: str, results: dict, visuals: dict):
    """Only seed entries are published automatically."""
    with connect(path) as db:
        db.execute(
            """UPDATE entries SET stage='Ready', results=?, visuals=?,
               published=(seed IS NOT NULL) WHERE id=? AND stage != 'Ready'""",
            (json.dumps(results), json.dumps(visuals), key),
        )


def published_count(db: sqlite3.Connection) -> int:
    return db.execute("SELECT count(*) FROM entries WHERE published").fetchone()[0]


def standings(path: Path, circuit: str = "") -> list[dict]:
    """Rank correct accepted shots per attempt, then fewer parallel MOVEs."""
    rows = []
    with connect(path) as db:
        for row in db.execute("SELECT id, name, results FROM entries WHERE published"):
            report = json.loads(row["results"])
            metrics = report["overall"]
            if circuit:
                by_name = {item["name"]: item for item in report["circuits"]}
                if circuit not in by_name:
                    continue
                metrics = by_name[circuit]
            rows.append(
                dict(
                    metrics,
                    id=row["id"],
                    name=row["name"],
                    width=report["width"],
                    eligible=bool(circuit) or report["qualified"],
                )
            )

    def score(row):
        return -row["success"] if row["eligible"] else 1, row["moves"]

    rows.sort(key=score)
    for i, row in enumerate(rows):
        if not row["eligible"]:
            row["rank"] = None
            continue
        row["rank"] = (
            i + 1 if not i or score(row) != score(rows[i - 1]) else rows[i - 1]["rank"]
        )
    return rows
