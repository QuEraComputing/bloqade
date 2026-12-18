"""Compile and simulate one snapshot in a fresh interpreter."""

import sys
import logging
import subprocess
from pathlib import Path

from . import store


def dispatch(path: Path, key: str):
    """Keep a timeout or native compiler failure local to one entry."""
    try:
        subprocess.run(
            [sys.executable, "-m", "leaderboard.evaluate", str(path), key],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        store.progress(
            path, key, "Failed", "Evaluation exceeded the three-minute time limit."
        )
    except (subprocess.CalledProcessError, OSError):
        store.progress(
            path, key, "Failed", "The simulator stopped before evaluation finished."
        )


def rates(*, shots, accepted, errors, **fields):
    return dict(
        **fields,
        shots=shots,
        accepted=accepted,
        errors=errors,
        success=(accepted - errors) / shots,
        acceptance=accepted / shots,
        error=errors / accepted if accepted else None,
    )


def evaluate(path: Path, key: str):
    from . import checks, visuals, benchmarks

    with store.connect(path) as db:
        raw = db.execute("SELECT snapshot FROM entries WHERE id=?", (key,)).fetchone()[
            0
        ]
    stage = "Checking correctness"
    try:
        store.progress(path, key, stage)
        code, tasks = checks.verify(raw)
        stage = "Simulating benchmarks"
        store.progress(path, key, stage)
        rows = [rates(**row) for row in benchmarks.run(tasks)]
        common = [row for row in rows if row["common"]]
        overall = rates(
            **{
                k: sum(row[k] for row in common)
                for k in ("moves", "shots", "accepted", "errors")
            }
        )
        results = dict(
            width=len(code.locations[0]),
            blocks=len(code.locations),
            checks=list(tasks),
            circuits=rows,
            overall=overall,
            qualified=len(common) == len(benchmarks.COMMON)
            and all(row["accepted"] for row in common),
        )
        stage = "Drawing gadgets"
        store.progress(path, key, stage)
        store.finish(path, key, results, visuals.describe(code))
    except Exception as exc:
        logging.exception("Evaluation failed for %s", key)
        reason = (
            str(exc)[:350]
            if isinstance(exc, ValueError)
            else "Check the layout, gate kernels and readout."
        )
        store.progress(path, key, "Failed", f"{stage} failed. {reason}")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), sys.argv[2])
