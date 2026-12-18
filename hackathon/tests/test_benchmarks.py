import json

from leaderboard.checks import verify
from leaderboard.benchmarks import COMMON, run

from bloqade.gemini.physical import qec


def test_ancillas_only_change_the_flagged_gate():
    _, flagged_tasks = verify(qec.dumps(qec.FourQubit()))
    _, bare_tasks = verify(qec.dumps(qec.FourQubit(use_ancillas=False)))
    flagged = run(flagged_tasks)
    bare = run(bare_tasks)

    shared = [row for row in flagged if row["common"]]
    assert tuple(row["name"] for row in shared) == COMMON
    assert shared == [row for row in bare if row["common"]]
    assert flagged[-1]["name"] == bare[-1]["name"] == "S gate"
    assert flagged[-1]["moves"] > bare[-1]["moves"]
    assert all(0 <= row["errors"] <= row["accepted"] < row["shots"] for row in flagged)
    assert json.loads(json.dumps(flagged)) == flagged
