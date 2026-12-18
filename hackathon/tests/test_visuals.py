import json
from itertools import pairwise

from leaderboard.visuals import describe

from bloqade.gemini.physical import qec


def test_transversal_gates_and_routes_share_the_layout():
    code = qec.loads(qec.dumps(qec.Steane7()))
    view = json.loads(json.dumps(describe(code)))
    gadgets = {g["name"]: g for g in view["gadgets"]}
    first, second = view["blocks"][:2]
    cx = gadgets["CX"]
    assert cx["frames"][0]["positions"] == first + second
    assert [g["qubits"] for g in cx["gates"]] == [[i, i + 7] for i in range(7)]

    moves = [f for f in cx["frames"] if f["name"] == "Move"]
    assert moves
    for previous, frame in pairwise(cx["frames"]):
        for i, (start, end) in enumerate(
            zip(previous["positions"], frame["positions"])
        ):
            if start != end:
                path = frame["paths"][str(i)]
                assert (path[0], path[-1]) == (start, end)
                assert i in frame["active"]

    h = gadgets["H"]
    assert len(h["gates"]) == len(first)
    assert all(f["positions"] == first for f in h["frames"])


def test_flagged_s_shows_the_extra_wire_and_atom():
    code = qec.loads(qec.dumps(qec.FourQubit()))
    view = describe(code)
    s = next(g for g in view["gadgets"] if g["name"] == "S")
    flag = s["labels"].index("a0")
    assert flag == len(view["blocks"][0])
    assert any(flag in g["qubits"] for g in s["gates"])
    assert all(len(f["positions"]) == len(s["labels"]) for f in s["frames"])
