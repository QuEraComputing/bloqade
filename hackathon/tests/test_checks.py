import json

import pytest
from leaderboard import checks

from bloqade.gemini.physical import qec


def test_examples_keep_distinct_codes_for_upload(tmp_path):
    checks.examples(tmp_path)
    seed = {path.read_text() for path in (tmp_path / "seed").glob("*.json")}
    upload = {path.read_text() for path in (tmp_path / "upload").glob("*.json")}
    assert len(seed) == len(upload) == 4
    assert seed.isdisjoint(upload)
    for snapshot in seed | upload:
        assert checks._load(snapshot).locations


def test_steane_preserves_bell_correlations():
    code, tasks = checks.verify(qec.dumps(qec.Steane7()))
    assert code.initialize_broadcast is not None
    task, expected = tasks["Bell pair"]
    assert expected == {(0, 0), (1, 1)}
    assert task.move_depth > 0


def test_incorrect_gate_fails_the_noiseless_check():
    code = qec.FourQubit()
    code.x = code.z
    with pytest.raises(ValueError, match="Logical X produced unexpected"):
        checks.verify(qec.dumps(code))


def test_reject_native_marker_and_unknown_kirin_classes():
    raw = qec.dumps(qec.FourQubit())
    with pytest.raises(ValueError, match="Native qlue"):
        checks.verify(json.dumps(dict(json.loads(raw), native_initialization=True)))
    with pytest.raises(ValueError, match="Unsupported Kirin class"):
        checks.verify(raw.replace("bloqade.lanes.bytecode.encoding", "unknown"))
