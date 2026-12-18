"""End-to-end submissions using a temporary SQLite database and real workers."""

import io
import time

from leaderboard import store
from leaderboard.web import create_app

from bloqade.gemini.physical import qec


def submit(client, name, code):
    snapshot = io.BytesIO(qec.dumps(code).encode())
    response = client.post(
        "/submit", data={"name": name, "snapshot": (snapshot, "code.json")}
    )
    assert response.status_code == 303
    url = response.location
    assert client.post(url + "/publish").status_code == 409
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if client.get(url + "/status").json["stage"] in ("Ready", "Failed"):
            return url
        time.sleep(0.1)
    raise TimeoutError("Evaluation did not finish")


def test_only_final_submission_appears_on_board(tmp_path):
    database = tmp_path / "test.sqlite3"
    client = create_app(database, tmp_path).test_client()
    url = submit(client, "Student A", qec.FourQubit(use_ancillas=False))
    preview = client.get(url).text
    assert "Final submit" in preview
    assert "Gate explorer" in preview and "Two-block Pauli" in preview
    assert "Student A" not in client.get("/").text

    assert client.get("/count").json["published"] == 0
    client.post(url + "/publish")
    assert client.get("/count").json["published"] == 1
    restarted = create_app(database, tmp_path).test_client()
    assert url in restarted.get("/").text
    assert "Final submit" not in restarted.get(url).text
    assert "Student A" in restarted.get("/?circuit=S+gate").text
    (first,) = store.standings(database)
    assert first["rank"] == 1
    assert first["success"] < first["acceptance"] < 1


def test_incorrect_readout_never_publishes(tmp_path):
    client = create_app(tmp_path / "test.sqlite3", tmp_path).test_client()
    code = qec.FourQubit()
    code.x = code.z
    url = submit(client, "Wrong X", code)
    assert "Logical X produced unexpected" in client.get(url).text
    assert client.post(url + "/publish").status_code == 409
    assert "Wrong X" not in client.get("/").text


def test_single_block_can_compete_in_supported_circuits(tmp_path):
    database = tmp_path / "test.sqlite3"
    client = create_app(database, tmp_path).test_client()
    code = qec.FourQubit()
    code.locations = code.locations[:1]
    url = submit(client, "Single block", code)
    assert client.post(url + "/publish").status_code == 303
    assert "Individual circuits only" in client.get("/").text
    assert store.standings(database)[0]["rank"] is None
    assert store.standings(database, "Logical X")[0]["rank"] == 1
    assert not store.standings(database, "Two-block Pauli")


def test_bad_uploads_are_rejected_before_simulation(tmp_path):
    client = create_app(tmp_path / "test.sqlite3", tmp_path).test_client()
    for name, raw in (("", b"{}"), ("My code", b"{"), ("My code", b"[]")):
        response = client.post(
            "/submit", data={"name": name, "snapshot": (io.BytesIO(raw), "test.json")}
        )
        assert response.status_code == 400
    assert (
        client.post("/submit", headers={"Origin": "https://example.org"}).status_code
        == 403
    )
