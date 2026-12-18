# Microarchitecture hackathon

Run a local leaderboard for Gemini microarchitectures. The app uses the Bloqade
checkout above this directory, including the snapshot format from
[PR #461](https://github.com/QuEraComputing/bloqade/pull/461). Its own lockfile
pins the circuit and lanes packages. It does not install web dependencies in the SDK.

## Start the server

Install [uv](https://docs.astral.sh/uv/) and run these commands from the repo root.

```sh
cd hackathon
uv run --locked --python 3.12 python -m leaderboard
```

Open [the leaderboard](http://127.0.0.1:8731). The first run exports the examples
and evaluates Four-qubit, Five-qubit, Shor 9 and Steane 7. The board refreshes as
results arrive. Later starts use the stored results and resume unfinished jobs.
Run one server per database. To start a separate competition, use
`--database round2.sqlite3`. The default file is `leaderboard.sqlite3`.

**Use a trusted local network and trusted files only.** The default server listens
on loopback. Set `--host` to the host computer's classroom IP to share the board.
Use `--port` to change the port. Anyone with access can upload. Anyone with a draft
URL can publish it. The app checks class references before loading Kirin IR and
runs up to two evaluations in separate processes with a three-minute limit each.
These processes have the host user's permissions. Keep the app off the public
internet. All fonts, diagrams and scripts load locally.

## Try a submission

1. Open **Sample files** and download one of the four variants. They also live
   in `examples/upload/`. Try the four-qubit variant without ancillas, then
   compare its S gate with the seeded Four-qubit entry.
2. Select **New submission**, enter a display name, select the JSON and click
   **Run checks**. Save the draft URL to revisit it. The server stores the
   snapshot and results in SQLite.
3. Review the checks and noisy results. Select a block in **Atom layout**.
   Select a gadget in **Gate explorer** and play or step through the compiled
   instructions. The diagram shows its physical circuit. Movement follows
   device lane waypoints. Playback speed is for inspection.
4. Click **Final submit** to add the entry to the board. The same URL becomes
   the entry page. Failed checks prevent publication.

To make a student file, use the same checkout to export an instance of a
[custom microarchitecture](../.agents/docs/gemini-physical-qec.md).

```python
from pathlib import Path
from bloqade.gemini.physical import qec

class ShortSteane(qec.Steane7):
    locations = qec.Steane7.locations[:2]

Path("short-steane.json").write_text(qec.dumps(ShortSteane()), encoding="utf-8")
```

Use a UTF-8 snapshot smaller than 5 MB. Native qlue initialization cannot be
serialized. The app accepts the Kirin classes used by the Gemini physical
kernels. If a new dialect is required, review the allowlist in
[`checks.py`](leaderboard/checks.py) before accepting it.

## Compare results

The check suite follows the [generic Bloqade runner](../test/gemini/test_microarchitectures.py).
It samples each supported circuit directly and through the compiled code with
2,048 noiseless shots. It checks detectors, the set of joint logical Z outcomes
and their frequencies with an eight percentage point tolerance. These are
circuit checks. A phase error invisible in the Z basis can pass.

The same compiled tasks run 4,096 seeded shots per circuit with Gemini noise.
A shot is accepted if no detector fires. A logical error is an accepted shot
outside the ideal set of outcomes. For a Bell pair, this means unequal bits.
The logical error rate is undefined when no shots survive. The move count is
the number of parallel MOVE instructions including preparation.

Overall success is the number of accepted correct shots divided by all
attempts across Logical zero, Logical X and Two-block Pauli. Higher success
wins, then fewer total MOVEs. Equal scores and moves share a rank. Designs
that lack two blocks or the required gates can publish and compete on
individual circuits. Use the circuit selector to compare supported designs
on Phase flip, Bell pair, Controlled phase or S gate as well.

## Tests

From this directory run `uv run --locked --python 3.12 pytest`. The web tests
run real simulations with temporary databases. The SDK test suite runs
separately from the repository root.
