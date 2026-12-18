"""Check trusted classroom snapshots against noiseless logical simulations."""

import json
from pathlib import Path
from collections import Counter

from kirin import ir, types
from bloqade.types import Qubit
from bloqade.lanes.bytecode.encoding import LocationAddress
from bloqade.decoders.dialects.annotate.types import (
    Detector,
    Observable,
    MeasurementResult,
)

from bloqade import squin
from bloqade.gemini import physical
from bloqade.simulation import PPVMSimulatorBackend
from bloqade.gemini.physical import qec
from bloqade.gemini.physical.simulation import PhysicalSimulatorTask

SHOTS = 2048
CheckedTasks = dict[str, tuple[PhysicalSimulatorTask, set[tuple]]]


def examples(folder: Path) -> None:
    """Export reference entries and separate examples for students to upload."""
    for stem, factory in (
        ("seed/Steane 7", qec.Steane7),
        ("seed/Shor 9", qec.Shor9),
        ("seed/Five-qubit", qec.FiveQubit),
        ("seed/Four-qubit", qec.FourQubit),
        ("upload/Flagged Steane 7", qec.FlaggedSteane7),
        (
            "upload/Flagged Steane 7 (no ancillas)",
            lambda: qec.FlaggedSteane7(use_ancillas=False),
        ),
        ("upload/Five-qubit (no ancillas)", lambda: qec.FiveQubit(use_ancillas=False)),
        ("upload/Four-qubit (no ancillas)", lambda: qec.FourQubit(use_ancillas=False)),
    ):
        path = folder / f"{stem}.json"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(qec.dumps(factory()), encoding="utf-8")


# Kirin imports classes by name. Restrict those references before qec.loads.
# This does not sandbox the compiler or bound the cost of a kernel.
_CLASSES = {
    bool,
    float,
    int,
    list,
    slice,
    str,
    tuple,
    type(None),
    ir.PyAttr,
    ir.Method,
    LocationAddress,
    Qubit,
    Detector,
    Observable,
    MeasurementResult,
}
_CLASSES.update(
    cls
    for cls in vars(types).values()
    if isinstance(cls, type) and issubclass(cls, ir.Attribute)
)
for _dialect in physical.kernel:
    _CLASSES.update(_dialect.attrs)
    _CLASSES.update(_dialect.stmts)
_ALLOWED = {
    (cls.__module__, cls.__name__)
    for cls in _CLASSES
    if cls.__name__ not in {"GetAttr", "SetAttribute"}
}
_ALLOWED.add(("py.ilist", "IList"))


def _check_unit(node):
    if node.get("__serialization_unit__"):
        descriptor = node["module_name"], node["class_name"]
    elif isinstance(unit := node.get("$u"), list) and len(unit) == 4:
        descriptor = unit[1], unit[2]
    else:
        return node
    if descriptor not in _ALLOWED:
        raise ValueError("Unsupported Kirin class in snapshot.")
    return node


def _load(raw: str) -> qec.Microarchitecture:
    try:
        document = json.loads(raw, object_hook=_check_unit)
        if not isinstance(document, dict):
            raise ValueError("Upload a microarchitecture exported by qec.dumps().")
        if document.get("native_initialization") or any(
            "native_initialization" in document.get(key, {})
            for key in ("kernels", "readouts")
        ):
            raise ValueError("Native qlue initialization cannot be submitted.")
        return qec.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON at line {exc.lineno}, column {exc.colno}."
        ) from exc
    except ValueError as exc:
        raise ValueError(f"Invalid microarchitecture. {str(exc)[:200]}") from exc
    except Exception as exc:
        raise ValueError(
            "Invalid snapshot. Export your code with qec.dumps()."
        ) from exc


# Same logical circuits as test/gemini/test_microarchitectures.py.
@squin.kernel
def logical_zero():
    return squin.broadcast.measure(squin.qalloc(1))


@squin.kernel
def phase_flip():
    q = squin.qalloc(1)
    squin.h(q[0])
    squin.z(q[0])
    squin.h(q[0])
    return squin.broadcast.measure(q)


@squin.kernel
def controlled_phase():
    q = squin.qalloc(2)
    squin.x(q[0])
    squin.h(q[1])
    squin.cz(q[0], q[1])
    squin.h(q[1])
    squin.x(q[0])
    return squin.broadcast.measure(q[::-1])


@squin.kernel
def bell_pair():
    q = squin.qalloc(2)
    squin.h(q[0])
    squin.cx(q[0], q[1])
    return squin.broadcast.measure(q)


@squin.kernel
def logical_x():
    q = squin.qalloc(1)
    squin.x(q[0])
    return squin.broadcast.measure(q)


@squin.kernel
def two_block_pauli():
    q = squin.qalloc(2)
    squin.x(q[0])
    squin.z(q[1])
    return squin.broadcast.measure(q)


@squin.kernel
def phase_gate():
    q = squin.qalloc(1)
    squin.s(q[0])
    return squin.broadcast.measure(q)


def verify(raw: str) -> tuple[qec.Microarchitecture, CheckedTasks]:
    """Compare full Z bit strings and retain the tasks for noisy benchmarking."""
    code = _load(raw)
    tasks: CheckedTasks = {}
    cases = (
        ("Logical zero", logical_zero, 1, ()),
        ("Logical X", logical_x, 1, ("x",)),
        ("Two-block Pauli", two_block_pauli, 2, ("x", "z")),
        ("Phase flip", phase_flip, 1, ("h", "z")),
        ("Bell pair", bell_pair, 2, ("h", "cx")),
        ("Controlled phase", controlled_phase, 2, ("x", "h", "cz")),
        ("S gate", phase_gate, 1, ("s",)),
    )
    # Use the same independent seed per circuit even if earlier gates are absent.
    for seed, (name, kernel, blocks, gates) in enumerate(cases, start=42):
        if blocks > len(code.locations) or any(
            getattr(code, gate, None) is None for gate in gates
        ):
            continue
        logical = PPVMSimulatorBackend(seed=42).sample(kernel, shots=SHOTS)
        expected = Counter(map(tuple, logical.measurements))
        try:
            compiled = qec.LowerToPhysical(code).emit(kernel)
            simulator = physical.GeminiPhysicalSimulator(
                backend=PPVMSimulatorBackend(seed=seed)
            )
            task = simulator.task(compiled)
            result = task.run(shots=SHOTS, with_noise=False)
        except Exception as exc:
            raise ValueError(
                f"{name} failed to compile or simulate. {str(exc)[:200]}"
            ) from exc

        if any(map(any, result.detectors)):
            raise ValueError(f"{name} triggered detectors without noise.")
        actual = Counter(map(tuple, result.observables))
        # Match the generic runner's eight percentage point tolerance for Bell sampling.
        if actual.keys() != expected.keys() or any(
            abs(actual[bits] - count) > 0.08 * SHOTS for bits, count in expected.items()
        ):
            raise ValueError(f"{name} produced unexpected logical measurements.")
        tasks[name] = task, set(expected)
    return code, tasks
