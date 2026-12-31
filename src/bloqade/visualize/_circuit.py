"""Read circuit structure directly from Kirin SSA without executing a kernel."""

import operator
from typing import Any
from dataclasses import dataclass

from kirin import ir, types
from bloqade.types import QubitType
from kirin.dialects import cf, py, scf, func, ilist
from bloqade.squin.gate import stmts as gate
from bloqade.native.dialects.gate import stmts as native_gate

from bloqade import qubit, squin, native

_Nodes = list[dict[str, Any]]
_Env = dict[ir.SSAValue, Any]
_Exit = tuple[bool, tuple]  # True for func.return, false for scf.yield
_MAX_ITEMS = 256
_MATH = {
    py.Add: (operator.add, "+"),
    py.Sub: (operator.sub, "-"),
    py.Mult: (operator.mul, "×"),
    py.Div: (operator.truediv, "/"),
    py.FloorDiv: (operator.floordiv, "//"),
    py.Mod: (operator.mod, "%"),
    py.Eq: (operator.eq, "=="),
    py.NotEq: (operator.ne, "!="),
    py.Lt: (operator.lt, "<"),
    py.LtE: (operator.le, "≤"),
    py.Gt: (operator.gt, ">"),
    py.GtE: (operator.ge, "≥"),
}


@dataclass(frozen=True, slots=True)
class _Wire:
    index: int


class _Register:
    def __init__(self, name: str):
        self.name = name


class _Limit(Exception):
    pass


def _text(value: Any) -> str:
    if type(value) is float:
        return f"{value:.6g}"
    if type(value) in (bool, int, str):
        return str(value)[:80]
    return "?"


def _constant(value: Any, *, scalar: bool = False) -> Any:
    # Keep Python callbacks and overloaded operators out of the traversal.
    if type(value) in (ir.PyAttr, ilist.IList):
        value = value.data
    if value is None or type(value) in (bool, float, range, ir.Method):
        return value
    if type(value) is int and value.bit_length() <= 128:
        return value
    if not scalar and type(value) in (list, tuple) and len(value) <= _MAX_ITEMS:
        return tuple(_constant(x, scalar=True) for x in value)
    if type(value) is slice and all(
        type(x) in (int, type(None)) for x in (value.start, value.stop, value.step)
    ):
        return value
    return "?"


def _same(a: Any, b: Any) -> bool:
    return a is b or (
        type(a) is type(b) and type(a) in (int, float, bool, _Wire) and a == b
    )


def _merge(a: tuple, b: tuple) -> tuple:
    return tuple(x if _same(x, y) else "?" for x, y in zip(a, b))


def _used(nodes: _Nodes) -> list[int]:
    wires = set()
    for node in nodes:
        wires.update(node.get("wires", ()))
        for field in ("then", "else", "body"):
            if field in node:
                wires.update(_used(node[field]))
        for body in node.get("iterations", ()):
            wires.update(_used(body))
    return sorted(wires)


class _Circuit:
    def __init__(self) -> None:
        self.wires: list[str] = []
        self.warnings: list[str] = []
        self.measurements = 0
        self.steps = 0
        self.gate_count = 0
        self.symbols: dict[tuple[_Register, int], _Wire] = {}
        self.library = {
            id(value)
            for module in (qubit, squin, squin.broadcast, native, native.broadcast)
            for value in vars(module).values()
            if isinstance(value, ir.Method)
        }

    def warn(self, message: str, nodes: _Nodes | None = None):
        """Mark incomplete information at the location where it occurs."""
        if message not in self.warnings:
            self.warnings.append(message)
        if nodes is not None:
            nodes.append({"kind": "note", "label": message})

    def wire(self, label: str | None = None) -> _Wire:
        """Assign each allocation a unique diagram row."""
        if len(self.wires) >= _MAX_ITEMS:
            raise _Limit("Circuit exceeds the 256-wire preview limit.")
        wire = _Wire(len(self.wires))
        self.wires.append(label or f"q{wire.index}")
        return wire

    def argument(self, value: ir.SSAValue) -> Any:
        """Use static qubit and register argument types for external wires."""
        name = value.name or "input"
        t = value.type
        if t == QubitType:
            return self.wire(name)
        if (
            isinstance(t, types.Generic)
            and t.body == ilist.IListType.body
            and t.vars
            and t.vars[0] == QubitType
        ):
            if (
                len(t.vars) > 1
                and isinstance(t.vars[1], types.Literal)
                and type(t.vars[1].data) is int
            ):
                return tuple(self.wire(f"{name}[{i}]") for i in range(t.vars[1].data))
            return _Register(name)
        return name

    def gates(self, stmt: ir.Statement, args: tuple, nodes: _Nodes) -> Any:
        """Pair registers by index, keeping the control and target order."""
        name = type(stmt).__name__
        if isinstance(stmt, gate.SingleQubitNonHermitianGate) and stmt.adjoint:
            name += "†"
        if isinstance(stmt, gate.CCZ):
            width = 3
        elif isinstance(stmt, (gate.ControlledGate, gate.TwoQubitGate, native_gate.CZ)):
            width = 2
        else:
            width = 1
        registers = args[-width:]
        if any(
            type(reg) is not tuple or any(not isinstance(q, _Wire) for q in reg)
            for reg in registers
        ):
            self.warn(f"{name} has unresolved wire operands.", nodes)
            return "?"
        if len({len(reg) for reg in registers}) != 1:
            self.warn(f"{name} has unequal register lengths.", nodes)
            return "?"
        results = []
        for row in zip(*registers):
            self.gate_count += 1
            if self.gate_count > 10000:
                raise _Limit("Circuit exceeds the 10,000-gate preview limit.")
            wires = [wire.index for wire in row]
            if len(set(wires)) != len(wires):
                self.warn(f"{name} uses a wire more than once.", nodes)
                continue
            node = {
                "kind": "gate",
                "name": name,
                "wires": wires,
                "params": [_text(v) for v in args[:-width]],
            }
            if isinstance(stmt, qubit.stmts.Measure):
                result = f"m{self.measurements}"
                self.measurements += 1
                results.append(result)
                node["result"] = result
            nodes.append(node)
        return tuple(results)

    def invoke(self, callee: Any, inputs: tuple, nodes: _Nodes, depth: int) -> Any:
        """Follow static calls with new argument bindings for each invocation."""
        if not isinstance(callee, ir.Method):
            self.warn("Dynamic call could not be resolved.", nodes)
            return "?"
        if callee is qubit.qalloc and inputs and type(inputs[0]) is not int:
            self.warn("Allocation size is unknown. Only indexed wires are shown.")
            return _Register(f"q{len(self.wires)}")
        body: _Nodes = []
        _, results = self.block(
            callee.callable_region.blocks[0], {}, (callee, *inputs), body, depth + 1
        )
        if body and id(callee) not in self.library:
            nodes.append(
                {
                    "kind": "call",
                    "name": callee.sym_name or "kernel",
                    "wires": _used(body),
                    "body": body,
                }
            )
        else:
            nodes.extend(body)
        return results[0] if results else None

    def statement(
        self, stmt: ir.Statement, args: tuple, nodes: _Nodes, depth: int
    ) -> Any:
        """Interpret the small subset of data operations needed to bind wires."""
        if isinstance(stmt, py.Constant):
            return _constant(stmt.value)
        if isinstance(stmt, func.Invoke):
            return self.invoke(stmt.callee, args, nodes, depth)
        if isinstance(stmt, func.Call):
            if stmt.kwargs:
                self.warn("Keyword arguments on a dynamic call are unresolved.", nodes)
                return "?"
            return self.invoke(args[0], args[1:], nodes, depth)
        if isinstance(stmt, qubit.stmts.New):
            return self.wire()
        if isinstance(
            stmt,
            (
                gate.Gate,
                native_gate.R,
                native_gate.Rz,
                native_gate.CZ,
                qubit.stmts.Measure,
                qubit.stmts.Reset,
            ),
        ):
            return self.gates(stmt, args, nodes)
        if (
            isinstance(stmt, qubit.stmts.MeasurementPredicate)
            and type(args[0]) is tuple
        ):
            return tuple(f"{type(stmt).__name__}({_text(x)})" for x in args[0])
        if isinstance(stmt, (ilist.New, py.tuple.New)):
            return args
        if isinstance(stmt, (ilist.Map, ilist.ForEach)):
            callee, items = args
            if type(items) in (tuple, range) and len(items) <= _MAX_ITEMS:
                return tuple(
                    self.invoke(callee, (item,), nodes, depth) for item in items
                )
            self.warn("Collection size is unknown or exceeds the preview limit.", nodes)
            return "?"
        if isinstance(stmt, py.Alias):
            return args[0]
        if isinstance(stmt, func.ConstantNone):
            return None
        if isinstance(stmt, py.GetItem):
            obj, index = args
            if type(obj) in (tuple, range) and type(index) in (int, slice):
                try:
                    return obj[index]
                except (ValueError, IndexError):
                    self.warn("Index outside the known register.", nodes)
            elif isinstance(obj, _Register) and type(index) is int:
                key = (obj, index)
                if key not in self.symbols:
                    self.symbols[key] = self.wire(f"{obj.name}[{index}]")
                return self.symbols[key]
        if isinstance(stmt, py.Slice) and all(
            x is None or type(x) is int for x in args
        ):
            return slice(*args)
        if isinstance(stmt, py.Len) and type(args[0]) in (tuple, range):
            return len(args[0])
        if (
            isinstance(stmt, (py.Range, ilist.stmts.Range))
            and all(type(x) is int for x in args)
            and args[-1]
        ):
            return range(*args)
        if isinstance(stmt, py.USub) and type(args[0]) in (int, float):
            return -args[0]
        if type(stmt) in _MATH:
            op, sign = _MATH[type(stmt)]
            a, b = args
            if type(a) in (float, int) and type(b) in (float, int):
                try:
                    return _constant(op(a, b))
                except ArithmeticError:
                    return "?"
            if (
                isinstance(stmt, py.Add)
                and type(a) is tuple
                and type(b) is tuple
                and len(a) + len(b) <= _MAX_ITEMS
            ):
                return a + b
            return f"({_text(a)} {sign} {_text(b)})"[:80]
        if stmt.regions or not stmt.has_trait(ir.Pure):
            self.warn(f"Unsupported operation {type(stmt).__name__}.", nodes)
        return (stmt.results[0].name if stmt.results else None) or "?"

    def loop(
        self, stmt: scf.For, args: tuple, env: _Env, nodes: _Nodes, depth: int
    ) -> _Exit:
        """Compress repeated layers, preserving different wire indices per iteration."""
        iterable, *rest = args
        known = type(iterable) in (tuple, range)
        count = len(iterable) if known else None
        if count is None:
            self.warn("Loop length is unknown. The body is symbolic.")
        elif count > _MAX_ITEMS:
            raise _Limit("Loop exceeds the 256-iteration preview limit.")
        initial = values = tuple(rest)
        block = stmt.body.blocks[0]
        label = block.args[0].name or "item"
        iterations: list[_Nodes] = []
        representative = (
            self.wire(f"{iterable.name}[i]")
            if isinstance(iterable, _Register)
            else label
        )
        returned = False
        for item in iterable if known else (representative,):
            body: _Nodes = []
            returned, values = self.block(block, env, (item, *values), body, depth + 1)
            iterations.append(body)
            if returned:
                self.warn("Early return in loop. Later iterations omitted.")
                break
        if iterations and any(iterations):
            node: dict[str, Any] = {"kind": "loop", "label": label, "count": count}
            if returned or any(body != iterations[0] for body in iterations[1:]):
                node["iterations"] = iterations
            else:
                node["body"] = iterations[0]
            nodes.append(node)
        return returned, values if known else _merge(initial, values)

    def block(
        self, block: ir.Block, outer: _Env, inputs: tuple, nodes: _Nodes, depth: int
    ) -> _Exit:
        """Return whether execution returned from a method and the exit values."""
        env = outer.copy()
        env.update(zip(block.args, inputs))
        return self._walk(block.first_stmt, env, nodes, depth)

    def _branch(
        self,
        stmt: scf.IfElse | cf.ConditionalBranch,
        env: _Env,
        nodes: _Nodes,
        depth: int,
    ) -> _Exit | None:
        cond = env.get(stmt.cond, "?")

        def visit(truth: bool, arm: _Nodes) -> _Exit:
            if isinstance(stmt, cf.ConditionalBranch):
                target = stmt.then_successor if truth else stmt.else_successor
                args = stmt.then_arguments if truth else stmt.else_arguments
                inputs = tuple(env.get(x, "?") for x in args)
            else:
                region = stmt.then_body if truth else stmt.else_body
                if not region.blocks:
                    return False, ()
                target, inputs = region.blocks[0], (cond,)
            return self.block(target, env, inputs, arm, depth + 1)

        if type(cond) is bool:
            done, values = visit(cond, nodes)
            if done or isinstance(stmt, cf.ConditionalBranch):
                return done, values
            env.update(zip(stmt.results, values))
            return None

        yes: _Nodes = []
        no: _Nodes = []
        nodes.append({"kind": "if", "label": _text(cond), "then": yes, "else": no})
        exits = [visit(True, yes), visit(False, no)]
        if isinstance(stmt, scf.IfElse):
            # NOTE: share the suffix unless a branch chooses different operands
            # for later operations, such as a different target for one gate.
            left, right = exits[0][1], exits[1][1]
            if not any(done for done, _ in exits) and all(
                not result.uses or _same(a, b)
                for result, a, b in zip(stmt.results, left, right)
            ):
                env.update(zip(stmt.results, left))
                return None
            for i, (done, outputs) in enumerate(exits):
                if not done:
                    local = env.copy()
                    local.update(zip(stmt.results, outputs))
                    exits[i] = self._walk(
                        stmt.next_stmt, local, (yes, no)[i], depth + 1
                    )
        return all(done for done, _ in exits), _merge(exits[0][1], exits[1][1])

    def _walk(
        self, current: ir.Statement | None, env: _Env, nodes: _Nodes, depth: int
    ) -> _Exit:
        if depth > 40:
            self.warn("Recursive or cyclic IR exceeds the depth limit.", nodes)
            return True, ("?",)
        while current is not None:
            stmt, current = current, current.next_stmt
            self.steps += 1
            if self.steps > 20000:
                raise _Limit("Circuit exceeds the operation preview limit.")
            args = tuple(env.get(arg, "?") for arg in stmt.args)
            if isinstance(stmt, (func.Return, scf.Yield)):
                return isinstance(stmt, func.Return), args
            if isinstance(stmt, cf.Branch):
                return self.block(stmt.successor, env, args, nodes, depth + 1)
            if isinstance(stmt, (scf.IfElse, cf.ConditionalBranch)):
                end = self._branch(stmt, env, nodes, depth)
                if end is not None:
                    return end
                continue
            if isinstance(stmt, scf.For):
                returned, values = self.loop(stmt, args, env, nodes, depth)
                if returned:
                    return True, values
            elif isinstance(stmt, py.unpack.Unpack):
                values = args[0] if type(args[0]) is tuple else ()
            else:
                values = (self.statement(stmt, args, nodes, depth),)
            env.update(zip(stmt.results, values))
        return False, ()


def describe_circuit(method: ir.Method) -> dict[str, Any]:
    """Extract an ordered tree of quantum operations and structural alternatives."""
    circuit = _Circuit()
    nodes: _Nodes = []
    try:
        entry = method.callable_region.blocks[0]
        args = tuple(circuit.argument(arg) for arg in entry.args[1:])
        circuit.block(entry, {}, (method, *args), nodes, 0)
    except (_Limit, OverflowError) as error:
        circuit.warn(str(error), nodes)
    return {"wires": circuit.wires, "nodes": nodes, "warnings": circuit.warnings}
