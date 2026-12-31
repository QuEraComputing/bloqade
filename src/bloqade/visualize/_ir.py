"""Read a Kirin method as inert data for the interactive IR outline."""

from typing import Any
from collections import Counter
from collections.abc import Iterator

from kirin import ir, decl, types
from kirin.dialects import cf, scf, func


def _label(value: object) -> str:
    """Describe common attributes without calling arbitrary Python repr hooks."""
    if isinstance(value, ir.PyAttr):
        return _label(value.data)
    if isinstance(value, ir.Method):
        return "@" + (value.sym_name or "<anonymous>")
    if isinstance(value, types.PyClass):
        return value.display_name
    if isinstance(value, types.Generic):
        args = [_label(arg) for arg in value.vars]
        if value.vararg is not None:
            args.append(_label(value.vararg.typ) + "…")
        return f"{_label(value.body)}[{', '.join(args)}]"
    if isinstance(value, types.Literal):
        return f"Literal[{_label(value.data)}]"
    if isinstance(value, types.TypeVar):
        return value.varname
    if isinstance(value, types.Union):
        return " | ".join(sorted(map(_label, value.types)))
    if isinstance(value, func.Signature):
        return f"({', '.join(map(_label, value.inputs))}) → {_label(value.output)}"
    if isinstance(value, types.FunctionType):
        return f"({', '.join(map(_label, value.params_type))}) → {_label(value.return_type)}"
    if isinstance(value, types.TypeAttribute):
        return getattr(value, "name", type(value).__name__)
    if type(value) is str:
        return repr(value[:120] + ("…" if len(value) > 120 else ""))
    if type(value) is tuple:
        items = [_label(item) for item in value[:8]]
        if len(value) > 8:
            items.append("…")
        return "(" + ", ".join(items) + ")"
    if type(value) is int and value.bit_length() > 512:
        return f"<{value.bit_length()}-bit integer>"
    if value is None or type(value) in (float, int, bool, complex):
        return repr(value)
    return f"<{type(value).__name__}>"


def _operation(op: ir.Statement) -> str:
    name = getattr(op, "name", type(op).__name__)
    return f"{op.dialect.name}.{name}" if op.dialect else name


def _bindings(op: ir.Statement) -> Iterator[tuple[int, ir.SSAValue]]:
    """Pair terminator operand slots with the SSA definitions they feed."""
    if not isinstance(op, (cf.Branch, cf.ConditionalBranch, scf.Yield)):
        return
    block = op.parent_block
    if block is None or block.last_stmt is not op:
        return
    if isinstance(op, scf.Yield):
        owner = op.parent_stmt
        if isinstance(owner, scf.IfElse) and len(op.args) == len(owner.results):
            yield from enumerate(owner.results)
        return

    # Kirin records separate operand slices for the two arms. In particular,
    # the condition is not passed unless it also occurs in an argument slice.
    fields = (
        ("arguments",)
        if isinstance(op, cf.Branch)
        else ("then_arguments", "else_arguments")
    )
    if len(op.successors) != len(fields):
        return
    for field, target in zip(fields, op.successors):
        slots = range(len(op.args))[op.args.get_slice(field)]
        if target.parent_node is op.parent_region and len(slots) == len(target.args):
            yield from zip(slots, target.args)


def describe_ir(method: ir.Method) -> dict[str, Any]:
    """Snapshot the ownership tree and cross-links using local, stable IDs.

    Include detached operations one SSA link away. Do not walk into other
    methods, follow arbitrary use chains, run passes or modify the method.
    """
    statements = {op: f"s{i}" for i, op in enumerate(method.code.walk())}
    blocks = {
        block: f"b{i}"
        for i, block in enumerate(
            block
            for op in statements
            for region in op.regions
            for block in region.blocks
        )
    }
    nodes: dict[str, dict[str, Any]] = {}
    values: dict[ir.SSAValue, int] = {}
    region_index = 0

    def ref(value: ir.SSAValue) -> int:
        return values.setdefault(value, len(values))

    for op, key in statements.items():
        children: list[str] = []
        row = nodes[key] = {
            "kind": "Statement",
            "name": _operation(op),
            "args": [ref(arg) for arg in op.args],
            "outputs": [ref(result) for result in op.results],
            "attributes": {k: _label(v) for k, v in op.attributes.items()},
            "successors": [blocks.get(b) for b in op.successors],
            "children": children,
        }
        if op.source is not None:
            row["line"] = op.source.lineno + op.source.lineno_begin
        if op.prev_stmt is not None:
            row["previous"] = statements.get(op.prev_stmt)
        if op.next_stmt is not None:
            row["next"] = statements.get(op.next_stmt)
        if not op.regions:
            continue
        try:
            fields = list(decl.fields(op).regions)
        except AttributeError:
            fields = []
        for i, region in enumerate(op.regions):
            region_id = f"r{region_index}"
            region_index += 1
            children.append(region_id)
            field = fields[i] if i < len(fields) else f"regions[{i}]"
            nodes[region_id] = {
                "kind": "Region",
                "name": f"Region {region_id} · {field}",
                "children": [blocks[b] for b in region.blocks],
            }
            for block in region.blocks:
                nodes[blocks[block]] = {
                    "kind": "Block",
                    "name": "Block ^" + blocks[block],
                    "outputs": [ref(arg) for arg in block.args],
                    "children": [statements[s] for s in block.stmts],
                }

    # A detached statement still consumes its operands, and its results can
    # still be inputs in the method. Keep these statements outside the tree.
    detached: dict[ir.Statement, str] = {}

    def include(op: ir.Statement) -> None:
        if op not in statements and op.parent_block is None:
            detached.setdefault(op, f"d{len(detached)}")

    for value in values:
        if isinstance(value, ir.ResultValue):
            include(value.stmt)
            if value.stmt not in statements:
                continue
        elif not isinstance(value, ir.BlockArgument) or value.block not in blocks:
            continue
        pending = (u for u in value.uses if u.stmt.parent_block is None)
        for use in sorted(pending, key=lambda u: (u.index, _operation(u.stmt))):
            include(use.stmt)

    for op in detached:
        for result in op.results:
            ref(result)
    for op, key in detached.items():
        nodes[key] = {
            "kind": "Statement",
            "name": _operation(op),
            "args": [values.get(arg) for arg in op.args],
            "outputs": [values[result] for result in op.results],
            "children": [],
        }

    # SSA names can be reused across scopes. Show distinct labels at joins.
    seen: Counter[str] = Counter()

    def label(value: ir.SSAValue, index: int) -> str:
        if not value.name:
            return f"%{index}"
        seen[value.name] += 1
        count = seen[value.name]
        return "%" + value.name + (f"#{count}" if count > 1 else "")

    def describe_value(v: ir.SSAValue, index: int) -> dict[str, Any]:
        users, pending = [], []
        outside = 0
        for use in v.uses:
            if use.stmt in statements:
                users.append((statements[use.stmt], use.index))
            elif use.stmt in detached:
                pending.append((detached[use.stmt], use.index))
            else:
                outside += 1
        item: dict[str, Any] = {
            "name": label(v, index),
            "type": _label(v.type),
            "users": sorted(users),
        }
        if pending:
            item["detachedUsers"] = sorted(pending)
        if outside:
            item["outsideUses"] = outside
        if isinstance(v, ir.DeletedSSAValue):
            item["deleted"] = True
        return item

    return {
        "name": method.sym_name or "<anonymous>",
        "nodes": nodes,
        "bindings": [
            (key, slot, values[dest])
            for op, key in statements.items()
            for slot, dest in _bindings(op)
            if dest in values and not isinstance(op.args[slot], ir.DeletedSSAValue)
        ],
        "detached": list(detached.values()),
        "values": [describe_value(v, index) for v, index in values.items()],
    }
