"""Read a Kirin method as inert data for the interactive IR outline."""

from typing import Any
from collections import Counter

from kirin import ir, decl, types
from kirin.dialects import func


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


def describe_ir(method: ir.Method) -> dict[str, Any]:
    """Snapshot the ownership tree and cross-links using local, stable IDs.

    Only uses within the current method are included. Referenced methods are
    named rather than traversed. No inference, verification or passes run.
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
        name = getattr(op, "name", type(op).__name__)
        children: list[str] = []
        row = nodes[key] = {
            "kind": "Statement",
            "name": f"{op.dialect.name}.{name}" if op.dialect else name,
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

    # SSA names can be reused across scopes. Show distinct labels at joins.
    seen: Counter[str] = Counter()

    def label(value: ir.SSAValue, index: int) -> str:
        if not value.name:
            return f"%{index}"
        seen[value.name] += 1
        count = seen[value.name]
        return "%" + value.name + (f"#{count}" if count > 1 else "")

    return {
        "name": method.sym_name or "<anonymous>",
        "nodes": nodes,
        "values": [
            {
                "name": label(v, index),
                "type": _label(v.type),
                "users": sorted(
                    (statements[u.stmt], u.index)
                    for u in v.uses
                    if u.stmt in statements
                ),
            }
            for v, index in values.items()
        ],
    }
