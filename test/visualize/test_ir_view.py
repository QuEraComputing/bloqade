import json

from kirin import ir, types
from kirin.prelude import basic_no_opt, structural_no_opt

from bloqade.visualize._ir import describe_ir


@structural_no_opt
def nested(flag: bool, x: int):
    doubled = x + x
    if flag:
        result = doubled + 1
    else:
        result = doubled - 1
    return result


@basic_no_opt
def jumps(flag: bool, x: int):
    if flag:
        return x
    return x + 1


def test_method_structure_and_cross_links():
    snapshot = describe_ir(nested)
    assert snapshot["name"] == "nested"
    nodes = snapshot["nodes"]
    assert nodes["s0"]["name"] == "func.func"
    assert nodes["s0"]["children"] == ["r0"]
    assert nodes["r0"]["children"] == ["b0"]
    branch = next(n for n in nodes.values() if n["name"] == "scf.if")
    assert [nodes[r]["name"] for r in branch["children"]] == [
        "Region r1 · then_body",
        "Region r2 · else_body",
    ]
    assert all(nodes[r]["children"] for r in branch["children"])
    first, second, *_ = nodes["b0"]["children"]
    assert nodes[first]["next"] == second
    assert nodes[second]["previous"] == first
    x = nodes["b0"]["outputs"][-1]
    assert nodes[first]["args"] == [x, x]
    assert snapshot["values"][x]["type"] == "int"
    assert snapshot["values"][x]["users"] == [(first, 0), (first, 1)]
    names = [value["name"] for value in snapshot["values"]]
    assert len(names) == len(set(names))
    assert json.dumps(snapshot) == json.dumps(describe_ir(nested))
    nested.verify()


def test_branch_targets_match_real_blocks():
    nodes = describe_ir(jumps)["nodes"]
    branch = next(n for n in nodes.values() if len(n.get("successors", ())) == 2)
    assert len(set(branch["successors"])) == 2
    for target in branch["successors"]:
        assert nodes[target]["kind"] == "Block"
        assert target in nodes["r0"]["children"]


def test_snapshot_does_not_format_arbitrary_objects():
    class Payload:
        def __repr__(self):
            raise AssertionError("the visualizer should never call this")

    method = nested.similar()
    method.code.attributes["opaque"] = ir.PyAttr(Payload())
    method.code.attributes["nested"] = ir.PyAttr((Payload(), 3))
    method.code.attributes["signature_hint"] = types.Generic(tuple, types.Int)
    attributes = describe_ir(method)["nodes"]["s0"]["attributes"]
    assert attributes["opaque"] == "<Payload>"
    assert attributes["nested"] == "(<Payload>, 3)"
    assert attributes["signature_hint"] == "tuple[int]"


def test_callee_reference_does_not_inline_or_run_it():
    from bloqade import squin

    @squin.kernel
    def pair():
        q = squin.qalloc(2)
        squin.cx(q[0], q[1])

    snapshot = describe_ir(pair)
    statements = [
        node for node in snapshot["nodes"].values() if node["kind"] == "Statement"
    ]
    assert len(statements) == len(list(pair.code.walk()))
    assert any(node["attributes"].get("callee") == "@cx" for node in statements)
    assert any(v["type"] == "Qubit" for v in snapshot["values"])
