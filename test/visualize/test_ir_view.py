import json

from kirin import ir, types
from kirin.dialects import py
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


@basic_no_opt
def merge(flag: bool, x: int):
    if flag:
        y = x + 1
    else:
        y = x - 1
    return y * 2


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


def test_branch_bindings_keep_operand_slots_separate_from_direct_uses():
    data = describe_ir(merge)
    nodes = data["nodes"]
    entry, yes, no, join = (nodes[b] for b in nodes["r0"]["children"])
    cond = entry["children"][-1]
    # The same flag occupies three slots. Only the last two feed block arguments.
    flag = entry["outputs"][1]
    assert nodes[cond]["args"] == [flag, flag, flag]
    yes_jump, no_jump = yes["children"][-1], no["children"][-1]
    joined_flag, y = join["outputs"]
    assert data["bindings"] == [
        (cond, 1, yes["outputs"][0]),
        (cond, 2, no["outputs"][0]),
        (yes_jump, 0, joined_flag),
        (yes_jump, 1, y),
        (no_jump, 0, joined_flag),
        (no_jump, 1, y),
    ]
    assert data["values"][y]["users"] == [(join["children"][1], 0)]


def test_yields_bind_only_to_the_immediate_if_results():
    @structural_no_opt
    def two_ifs(a: bool, b: bool, x: int):
        if a:
            if b:
                y = x + 1
            else:
                y = x - 1
        else:
            y = x
        return y

    data = describe_ir(two_ifs)
    nodes = data["nodes"]
    branches = [n for n in nodes.values() if n["name"] == "scf.if"]
    assert len(branches) == 2
    expected = []
    for branch in branches:
        for region in branch["children"]:
            (block,) = nodes[region]["children"]
            term = nodes[block]["children"][-1]
            assert nodes[term]["name"] == "scf.yield"
            expected.extend((term, i, v) for i, v in enumerate(branch["outputs"]))
    assert sorted(data["bindings"]) == sorted(expected)


def test_mismatched_block_arguments_leave_only_the_valid_arm_bound():
    method = jumps.similar()
    yes = method.callable_region.blocks[1]
    yes.args.append_from(types.Int)
    data = describe_ir(method)
    cond = data["nodes"]["b0"]["children"][-1]
    assert data["bindings"] == [(cond, 2, data["nodes"]["b2"]["outputs"][0])]


@structural_no_opt
def pending(x: int):
    _temp = x + x
    return x


def test_repeated_uses_survive_detach_and_disappear_on_delete():
    method = pending.similar()
    block = method.callable_region.blocks[0]
    temp = block.stmts.at(0).results[0]
    add = py.Add(temp, temp)

    def inspect():
        data = describe_ir(method)
        index = data["nodes"]["s1"]["outputs"][0]
        return data, data["values"][index]

    before, value = inspect()
    assert before["detached"] == ["d0"]
    assert value["users"] == []
    assert value["detachedUsers"] == [("d0", 0), ("d0", 1)]
    assert len(temp.uses) == 2 and add.parent_block is None
    assert before["nodes"]["b0"]["children"] == ["s1", "s2"]
    add.insert_before(block.stmts.at(-1))
    attached, value = inspect()
    assert attached["detached"] == []
    assert value["users"] == [("s2", 0), ("s2", 1)]
    assert "detachedUsers" not in value
    add.detach()
    assert inspect()[0] == before
    add.delete()
    after, value = inspect()
    assert after["detached"] == []
    assert value["users"] == []
    assert "detachedUsers" not in value
    method.verify()


def test_operand_can_point_to_a_detached_producer_or_a_deleted_value():
    method = pending.similar()
    block = method.callable_region.blocks[0]
    first = block.stmts.at(0)
    consumer = py.Add(first.results[0], first.results[0])
    consumer.insert_before(block.stmts.at(-1))
    first.detach()
    data = describe_ir(method)
    (producer,) = data["detached"]
    (result,) = data["nodes"][producer]["outputs"]
    assert data["nodes"]["s1"]["args"] == [result, result]
    assert data["values"][result]["users"] == [("s1", 0), ("s1", 1)]
    first.delete(safe=False)
    data = describe_ir(method)
    assert not data["detached"]
    assert all(data["values"][v]["deleted"] for v in data["nodes"]["s1"]["args"])


def test_detached_snapshot_stops_at_one_link_and_counts_outside_uses():
    method = pending.similar()
    block = method.callable_region.blocks[0]
    value = block.stmts.at(0).results[0]
    external = py.Constant(123456789)
    partial = py.Add(value, external.result)
    other = py.Add(value, value)
    other.attributes["private"] = ir.PyAttr("unrelated data")
    ir.Block(stmts=[other])
    py.Add(partial.result, partial.result)
    data = describe_ir(method)
    (key,) = data["detached"]
    row = data["nodes"][key]
    assert row["args"][1] is None
    assert data["values"][row["args"][0]]["outsideUses"] == 2
    assert data["values"][row["outputs"][0]]["outsideUses"] == 2
    assert "unrelated data" not in json.dumps(data)
    assert "123456789" not in json.dumps(data)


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
