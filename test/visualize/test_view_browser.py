"""Optional integration tests for the actual offline HTML, using headless Chrome."""

import os
import subprocess

import pytest
from bloqade.types import Qubit
from kirin.dialects import py

from bloqade import squin, visualize

from .test_ir_view import merge, nested, pending
from .test_kernel_views import feedback

_browser = os.environ.get("BLOQADE_TEST_BROWSER")
pytestmark = pytest.mark.skipif(
    not _browser, reason="Set BLOQADE_TEST_BROWSER to Chrome"
)


def probe(tmp_path, view, checks):
    script = f"""
    <script>
    const find = selector => document.querySelector(selector);
    const all = selector => [...document.querySelectorAll(selector)];
    const check = (ok, message) => {{
      if (!ok) throw new Error(message);
    }};
    try {{
      {checks}
      document.title = "Passed";
    }} catch (error) {{ document.title = String(error); }}
    </script>
    """
    path = tmp_path / "example.html"
    path.write_text(
        view.to_html().replace("</body>", script + "</body>"), encoding="utf8"
    )
    result = subprocess.run(
        [
            _browser,
            "--headless",
            "--no-first-run",
            "--disable-background-networking",
            "--disable-sync",
            f"--user-data-dir={tmp_path / 'profile'}",
            "--dump-dom",
            path.as_uri(),
        ],
        capture_output=True,
        check=True,
        timeout=30,
        text=True,
    )
    assert result.stdout.split("<title>")[1].split("</title>")[0] == "Passed"


def test_circuit_and_ir_navigation(tmp_path):
    probe(
        tmp_path,
        visualize.draw(feedback),
        """
        check(find('.vc-stepper').textContent.includes('of 8'), 'path product');
        check(find('.vc-stepper').hidden && all('.vc-path').length === 1, 'one circuit');
        const blocks = all('.vc-conditional');
        check(blocks.length === 3, 'feedback and both loop iterations');
        const [yes, no] = blocks[0].querySelectorAll('.vc-arm');
        check(yes.textContent.includes('m0') && no.textContent === 'Else', 'condition');
        const x = find('[data-gate="X"]'), z = find('[data-gate="Z"]');
        const inside = (gate, arm) => {
          const g = gate.getBoundingClientRect(), a = arm.getBoundingClientRect();
          return a.left < g.left && g.right < a.right && a.top < g.top && g.bottom < a.bottom;
        };
        check(inside(x, yes) && inside(z, no) && x.offsetTop === z.offsetTop, 'same wire');
        check(blocks[1].textContent.includes('Else · idle'), 'empty else');
        check(all('[data-gate="Measure"]').length === 4, 'shared readout once');
        check(all('.vc-dot').length === 2, 'two iterations of controlled gates');
        find('.vc-gate.call').click();
        check(!find('.vc-gate.call') && all('.vc-dot').length === 3, 'unfold call');
        const gates = all('.vc-gate');
        check(gates[2].dataset.gate === 'Measure', 'measurement');
        check(gates[3].offsetLeft > gates[2].offsetLeft, 'feedback follows readout');
        gates[2].click();
        check(find('.vc-path .vc-info').textContent.includes('m0'), 'result');
        find('.vc-mode').click();
        check(!find('.vc-stepper').hidden && !find('[data-gate="Z"]'), 'one path');
        find('.vc-decision').click();
        check(find('.vc-stepper input').value === '5' && find('[data-gate="Z"]'), 'else arm');
        find('[aria-label="Next path"]').click();
        check(find('.vc-stepper input').value === '6', 'next path');
        find('[aria-label="Previous path"]').click();
        find('.vc-compare').click();
        check(all('.vc-path').length === 4, 'compare four paths');
        all('nav button')[1].click();
        const invoke = all('.ir-name').find(b => b.textContent === 'func.invoke');
        invoke.click();
        check(['Uses', 'Operand 0', 'Block ^b0'].every(s =>
            find('.ir-inspector').textContent.includes(s)), 'ownership and SSA');
        find('.ir-inspector .ir-ref').click();
        check(find('.ir-inspector').closest('li').dataset.node === 's0', 'follow owner');
        all('.ir-action')[0].click();
        check(!invoke.checkVisibility(), 'fold all');
        all('.ir-action')[1].click();
        check(invoke.checkVisibility(), 'expand all');
        all('nav button')[0].click();
        check(all('.vc-path').length === 4 && find('.vc-path').checkVisibility(), 'preserve view');
        find('.vc-mode').click();
        check(all('.vc-path').length === 1 && all('.vc-conditional').length === 3, 'overview');
        find('.vc-mode').click();
        check(find('.vc-stepper input').value === '5', 'resume path');
        """,
    )


def test_circuit_symbols_and_wire_highlights(tmp_path):
    @squin.kernel
    def operations(theta: float):
        q = squin.qalloc(4)
        squin.rx(theta, q[1])
        squin.cx(q[3], q[0])
        squin.cy(q[0], q[1])
        squin.cz(q[3], q[2])
        squin.swap(q[2], q[0])
        squin.ccz(q[3], q[1], q[0])
        squin.reset(q[1])
        return squin.broadcast.measure(q)

    probe(
        tmp_path,
        visualize.circuit(operations),
        """
        const gate = name => find('[data-gate="' + name + '"]');
        const y = el => {const b = el.getBoundingClientRect(); return b.top + b.height/2};
        const wires = all('.vc-wire');
        const aligned = (el, i) => Math.abs(y(el) - y(wires[i])) < 1;
        const cx = gate('CX'), control = cx.querySelector('.vc-dot');
        check(aligned(control, 3) && aligned(cx.querySelector('.vc-target'), 0),
          'control below target');
        const bounds = control.getBoundingClientRect();
        const hit = document.elementFromPoint(bounds.x + bounds.width / 2, y(control));
        check(cx.contains(hit), 'clickable control');
        hit.click();
        check(cx.getAttribute('aria-pressed') === 'true' &&
          all('.vc-wire.active').map(el=>el.textContent).join() === 'q0,q3', 'active operands');
        cx.click();
        check(!find('.vc-wire.active'), 'clear');
        check(gate('CY').textContent === 'Y', 'controlled Y');
        check(gate('CZ').querySelector('.vc-phase') &&
          gate('CCZ').querySelectorAll('.vc-dot').length === 2, 'phase gates');
        const crosses = all('[data-gate=Swap] .vc-cross');
        check(crosses.length === 2 && aligned(crosses[0], 2) && aligned(crosses[1], 0),
          'symmetric swap');
        check(gate('Rx').querySelector('sub').textContent === 'x' &&
          gate('Rx').title.includes('theta'), 'rotation axis and angle');
        check(gate('Measure').title.startsWith('Measure (m0)') &&
          all('[data-gate=Measure] svg').length === 4 && gate('Reset').textContent === 'Reset',
          'measurements have distinct result labels and reset is separate');
        """,
    )


def test_collapsed_call_skips_unused_wire_and_keeps_its_own_name(tmp_path):
    @squin.kernel
    def CX(a: Qubit, b: Qubit):
        squin.cx(a, b)

    @squin.kernel
    def caller():
        q = squin.qalloc(3)
        CX(q[0], q[2])

    probe(
        tmp_path,
        visualize.circuit(caller),
        """
        const call = find('.vc-gate.call');
        check(call.classList.contains('sparse') && call.textContent === 'CX' &&
          all('.vc-pin').length === 2 && !find('.vc-target'), 'only two connected wires');
        // A background Chrome window may not dispatch focus on load.
        call.dispatchEvent(new FocusEvent('focus'));
        check(all('.vc-wire.active').map(el=>el.textContent).join() === 'q0,q2',
          'focus leaves q1 out');
        call.dispatchEvent(new FocusEvent('blur'));
        check(!find('.vc-wire.active'), 'blur clears the highlight');
        call.click();
        check(find('.vc-target') && !find('.vc-gate.call'), 'expanded CX is a real gate');
        """,
    )


def test_statement_lifecycle_and_operand_slot_navigation(tmp_path):
    method = pending.similar()
    first = method.callable_region.blocks[0].stmts.at(0)
    temp = first.results[0]
    py.Add(temp, temp)
    probe(
        tmp_path,
        visualize.pretty_print(method),
        """
        const detail = key => all('.ir-inspector .ir-key')
          .find(el => el.textContent === key)?.nextElementSibling;
        find('[data-node=s1] .ir-use').click();
        check(all('.ir-edge').length === 2 &&
          all('[data-node=d0] [data-trace=use]').length === 2, 'two detached slots');
        find('.ir-clear').click();
        find('[data-node=s0] .ir-name').click();
        check(detail('State').textContent === 'Method root', 'root is not detached');
        find('[data-node=s1] .ir-name').click();
        check(detail('State').textContent === 'Attached', 'attached');
        check(detail('Parent block').textContent === 'Block ^b0', 'actual parent');
        check(detail('Uses').textContent === '0 in method', 'method scope');
        const links = detail('Detached uses').querySelectorAll('button');
        check(links.length === 2 && [...links].every((link, i) =>
          link.textContent.endsWith('operand ' + i)), 'two slots of one detached user');
        check(detail('SSA deletion').textContent.includes('Blocked'), 'recorded uses');
        links[1].click();
        check(detail('State').textContent === 'Detached' && !detail('Owner'), 'no owner');
        check(detail('Parent block').textContent === 'None', 'no parent');
        check(!detail('Previous') && !detail('Next'), 'no linked list neighbors');
        check(detail('Operand 0').textContent === detail('Operand 1').textContent, 'alias');
        check(detail('Result 0') && !detail('Detached uses'), 'independent result uses');
        detail('Operand 0').querySelector('button').click();
        check(detail('State').textContent === 'Attached', 'follow definition back');
        """,
    )


@pytest.mark.parametrize(("method", "name"), [(merge, "%y"), (nested, "%result")])
def test_selected_value_connects_branch_inputs_and_direct_uses(tmp_path, method, name):
    probe(
        tmp_path,
        visualize.pretty_print(method),
        f"const selected = '{name}';"
        + """
        const tokens = () => all('.ir-row .ir-use');
        const token = label => tokens().find(b => b.textContent === label);
        const count = kind => all('.ir-edge[data-kind=' + kind + ']').length;
        const def = token(selected);
        check(!find('.ir-edge') && !find('[data-trace]'), 'no initial trace');
        def.click();
        check(def.dataset.trace === 'definition' && count('bind') === 2, 'merge');
        check(count('use') === 3 && find('.ir-direct').textContent === '1 use',
          'two branch producers, one use of the selected value');
        check(all('.ir-row [aria-pressed=true]').length === 2, 'only chosen value');
        check(token(selected+'#2').dataset.trace === 'binding' &&
          token(selected+'#3').dataset.trace === 'binding', 'both branches');
        check(!token('%x').dataset.trace, 'no unrelated transitive trace');
        const incoming = find('.ir-binding');
        incoming.click();
        const first = document.activeElement;
        incoming.click();
        check(first !== document.activeElement && first.dataset.trace === 'binding' &&
          document.activeElement.dataset.trace === 'binding', 'visit both inputs');
        const toggle = find('.ir-toggle input');
        toggle.click();
        check(!find('.ir-edge') && find('.ir-definition').textContent === selected,
          'hide arrows without losing selection');
        toggle.click();
        check(count('bind') === 2, 'restore arrows');
        token(selected+'#2').click();
        check(count('bind') === 1 && count('use') === 1 &&
          find('.ir-binding').textContent === '1 outgoing', 'one branch only');
        find('.ir-binding').click();
        check(document.activeElement === def, 'follow forwarded value');
        def.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape', bubbles:true}));
        check(!find('.ir-edge') && !find('[data-trace]'), 'escape clears');
        """,
    )


def test_repeated_slots_remain_navigable_after_folding(tmp_path):
    probe(
        tmp_path,
        visualize.pretty_print(nested),
        """
        const x = all('.ir-use').find(el => el.textContent === '%x');
        x.click();
        check(find('.ir-direct').textContent === '2 uses', 'duplicate operands');
        const paths = all('.ir-edge');
        check(paths.length === 2 && paths[0].getAttribute('d') !== paths[1].getAttribute('d'),
          'distinct endpoints');
        const next = find('.ir-direct');
        all('.ir-action')[0].click();
        check(!find('.ir-edge'), 'no arrows to folded rows');
        next.click();
        const first = document.activeElement;
        check(first.checkVisibility() && all('.ir-edge').length === 2, 'unfold use');
        next.click();
        check(document.activeElement !== first && document.activeElement.textContent === '%x',
          'visit next slot');
        find('.ir-definition').click();
        check(document.activeElement === x, 'jump to definition');
        x.click();
        check(!find('.ir-edge') && !find('[data-trace]'), 'click again clears');
        """,
    )


def test_jump_to_last_path_without_building_all_the_others(tmp_path):
    @squin.kernel
    def many():
        q = squin.qalloc(2)
        for _ in range(60):
            if squin.is_one(squin.measure(q[0])):
                squin.x(q[1])
            else:
                squin.z(q[1])

    probe(
        tmp_path,
        visualize.circuit(many),
        """
        check(all('.vc-conditional').length === 60, 'one block per iteration');
        const [first, second] = all('[data-gate=X]');
        first.click();
        second.click();
        check(first.getAttribute('aria-pressed') === 'false' &&
          second.getAttribute('aria-pressed') === 'true', 'distinct loop instances');
        for (const gate of ['X', 'Z', 'Measure'])
          check(all('[data-gate="' + gate + '"]').length === 60, 'linear gate count');
        find('.vc-mode').click();
        const input = find('.vc-stepper input');
        input.value = String(2n ** 60n);
        input.dispatchEvent(new Event('change'));
        check(input.value === '1152921504606846976', 'exact rank');
        check(all('[data-gate="Z"]').length === 60, 'all else arms');
        check(all('.vc-path').length === 1, 'only one diagram mounted');
        """,
    )


def test_nested_conditionals_in_repeated_calls(tmp_path):
    @squin.kernel
    def choose(q: Qubit, a: bool, b: bool):
        if a:
            if b:
                squin.x(q)
            else:
                squin.z(q)
        else:
            squin.h(q)

    @squin.kernel
    def repeated(a: bool, b: bool):
        q = squin.qalloc(1)
        for _ in range(2):
            choose(q[0], a, b)

    probe(
        tmp_path,
        visualize.circuit(repeated),
        """
        const blocks = all('.vc-conditional');
        check(blocks.length === 4, 'open calls containing branches');
        const outer = blocks[0].querySelector('.vc-arm').getBoundingClientRect();
        const inner = blocks[1].getBoundingClientRect();
        check(inner.top >= outer.top + 22 && inner.right <= outer.right, 'nested inside if');
        find('.vc-group button').click();
        check(all('.vc-conditional').length === 2, 'collapse one occurrence');
        find('.vc-gate.call').click();
        check(all('.vc-conditional').length === 4, 'expand one occurrence');
        find('.vc-calls').click();
        check(all('.vc-gate.call').length === 2, 'collapse both calls');
        """,
    )


def test_unresolved_branch_is_not_idle(tmp_path):
    @squin.kernel
    def noise(q: Qubit, flag: bool):
        if flag:
            squin.depolarize(0.1, q)

    @squin.kernel
    def caller(q: Qubit, flag: bool):
        noise(q, flag)

    probe(
        tmp_path,
        visualize.circuit(caller),
        """
        const [yes, no] = all('.vc-arm');
        check(yes.textContent.includes('partial') && no.textContent.includes('idle'),
              'unresolved operation vs empty branch');
        check(find('.vc-notes').textContent.includes('Depolarize'), 'reason');
        """,
    )
