"""Optional integration tests for the actual offline HTML, using headless Chrome."""

import os
import subprocess

import pytest

from bloqade import squin, visualize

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
        check(all('.vc-dot').length === 2, 'two iterations of controlled gates');
        find('.vc-gate.call').click();
        check(!find('.vc-gate.call') && all('.vc-dot').length === 3, 'unfold call');
        const gates = all('.vc-gate');
        check(gates[2].dataset.gate === 'Measure', 'measurement');
        check(gates[3].offsetLeft > gates[2].offsetLeft, 'feedback follows readout');
        gates[2].click();
        check(find('.vc-path .vc-info').textContent.includes('m0'), 'result');
        find('.vc-decision').click();
        check(find('.vc-stepper input').value === '5' && find('[data-gate="Z"]'), 'else arm');
        find('[aria-label="Next path"]').click();
        check(find('.vc-stepper input').value === '6', 'next path');
        find('[aria-label="Previous path"]').click();
        all('.vc-toolbar > button')[0].click();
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
        const input = find('.vc-stepper input');
        input.value = String(2n ** 60n);
        input.dispatchEvent(new Event('change'));
        check(input.value === '1152921504606846976', 'exact rank');
        check(all('[data-gate="Z"]').length === 60, 'all else arms');
        check(all('.vc-path').length === 1, 'only one diagram mounted');
        """,
    )
