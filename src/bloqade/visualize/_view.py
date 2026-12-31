"""Self-contained kernel views for notebooks and offline HTML files."""

import json
from html import escape
from pathlib import Path
from importlib.resources import files

from kirin import ir


class KernelView:
    """A snapshot for display in a trusted notebook or an HTML file.

    The HTML includes the method name, operations and displayed constants.
    Treat saved files like the program they describe.
    """

    def __init__(self, html: str):
        """Store the generated HTML without retaining the method."""
        self._html = html

    def to_html(self) -> str:
        """Return a standalone HTML document with inline offline assets."""
        return self._html

    def save(self, path: str | Path) -> None:
        """Write the current view to a UTF-8 HTML file."""
        Path(path).write_text(self.to_html(), encoding="utf-8")

    def _repr_html_(self) -> str:
        # Isolate CSS, ids and events when a notebook shows several views.
        return (
            '<iframe title="Bloqade kernel" sandbox="allow-scripts" '
            'style="width:100%;height:520px;border:0" '
            f'srcdoc="{escape(self.to_html())}"></iframe>'
        )


def _gate_group(method: ir.Method) -> bool:
    return any(d.name in ("squin.gate", "native.gate") for d in method.dialects)


def _view(method: ir.Method, *, gates: bool, outline: bool) -> KernelView:
    if not isinstance(method, ir.Method):
        raise TypeError("Expected a Kirin ir.Method (a decorated kernel).")
    assets = files(__package__)
    style = assets.joinpath("view.css").read_text(encoding="utf-8")
    scripts = []
    data: dict[str, object] = {"name": method.sym_name or "<anonymous>"}
    if gates and _gate_group(method):
        from ._circuit import describe_circuit

        data["circuit"] = describe_circuit(method)
        scripts.append(assets.joinpath("circuit.js").read_text(encoding="utf-8"))
    elif not outline:
        raise ValueError(
            "Expected the SQuIN or native gate dialect. "
            "Use bloqade.visualize.pretty_print(method) for arbitrary Kirin IR."
        )
    if outline:
        from ._ir import describe_ir

        data["ir"] = describe_ir(method)
        style += assets.joinpath("ir.css").read_text(encoding="utf-8")
        scripts.append(assets.joinpath("ir.js").read_text(encoding="utf-8"))

    # Keep user data out of executable script and prevent HTML end tags.
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    scripts.append(assets.joinpath("view.js").read_text(encoding="utf-8"))
    script = "\n".join(scripts)
    return KernelView(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy"
 content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Bloqade kernel</title><style>{style}</style></head>
<body><header><h1></h1><nav aria-label="View"></nav></header>
<main></main><noscript>Enable JavaScript to inspect this kernel.</noscript>
<script type="application/json" id="bloqade-data">{payload}</script>
<script>(() => {{
"use strict";
{script}
}})();</script></body></html>""")


def draw(method: ir.Method) -> KernelView:
    """Show a circuit and IR for gate kernels, otherwise just the IR outline.

    Pass a Kirin `ir.Method`. SQuIN and native gate kernels open with both
    circuit and IR tabs. Other methods open the IR outline directly.
    Reads the current IR without compiling, running or modifying the kernel.
    Display the returned view in a trusted notebook or call its `save` method.
    """
    return _view(method, gates=True, outline=True)


def circuit(method: ir.Method) -> KernelView:
    """Draw a SQuIN or native gate kernel from its current IR.

    Hover over a gate or focus it with the keyboard to highlight its wires.
    Select it to keep the highlight and display its full label. A meter shows
    a measurement and its result name. Expand a named call to see its gates.
    When a call skips wires, only the marked wires participate.

    Each conditional shows both arms on the same wires. Calls containing a
    conditional start expanded. Choose Explore paths to isolate or compare
    structural alternatives. Some paths may be infeasible.
    Loops with unknown trip counts show one illustrative body. Unsupported
    effects and incomplete structure are reported in the diagram.
    Known loops repeat with iteration-specific wire bindings. An unknown
    trip count shows one illustrative body. Previews stop at 256 wires,
    256 items per loop, 10,000 gates, 20,000 statement visits or 40 levels
    of nesting. Use `pretty_print` to see the underlying control flow.
    """
    return _view(method, gates=True, outline=False)


def pretty_print(method: ir.Method) -> KernelView:
    """Show an interactive ownership outline and SSA links for a Kirin method.

    Select a value in the outline to trace its uses (solid arrows). Dashed
    arrows show values forwarded to block arguments by Kirin branches or
    yielded to an enclosing scf.if result. These bindings do not count as
    additional uses. Other operations show only recorded SSA uses. Click a
    count to visit the corresponding rows, or press Escape to clear the trace.

    All dialects use the same statement, region and block hierarchy. The
    inspector shows the current parent block and recorded uses per operand
    slot. Detached statements directly consuming or supplying a method value
    appear separately. More distant uses are counted without expanding them.
    A snapshot cannot show disconnected objects or distinguish a new statement
    from one removed from a block. Calls name the callee without expanding it.
    Unfamiliar attributes display their type names.
    """
    return _view(method, gates=False, outline=True)
