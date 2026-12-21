from __future__ import annotations

import json
from io import BytesIO
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from kirin import ir
from matplotlib import pyplot as plt, animation
from kirin.dialects import py
from bloqade.lanes.prelude import kernel
from bloqade.lanes.dialects import move
from bloqade.lanes.arch.spec import ArchSpec
from bloqade.lanes.analysis.atom import AtomState
from bloqade.lanes.bytecode.word import Word
from bloqade.lanes.bytecode._native import (
    Grid as RustGrid,
    Mode as RustMode,
    Zone as RustZone,
    SiteBus,
    LocationAddress as RustLocAddr,
)
from bloqade.lanes.bytecode.encoding import Direction, SiteLaneAddress
from bloqade.lanes.rewrite.transversal import steane_star_theta
from bloqade.lanes.analysis.atom.atom_state_data import AtomStateData

from bloqade.gemini.visualize import plotly_debug
from bloqade.gemini.visualize.plotly_debug import DebugStep


@pytest.fixture
def small_arch_spec() -> ArchSpec:
    word = Word(sites=((0, 0), (1, 0)))
    rust_grid = RustGrid.from_positions([0.0, 1.0], [0.0])
    rust_zone = RustZone(
        name="test",
        grid=rust_grid,
        site_buses=[SiteBus(src=[0], dst=[1])],
        word_buses=[],
        words_with_site_buses=[0],
        sites_with_word_buses=[],
        entangling_pairs=[],
    )
    rust_mode = RustMode(
        name="all",
        zones=[0],
        bitstring_order=[RustLocAddr(0, 0, 0), RustLocAddr(0, 0, 1)],
    )
    lane = SiteLaneAddress(
        word_id=0,
        site_id=0,
        bus_id=0,
        direction=Direction.FORWARD,
        zone_id=0,
    )
    return ArchSpec.from_components(
        words=(word,),
        zones=(rust_zone,),
        modes=[rust_mode],
        paths={lane: ((0.0, 0.0), (0.5, 0.75), (1.0, 0.0))},
    )


def _state_at(arch_spec: ArchSpec, *, moved: bool) -> tuple[AtomState, Any]:
    lane = SiteLaneAddress(
        word_id=0,
        site_id=0,
        bus_id=0,
        direction=Direction.FORWARD,
        zone_id=0,
    )
    src, dst = arch_spec.get_endpoints(lane)
    location = dst if moved else src
    state = AtomState(
        AtomStateData.from_fields(
            locations_to_qubit={location: 0},
            qubit_to_locations={0: location},
            prev_lanes={0: lane} if moved else None,
        )
    )
    return state, lane


def test_build_debugger_figure_has_clickable_step_slider(
    plotly, monkeypatch, small_arch_spec: ArchSpec
) -> None:
    state, _ = _state_at(small_arch_spec, moved=False)
    step = DebugStep(move.Load(), state, "Step 1 / 1: Load()")
    monkeypatch.setattr(plotly_debug, "collect_debug_steps", lambda *_args: [step])

    figure = plotly_debug.build_plotly_debugger_figure(
        MagicMock(),
        small_arch_spec,
        interactive=True,
        pause_time=0.5,
        atom_marker="o",
        theme="light",
        height=600,
    )

    # 2 architecture + 3 static circuit + 1 route + circuit highlight + gate + atoms
    assert len(cast(Any, figure.data)) == 9
    assert len(figure.frames) == 1
    assert len(figure.layout.sliders) == 1
    assert figure.layout.sliders[0].steps[0].method == "animate"
    assert figure.layout.meta["bloqadePlotlyDebugger"] == {
        "stepCount": 1,
        "frameCount": 1,
        "frameDurationMs": 500,
        "autoPlay": False,
        "frameNames": ["step-0"],
        "routeTraceCount": 1,
        "architectureTraceCount": 2,
        "circuitTraceIndices": [2, 3, 4],
        "circuitColumnCount": 0,
        "circuitStepColumns": [],
    }
    html = figure.to_html(full_html=False, include_plotlyjs=False)
    assert "plotly_animatingframe" in html
    assert "'sliders[0].active': frameIndex" in html
    site_trace = cast(Any, figure.data)[
        figure.layout.meta["archVisualizerSiteTraceIndex"]
    ]
    atom_trace = cast(Any, figure.data[-1])
    assert site_trace.name == "sites"
    assert site_trace.marker.color == "#e2e8f0"
    assert site_trace.marker.size == 9
    assert figure.layout.meta["archVisualizerSiteLanePreviewMode"] == "hover"
    assert "grid (x, y)" in site_trace.hovertemplate
    assert list(atom_trace.text) == ["0"]
    assert "atom %{customdata[0]}" in atom_trace.hovertemplate
    assert "(zone, word, site)" in atom_trace.hovertemplate
    assert "grid (x, y)" in atom_trace.hovertemplate
    assert list(atom_trace.customdata[0]) == [0, 0, 0, 0, 0, 0, ""]
    assert atom_trace.meta["bloqadeTraceKind"] == "atom"


def test_gate_parameters_are_shown_on_affected_atom_and_gate(
    plotly, monkeypatch, small_arch_spec: ArchSpec
) -> None:
    state, _ = _state_at(small_arch_spec, moved=False)
    location = state.data.qubit_to_locations[0]
    load = move.Load()
    axis_angle = py.Constant(value=ir.PyAttr(0.25))
    rotation_angle = py.Constant(value=ir.PyAttr(1.5))
    statement = move.LocalR(
        current_state=load.result,
        axis_angle=axis_angle.result,
        rotation_angle=rotation_angle.result,
        location_addresses=(location,),
    )
    step = DebugStep(
        statement,
        state,
        "Step 1 / 1: LocalR(0.25, 1.5)",
        parameter_values=(0.25, 1.5),
    )
    monkeypatch.setattr(plotly_debug, "collect_debug_steps", lambda *_args: [step])

    figure = plotly_debug.build_plotly_debugger_figure(
        MagicMock(),
        small_arch_spec,
        interactive=True,
        pause_time=0.5,
        atom_marker="o",
        theme="light",
        height=600,
    )

    gate_trace = cast(Any, figure.data[-2])
    atom_trace = cast(Any, figure.data[-1])
    expected = "LocalR(axis_angle=0.25, rotation_angle=1.5)"
    assert expected in gate_trace.hovertemplate
    assert atom_trace.customdata[0][6] == f"<br><b>gate:</b> {expected}"
    assert "%{customdata[6]}" in atom_trace.hovertemplate


def test_global_gate_is_visible_and_hoverable_on_single_row_architecture(
    plotly, monkeypatch, small_arch_spec: ArchSpec
) -> None:
    state, _ = _state_at(small_arch_spec, moved=False)
    load = move.Load()
    axis_angle = py.Constant(value=ir.PyAttr(0.125))
    rotation_angle = py.Constant(value=ir.PyAttr(-0.5))
    statement = move.GlobalR(
        current_state=load.result,
        axis_angle=axis_angle.result,
        rotation_angle=rotation_angle.result,
    )
    step = DebugStep(
        statement,
        state,
        "Step 1 / 1: GlobalR(0.125, -0.5)",
        parameter_values=(0.125, -0.5),
    )
    monkeypatch.setattr(plotly_debug, "collect_debug_steps", lambda *_args: [step])

    figure = plotly_debug.build_plotly_debugger_figure(
        MagicMock(),
        small_arch_spec,
        interactive=True,
        pause_time=0.5,
        atom_marker="o",
        theme="light",
        height=600,
    )

    gate_trace = cast(Any, figure.data[-2])
    atom_trace = cast(Any, figure.data[-1])
    expected = "GlobalR(axis_angle=0.125, rotation_angle=-0.5)"
    assert gate_trace.fill == "toself"
    assert gate_trace.hoveron == "fills"
    assert gate_trace.zorder == -10
    assert min(gate_trace.y) < max(gate_trace.y)
    assert expected in gate_trace.hovertemplate
    assert atom_trace.customdata[0][6] == f"<br><b>gate:</b> {expected}"


def test_collect_debug_steps_resolves_global_gate_parameters_from_frame(
    small_arch_spec: ArchSpec,
) -> None:
    @kernel
    def global_gate_kernel():
        state = move.load()
        state = move.fill(
            state,
            location_addresses=(move.LocationAddress(0, 0, 0),),
        )
        move.global_r(state, axis_angle=0.125, rotation_angle=-0.5)

    global_step = next(
        step
        for step in plotly_debug.collect_debug_steps(
            global_gate_kernel, small_arch_spec
        )
        if isinstance(step.statement, move.GlobalR)
    )

    assert global_step.parameter_values == (0.125, -0.5)
    assert global_step.title.endswith("GlobalR(0.125, -0.5)")


def test_star_r_highlights_only_its_target_and_has_a_circuit_column(
    plotly, small_arch_spec: ArchSpec
) -> None:
    _, lane = _state_at(small_arch_spec, moved=False)
    source, target = small_arch_spec.get_endpoints(lane)

    @kernel
    def star_program():
        state = move.fill(move.load(), location_addresses=(source, target))
        move.star_r(
            state, 0.125, 0.1, location_addresses=(target,), qubit_indices=(0, 2, 4)
        )

    figure = plotly_debug.build_plotly_debugger_figure(
        star_program,
        small_arch_spec,
        interactive=True,
        pause_time=0.5,
        atom_marker="o",
        theme="light",
        height=600,
    )
    gate, atoms = cast(Any, figure.frames[-1].data)[-2:]
    assert gate.name == "StarR"
    assert list(gate.x) == [small_arch_spec.get_position(target)[0]]
    assert atoms.customdata[0][6] == ""
    assert "StarR(axis_angle=0.125, rotation_angle=0.1)" in atoms.customdata[1][6]
    gates = next(
        trace for trace in cast(Any, figure.data) if trace.name == "Circuit gates"
    )
    assert list(gates.text) == ["R*"]
    assert gates.customdata[0][3] == 1


def test_compiled_and_unbound_angles_keep_their_operand_positions(
    small_arch_spec: ArchSpec,
) -> None:
    @kernel(fold=False)
    def angle_program(axis: float):
        state = move.fill(
            move.load(), location_addresses=(move.LocationAddress(0, 0, 0),)
        )
        state = move.local_rz(
            state,
            steane_star_theta(0.125),
            location_addresses=(move.LocationAddress(0, 0, 0),),
        )
        move.global_r(state, axis, 0.25)

    steps = plotly_debug.collect_debug_steps(angle_program, small_arch_spec)
    local_gate, global_gate = plotly_debug.circuit_columns(steps, small_arch_spec)
    assert steps[-2].parameter_values == pytest.approx((steane_star_theta(0.125),))
    assert "rotation_angle=" in local_gate.description
    assert global_gate.description == "GlobalR(axis_angle=?, rotation_angle=0.25)"


@pytest.mark.parametrize("lowered", [False, True])
def test_gate_and_measurement_do_not_repeat_transport(
    plotly, small_arch_spec: ArchSpec, lowered: bool
) -> None:
    _, lane = _state_at(small_arch_spec, moved=False)

    @kernel
    def transport():
        state = move.fill(
            move.load(), location_addresses=(move.LocationAddress(0, 0, 0),)
        )
        state = move.move(state, lanes=(lane,))
        state = move.global_rz(state, 0.125)
        move.end_measure(state, zone_addresses=(move.ZoneAddress(0),))

    if not lowered:
        # The stack-move frontend emits a two-result Measure before lowering.
        end = next(
            s
            for s in transport.callable_region.walk()
            if isinstance(s, move.EndMeasure)
        )
        move.Measure(
            end.current_state, zone_addresses=end.zone_addresses
        ).insert_before(end)
        end.delete()

    figure = plotly_debug.build_plotly_debugger_figure(
        transport,
        small_arch_spec,
        interactive=True,
        pause_time=0.5,
        atom_marker="o",
        theme="light",
        height=600,
    )
    frames = cast(Any, figure.frames)
    assert len(frames) == 5
    assert [f.data[0].visible for f in frames] == [False, False, True, False, False]
    expected = "EndMeasure" if lowered else "Measure"
    assert frames[-1].data[-2].name == expected
    assert f"{expected}(zones=(0,))" in frames[-1].data[-1].customdata[0][6]
    assert figure.layout.meta["bloqadePlotlyDebugger"]["circuitStepColumns"] == [3, 4]
    gates = next(
        trace for trace in cast(Any, figure.data) if trace.name == "Circuit gates"
    )
    assert gates.customdata[-1][4] == "measurement"


def test_end_measure_is_a_distinct_zone_wide_debug_step(
    plotly,
    small_arch_spec: ArchSpec,
) -> None:
    @kernel
    def measuring_kernel():
        state = move.load()
        state = move.fill(
            state,
            location_addresses=(move.LocationAddress(0, 0, 0),),
        )
        move.end_measure(state, zone_addresses=(move.ZoneAddress(0),))

    steps = plotly_debug.collect_debug_steps(measuring_kernel, small_arch_spec)

    assert isinstance(steps[-1].statement, move.EndMeasure)
    assert steps[-1].state.data.qubit_to_locations == {0: move.LocationAddress(0, 0, 0)}
    assert "EndMeasure()" in steps[-1].title

    figure = plotly_debug.build_plotly_debugger_figure(
        measuring_kernel,
        small_arch_spec,
        interactive=True,
        pause_time=0.5,
        atom_marker="o",
        theme="light",
        height=600,
    )
    gate_trace = cast(Any, figure.frames[-1].data[-2])
    atom_trace = cast(Any, figure.frames[-1].data[-1])
    assert gate_trace.name == "EndMeasure"
    assert gate_trace.fill == "toself"
    assert gate_trace.fillcolor == "#d97706"
    assert "EndMeasure(zones=(0,))" in gate_trace.hovertemplate
    assert "EndMeasure(zones=(0,))" in atom_trace.customdata[0][6]


def test_move_path_hover_shows_source_and_destination(
    plotly, monkeypatch, small_arch_spec: ArchSpec
) -> None:
    state, _ = _state_at(small_arch_spec, moved=True)
    monkeypatch.setattr(
        plotly_debug,
        "collect_debug_steps",
        lambda *_args: [DebugStep(move.Load(), state, "Step 1 / 1: Load()")],
    )

    figure = plotly_debug.build_plotly_debugger_figure(
        MagicMock(),
        small_arch_spec,
        interactive=True,
        pause_time=1.0,
        atom_marker="s",
        theme="light",
        height=600,
    )

    debugger_meta = figure.layout.meta["bloqadePlotlyDebugger"]
    dynamic_start = debugger_meta["architectureTraceCount"] + len(
        debugger_meta["circuitTraceIndices"]
    )
    route_traces = cast(Any, figure.data[dynamic_start : dynamic_start + 2])
    route_trace = route_traces[0]
    atom_trace = cast(Any, figure.data[-1])
    assert len(cast(Any, figure.data)) == 10
    assert figure.layout.meta["bloqadePlotlyDebugger"]["routeTraceCount"] == 2
    assert route_trace.visible is True
    assert route_trace.hoverinfo == "skip"
    assert route_trace.hovertemplate is None
    assert route_trace.meta["bloqadeTraceKind"] == "movePath"
    assert route_trace.meta["segments"] == [
        {
            "atomId": 0,
            "busLabel": "Zone ID 0, Site bus 0",
            "source": "(0, 0, 0)",
            "destination": "(0, 0, 1)",
            "color": "rgb(68, 1, 84)",
            "start": [0.0, 0.0],
            "end": [0.5, 0.75],
        }
    ]
    assert list(route_trace.marker.symbol) == ["circle", "arrow", "circle"]
    assert route_trace.marker.size[1] == 16
    assert route_trace.marker.angleref == "up"
    assert route_trace.marker.line.width == 1.5
    assert route_trace.line.width == 4
    assert route_trace.line.color != route_traces[1].line.color
    assert list(route_trace.x[:2]) == pytest.approx([0.0, 0.5])
    assert list(route_traces[1].x[:2]) == pytest.approx([0.5, 1.0])
    assert len(cast(Any, figure.frames[0].data)) == 5
    bus_trace = cast(Any, figure.data[0])
    assert bus_trace.line.dash == "dash"
    assert atom_trace.marker.symbol == "square"


def test_only_standalone_debugger_html_requests_initial_focus(
    plotly, monkeypatch, small_arch_spec: ArchSpec, tmp_path
) -> None:
    state, _ = _state_at(small_arch_spec, moved=False)
    steps = [DebugStep(move.Load(), state, f"Step {i}") for i in (1, 2)]
    monkeypatch.setattr(plotly_debug, "collect_debug_steps", lambda *_args: steps)
    figure = plotly_debug.build_plotly_debugger_figure(
        MagicMock(),
        small_arch_spec,
        interactive=True,
        pause_time=1.0,
        atom_marker="o",
        theme="light",
        height=600,
    )

    focus_guard = "document.activeElement === document.body"
    for full_html in (True, False):
        options = {"full_html": full_html, "include_plotlyjs": False}
        html = figure.to_html(**options)
        assert (focus_guard in html) == full_html
        output = tmp_path / "debugger.html"
        figure.write_html(output, **options)
        assert (focus_guard in output.read_text(encoding="utf-8")) == full_html


def test_shorter_route_frames_hide_preceding_arrows(
    plotly, monkeypatch, small_arch_spec: ArchSpec
) -> None:
    moved_state, _ = _state_at(small_arch_spec, moved=True)
    stationary_state, _ = _state_at(small_arch_spec, moved=False)
    monkeypatch.setattr(
        plotly_debug,
        "collect_debug_steps",
        lambda *_args: [
            DebugStep(move.Load(), moved_state, "Move"),
            DebugStep(move.Load(), stationary_state, "Stationary"),
        ],
    )

    figure = plotly_debug.build_plotly_debugger_figure(
        MagicMock(),
        small_arch_spec,
        interactive=True,
        pause_time=1.0,
        atom_marker="o",
        theme="light",
        height=600,
    )

    moved_route_traces = cast(Any, figure.frames[0].data[:2])
    stationary_route_traces = cast(Any, figure.frames[1].data[:2])
    assert all(trace.visible is True for trace in moved_route_traces)
    assert all(trace.visible is False for trace in stationary_route_traces)
    assert all(list(trace.x) == [] for trace in stationary_route_traces)
    slider = figure.layout.sliders[0]
    assert slider.pad.l == slider.pad.r == 42
    assert slider.transition.duration == 0
    playback_menu = figure.layout.updatemenus[-1]
    assert [button.label for button in playback_menu.buttons] == [
        "Play steps",
        "Pause",
    ]
    assert [button.method for button in playback_menu.buttons] == [
        "animate",
        "animate",
    ]
    assert playback_menu.x == pytest.approx(0.0)
    assert playback_menu.xanchor == "left"
    assert playback_menu.y == pytest.approx(1.09)
    assert [menu.x for menu in figure.layout.updatemenus[:-1]] == pytest.approx(
        [0.18, 0.47, 0.75]
    )
    assert all(
        menu.y == pytest.approx(playback_menu.y)
        for menu in figure.layout.updatemenus[:-1]
    )


def test_noninteractive_figure_hides_controls(
    plotly, monkeypatch, small_arch_spec: ArchSpec
) -> None:
    state, _ = _state_at(small_arch_spec, moved=False)
    monkeypatch.setattr(
        plotly_debug,
        "collect_debug_steps",
        lambda *_args: [DebugStep(move.Load(), state, "Load()")],
    )

    figure = plotly_debug.build_plotly_debugger_figure(
        MagicMock(),
        small_arch_spec,
        interactive=False,
        pause_time=1.0,
        atom_marker="o",
        theme="light",
        height=600,
    )

    assert not figure.layout.sliders
    assert len(figure.layout.updatemenus) == 3
    assert all(
        "Play steps" not in [button.label for button in menu.buttons]
        for menu in figure.layout.updatemenus
    )


@pytest.fixture
def playback_kernel():
    @kernel
    def program():
        state = move.load()
        move.fill(state, location_addresses=(move.LocationAddress(0, 0, 0),))

    return program


@pytest.mark.parametrize("interactive", [True, False])
def test_debugger_html_preserves_playback(
    plotly, small_arch_spec: ArchSpec, playback_kernel, interactive, tmp_path
) -> None:
    figure = plotly_debug.plotly_debugger(
        playback_kernel,
        small_arch_spec,
        interactive=interactive,
        pause_time=0.375,
        show=False,
    )
    assert figure is not None and len(figure.frames) >= 2
    options = dict(include_plotlyjs=False, div_id="demo")
    output = tmp_path / "debugger.html"
    figure.write_html(output, **options)
    play = "Plotly.animate('demo', null"
    for html in (figure.to_html(**options), output.read_text(encoding="utf-8")):
        if interactive:
            assert play not in html
        else:
            assert play + ", " in html
            animation = html.split(play + ", ", 1)[1].split(");", 1)[0]
            assert json.loads(animation)["frame"]["duration"] == 375

    assert play not in figure.to_html(**options, auto_play=False)
    html = figure.to_html(**options, auto_play=True, animation_opts={"mode": "next"})
    assert play + ', {"mode": "next"}' in html


def test_debugger_recognizes_hosted_jupyter_shell(
    plotly, small_arch_spec: ArchSpec, playback_kernel
) -> None:
    base = type("ZMQInteractiveShell", (), {})
    hosted_shell = type("HostedKernelShell", (base,), {})()
    with (
        patch("IPython.core.getipython.get_ipython", return_value=hosted_shell),
        patch("bloqade.gemini.visualize.arch.PLOTLYJS_MODE", False),
        patch("IPython.display.display") as display,
        patch("plotly.io._base_renderers.open_html_in_browser") as open_browser,
    ):
        plotly_debug.plotly_debugger(playback_kernel, small_arch_spec)

    assert not open_browser.called
    assert "Plotly.addFrames(" in display.call_args.args[0].data
    assert "Plotly.animate('" not in display.call_args.args[0].data


def test_plotly_debugger_defaults_to_browser_outside_jupyter(
    plotly, small_arch_spec: ArchSpec, playback_kernel
) -> None:
    with (
        patch("IPython.core.getipython.get_ipython", return_value=None),
        patch("plotly.io._base_renderers.open_html_in_browser") as open_browser,
    ):
        result = plotly_debug.plotly_debugger(playback_kernel, small_arch_spec)

    assert result is None
    html = open_browser.call_args.args[0]
    assert '"scrollZoom": true' in html
    assert "Plotly.animate('" not in html


def test_plotly_debugger_can_return_figure_without_displaying(
    monkeypatch, small_arch_spec: ArchSpec
) -> None:
    figure = MagicMock()
    monkeypatch.setattr(
        plotly_debug, "build_plotly_debugger_figure", lambda *_args, **_kwargs: figure
    )

    result = plotly_debug.plotly_debugger(MagicMock(), small_arch_spec, show=False)

    assert result is figure
    figure.show.assert_not_called()


def test_plotly_debugger_exports_mp4_without_displaying(
    monkeypatch, small_arch_spec: ArchSpec, tmp_path
) -> None:
    figure = MagicMock()
    export = MagicMock()
    monkeypatch.setattr(
        plotly_debug, "build_plotly_debugger_figure", lambda *_args, **_kwargs: figure
    )
    monkeypatch.setattr(plotly_debug, "_export_plotly_mp4", export)
    output = tmp_path / "plotly.mp4"

    assert (
        plotly_debug.plotly_debugger(
            MagicMock(), small_arch_spec, to_mp4=output, show=False
        )
        is figure
    )
    export.assert_called_once_with(figure, output, 1.0)
    figure.show.assert_not_called()


def test_plotly_mp4_export_applies_each_frame(plotly, monkeypatch, tmp_path) -> None:
    if not animation.writers.is_available("ffmpeg"):
        pytest.skip("FFmpeg is not installed")
    go = plotly_debug._plotly()
    figure = go.Figure(
        data=[go.Scatter(x=[0], y=[0])],
        frames=[
            go.Frame(data=[go.Scatter(x=[1], y=[0])], traces=[0]),
            go.Frame(data=[go.Scatter(x=[2], y=[0])], traces=[0]),
        ],
    )
    figure.update_layout(
        width=32,
        height=32,
        sliders=[
            {
                "active": 0,
                "currentvalue": {"prefix": "Step: "},
                "steps": [
                    {"label": "1", "method": "animate", "args": [["step-0"]]},
                    {"label": "2", "method": "animate", "args": [["step-1"]]},
                ],
            }
        ],
    )
    observed: list[tuple[list[int], int]] = []

    def fake_to_image(self, *, format: str) -> bytes:
        assert format == "png"
        observed.append((list(self.data[0].x), self.layout.sliders[0].active))
        image = BytesIO()
        plt.imsave(image, np.zeros((8, 8, 3)), format="png")
        return image.getvalue()

    monkeypatch.setattr(go.Figure, "to_image", fake_to_image)
    output = tmp_path / "plotly.mp4"
    plotly_debug._export_plotly_mp4(figure, output, pause_time=0)

    assert observed == [([1], 0), ([2], 1)]
    assert figure.layout.sliders[0].active == 0
    assert output.read_bytes()[4:8] == b"ftyp"


def test_plotly_mp4_reports_missing_image_renderer_and_removes_partial_file(
    plotly, monkeypatch, tmp_path
) -> None:
    if not animation.writers.is_available("ffmpeg"):
        pytest.skip("FFmpeg is not installed")
    go = plotly_debug._plotly()
    figure = go.Figure(data=[go.Scatter(x=[0], y=[0])])
    figure.update_layout(width=32, height=32)

    def missing_kaleido(self, *, format: str) -> bytes:
        raise ValueError("Image export using the kaleido engine requires kaleido")

    monkeypatch.setattr(go.Figure, "to_image", missing_kaleido)
    output = tmp_path / "missing-kaleido.mp4"
    with pytest.raises(RuntimeError, match="Kaleido"):
        plotly_debug._export_plotly_mp4(figure, output, pause_time=0)
    assert not output.exists()


def test_plotly_debugger_argument_validation(small_arch_spec: ArchSpec) -> None:
    with pytest.raises(ValueError, match="pause_time"):
        plotly_debug.build_plotly_debugger_figure(
            MagicMock(),
            small_arch_spec,
            interactive=True,
            pause_time=-1.0,
            atom_marker="o",
            theme="light",
            height=600,
        )


def test_move_path_and_site_preview_name_a_bus_identically(
    plotly,
    small_arch_spec: ArchSpec,
) -> None:
    """One bus gets one name, whichever hover surfaces it.

    The JS controller shows the ``previewLabel`` baked into the figure when a
    site is hovered; ``_lane_bus_label`` builds the name in Python when a move
    path is hovered. Both appear in the same figure, so a divergence reads as
    two different buses. They share a builder now -- this fails if that is
    undone on either side.
    """
    import json

    from bloqade.gemini.visualize.arch import ArchVisualizer

    payload = ArchVisualizer(small_arch_spec).plot_interactive().to_json()
    assert payload is not None
    figure = json.loads(payload)
    baked = {
        entry["previewLabel"]
        for entry in figure["layout"]["meta"]["archVisualizerSiteLanePaths"]
    }
    derived = {plotly_debug._lane_bus_label(lane) for lane in small_arch_spec.paths}

    assert baked, "fixture should contribute at least one lane preview"
    assert baked == derived


def test_dark_theme_reaches_the_figure(
    plotly, monkeypatch, small_arch_spec: ArchSpec
) -> None:
    """The debugger's own palette is separate from the architecture's.

    ``plot_interactive`` themes the sites and buses; these colours theme the
    atoms, gates and circuit panel layered on top, so both have to switch.
    """
    dark = plotly_debug._theme_colors("dark")
    light = plotly_debug._theme_colors("light")

    assert dark.keys() == light.keys()
    assert dark["atom"] != light["atom"]

    state, _ = _state_at(small_arch_spec, moved=False)
    monkeypatch.setattr(
        plotly_debug,
        "collect_debug_steps",
        lambda *_args: [DebugStep(move.Load(), state, "Step 1 / 1: Load()")],
    )
    figure = plotly_debug.build_plotly_debugger_figure(
        MagicMock(),
        small_arch_spec,
        interactive=True,
        pause_time=0.5,
        atom_marker="o",
        theme="dark",
        height=600,
    )

    assert figure.layout.paper_bgcolor == "#0f172a"
    assert cast(Any, figure.data[-1]).marker.color == dark["atom"]


def test_zone_gate_bounds_are_absent_for_an_unoccupied_zone(
    small_arch_spec: ArchSpec,
) -> None:
    """A zone with no locations has no region to shade, so the gate draws empty."""
    assert plotly_debug._zone_gate_bounds({0}, small_arch_spec) is not None
    assert plotly_debug._zone_gate_bounds({99}, small_arch_spec) is None


def test_debugger_figure_without_steps_uses_placeholder_traces(
    plotly, monkeypatch, small_arch_spec: ArchSpec
) -> None:
    """A kernel the interpreter yields no atom state for still builds a figure.

    The placeholders keep the trace indices the frames address stable, so the
    figure stays animatable if steps appear later.
    """
    monkeypatch.setattr(plotly_debug, "collect_debug_steps", lambda *_args: [])

    figure = plotly_debug.build_plotly_debugger_figure(
        MagicMock(),
        small_arch_spec,
        interactive=True,
        pause_time=0.5,
        atom_marker="o",
        theme="light",
        height=600,
    )

    assert figure.frames == ()
    assert not figure.layout.sliders
    assert figure.layout.title.text == "Plotly move debugger: no atom-state steps"
    # Route, circuit-highlight, gate and atom placeholders: empty and hidden.
    placeholders = cast(Any, figure.data)[-4:]
    assert [trace.name for trace in placeholders] == [
        "Move path",
        "Circuit highlight",
        "Gate highlight",
        "Atoms",
    ]
    assert all(trace.visible is False for trace in placeholders)
    assert all(list(trace.x) == [] for trace in placeholders)


def test_unsupported_theme_is_rejected(
    plotly, monkeypatch, small_arch_spec: ArchSpec
) -> None:
    """An unknown theme is a hard error rather than a silent fallback.

    Note the figure only rejects it after interpreting the kernel --
    ``pause_time`` and ``circuit_window`` are checked up front, but the palette
    is built after ``collect_debug_steps`` has already run.
    """
    with pytest.raises(ValueError, match="theme must be 'light' or 'dark'"):
        plotly_debug._theme_colors(cast(Any, "sepia"))

    state, _ = _state_at(small_arch_spec, moved=False)
    monkeypatch.setattr(
        plotly_debug,
        "collect_debug_steps",
        lambda *_args: [DebugStep(move.Load(), state, "Step 1 / 1: Load()")],
    )
    with pytest.raises(ValueError, match="theme must be 'light' or 'dark'"):
        plotly_debug.build_plotly_debugger_figure(
            MagicMock(),
            small_arch_spec,
            interactive=True,
            pause_time=0.5,
            atom_marker="o",
            theme=cast(Any, "sepia"),
            height=600,
        )
