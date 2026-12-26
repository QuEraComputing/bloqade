"""Opt-in checks of standalone and embedded figures with Plotly.js and Playwright.

See docs/digital/examples/arch/interactive_visualization.md for setup.
"""

import pytest
from bloqade.lanes.prelude import kernel
from bloqade.lanes.dialects import move
from bloqade.lanes.arch.gemini.physical import get_arch_spec

from bloqade.gemini.visualize import plotly_debugger
from bloqade.gemini.visualize.arch import ArchVisualizer


@pytest.fixture(scope="module", params=["chromium", "webkit"])
def browser(request):
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as runtime:
        browser = getattr(runtime, request.param).launch()
        yield browser
        browser.close()


@pytest.fixture
def page(plotly, browser, request):
    page = browser.new_page(**getattr(request, "param", {}))
    errors = []
    page.on("pageerror", lambda error: errors.append(error))
    yield page
    page.close()
    assert not errors


@pytest.mark.parametrize(
    "page",
    [dict(is_mobile=True, has_touch=True, viewport={"width": 390, "height": 844})],
    indirect=True,
)
def test_touch_site_selection(page, tmp_path):
    path = tmp_path / "touch.html"
    figure = ArchVisualizer(get_arch_spec()).plot_interactive(site_lane_preview="click")
    figure.write_html(path)
    page.goto(path.as_uri())
    page.get_by_role("button", name="Transport buses").wait_for(timeout=5000)
    assert page.evaluate("document.documentElement.scrollWidth") == 390
    title = page.locator(".gtitle").bounding_box()
    modebar = page.locator(".modebar").bounding_box()
    assert title["y"] + title["height"] <= modebar["y"]

    # A double tap resets the axes before the click reaches the plot. The
    # second tap must still unpin the site at the original touch coordinates.
    index = 44  # An interior site that shifts when Plotly resets the axes.
    site = page.locator(".xy .points .point").nth(index)
    box = site.bounding_box()
    assert box is not None
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    lanes = page.locator("[data-arch-visualizer-site-lane]")
    page.touchscreen.tap(x, y)
    lanes.first.wait_for()
    site_trace = figure.data[figure.layout.meta["archVisualizerSiteTraceIndex"]]
    key = ",".join(map(str, site_trace.customdata[index][:3]))
    assert lanes.count() == len(
        figure.layout.meta["archVisualizerSiteLanePathRefs"][key]
    )
    page.touchscreen.tap(x, y)
    lanes.first.wait_for(state="detached")


def test_repeated_resize_preserves_architecture_scale(page, tmp_path):
    path = tmp_path / "resize.html"
    ArchVisualizer(get_arch_spec()).plot_interactive().write_html(path)
    page.goto(path.as_uri())
    page.get_by_role("button", name="Show all buses").wait_for()
    # The two axes have the same physical scale. Plotly can expand their
    # ranges alternately on every resize until all sites are indistinguishable.
    sites = page.locator(".xy .points").first
    width = sites.bounding_box()["width"]
    for _ in range(3):
        for size in (440, 1280):
            page.set_viewport_size({"width": size, "height": 800})
            page.wait_for_function("""() => {
                    const plot = document.querySelector('.js-plotly-plot');
                    return plot._fullLayout.width === plot.clientWidth;
                }""")
    assert sites.bounding_box()["width"] == pytest.approx(width, abs=1)


def test_bus_selection_survives_resizing(page, tmp_path):
    path = tmp_path / "architecture.html"
    ArchVisualizer(get_arch_spec()).plot_interactive().write_html(path)
    page.goto(path.as_uri())
    page.get_by_role("button", name="Show all buses").click()
    buses = page.locator("input[type=checkbox]")
    assert buses.count() > 0
    page.set_viewport_size({"width": 390, "height": 840})
    toggle = page.get_by_role("button", name="Transport buses")
    toggle.click()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.get_by_role("button", name="Clear all buses").click()
    assert page.locator("input:checked").count() == 0
    page.keyboard.press("Escape")
    assert toggle.get_attribute("aria-expanded") == "false"
    page.set_viewport_size({"width": 1200, "height": 840})
    page.get_by_role("button", name="Undo bus or lane visibility change").click()
    assert page.locator("input:checked").count() == buses.count()
    page.wait_for_function("""() => {
            const plot = document.querySelector('.js-plotly-plot');
            return plot.layout.meta.archVisualizerBusTraceIndices.every(
                i => plot.data[i].visible === true
            );
        }""")


@pytest.mark.parametrize("standalone", [True, False])
def test_debugger_navigation(page, tmp_path, standalone):
    target = move.LocationAddress(0, 0, 0)

    @kernel
    def program():
        state = move.fill(move.load(), location_addresses=(target,))
        state = move.star_r(
            state, 0.125, 0.1, location_addresses=(target,), qubit_indices=(0, 2, 4)
        )
        move.end_measure(state, zone_addresses=(move.ZoneAddress(0),))

    figure = plotly_debugger(program, get_arch_spec(), show=False)
    assert figure is not None and len(figure.frames) >= 2
    path = tmp_path / "debugger.html"
    if standalone:
        figure.write_html(path)
    else:
        # Exercise the notebook fragment in a narrow output with a host page.
        fragment = figure.to_html(full_html=False)
        path.write_text(
            f'<main style="width: 540px">{fragment}</main>', encoding="utf8"
        )
    page.goto(path.as_uri())
    previous = page.get_by_role("button", name="Previous step")
    previous.wait_for()
    assert previous.is_disabled()
    if not standalone:
        page.get_by_role("button", name="Transport buses").click()
    page.locator("summary").first.click()
    page.locator("input[type=checkbox]").first.check()
    page.set_viewport_size({"width": 720, "height": 900})
    page.keyboard.press("Escape")
    page.get_by_role("button", name="Pause").click()
    page.keyboard.press("End")
    page.wait_for_function(
        """i => document.querySelector('.js-plotly-plot').layout.sliders[0].active === i""",
        arg=len(figure.frames) - 1,
    )
    assert page.get_by_role("button", name="Next step").is_disabled()
    page.get_by_text("EndMeasure()", exact=False).wait_for()
    page.keyboard.press("ArrowLeft")
    page.get_by_text("StarR(0.125, 0.1)", exact=False).wait_for()
    assert page.locator("input:checked").count() == 1
    page.keyboard.press("Home")
    page.wait_for_function(
        "() => document.querySelector('.js-plotly-plot').layout.sliders[0].active === 0"
    )
    assert previous.is_disabled()


def test_gate_jump_keeps_circuit_zoom(page, tmp_path):
    @kernel
    def program():
        state = move.fill(
            move.load(), location_addresses=(move.LocationAddress(0, 0, 0),)
        )
        state = move.global_rz(state, 0.125)
        state = move.global_rz(state, 0.25)
        move.global_rz(state, 0.375)

    figure = plotly_debugger(program, get_arch_spec(), show=False)
    assert figure is not None
    path = tmp_path / "zoom.html"
    # Avoid interpreting the drag release and immediate click as a double-click reset.
    figure.write_html(path, config={"doubleClick": False})
    page.goto(path.as_uri())
    page.get_by_role("button", name="Next step").wait_for()
    plot = page.locator(".js-plotly-plot")
    box = page.locator(".x2y2 .nsewdrag").bounding_box()
    assert box is not None
    page.mouse.move(box["x"] + 5, box["y"] + 5)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] - 5, steps=8)
    page.mouse.up()
    page.wait_for_function(
        "() => document.querySelector('.js-plotly-plot')._fullLayout.xaxis2.range[1] < 1.5"
    )
    zoom = plot.evaluate("p => p._fullLayout.xaxis2.range")
    # The first Rz gate is at column 0, wire 0. WebKit can report the
    # original SVG text bounds while Plotly applies the zoom transform.
    x, y = plot.evaluate("""p => {
        const rect = p.getBoundingClientRect();
        const {xaxis2: x, yaxis2: y} = p._fullLayout;
        return [rect.left + x._offset + x.l2p(0), rect.top + y._offset + y.l2p(0)];
    }""")
    page.mouse.move(x, y, steps=8)
    page.wait_for_function(
        """() => document.querySelector('.hoverlayer').textContent.includes('click to jump')"""
    )
    page.mouse.click(x, y)
    page.get_by_text("Step 3 / 5").wait_for()
    assert plot.evaluate("p => p._fullLayout.xaxis2.range") == pytest.approx(zoom)

    page.keyboard.press("End")
    page.get_by_text("Step 5 / 5").wait_for()
    left, right = plot.evaluate("p => p._fullLayout.xaxis2.range")
    assert left < 2 < right
    assert right - left == pytest.approx(zoom[1] - zoom[0])
