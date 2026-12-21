"""Opt-in checks of standalone exports with real Plotly.js and Playwright.

See docs/digital/examples/arch/interactive_visualization.md for setup.
"""

import pytest
from bloqade.lanes.prelude import kernel
from bloqade.lanes.dialects import move
from bloqade.lanes.arch.gemini.physical import get_arch_spec

from bloqade.gemini.visualize import plotly_debugger
from bloqade.gemini.visualize.arch import ArchVisualizer


@pytest.fixture
def page(plotly):
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as runtime:
        browser = runtime.chromium.launch()
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(error))
        yield page
        browser.close()
        assert not errors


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


def test_debugger_navigation(page, tmp_path):
    @kernel
    def program():
        state = move.load()
        move.fill(state, location_addresses=(move.LocationAddress(0, 0, 0),))

    figure = plotly_debugger(program, get_arch_spec(), show=False)
    assert figure is not None and len(figure.frames) >= 2
    path = tmp_path / "debugger.html"
    figure.write_html(path)
    page.goto(path.as_uri())
    previous = page.get_by_role("button", name="Previous step")
    previous.wait_for()
    assert previous.is_disabled()
    page.get_by_role("button", name="Pause").click()
    page.keyboard.press("End")
    page.wait_for_function(
        """i => document.querySelector('.js-plotly-plot').layout.sliders[0].active === i""",
        arg=len(figure.frames) - 1,
    )
    assert page.get_by_role("button", name="Next step").is_disabled()
    page.keyboard.press("Home")
    page.wait_for_function(
        "() => document.querySelector('.js-plotly-plot').layout.sliders[0].active === 0"
    )
    assert previous.is_disabled()
