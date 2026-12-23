"""Check the chart through Matplotlib's public artists and exported figures."""

import sys
import subprocess

import numpy as np
import pytest

from bloqade.results import Analysis


@pytest.fixture
def axes():
    plt = pytest.importorskip("matplotlib.pyplot")
    fig, ax = plt.subplots()
    try:
        yield ax
    finally:
        plt.close(fig)


def _outcomes(ax):
    return [label.get_text() for label in ax.get_xticklabels()]


def _heights(ax):
    return [[bar.get_height() for bar in group] for group in ax.containers]


def test_plot_creates_exportable_figure(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    original = dict(plt.rcParams)
    data = Analysis(counts={"10": 3, "00": 1, "11": 0})
    ax = data.plot_distribution(title="Readout")
    try:
        assert ax.get_title(loc="left") == "Readout"
        assert _outcomes(ax) == ["00", "10"]
        assert _heights(ax) == [[0.25, 0.75]]
        assert ax.get_ylim()[0] == 0
        assert all(0 <= t <= 1 for t in ax.get_yticks())
        assert [t.get_text() for t in ax.texts] == ["25%", "75%"]
        assert ax.get_legend_handles_labels()[1] == ["4 shots"]
        assert plt.gcf() is ax.figure
        plt.gcf().savefig(tmp_path / "readout.svg")
        assert "Readout" in (tmp_path / "readout.svg").read_text()
        assert dict(plt.rcParams) == original
    finally:
        plt.close(ax.figure)


def test_plot_compares_selected_shots_with_state_in_column_order(axes):
    shots = Analysis.from_results({"XX": [[0, 1]], "ZZ": [[1, 0], [0, 1]]})
    state = Analysis(state_vector=[0, 1, 0, 0])
    assert state.probabilities(basis="ZZ") == {"10": 1}
    assert state.plot_distribution(compare=shots, basis="ZZ", ax=axes) is axes
    assert "ZZ" in axes.get_xlabel()
    assert _outcomes(axes) == ["01", "10"]
    assert _heights(axes) == [[0.0, 1.0], [0.5, 0.5]]
    assert axes.get_legend_handles_labels()[1] == ["State vector", "2 shots"]


def test_plot_compares_disjoint_support_without_rescaling(axes):
    first = Analysis(counts={"00": 6, "01": 4})
    second = Analysis(density_matrix=np.diag([0, 0.7, 0, 0.3]))
    first.plot_distribution(
        compare=second, sort="probability", number_to_keep=2, ax=axes
    )
    assert _outcomes(axes) == ["10", "00", "Other"]
    assert _heights(axes) == [[0.0, 0.6, 0.4], [0.7, 0.0, 0.3]]
    assert axes.get_legend_handles_labels()[1] == ["10 shots", "Density matrix"]
    assert first.probabilities() == {"00": 0.6, "01": 0.4}


def test_plot_preserves_tiny_tail_and_never_fabricates_shots(axes):
    data = Analysis(probabilities={"11": 1e-12, "00": 1 - 1e-12}, basis="XY")
    data.plot_distribution(ax=axes, number_to_keep=1)
    assert "XY" in axes.get_xlabel()
    assert _outcomes(axes) == ["00", "Other"]
    assert _heights(axes)[0][-1] == 1e-12
    assert axes.get_legend_handles_labels()[1] == ["Supplied probabilities"]
    assert [t.get_text() for t in axes.texts] == [">99.9%", "<0.1%"]


@pytest.mark.parametrize("limit", [None, 12])
def test_plot_tie_breaking_and_full_support(axes, limit):
    counts = {f"{i:06b}": 1 for i in reversed(range(16))}
    Analysis(counts=counts).plot_distribution(
        number_to_keep=limit, ax=axes, bar_labels=False
    )
    expected = sorted(counts) if limit is None else sorted(counts)[:limit] + ["Other"]
    assert _outcomes(axes) == expected
    assert sum(_heights(axes)[0]) == 1
    assert not axes.texts


def test_plot_handles_sparse_wide_register():
    plt = pytest.importorskip("matplotlib.pyplot")
    keys = ["0" * 64, "1" * 64]
    basis = "XY" * 32
    ax = Analysis(counts=dict.fromkeys(keys, 1), basis=basis).plot_distribution()
    try:
        assert _outcomes(ax) == keys
        assert _heights(ax) == [[0.5, 0.5]]
        assert basis in ax.get_xlabel().replace("\n", "")
        fig = plt.gcf()
        fig.canvas.draw()
        for text in [ax.xaxis.label, *ax.get_xticklabels()]:
            bbox = text.get_window_extent()
            assert 0 <= bbox.x0 < bbox.x1 <= fig.bbox.width
            assert 0 <= bbox.y0 < bbox.y1 <= fig.bbox.height
    finally:
        plt.close(ax.figure)


def test_plot_rejects_ambiguous_or_incompatible_bases_before_drawing(axes):
    runs = Analysis.from_results({"X": [0], "Z": [1]})
    with pytest.raises(ValueError, match="Select a basis"):
        runs.plot_distribution(ax=axes)
    state = Analysis(state_vector=[1, 0])
    with pytest.raises(ValueError, match="computational basis"):
        runs.plot_distribution(compare=state, basis="X", ax=axes)
    with pytest.raises(ValueError, match="same width and basis"):
        state.plot_distribution(compare=Analysis(counts={"0": 1}, basis="Y"), ax=axes)
    with pytest.raises(ValueError, match="same width and basis"):
        state.plot_distribution(compare=Analysis(counts={"00": 1}), ax=axes)
    assert not axes.patches


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_plot_rejects_invalid_limit(axes, limit):
    data = Analysis(counts={"0": 1})
    with pytest.raises(ValueError, match="number_to_keep"):
        data.plot_distribution(ax=axes, number_to_keep=limit)


@pytest.mark.parametrize(
    "kwargs, error, message",
    [
        ({"sort": "shots"}, ValueError, "sort"),
        ({"compare": {"0": 1}}, TypeError, "Analysis"),
    ],
)
def test_plot_rejects_invalid_order_and_comparison(axes, kwargs, error, message):
    with pytest.raises(error, match=message):
        Analysis(counts={"0": 1}).plot_distribution(ax=axes, **kwargs)


def test_dense_state_ties_and_low_weight_outcomes_in_comparison(axes):
    # In the uniform state, the first three display labels win the tie. The
    # last label still has its full state weight when a measurement selects it.
    state = Analysis(state_vector=np.full(4096, 1 / 64))
    shots = Analysis(counts={"1" * 12: 1})
    state.plot_distribution(compare=shots, number_to_keep=3, ax=axes)
    assert _outcomes(axes) == ["0" * 12, "0" * 11 + "1", "1" * 12, "Other"]
    assert _heights(axes) == [[1 / 4096] * 3 + [4093 / 4096], [0, 0, 1, 0]]


@pytest.mark.parametrize("limit", [2, np.uint64(2)])
def test_state_selection_agrees_with_bit_reversed_array_indices(axes, limit):
    state = Analysis(state_vector=np.sqrt([0.1, 0.4, 0, 0, 0.2, 0, 0.3, 0]))
    state.plot_distribution(sort="probability", number_to_keep=limit, ax=axes)
    assert _outcomes(axes) == ["100", "011", "Other"]
    assert _heights(axes)[0] == pytest.approx([0.4, 0.3, 0.3])
    assert state.probabilities() == pytest.approx(
        {"000": 0.1, "100": 0.4, "001": 0.2, "011": 0.3}
    )


def test_analysis_works_without_matplotlib():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["matplotlib"] = None
from bloqade.results import Analysis

data = Analysis(counts={"0": 1})
assert data.probabilities() == {"0": 1.0}
try:
    data.plot_distribution()
except ImportError as exc:
    assert "bloqade[atom-vis]" in str(exc)
else:
    raise AssertionError("Expected a missing Matplotlib error")
""",
        ],
        check=True,
    )
