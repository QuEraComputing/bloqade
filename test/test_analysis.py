import numpy as np
import pytest

from bloqade.analysis.tomography import TomographyResult
from bloqade.results import Analysis
from bloqade.simulation import BackendSample


def test_measurements_preserve_shot_order_and_use_sample_standard_error():
    rows = np.array([[1, 0], [0, 0], [1, 1], [0, 0]], dtype=bool)
    data = Analysis(BackendSample(measurements=rows))
    assert data.measurement_bases == ("ZZ",)
    assert data.counts() == {"10": 1, "00": 2, "11": 1}
    assert data.probabilities() == {"10": 0.25, "00": 0.5, "11": 0.25}
    assert data.expectation("ZZ") == 0.5
    assert data.expectation("II") == 1
    assert data.variance("ZZ") == pytest.approx(0.75)
    assert data.standard_error("ZZ") == pytest.approx(0.5)
    np.testing.assert_array_equal(data.samples(), rows)

    rows[:] = False
    data.samples()[:] = 0
    data.counts().clear()
    data.probabilities().clear()
    assert data.samples()[0].tolist() == [1, 0]
    assert data.counts()["10"] == 1
    assert data.expectation("ZZ") == 0.5


def test_basis_and_identity_factors():
    data = Analysis(counts={"01": 3, "11": 1}, basis="XY")
    assert data.expectation("XY") == -0.5
    assert data.expectation("XI") == 0.5
    assert data.expectation("IY") == -1
    with pytest.raises(ValueError, match="ZZ basis"):
        data.expectation("ZZ")
    with pytest.raises(ValueError, match="Original samples"):
        data.samples()


def test_separate_experiments_require_selection_when_ambiguous():
    data = Analysis(
        {
            "XX": BackendSample(measurements=np.array([[0, 1], [0, 1]])),
            "XZ": [[1, 0]],
        }
    )
    assert data.measurement_bases == ("XX", "XZ")
    assert data.expectation("XX") == -1
    assert data.expectation("IZ") == 1
    assert data.expectation("XI", basis="XZ") == -1
    assert data.expectation("XI", basis="XX") == 1
    assert data.counts(basis="XX") == {"01": 2}
    assert data.standard_error("XX") == 0
    with pytest.raises(ValueError, match="Select a basis"):
        data.probabilities()
    with pytest.raises(ValueError, match="Select a basis"):
        data.expectation("XI")
    with pytest.raises(ValueError, match="Unknown basis"):
        data.counts(basis="YY")


def test_single_qubit_tomography_uses_separate_sample_sets():
    data = Analysis({"X": [[0], [1]], "Y": [[1], [0]], "Z": [[0], [0], [0]]})
    result = data.tomography()
    np.testing.assert_allclose(result.density_matrix, np.diag([1, 0]))
    assert result.fidelity_bloch([0, 0, 1]) == pytest.approx(1)
    with pytest.raises(ValueError, match="tomography"):
        Analysis(samples=[[0]]).tomography()


def test_from_results_exposes_tomography_and_per_basis_statistics():
    # Prepare the +Y state. The three experiments have different shot counts.
    results = {
        "Z": BackendSample(measurements=np.array([[0], [1]])),
        "X": BackendSample(measurements=np.array([[0], [1], [1], [0]])),
        "Y": BackendSample(measurements=np.zeros((3, 1), dtype=bool)),
    }
    data = Analysis.from_results(results)
    assert data.counts(basis="X") == {"0": 2, "1": 2}
    assert data.expectation("Y") == 1
    np.testing.assert_allclose(data.density_matrix, [[0.5, -0.5j], [0.5j, 0.5]])
    assert data.fidelity_bloch([0, 1, 0]) == pytest.approx(1)
    assert data.fidelity_bloch([0, -1, 0]) == pytest.approx(0)
    with pytest.raises(ValueError, match="squared norm"):
        data.fidelity_bloch([0, 1.00001, 0])
    with pytest.raises(ValueError, match="tol"):
        data.fidelity_bloch([0, 1, 0], tol=-1e-5)

    # Changes to exported arrays must not affect further queries.
    data.density_matrix[:] = 0
    data.shots_by_basis["Y"][:] = 1
    assert data.expectation("Y") == 1
    assert data.fidelity_bloch([0, 1, 0]) == pytest.approx(1)


def test_from_results_accepts_existing_tomography_data():
    # Finite shots can give a nonphysical linear estimate. Keep it unchanged.
    shots = {"X": np.array([0, 0]), "Y": np.array([0]), "Z": np.array([0, 1])}
    legacy = TomographyResult(shots)
    for data in (Analysis.from_results(shots), Analysis(legacy)):
        np.testing.assert_allclose(data.density_matrix, legacy.density_matrix)
        for basis, rows in shots.items():
            np.testing.assert_array_equal(data.shots_by_basis[basis], rows)
        target = [1, 0, 0]
        assert data.fidelity_bloch(target) == pytest.approx(
            legacy.fidelity_bloch(target)
        )


def test_incomplete_tomography_keeps_individual_experiments_usable():
    data = Analysis.from_results({"X": [0, 1], "Z": [[0], [0]]})
    assert data.expectation("Z") == 1
    with pytest.raises(ValueError, match="X, Y and Z"):
        _ = data.density_matrix
    with pytest.raises(ValueError, match="X, Y and Z"):
        data.fidelity_bloch([0, 0, 1])
    with pytest.raises(ValueError, match="per column"):
        Analysis.from_results({"X": [[1, 0]]})
    with pytest.raises(ValueError, match="nonempty"):
        Analysis.from_results({"Y": []})
    with pytest.raises(ValueError, match="No raw measurements"):
        Analysis.from_results({"Z": BackendSample(detectors=np.array([[1]]))})


def test_probabilities_do_not_invent_counts_or_sampling_error():
    data = Analysis(probabilities={(True, False): 0.25, (0, 0): 0.75})
    assert data.expectation("ZI") == 0.5
    with pytest.raises(ValueError, match="Counts require"):
        data.counts()
    with pytest.raises(ValueError, match="recorded shots"):
        data.standard_error("ZZ")
    with pytest.raises(ValueError, match="recorded shots"):
        Analysis(counts={"0": 1}).standard_error("Z")
    with pytest.raises(ValueError, match="recorded measurements"):
        Analysis(state_vector=[1, 0]).counts()


def test_histogram_draws_sorted_nonzero_probabilities():
    pyplot = pytest.importorskip("matplotlib.pyplot")
    fig, ax = pyplot.subplots()
    try:
        data = Analysis(counts={"11": 3, "01": 0, "00": 1})
        assert data.plot_histogram(ax=ax) is ax
        assert [tick.get_text() for tick in ax.get_xticklabels()] == ["00", "11"]
        assert [bar.get_height() for bar in ax.patches] == [0.25, 0.75]
    finally:
        pyplot.close(fig)


@pytest.mark.parametrize(
    "inputs",
    [
        {},
        {"samples": [[0]], "counts": {"0": 1}},
        {"samples": [[0, None]]},
        {"samples": [[0, 2]]},
        {"samples": [0, 1]},
        {"samples": [[1]], "basis": "XZ"},
        {"samples": [[1]], "basis": "I"},
        {"counts": {}},
        {"counts": {"10": 0}},
        {"counts": {"0": -1}},
        {"counts": {"0": 1.5}},
        {"counts": {"0": 1, "00": 2}},
        {"counts": {"0": 1, (0,): 1}},
        {"probabilities": {"0": np.inf}},
        {"probabilities": {"1": -0.5, "0": 1.5}},
        {"probabilities": {"11": 0.1}},
        {"probabilities": {(0, 2): 1}},
        {"result": {"X": [[1]], "YY": [[0, 1]]}},
        {"result": BackendSample(detectors=np.array([[1]]))},
        {"state_vector": [0, 1], "basis": "X"},
    ],
)
def test_reject_inconsistent_or_incomplete_data(inputs):
    with pytest.raises(ValueError):
        Analysis(**inputs)


@pytest.mark.parametrize("label", ["X", "ZXQ", "gg"])
def test_invalid_observable(label):
    with pytest.raises(ValueError, match="Pauli"):
        Analysis(samples=[[1, 1]]).expectation(label)
