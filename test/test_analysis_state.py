import numpy as np
import pytest

from bloqade.results import Analysis


def test_state_and_density_matrix_agree_in_qubit_order():
    # q0 is the +Y eigenstate and q1 is |1>. PyQrack stores q0 in the low bit.
    psi = np.array([0, 0, 1, 1j], dtype=np.complex64) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    for analysis in (Analysis(state_vector=psi), Analysis(density_matrix=rho)):
        np.testing.assert_allclose(analysis.density_matrix, rho)
        analysis.density_matrix[:] = 0
        np.testing.assert_allclose(analysis.density_matrix, rho)
        assert analysis.probabilities() == pytest.approx({"01": 0.5, "11": 0.5})
        assert analysis.expectation("YI") == pytest.approx(1)
        assert analysis.expectation("IZ") == pytest.approx(-1)
        assert analysis.expectation("YZ") == pytest.approx(-1)
        assert analysis.expectation("ZY") == pytest.approx(0)


def test_coherence_distinguishes_states_with_identical_probabilities():
    bell = Analysis(state_vector=np.array([1, 0, 0, 1]) / np.sqrt(2))
    mixture = Analysis(density_matrix=np.diag([0.5, 0, 0, 0.5]))
    assert bell.probabilities() == pytest.approx(mixture.probabilities())
    assert bell.expectation("XX") == pytest.approx(1)
    assert bell.expectation("YY") == pytest.approx(-1)
    assert mixture.expectation("XX") == pytest.approx(0)
    assert mixture.expectation("ZZ") == pytest.approx(1)


@pytest.mark.parametrize(
    "invalid",
    [
        {"state_vector": []},
        {"state_vector": [1, 0, 0]},
        {"state_vector": [[1, 0]]},
        {"state_vector": [np.nan, 1]},
        {"state_vector": [1, 1]},
        {"density_matrix": [[1, 0]]},
        {"density_matrix": [[1, 1], [0, 0]]},
        {"density_matrix": np.eye(2)},
        {"density_matrix": [[0.5, 1], [1, 0.5]]},
    ],
)
def test_invalid_state(invalid):
    with pytest.raises(ValueError):
        Analysis(**invalid)
