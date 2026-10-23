"""Hand-checkable tests for European option payoffs."""

import numpy as np

from deephedge.payoffs import call_spread, european_call


def test_european_call_hand_computed_values():
    np.testing.assert_array_equal(
        european_call(np.array([80.0, 100.0, 120.0]), 100.0),
        np.array([0.0, 0.0, 20.0]),
    )


def test_call_spread_hand_computed_values_and_bounds():
    terminal = np.array([80.0, 100.0, 110.0, 120.0, 140.0])
    spread = call_spread(terminal, 100.0, 120.0)
    np.testing.assert_array_equal(spread, np.array([0.0, 0.0, 0.5, 1.0, 1.0]))
    assert ((spread >= 0.0) & (spread <= 1.0)).all()
