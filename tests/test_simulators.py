"""Statistical smoke tests for the market simulators."""

import numpy as np

from deephedge.simulators.black_scholes import simulate_bs
from deephedge.simulators.heston import simulate_heston
from deephedge.utils.seeding import make_rng


def _heston(n_paths=80_000, seed=17):
    return simulate_heston(
        n_paths=n_paths,
        n_steps=30,
        T=30 / 365,
        s0=100.0,
        v0=0.04,
        alpha=1.0,
        b=0.04,
        rho=-0.7,
        sigma=2.0,
        rng=np.random.default_rng(seed),
    )


def test_heston_shapes_initial_values_and_finite_nonnegative_paths():
    result = _heston(n_paths=512)
    S, V = result["S"], result["V"]
    assert S.shape == (512, 31, 2)
    assert V.shape == (512, 31)
    assert S.dtype == V.dtype == np.float64
    assert np.isfinite(S).all() and np.isfinite(V).all()
    assert (V >= 0).all()
    np.testing.assert_array_equal(S[:, 0, 0], 100.0)
    expected_s2_0 = 0.04 * (30 / 365)
    np.testing.assert_allclose(S[:, 0, 1], expected_s2_0, rtol=0, atol=1e-15)


def test_heston_reproducibility_and_seed_sensitivity():
    first = _heston(n_paths=200, seed=3)
    second = _heston(n_paths=200, seed=3)
    different = _heston(n_paths=200, seed=4)
    np.testing.assert_array_equal(first["S"], second["S"])
    np.testing.assert_array_equal(first["V"], second["V"])
    assert not np.array_equal(first["S"], different["S"])


def test_heston_variance_moments():
    result = _heston()
    V = result["V"]
    alpha, b, sigma, v0, T, n = 1.0, 0.04, 2.0, 0.04, 30 / 365, V.shape[0]
    for step in (5, 15, 30):
        t = step * T / 30
        decay = np.exp(-alpha * t)
        expected_mean = b + (v0 - b) * decay
        expected_var = (
            v0 * sigma**2 / alpha * (decay - decay**2)
            + b * sigma**2 / (2 * alpha) * (1 - decay) ** 2
        )
        sample = V[:, step]
        mean_se = np.sqrt(expected_var / n)
        assert abs(sample.mean() - expected_mean) <= 4 * mean_se
        sample_var = sample.var(ddof=1)
        var_se = sample.var(ddof=1) * np.sqrt(2 / (n - 1))
        assert abs(sample_var - expected_var) <= 4 * var_se


def test_heston_stock_and_variance_swap_martingale_means():
    result = _heston(n_paths=120_000)
    S = result["S"]
    terminal_stock = S[:, -1, 0]
    stock_se = terminal_stock.std(ddof=1) / np.sqrt(terminal_stock.size)
    assert abs(terminal_stock.mean() - 100.0) <= 4 * stock_se

    terminal_variance_swap = S[:, -1, 1]
    variance_swap_se = terminal_variance_swap.std(ddof=1) / np.sqrt(terminal_variance_swap.size)
    assert abs(terminal_variance_swap.mean() - S[0, 0, 1]) <= 4 * variance_swap_se


def test_heston_stock_and_variance_increments_have_negative_correlation_near_rho():
    result = _heston(n_paths=120_000)
    S, V = result["S"], result["V"]
    log_return = np.log(S[:, 1:, 0] / S[:, :-1, 0]).ravel()
    variance_increment = np.diff(V, axis=1).ravel()
    correlation = np.corrcoef(log_return, variance_increment)[0, 1]
    se = (1 - correlation**2) / np.sqrt(log_return.size - 2)
    assert correlation < 0
    assert abs(correlation - (-0.7)) <= 4 * se


def test_integral_rule_trapezoid_is_supported():
    result = simulate_heston(
        8, 3, 0.1, 100.0, 0.04, 1.0, 0.04, -0.7, 2.0,
        np.random.default_rng(1), integral_rule="trapezoid",
    )
    assert result["S"].shape == (8, 4, 2)
    assert np.isfinite(result["S"]).all()


def test_heston_substeps_sample_fine_grid_and_return_trading_dates():
    params = dict(
        n_paths=128, T=30 / 365, s0=100.0, v0=0.04, alpha=1.0,
        b=0.04, rho=-0.7, sigma=2.0, integral_rule="trapezoid",
    )
    coarse = simulate_heston(n_steps=3, n_substeps=2, rng=np.random.default_rng(81), **params)
    fine = simulate_heston(n_steps=6, n_substeps=1, rng=np.random.default_rng(81), **params)
    np.testing.assert_array_equal(coarse["S"], fine["S"][:, ::2, :])
    np.testing.assert_array_equal(coarse["V"], fine["V"][:, ::2])


def test_heston_default_and_explicit_single_substep_are_identical():
    params = dict(
        n_paths=64, n_steps=7, T=30 / 365, s0=100.0, v0=0.04,
        alpha=1.0, b=0.04, rho=-0.7, sigma=2.0,
    )
    default = simulate_heston(rng=np.random.default_rng(6), **params)
    explicit = simulate_heston(rng=np.random.default_rng(6), n_substeps=1, **params)
    np.testing.assert_array_equal(default["S"], explicit["S"])
    np.testing.assert_array_equal(default["V"], explicit["V"])


def test_random_streams_are_reproducible_and_distinct():
    sequences = {
        name: make_rng(1234, name).standard_normal(100)
        for name in ("train", "val", "test")
    }
    for name, values in sequences.items():
        np.testing.assert_array_equal(values, make_rng(1234, name).standard_normal(100))
    assert not np.array_equal(sequences["train"], sequences["val"])
    assert not np.array_equal(sequences["train"], sequences["test"])
    assert not np.array_equal(sequences["val"], sequences["test"])


def test_black_scholes_martingale_and_log_return_scale():
    n_paths, n_steps, T, s0, sigma = 100_000, 30, 30 / 365, 100.0, 0.3
    S = simulate_bs(n_paths, n_steps, T, s0, sigma, np.random.default_rng(32))
    assert S.shape == (n_paths, n_steps + 1, 1)
    assert S.dtype == np.float64
    assert np.isfinite(S).all()
    np.testing.assert_array_equal(S[:, 0, 0], s0)
    terminal = S[:, -1, 0]
    mean_se = terminal.std(ddof=1) / np.sqrt(n_paths)
    assert abs(terminal.mean() - s0) <= 4 * mean_se

    log_terminal = np.log(terminal / s0)
    expected_std = sigma * np.sqrt(T)
    std_se = expected_std / np.sqrt(2 * (n_paths - 1))
    assert abs(log_terminal.std(ddof=1) - expected_std) <= 4 * std_se
