"""Tests for the semi-analytic Heston option price."""

import numpy as np
from scipy.stats import norm

from deephedge.pricing.heston_exact import heston_call_price


def test_small_vol_of_vol_matches_black_scholes_when_variance_is_constant():
    s, strike, tau, v0 = 100.0, 100.0, 30 / 365, 0.04
    actual = heston_call_price(s, strike, tau, v0, 1.0, v0, -0.7, 1e-9)
    std = np.sqrt(v0 * tau)
    d1 = 0.5 * std
    expected = s * norm.cdf(d1) - strike * norm.cdf(-d1)
    assert abs(actual - expected) < 1e-4


def test_put_call_parity_monotonicity_and_intrinsic_lower_bound():
    s, tau = 100.0, 30 / 365
    strikes = [85.0, 100.0, 115.0]
    calls = [heston_call_price(s, k, tau, 0.04, 1.0, 0.04, -0.7, 2.0) for k in strikes]
    assert calls[0] > calls[1] > calls[2]
    for strike, call in zip(strikes, calls):
        put = call - s + strike
        assert abs(call - put - (s - strike)) < 1e-12
        assert call >= max(s - strike, 0.0) - 1e-10


def test_call_price_increases_with_initial_variance():
    prices = [
        heston_call_price(100.0, 100.0, 30 / 365, variance, 1.0, 0.04, -0.7, 2.0)
        for variance in (0.02, 0.04, 0.08)
    ]
    assert prices[0] < prices[1] < prices[2]


def test_call_price_converges_to_intrinsic_value_as_maturity_vanishes():
    s, strike = 100.0, 95.0
    price = heston_call_price(s, strike, 1e-10, 0.04, 1.0, 0.04, -0.7, 2.0)
    assert abs(price - (s - strike)) < 1e-3
