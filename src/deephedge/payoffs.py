"""Vanilla European option payoff functions."""

from __future__ import annotations

import numpy as np


def european_call(S_T: np.ndarray | float, K: float) -> np.ndarray:
    """Return the European call payoff ``max(S_T - K, 0)`` elementwise."""
    return np.maximum(np.asarray(S_T) - K, 0.0)


def call_spread(S_T: np.ndarray | float, K1: float, K2: float) -> np.ndarray:
    """Return a unit-notional call spread payoff normalized by its width."""
    if K2 <= K1:
        raise ValueError("K2 must be greater than K1")
    return (european_call(S_T, K1) - european_call(S_T, K2)) / (K2 - K1)
