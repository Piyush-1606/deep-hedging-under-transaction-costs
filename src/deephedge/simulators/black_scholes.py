"""Exact zero-drift Black–Scholes stock path simulation."""

from __future__ import annotations

import numpy as np


def simulate_bs(
    n_paths: int,
    n_steps: int,
    T: float,
    s0: float,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate exact lognormal paths with zero interest and dividend rates."""
    if n_paths <= 0 or n_steps <= 0:
        raise ValueError("n_paths and n_steps must be positive")
    if T <= 0 or s0 <= 0 or sigma < 0:
        raise ValueError("T and s0 must be positive and sigma nonnegative")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")

    dt = T / n_steps
    increments = rng.standard_normal((n_paths, n_steps)) * np.sqrt(dt)
    log_paths = np.concatenate(
        (np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)), axis=1
    )
    times = np.arange(n_steps + 1, dtype=np.float64) * dt
    paths = s0 * np.exp(-0.5 * sigma**2 * times[None, :] + sigma * log_paths)
    return paths[:, :, None].astype(np.float64, copy=False)
