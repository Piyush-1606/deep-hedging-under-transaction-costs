"""Black–Scholes model-delta hedge benchmark."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr


def model_delta_bs(
    S: np.ndarray,
    K: float,
    sigma: float,
    T: float,
    n_steps: int,
) -> np.ndarray:
    """Return zero-rate European call deltas with shape ``[N, n_steps, 1]``."""
    S = np.asarray(S)
    if S.ndim != 3 or S.shape[1] != n_steps + 1 or S.shape[2] < 1:
        raise ValueError("S must have shape [N, n_steps+1, d]")
    if K <= 0 or T <= 0 or sigma < 0 or n_steps <= 0:
        raise ValueError("K and T must be positive, sigma nonnegative, and n_steps positive")
    if np.any(S[:, :n_steps, 0] <= 0):
        raise ValueError("stock prices must be positive")

    times_to_maturity = T * (n_steps - np.arange(n_steps)) / n_steps
    if sigma == 0:
        # At zero volatility, delta is the derivative of intrinsic value; use
        # one-half at the strike as the conventional symmetric subgradient.
        delta = np.where(S[:, :n_steps, 0] > K, 1.0,
                         np.where(S[:, :n_steps, 0] < K, 0.0, 0.5))
    else:
        d1 = (
            np.log(S[:, :n_steps, 0] / K)
            + 0.5 * sigma**2 * times_to_maturity[None, :]
        ) / (sigma * np.sqrt(times_to_maturity)[None, :])
        delta = ndtr(d1)
    return delta[:, :, None].astype(np.float64, copy=False)
