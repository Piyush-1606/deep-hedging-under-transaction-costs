"""Simulate Heston stock and variance-swap paths.

The variance transition is sampled exactly from the CIR noncentral chi-square
law. This exact transition and the variance-swap expectation below follow
Buehler et al. (2019), Eqs. 29–31. For the stock transition we use the paper's
simplified Broadie–Kaya scheme (footnote to those equations), in the explicit
correlated form specified for this project:

    c = sigma**2 * (1 - exp(-alpha*dt)) / (4*alpha)
    df = 4*alpha*b / sigma**2
    nc = V_k * exp(-alpha*dt) / c
    V_{k+1} = c * noncentral_chisquare(df, nc)

    I_k = dt * V_k  (``integral_rule="left"``; optionally trapezoidal)
    log(S_{k+1}/S_k) = -0.5*I_k
        + (rho/sigma)*(V_{k+1}-V_k-alpha*b*dt+alpha*I_k)
        + sqrt((1-rho**2)*I_k)*Z_k,

where Z is independent standard normal noise. The selected integral rule and
this exact correlated S-step are implementation choices for this project.
The variance-swap component is the accumulated integral plus the conditional
expected remaining integral, L(t,v) = (v-b)/alpha *
(1-exp(-alpha*(T-t))) + b*(T-t). Thus S2_T is the realized integrated
variance. Interest rates and stock drift are zero.
"""

from __future__ import annotations

from typing import Literal

import numpy as np


def simulate_heston(
    n_paths: int,
    n_steps: int,
    T: float,
    s0: float,
    v0: float,
    alpha: float,
    b: float,
    rho: float,
    sigma: float,
    rng: np.random.Generator,
    integral_rule: Literal["left", "trapezoid"] = "left",
) -> dict[str, np.ndarray]:
    """Return simulated ``S`` (stock, variance swap) and variance ``V`` paths."""
    if n_paths <= 0 or n_steps <= 0:
        raise ValueError("n_paths and n_steps must be positive")
    if T <= 0 or s0 <= 0 or v0 < 0 or alpha <= 0 or b < 0 or sigma <= 0:
        raise ValueError("T, s0, alpha, and sigma must be positive; v0 and b nonnegative")
    if not -1 <= rho <= 1:
        raise ValueError("rho must be between -1 and 1")
    if integral_rule not in ("left", "trapezoid"):
        raise ValueError("integral_rule must be 'left' or 'trapezoid'")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")

    dt = T / n_steps
    decay = np.exp(-alpha * dt)
    c = sigma**2 * (1.0 - decay) / (4.0 * alpha)
    degrees_freedom = 4.0 * alpha * b / sigma**2
    S = np.empty((n_paths, n_steps + 1, 2), dtype=np.float64)
    V = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    S[:, 0, 0] = s0
    V[:, 0] = v0

    def expected_remaining(t: float, variance: np.ndarray) -> np.ndarray:
        remaining = T - t
        return ((variance - b) / alpha) * (1.0 - np.exp(-alpha * remaining)) + b * remaining

    S[:, 0, 1] = expected_remaining(0.0, V[:, 0])
    realized_integral = np.zeros(n_paths, dtype=np.float64)

    for k in range(n_steps):
        current_v = V[:, k]
        noncentrality = current_v * decay / c
        next_v = c * rng.noncentral_chisquare(degrees_freedom, noncentrality, size=n_paths)
        V[:, k + 1] = next_v

        if integral_rule == "left":
            interval_integral = dt * current_v
        else:
            interval_integral = 0.5 * dt * (current_v + next_v)

        z = rng.standard_normal(n_paths)
        log_increment = (
            -0.5 * interval_integral
            + (rho / sigma) * (next_v - current_v - alpha * b * dt + alpha * interval_integral)
            + np.sqrt((1.0 - rho**2) * interval_integral) * z
        )
        S[:, k + 1, 0] = S[:, k, 0] * np.exp(log_increment)
        realized_integral += interval_integral
        t_next = (k + 1) * dt
        S[:, k + 1, 1] = realized_integral + expected_remaining(t_next, next_v)

    return {"S": S, "V": V}
