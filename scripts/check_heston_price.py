"""Estimate the Heston at-the-money call price on one million paths."""

from __future__ import annotations

import numpy as np

from deephedge.payoffs import european_call
from deephedge.simulators.heston import simulate_heston
from deephedge.utils.seeding import make_rng


def main() -> None:
    n_paths = 1_000_000
    chunk_size = 25_000
    rng = make_rng(2026, "test")
    payoff_sum = 0.0
    payoff_square_sum = 0.0

    for start in range(0, n_paths, chunk_size):
        count = min(chunk_size, n_paths - start)
        result = simulate_heston(
            n_paths=count,
            n_steps=30,
            T=30 / 365,
            s0=100.0,
            v0=0.04,
            alpha=1.0,
            b=0.04,
            rho=-0.7,
            sigma=2.0,
            rng=rng,
        )
        payoff = european_call(result["S"][:, -1, 0], 100.0)
        payoff_sum += float(payoff.sum(dtype=np.float64))
        payoff_square_sum += float(np.square(payoff).sum(dtype=np.float64))

    estimate = payoff_sum / n_paths
    sample_variance = (payoff_square_sum - n_paths * estimate**2) / (n_paths - 1)
    standard_error = np.sqrt(sample_variance / n_paths)
    paper_value = 1.69
    print(f"Paths: {n_paths:,}")
    print(f"Monte Carlo call price: {estimate:.6f}")
    print(f"Standard error: {standard_error:.6f}")
    print(f"Paper-reported q: {paper_value:.2f}")
    print(f"Difference from 1.69: {estimate - paper_value:+.6f}")


if __name__ == "__main__":
    main()
