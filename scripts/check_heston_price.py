"""Compare Heston Monte Carlo prices with the semi-analytic price."""

from __future__ import annotations

import time

import numpy as np

from deephedge.payoffs import european_call
from deephedge.pricing.heston_exact import heston_call_price
from deephedge.simulators.heston import simulate_heston
from deephedge.utils.seeding import make_rng


def _mean_and_se(total: float, total_squared: float, n: int) -> tuple[float, float]:
    mean = total / n
    variance = (total_squared - n * mean**2) / (n - 1)
    return mean, np.sqrt(max(variance, 0.0) / n)


def main() -> None:
    n_paths = 1_000_000
    chunk_size = 100_000
    params = dict(s=100.0, K=100.0, tau=30 / 365, v=0.04,
                  alpha=1.0, b=0.04, rho=-0.7, sigma=2.0)
    exact = heston_call_price(**params)
    print(f"Exact zero-rate Heston call price: {exact:.8f}")
    print(f"Paper-reported q: 1.69000000 (difference: {exact - 1.69:+.8f})")
    print("n_substeps  integral_rule   call price (SE)    E[S1_T] (SE)       E[S2_T] (SE)       runtime (s)")

    for n_substeps in (1, 2, 4, 8, 16):
        for integral_rule in ("left", "trapezoid"):
            # Resetting to the same seed makes each row a paired comparison.
            rng = make_rng(2026, "test")
            sums = np.zeros(3, dtype=np.float64)
            squares = np.zeros(3, dtype=np.float64)
            started = time.perf_counter()

            for start in range(0, n_paths, chunk_size):
                count = min(chunk_size, n_paths - start)
                result = simulate_heston(
                    n_paths=count,
                    n_steps=30,
                    T=params["tau"],
                    s0=params["s"],
                    v0=params["v"],
                    alpha=params["alpha"],
                    b=params["b"],
                    rho=params["rho"],
                    sigma=params["sigma"],
                    rng=rng,
                    integral_rule=integral_rule,
                    n_substeps=n_substeps,
                )
                terminal_stock = result["S"][:, -1, 0]
                observations = np.column_stack((
                    european_call(terminal_stock, params["K"]),
                    terminal_stock,
                    result["S"][:, -1, 1],
                ))
                sums += observations.sum(axis=0, dtype=np.float64)
                squares += np.square(observations).sum(axis=0, dtype=np.float64)

            runtime = time.perf_counter() - started
            estimates = [_mean_and_se(sums[i], squares[i], n_paths) for i in range(3)]
            call, stock, variance_swap = estimates
            print(
                f"{n_substeps:10d}  {integral_rule:13s}  "
                f"{call[0]:.6f} ({call[1]:.6f})  "
                f"{stock[0]:.6f} ({stock[1]:.6f})  "
                f"{variance_swap[0]:.8f} ({variance_swap[1]:.8f})  {runtime:10.2f}"
            )


if __name__ == "__main__":
    main()
