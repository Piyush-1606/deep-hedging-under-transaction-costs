"""Evaluation summaries for terminal hedging strategies."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from deephedge.portfolio import terminal_pnl_breakdown
from deephedge.risk import empirical_cvar, entropic_objective, mean_squared_loss


def _tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(dtype=torch.float64)
    return torch.as_tensor(np.asarray(value), dtype=torch.float64)


def evaluate_strategy(
    S: Any,
    delta: Any,
    Z: Any,
    p0: float | Any,
    eps: float,
    alpha: float,
    lam: float,
) -> dict[str, float]:
    """Evaluate P&L, risk, costs, and turnover for a supplied price ``p0``."""
    result = terminal_pnl_breakdown(_tensor(S), _tensor(delta), _tensor(Z), p0, eps)
    pnl = result["pnl"]
    loss = -pnl
    summary = {
        "mean_pnl": float(pnl.mean()),
        "std_pnl": float(pnl.std(unbiased=True)),
        "mean_squared_hedging_error": float(mean_squared_loss(pnl)),
        f"empirical_cvar_{alpha:g}": float(empirical_cvar(loss, alpha)),
        "entropic_risk": float(entropic_objective(pnl, lam)),
        "mean_transaction_cost": float(result["costs"].mean()),
        "mean_turnover": float(result["turnover"].mean()),
        "min_pnl": float(pnl.min()),
        "max_pnl": float(pnl.max()),
    }
    for level in (0.5, 0.95, 0.99):
        summary[f"empirical_cvar_{level:g}"] = float(empirical_cvar(loss, level))
    return summary


def summarize_holdings(delta: Any) -> dict[str, Any]:
    """Summarize hedge sizes overall and across early/middle/late dates.

    Date ranges split the trading steps into consecutive thirds; each
    instrument's statistics pool paths and dates within the range.
    """
    holdings = _tensor(delta).detach().cpu().numpy()
    if holdings.ndim != 3 or holdings.shape[0] == 0 or holdings.shape[1] == 0:
        raise ValueError("delta must have nonempty shape [N, n, d]")
    n_steps, n_assets = holdings.shape[1:]
    bounds = np.linspace(0, n_steps, 4, dtype=int)
    result: dict[str, Any] = {"overall": {}, "date_ranges": {}}

    def stats(values: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    for instrument in range(n_assets):
        result["overall"][f"instrument_{instrument}"] = stats(holdings[:, :, instrument])
    for segment in range(3):
        start, stop = int(bounds[segment]), int(bounds[segment + 1])
        if stop == start:
            continue
        label = f"steps_{start}_to_{stop - 1}"
        result["date_ranges"][label] = {
            f"instrument_{instrument}": stats(holdings[:, start:stop, instrument])
            for instrument in range(n_assets)
        }
    return result
