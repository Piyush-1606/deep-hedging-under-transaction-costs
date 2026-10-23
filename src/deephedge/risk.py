"""PyTorch objectives for losses and terminal P&L."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def cvar_objective(loss: torch.Tensor, w: torch.Tensor, alpha: float) -> torch.Tensor:
    """Return the CVaR/OCE objective at confidence level ``alpha``."""
    if not 0 <= alpha < 1:
        raise ValueError("alpha must satisfy 0 <= alpha < 1")
    return w + F.relu(loss - w).mean() / (1.0 - alpha)


def entropic_objective(pnl: torch.Tensor, lam: float) -> torch.Tensor:
    """Return the entropic risk objective using a stable log-sum-exp."""
    if lam <= 0:
        raise ValueError("lam must be positive")
    log_mean_exp = torch.logsumexp(-lam * pnl.reshape(-1), dim=0) - torch.log(
        pnl.new_tensor(pnl.numel())
    )
    return log_mean_exp / lam


def empirical_cvar(loss: torch.Tensor, alpha: float) -> torch.Tensor:
    """Return the empirical mean of the worst ``1-alpha`` tail.

    Fractional tail mass is handled by weighting the boundary observation,
    which matches the minimum of the empirical OCE objective over ``w``.
    """
    if not 0 <= alpha < 1:
        raise ValueError("alpha must satisfy 0 <= alpha < 1")
    values = loss.reshape(-1).sort(descending=True).values
    if values.numel() == 0:
        raise ValueError("loss must contain at least one value")
    tail_mass = (1.0 - alpha) * values.numel()
    full_count = int(tail_mass)
    fractional_count = tail_mass - full_count
    total = values[:full_count].sum()
    if fractional_count > 0:
        total = total + fractional_count * values[full_count]
    return total / tail_mass


def mean_squared_loss(pnl: torch.Tensor) -> torch.Tensor:
    """Return the mean squared terminal loss (equivalently, squared P&L)."""
    return pnl.square().mean()
