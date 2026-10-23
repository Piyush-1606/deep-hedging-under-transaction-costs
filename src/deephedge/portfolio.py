"""Differentiable terminal portfolio accounting (Buehler et al., Eq. 1)."""

from __future__ import annotations

from typing import Any

import torch


def terminal_pnl_breakdown(
    S: torch.Tensor,
    delta: torch.Tensor,
    Z: torch.Tensor,
    p0: torch.Tensor | float,
    eps: torch.Tensor | float,
    liquidate_at_T: bool = False,
) -> dict[str, torch.Tensor]:
    """Return per-path P&L components, costs, and absolute turnover.

    ``S`` has shape ``[N, n+1, d]`` and holdings ``delta`` has shape
    ``[N, n, d]``. The first trade is from zero holdings at time zero. If
    requested, terminal turnover closes the final position at ``S_T``.
    """
    if S.ndim != 3 or delta.ndim != 3:
        raise ValueError("S and delta must be rank-3 tensors")
    n_paths, n_dates, n_assets = S.shape
    if n_dates < 2 or delta.shape != (n_paths, n_dates - 1, n_assets):
        raise ValueError("delta must have shape [N, n, d] matching S [N, n+1, d]")
    if Z.shape != (n_paths,):
        raise ValueError("Z must have shape [N]")

    Z = Z.to(device=S.device, dtype=S.dtype)
    delta = delta.to(device=S.device, dtype=S.dtype)
    p0_tensor = torch.as_tensor(p0, device=S.device, dtype=S.dtype)
    if p0_tensor.ndim == 0:
        p0_tensor = p0_tensor.expand(n_paths)
    elif p0_tensor.shape != (n_paths,):
        raise ValueError("p0 must be a scalar or have shape [N]")
    eps_tensor = torch.as_tensor(eps, device=S.device, dtype=S.dtype)
    if eps_tensor.ndim != 0:
        raise ValueError("eps must be a scalar")
    if bool((eps_tensor < 0).detach()):
        raise ValueError("eps must be nonnegative")

    zero_position = torch.zeros_like(delta[:, :1, :])
    previous = torch.cat((zero_position, delta[:, :-1, :]), dim=1)
    trades = delta - previous
    gains = (delta * (S[:, 1:, :] - S[:, :-1, :])).sum(dim=(1, 2))
    cost_terms = S[:, :-1, :] * trades.abs()
    turnover = trades.abs().sum(dim=(1, 2))
    costs = eps_tensor * cost_terms.sum(dim=(1, 2))

    if liquidate_at_T:
        terminal_trade = delta[:, -1, :].abs()
        costs = costs + eps_tensor * (S[:, -1, :] * terminal_trade).sum(dim=1)
        turnover = turnover + terminal_trade.sum(dim=1)

    pnl = -Z + p0_tensor + gains - costs
    return {"pnl": pnl, "gains": gains, "costs": costs, "turnover": turnover}


def terminal_pnl(
    S: torch.Tensor,
    delta: torch.Tensor,
    Z: torch.Tensor,
    p0: torch.Tensor | float,
    eps: torch.Tensor | float,
    liquidate_at_T: bool = False,
) -> torch.Tensor:
    """Compute per-path terminal P&L, with optional cost to liquidate at T."""
    return terminal_pnl_breakdown(S, delta, Z, p0, eps, liquidate_at_T)["pnl"]
