"""Fixed, causal feature standardizations for the supported market models.

The paper uses inputs ``(log S^1_k, V_k)``. Centering log-price at ``s0`` and
scaling variance deviation by ``b`` are our fixed standardization choices;
they introduce no trainable parameters. Each feature uses only values at the
current time ``t_k`` (and therefore contains no future information).
"""

from __future__ import annotations

import torch


def make_features_heston(
    S: torch.Tensor, V: torch.Tensor, s0: float, b: float
) -> torch.Tensor:
    """Build ``[N, n, 2]`` Heston features from trading-date states."""
    if S.ndim != 3 or S.shape[-1] < 1:
        raise ValueError("S must have shape [N, n+1, d] with a stock in channel 0")
    if V.ndim != 2 or V.shape[0] != S.shape[0] or V.shape[1] != S.shape[1]:
        raise ValueError("V must have shape [N, n+1] matching the first two S dimensions")
    if s0 <= 0 or b <= 0:
        raise ValueError("s0 and b must be positive")
    stock = S[:, :-1, 0]
    variance = V[:, :-1].to(device=S.device, dtype=S.dtype)
    if bool((stock <= 0).any()):
        raise ValueError("stock prices must be positive to compute log returns")
    return torch.stack((torch.log(stock / s0), (variance - b) / b), dim=-1)


def make_features_bs(S: torch.Tensor, s0: float) -> torch.Tensor:
    """Build ``[N, n, 1]`` Black–Scholes log-price features."""
    if S.ndim != 3 or S.shape[-1] < 1:
        raise ValueError("S must have shape [N, n+1, d] with a stock in channel 0")
    if s0 <= 0:
        raise ValueError("s0 must be positive")
    stock = S[:, :-1, 0]
    if bool((stock <= 0).any()):
        raise ValueError("stock prices must be positive to compute log returns")
    return torch.log(stock / s0).unsqueeze(-1)
