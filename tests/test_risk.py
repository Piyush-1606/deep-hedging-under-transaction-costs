"""Tests for CVaR/OCE, entropic, and mean-square objectives."""

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from deephedge.risk import (
    cvar_objective,
    empirical_cvar,
    entropic_objective,
    mean_squared_loss,
)


def test_profit_and_loss_sign_convention():
    pnl = torch.tensor([3.0, -2.0], dtype=torch.float64)
    loss = -pnl
    torch.testing.assert_close(loss, torch.tensor([-3.0, 2.0], dtype=torch.float64))
    assert pnl[0] > 0 and loss[0] < 0
    assert pnl[1] < 0 and loss[1] > 0


def test_constant_pnl_has_matching_cvar_and_entropic_risk():
    pnl = torch.full((200,), 2.75, dtype=torch.float64)
    loss = -pnl
    expected_risk = -2.75
    torch.testing.assert_close(empirical_cvar(loss, 0.8), torch.tensor(expected_risk, dtype=torch.float64))
    torch.testing.assert_close(
        cvar_objective(loss, torch.tensor(expected_risk, dtype=torch.float64), 0.8),
        torch.tensor(expected_risk, dtype=torch.float64),
    )
    torch.testing.assert_close(
        entropic_objective(pnl, 0.7), torch.tensor(expected_risk, dtype=torch.float64)
    )


def test_cvar_oce_minimum_matches_empirical_tail_and_quantile():
    generator = torch.Generator().manual_seed(52)
    loss = torch.randn(100_000, generator=generator, dtype=torch.float64) * 1.2 + 0.4
    alpha = 0.95
    sample = loss.numpy()
    result = minimize_scalar(
        lambda w: cvar_objective(loss, torch.tensor(w, dtype=torch.float64), alpha).item(),
        bounds=(float(sample.min()), float(sample.max())),
        method="bounded",
        options={"xatol": 1e-10},
    )
    target = empirical_cvar(loss, alpha).item()
    assert abs(result.fun - target) < 1e-6

    quantile = np.quantile(sample, alpha)
    density_at_quantile = np.exp(-0.5 * ((quantile - 0.4) / 1.2) ** 2) / (1.2 * np.sqrt(2 * np.pi))
    quantile_se = np.sqrt(alpha * (1 - alpha) / len(sample)) / density_at_quantile
    assert abs(result.x - quantile) <= 4 * quantile_se


def test_entropic_objective_converges_to_negative_mean_for_small_lambda():
    pnl = torch.tensor([-2.0, -0.5, 0.0, 1.0, 2.0], dtype=torch.float64)
    objective = entropic_objective(pnl, 1e-6)
    torch.testing.assert_close(objective, -pnl.mean(), atol=1e-6, rtol=0)


def test_cvar_ordering_and_mean_squared_loss():
    generator = torch.Generator().manual_seed(99)
    pnl = torch.randn(50_000, generator=generator, dtype=torch.float64) + 0.2
    loss = -pnl
    cvar_99 = empirical_cvar(loss, 0.99)
    cvar_50 = empirical_cvar(loss, 0.5)
    negative_mean = -pnl.mean()
    assert cvar_99 >= cvar_50 >= negative_mean
    torch.testing.assert_close(mean_squared_loss(pnl), pnl.square().mean())
