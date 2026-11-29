"""Tests for terminal P&L accounting and differentiability."""

import torch

from deephedge.portfolio import terminal_pnl, terminal_pnl_breakdown


def test_hand_computed_two_path_single_asset_accounting():
    S = torch.tensor(
        [[[10.0], [12.0], [11.0], [15.0]], [[20.0], [18.0], [19.0], [17.0]]],
        dtype=torch.float64,
    )
    delta = torch.tensor([[[1.0], [2.0], [1.0]], [[0.5], [0.5], [-0.5]]], dtype=torch.float64)
    Z = torch.tensor([7.0, 2.0], dtype=torch.float64)
    result = terminal_pnl_breakdown(S, delta, Z, p0=3.0, eps=0.1)
    torch.testing.assert_close(result["gains"], torch.tensor([4.0, 0.5], dtype=torch.float64))
    torch.testing.assert_close(result["costs"], torch.tensor([3.3, 2.9], dtype=torch.float64))
    torch.testing.assert_close(result["turnover"], torch.tensor([3.0, 1.5], dtype=torch.float64))
    torch.testing.assert_close(result["pnl"], torch.tensor([-3.3, -1.4], dtype=torch.float64))


def test_two_asset_accounting_and_terminal_liquidation_option():
    S = torch.tensor(
        [[[10.0, 20.0], [12.0, 18.0], [11.0, 19.0], [15.0, 17.0]]],
        dtype=torch.float64,
    )
    delta = torch.tensor([[[1.0, 2.0], [2.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
    Z = torch.tensor([5.0], dtype=torch.float64)
    result = terminal_pnl_breakdown(S, delta, Z, p0=torch.tensor([1.0]), eps=0.1)
    # Gains: (2 - 4) + (-2 + 1) + (4 + 0) = 1; costs: 11.0.
    torch.testing.assert_close(result["gains"], torch.tensor([1.0], dtype=torch.float64))
    torch.testing.assert_close(result["costs"], torch.tensor([11.0], dtype=torch.float64))
    torch.testing.assert_close(result["turnover"], torch.tensor([7.0], dtype=torch.float64))
    torch.testing.assert_close(result["pnl"], torch.tensor([-14.0], dtype=torch.float64))

    liquidated = terminal_pnl_breakdown(S, delta, Z, p0=1.0, eps=0.1, liquidate_at_T=True)
    torch.testing.assert_close(liquidated["costs"], torch.tensor([12.5], dtype=torch.float64))
    torch.testing.assert_close(liquidated["turnover"], torch.tensor([8.0], dtype=torch.float64))


def test_zero_and_constant_holdings_accounting():
    S = torch.tensor([[[4.0], [6.0], [5.0], [9.0]], [[8.0], [7.0], [10.0], [6.0]]])
    Z = torch.tensor([3.0, 4.0])
    no_holdings = torch.zeros((2, 3, 1))
    torch.testing.assert_close(
        terminal_pnl(S, no_holdings, Z, p0=2.0, eps=0.3),
        -Z + 2.0,
    )

    constant = torch.full((2, 3, 1), 1.5)
    result = terminal_pnl_breakdown(S, constant, Z, p0=0.0, eps=0.0)
    torch.testing.assert_close(result["gains"], 1.5 * (S[:, -1, 0] - S[:, 0, 0]))
    torch.testing.assert_close(result["costs"], torch.zeros(2))
    # First trade is from delta_{-1}=0, so turnover includes |1.5| at k=0.
    torch.testing.assert_close(result["turnover"], torch.tensor([1.5, 1.5]))


def test_pnl_gradient_matches_finite_difference():
    S = torch.tensor([[[10.0], [12.0], [11.0]]], dtype=torch.float64)
    delta = torch.tensor([[[0.4], [0.8]]], dtype=torch.float64, requires_grad=True)
    Z = torch.tensor([1.0], dtype=torch.float64)
    pnl = terminal_pnl(S, delta, Z, p0=0.0, eps=0.03).sum()
    gradient = torch.autograd.grad(pnl, delta)[0]

    def value(d):
        return terminal_pnl(S, d, Z, p0=0.0, eps=0.03).item()

    step = 1e-6
    for index in range(2):
        plus, minus = delta.detach().clone(), delta.detach().clone()
        plus[0, index, 0] += step
        minus[0, index, 0] -= step
        finite_difference = (value(plus) - value(minus)) / (2 * step)
        assert abs(gradient[0, index, 0].item() - finite_difference) < 1e-7


def test_zero_cost_equivalence_and_gross_cost_net_decomposition():
    S = torch.tensor([[[10.0, 20.0], [12.0, 19.0], [11.0, 22.0]]], dtype=torch.float64)
    delta = torch.tensor([[[1.0, 0.5], [0.25, 1.0]]], dtype=torch.float64)
    Z = torch.tensor([3.0], dtype=torch.float64)
    zero = terminal_pnl_breakdown(S, delta, Z, p0=2.0, eps=0.0)
    torch.testing.assert_close(zero["costs"], torch.zeros_like(zero["costs"]))
    torch.testing.assert_close(zero["pnl"], -Z + 2.0 + zero["gains"])
    charged = terminal_pnl_breakdown(S, delta, Z, p0=2.0, eps=0.01)
    torch.testing.assert_close(charged["pnl"], -Z + 2.0 + charged["gains"] - charged["costs"])
    torch.testing.assert_close(charged["costs"], torch.tensor([0.385], dtype=torch.float64))


def test_initial_establishment_and_maturity_liquidation_costs_are_each_charged_once():
    S = torch.tensor([[[10.0], [12.0], [13.0]]], dtype=torch.float64)
    delta = torch.tensor([[[2.0], [2.0]]], dtype=torch.float64)
    Z = torch.tensor([0.0], dtype=torch.float64)
    held = terminal_pnl_breakdown(S, delta, Z, p0=0.0, eps=0.1)
    # Entry costs 0.1*10*2. No rebalance cost; no default T liquidation.
    torch.testing.assert_close(held["costs"], torch.tensor([2.0], dtype=torch.float64))
    torch.testing.assert_close(held["turnover"], torch.tensor([2.0], dtype=torch.float64))
    closed = terminal_pnl_breakdown(S, delta, Z, p0=0.0, eps=0.1, liquidate_at_T=True)
    torch.testing.assert_close(closed["costs"], torch.tensor([4.6], dtype=torch.float64))
    torch.testing.assert_close(closed["turnover"], torch.tensor([4.0], dtype=torch.float64))


def test_mse_objective_has_gradient_through_transaction_costs():
    S = torch.tensor([[[10.0], [12.0], [11.0]]], dtype=torch.float64)
    Z = torch.tensor([1.0], dtype=torch.float64)
    delta = torch.tensor([[[0.4], [0.8]]], dtype=torch.float64, requires_grad=True)
    net = terminal_pnl_breakdown(S, delta, Z, p0=0.5, eps=0.03)["pnl"]
    mse = net.square().mean()
    grad = torch.autograd.grad(mse, delta)[0]
    assert torch.isfinite(grad).all()
    assert torch.count_nonzero(grad) == delta.numel()

    gross = terminal_pnl_breakdown(S, delta.detach(), Z, p0=0.5, eps=0.0)["pnl"]
    charged = terminal_pnl_breakdown(S, delta.detach(), Z, p0=0.5, eps=0.03)["pnl"]
    assert not torch.equal(gross, charged)
