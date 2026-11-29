# Project conventions

- P&L = -Z + p0 + sum delta_k*(S_{k+1}-S_k) - costs.
- Positive P&L is profit; negative P&L is loss.
- Loss = -P&L.
- Costs reduce wealth.
- Proportional trading costs at date k are epsilon * sum_i(S^i_k * |delta^i_k - delta^i_{k-1}|), with delta_{-1}=0; the initial hedge establishment trade is charged.
- Terminal liquidation is not charged by default, matching the zero-maturity-cost experiment convention. It is included only when `liquidate_at_T=True` is explicitly requested.
- `epsilon` is a fractional rate (for example, 0.001 means 0.10%), not a percentage number.
- Terminal net P&L is gross trading P&L minus the transaction costs, with the cost term applied exactly once.
- Interest rates are zero.
- All payments occur at time T.
- Networks may use only information available at time t_k.
