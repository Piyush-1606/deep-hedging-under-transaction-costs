"""Time-specific neural hedging strategies from Buehler et al. (2019)."""

from __future__ import annotations

import torch
from torch import nn


class DeepHedge(nn.Module):
    """A causal hedging policy with a separate feed-forward net per time.

    Each step network has three linear layers and two BatchNorm/ReLU hidden
    blocks, following the architecture in Buehler et al. (2019), Sections 4.2
    and 5.1. The networks do not share parameters. With ``recurrent=True``,
    the previous (already scaled) holdings are appended to the current feature
    vector; the initial previous holding is zero.

    ``output_scale`` is a fixed per-instrument multiplier (default all ones).
    It is our choice, intended to accommodate instruments such as a variance
    swap whose hedge units may be much larger than stock hedge units. The last
    layer weights are initialized with a small normal scale (standard
    deviation 1e-3), also our choice, to start with modest hedge positions.
    """

    def __init__(
        self,
        n_steps: int,
        feature_dim: int,
        d: int,
        recurrent: bool = True,
        hidden: int | None = None,
        output_scale: torch.Tensor | tuple[float, ...] | list[float] | None = None,
    ) -> None:
        super().__init__()
        if n_steps <= 0 or feature_dim <= 0 or d <= 0:
            raise ValueError("n_steps, feature_dim, and d must be positive")
        hidden_dim = d + 15 if hidden is None else hidden
        if hidden_dim <= 0:
            raise ValueError("hidden must be positive")

        self.n_steps = n_steps
        self.feature_dim = feature_dim
        self.d = d
        self.recurrent = recurrent
        self.hidden = hidden_dim
        self.input_dim = feature_dim + (d if recurrent else 0)

        if output_scale is None:
            scale = torch.ones(d, dtype=torch.get_default_dtype())
        else:
            scale = torch.as_tensor(output_scale, dtype=torch.get_default_dtype()).detach()
            if scale.ndim == 0:
                scale = scale.expand(d).clone()
            if scale.shape != (d,):
                raise ValueError("output_scale must be a scalar or have shape [d]")
            if not torch.isfinite(scale).all():
                raise ValueError("output_scale must contain only finite values")
        self.register_buffer("output_scale", scale)

        self.networks = nn.ModuleList(
            self._make_step_network() for _ in range(n_steps)
        )

    def _make_step_network(self) -> nn.Sequential:
        network = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden),
            nn.BatchNorm1d(self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.BatchNorm1d(self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, self.d),
        )
        final_layer = network[-1]
        assert isinstance(final_layer, nn.Linear)
        nn.init.normal_(final_layer.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(final_layer.bias)
        return network

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map causal features ``[N, n_steps, feature_dim]`` to holdings."""
        if features.ndim != 3:
            raise ValueError("features must have shape [N, n_steps, feature_dim]")
        if features.shape[1:] != (self.n_steps, self.feature_dim):
            raise ValueError(
                f"expected features with shape [N, {self.n_steps}, {self.feature_dim}]"
            )

        n_paths = features.shape[0]
        previous = features.new_zeros((n_paths, self.d))
        outputs = []
        scale = self.output_scale.to(device=features.device, dtype=features.dtype)
        for k, network in enumerate(self.networks):
            current = features[:, k, :]
            if self.recurrent:
                current = torch.cat((current, previous), dim=-1)
            holding = network(current) * scale
            outputs.append(holding)
            previous = holding
        return torch.stack(outputs, dim=1)
