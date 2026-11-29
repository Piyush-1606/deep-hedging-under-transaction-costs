"""Time-specific neural hedging strategies from Buehler et al. (2019)."""

from __future__ import annotations

import torch
from torch import nn


class DeepHedge(nn.Module):
    """A causal hedging policy with a separate feed-forward net per time.

    Each step network has three linear layers and two BatchNorm/ReLU hidden
    blocks, following the architecture in Buehler et al. (2019), Sections 4.2
    and 5.1. ``normalization='batchnorm'`` preserves the original default;
    ``'layernorm'`` is a per-path alternative without running statistics.
    The networks do not share parameters. With ``recurrent=True``,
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
        normalization: str = "batchnorm",
        recurrent_scale: torch.Tensor | tuple[float, ...] | list[float] | None = None,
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
        if normalization not in {"batchnorm", "layernorm"}:
            raise ValueError("normalization must be 'batchnorm' or 'layernorm'")
        self.normalization = normalization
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
        # Optional fixed units for recurrent inputs. None preserves the
        # historical architecture exactly. A scale matching output_scale
        # expresses prior holdings in typical output units without clipping.
        if recurrent_scale is None:
            # A None buffer is omitted from state_dict, preserving strict
            # checkpoint compatibility with models saved before this option.
            self.register_buffer("recurrent_scale", None)
        else:
            rec_scale = torch.as_tensor(recurrent_scale, dtype=torch.get_default_dtype()).detach()
            if rec_scale.ndim == 0:
                rec_scale = rec_scale.expand(d).clone()
            if rec_scale.shape != (d,) or not torch.isfinite(rec_scale).all() or bool((rec_scale <= 0).any()):
                raise ValueError("recurrent_scale must be positive finite scalar or have shape [d]")
            self.register_buffer("recurrent_scale", rec_scale)

        self.networks = nn.ModuleList(
            self._make_step_network() for _ in range(n_steps)
        )

    def _make_step_network(self) -> nn.Sequential:
        norm = nn.BatchNorm1d if self.normalization == "batchnorm" else nn.LayerNorm
        network = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden), norm(self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, self.hidden), norm(self.hidden), nn.ReLU(),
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
                if self.recurrent_scale is None:
                    # Historical unnormalized recurrence, kept operation for
                    # operation for the default model and old checkpoints.
                    current = torch.cat((current, previous), dim=-1)
                else:
                    rec_scale = self.recurrent_scale.to(device=features.device, dtype=features.dtype)
                    current = torch.cat((current, previous / rec_scale), dim=-1)
            holding = network(current) * scale
            outputs.append(holding)
            previous = holding
        return torch.stack(outputs, dim=1)

    def forward_step(self, time_index: int, features_k: torch.Tensor,
                     previous_holding: torch.Tensor) -> torch.Tensor:
        """Evaluate a single decision with a controlled previous holding.

        Intended for recurrent sensitivity diagnostics; this follows the same
        fixed normalization and output scaling as ``forward`` and never clips.
        """
        if not 0 <= time_index < self.n_steps:
            raise IndexError("time_index out of range")
        if features_k.ndim != 2 or features_k.shape[1] != self.feature_dim:
            raise ValueError("features_k must have shape [N, feature_dim]")
        if previous_holding.shape != (features_k.shape[0], self.d):
            raise ValueError("previous_holding must have shape [N, d]")
        current=features_k
        if self.recurrent:
            previous=previous_holding
            if self.recurrent_scale is not None:
                previous=previous/self.recurrent_scale.to(device=previous.device,dtype=previous.dtype)
            current=torch.cat((current,previous),dim=-1)
        scale=self.output_scale.to(device=features_k.device,dtype=features_k.dtype)
        return self.networks[time_index](current)*scale
