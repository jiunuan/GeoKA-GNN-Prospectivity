"""Standard B-spline KAN linear layer."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class KANLinear(nn.Module):
    """KAN linear layer with a fixed grid and cubic B-spline bases by default."""

    _version = 2

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        base_activation: str = "SiLU",
        grid_range: tuple[float, float] = (-1.0, 1.0),
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("KAN input and output dimensions must be positive")
        if grid_size <= 0 or spline_order <= 0:
            raise ValueError("grid_size and spline_order must be positive")
        if base_activation.lower() != "silu":
            raise ValueError("base_activation must be SiLU")
        if grid_range[0] >= grid_range[1]:
            raise ValueError("KAN grid_range must be strictly increasing")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.grid_size = int(grid_size)
        self.spline_order = int(spline_order)
        self.base_activation_name = "SiLU"
        basis_count = self.grid_size + self.spline_order

        step = (grid_range[1] - grid_range[0]) / self.grid_size
        grid = torch.arange(
            -self.spline_order,
            self.grid_size + self.spline_order + 1,
            dtype=torch.float32,
        )
        grid = grid * step + grid_range[0]
        self.register_buffer(
            "grid",
            grid.unsqueeze(0).expand(self.in_features, -1).contiguous(),
        )
        self.base_activation = nn.SiLU()
        self.base_weight = nn.Parameter(
            torch.empty(self.out_features, self.in_features)
        )
        self.spline_weight = nn.Parameter(
            torch.empty(self.out_features, self.in_features, basis_count)
        )
        self.spline_branch_weight = nn.Parameter(torch.empty_like(self.base_weight))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize the SiLU weights, B-spline coefficients and spline branch weights."""
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, mean=0.0, std=0.01)
        nn.init.ones_(self.spline_branch_weight)

    @property
    def scaled_spline_weight(self) -> torch.Tensor:
        """Return the effective coefficients w_s * c_k of each connection."""
        return self.spline_branch_weight.unsqueeze(-1) * self.spline_weight

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
    ):
        branch_key = prefix + "spline_branch_weight"
        if (local_metadata.get("version", 1) < 2 and branch_key not in state_dict
                and prefix + "spline_weight" in state_dict):
            state_dict[branch_key] = torch.ones_like(self.spline_branch_weight)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
        )

    def b_splines(self, inputs: torch.Tensor) -> torch.Tensor:
        """Evaluate the B-spline basis for each input feature using Cox-de Boor recursion."""
        flattened = inputs.reshape(-1, self.in_features)
        values = flattened.unsqueeze(-1)
        grid = self.grid
        bases = (
            (values >= grid[:, :-1]) & (values < grid[:, 1:])
        ).to(values.dtype)
        for order in range(1, self.spline_order + 1):
            left_numerator = values - grid[:, : -(order + 1)]
            left_denominator = (
                grid[:, order:-1] - grid[:, : -(order + 1)]
            ).clamp_min(1.0e-12)
            right_numerator = grid[:, order + 1 :] - values
            right_denominator = (
                grid[:, order + 1 :] - grid[:, 1:-order]
            ).clamp_min(1.0e-12)
            bases = (
                left_numerator / left_denominator * bases[..., :-1]
                + right_numerator / right_denominator * bases[..., 1:]
            )
        return bases.reshape(
            *inputs.shape[:-1],
            self.in_features,
            self.grid_size + self.spline_order,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Compute the sum of the SiLU base branch and the B-spline branch."""
        original_shape = inputs.shape[:-1]
        flattened = inputs.reshape(-1, self.in_features)
        base_output = F.linear(
            self.base_activation(flattened),
            self.base_weight,
        )
        spline_basis = self.b_splines(inputs).reshape(
            -1,
            self.in_features * (self.grid_size + self.spline_order),
        )
        spline_weight = self.scaled_spline_weight.reshape(
            self.out_features,
            -1,
        )
        spline_output = F.linear(spline_basis, spline_weight)
        return (base_output + spline_output).reshape(
            *original_shape,
            self.out_features,
        )


def spline_l1_penalty(module: nn.Module) -> torch.Tensor:
    """Sum the mean absolute effective spline coefficients across the model's KAN layers."""
    penalties = [
        child.scaled_spline_weight.abs().mean()
        for child in module.modules()
        if isinstance(child, KANLinear)
    ]
    if not penalties:
        return torch.zeros((), device=next(module.parameters()).device)
    return torch.stack(penalties).sum()
