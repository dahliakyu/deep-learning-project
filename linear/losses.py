"""Loss breakdowns shared by the baseline and shape-conditioned trainers."""

from collections.abc import Iterable
from dataclasses import dataclass, fields

import torch
from definitions import PINN, PINN_SHAPE, grad
from simulation import Batch


@dataclass
class LossBreakdown:
    """The five independent terms summed by the training objective."""

    velocity_data: torch.Tensor
    pressure_data: torch.Tensor
    no_slip: torch.Tensor
    physics_x: torch.Tensor
    physics_y: torch.Tensor

    @property
    def physics_total(self) -> torch.Tensor:
        return self.physics_x + self.physics_y

    @property
    def total(self) -> torch.Tensor:
        # physics_total is an aggregate for reporting, not a sixth term.
        return (
            self.velocity_data
            + self.pressure_data
            + self.no_slip
            + self.physics_x
            + self.physics_y
        )

    @classmethod
    def mean(cls, breakdowns: Iterable["LossBreakdown"]) -> "LossBreakdown":
        """Average corresponding terms without detaching them from autograd."""
        items = tuple(breakdowns)
        if not items:
            raise ValueError("At least one loss breakdown is required")
        return cls(
            **{
                field.name: torch.stack(
                    [getattr(item, field.name) for item in items]
                ).mean(dim=0)
                for field in fields(cls)
            }
        )

    @staticmethod
    def _value(value: torch.Tensor) -> str:
        return f"{value.detach().item():.6e}"

    def format(self) -> str:
        """Format every independent term and the aggregate physics loss."""
        return (
            f"total {self._value(self.total)}  "
            f"velocity_data {self._value(self.velocity_data)}  "
            f"pressure_data {self._value(self.pressure_data)}  "
            f"no_slip {self._value(self.no_slip)}  "
            f"physics_x {self._value(self.physics_x)}  "
            f"physics_y {self._value(self.physics_y)}  "
            f"physics_total {self._value(self.physics_total)}"
        )


def masked_mse(
    values: torch.Tensor,
    mask: torch.Tensor,
    *,
    group_index: torch.Tensor | None = None,
    num_groups: int | None = None,
) -> torch.Tensor:
    """Masked MSE without data-dependent host transfers or boolean indexing.

    If ``group_index`` is supplied, return the unweighted mean of the per-group
    MSEs. Empty masks/groups contribute zero instead of producing NaN.
    """
    if (group_index is None) != (num_groups is None):
        raise ValueError("group_index and num_groups must be supplied together")
    if values.ndim == 0:
        raise ValueError("values must have a batch dimension")

    flat_values = (
        values.flatten(start_dim=1) if values.ndim > 1 else values.unsqueeze(1)
    )
    weights = mask.to(dtype=values.dtype).reshape(values.shape[0], 1)
    weighted_squares = flat_values.square() * weights
    values_per_point = flat_values.shape[1]

    if group_index is None:
        count = weights.sum() * values_per_point
        return weighted_squares.sum() / count.clamp_min(1)

    if num_groups <= 0:
        raise ValueError("num_groups must be positive")
    sums = flat_values.new_zeros((num_groups, values_per_point)).index_add(
        0, group_index, weighted_squares
    )
    counts = weights.new_zeros((num_groups,)).index_add(
        0, group_index, weights[:, 0]
    )
    per_group = sums.sum(dim=1) / (counts * values_per_point).clamp_min(1)
    return per_group.mean()


def loss_fn(
    model: PINN | PINN_SHAPE,
    batch: Batch,
    *,
    latent: torch.Tensor | None = None,
    lambda1: torch.Tensor | None = None,
    lambda2: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the total loss for an already sampled batch."""
    return loss_breakdown(
        model, batch, latent=latent, lambda1=lambda1, lambda2=lambda2
    ).total


def residuals(
    model: PINN | PINN_SHAPE,
    coords: torch.Tensor,
    *,
    latent: torch.Tensor | None = None,
    lambda1: torch.Tensor | None = None,
    lambda2: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return predictions and the two Navier--Stokes residuals."""
    coords = coords.detach().requires_grad_(True)
    if isinstance(model, PINN_SHAPE):
        if latent is None:
            raise ValueError("latent is required for PINN_SHAPE")
        u, v, pressure = model(coords, latent)
    else:
        u, v, pressure = model(coords)
    dp = grad(pressure, coords)
    lambda1 = model.lambda1 if lambda1 is None else lambda1
    lambda2 = model.lambda2 if lambda2 is None else lambda2
    residual_values: list[torch.Tensor] = []
    for velocity, dp_component in ((u, dp[:, 0:1]), (v, dp[:, 1:2])):
        dvelocity = grad(velocity, coords)
        wx, wy, wt = (dvelocity[:, i : i + 1] for i in range(3))
        laplacian = grad(wx, coords)[:, 0:1] + grad(wy, coords)[:, 1:2]
        residual_values.append(
            wt + lambda1 * (u * wx + v * wy) + dp_component - lambda2 * laplacian
        )
    return u, v, pressure, *residual_values


def loss_breakdown(
    model: PINN | PINN_SHAPE,
    batch: Batch,
    *,
    latent: torch.Tensor | None = None,
    lambda1: torch.Tensor | None = None,
    lambda2: torch.Tensor | None = None,
    simulation_index: torch.Tensor | None = None,
    num_simulations: int | None = None,
) -> LossBreakdown:
    """Return loss terms for a batch, optionally averaged per simulation.

    ``simulation_index`` contains one group index per point. Supplying it keeps
    the combined forward pass while preserving the old equal weight per file.
    """
    if (simulation_index is None) != (num_simulations is None):
        raise ValueError(
            "simulation_index and num_simulations must be supplied together"
        )
    coords, target_u, target_p, fluid = batch
    u, v, pressure, f, g = residuals(
        model, coords, latent=latent, lambda1=lambda1, lambda2=lambda2
    )
    velocity = torch.cat([u, v], dim=1)
    # Pressure is already dynamic p*, so its MSE needs no experimental weight.
    group_args = {
        "group_index": simulation_index,
        "num_groups": num_simulations,
    }
    return LossBreakdown(
        velocity_data=masked_mse(velocity - target_u, fluid, **group_args),
        pressure_data=masked_mse(pressure - target_p, fluid, **group_args),
        # No slip inside the object.
        no_slip=masked_mse(velocity, ~fluid, **group_args),
        physics_x=masked_mse(f, fluid, **group_args),
        physics_y=masked_mse(g, fluid, **group_args),
    )
