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


def masked_mse(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # A random batch can contain no solid points; an empty mean would be NaN.
    if not mask.any():
        return values[:0].sum()
    return values[mask].square().mean()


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
) -> LossBreakdown:
    """Return each independent loss term for an already sampled batch."""
    coords, target_u, target_p, fluid = batch
    u, v, pressure, f, g = residuals(
        model, coords, latent=latent, lambda1=lambda1, lambda2=lambda2
    )
    velocity = torch.cat([u, v], dim=1)
    # Pressure is already dynamic p*, so its MSE needs no experimental weight.
    return LossBreakdown(
        velocity_data=masked_mse(velocity - target_u, fluid),
        pressure_data=masked_mse(pressure - target_p, fluid),
        no_slip=masked_mse(velocity, ~fluid),  # no slip inside the object
        physics_x=masked_mse(f, fluid),
        physics_y=masked_mse(g, fluid),
    )
