"""Loss breakdowns shared by the baseline and shape-conditioned trainers."""

from collections.abc import Iterable
from dataclasses import dataclass, fields

import torch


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
