"""Shared model and checkpoint definitions for the PINN scripts."""

from collections.abc import Sequence
from pathlib import Path

import torch
from simulation import Simulation
from torch import nn


def grad(output: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        output, inputs, torch.ones_like(output), create_graph=True
    )[0]


class PINN(nn.Module):
    """Map coordinates to velocity and pressure with optional feature scaling."""

    def __init__(
        self,
        input_center: Sequence[float] | None = None,
        input_scale: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        center = [0.0, 0.0, 0.0] if input_center is None else list(input_center)
        scale = [1.0, 1.0, 1.0] if input_scale is None else list(input_scale)
        if len(center) != 3 or len(scale) != 3 or any(s <= 0 for s in scale):
            raise ValueError(
                "input_center/input_scale must have length three; "
                "scales must be positive"
            )
        # Persistent buffers save the exact feature transform in state_dict.
        self.register_buffer("input_center", torch.tensor(center, dtype=torch.float32))
        self.register_buffer("input_scale", torch.tensor(scale, dtype=torch.float32))
        layers: list[nn.Module] = []
        input_size = 3
        for _ in range(8):
            layers.extend([nn.Linear(input_size, 20), nn.Tanh()])
            input_size = 20
        layers.append(nn.Linear(input_size, 2))  # stream function and pressure
        self.net = nn.Sequential(*layers)
        self.lambda1 = nn.Parameter(torch.zeros(()))
        self.lambda2 = nn.Parameter(torch.zeros(()))

    # Coordinates are in space-time
    def forward(
        self, coords: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Normalize only network features. Derivatives are taken wrt coords, not
        # h, so autograd includes this transform without changing the PDE units.
        h = (coords - self.input_center) / self.input_scale
        psi, pressure = self.net(h).split(1, dim=1)
        dpsi = grad(psi, coords)
        u = dpsi[:, 1:2]
        v = -dpsi[:, 0:1]
        return u, v, pressure


class PINN_SHAPE(nn.Module):
    """Shape-conditioned model with a CNN geometry encoder."""

    def __init__(
        self,
        latent_size: int = 8,
        input_center: Sequence[float] | None = None,
        input_scale: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        center = [0.0, 0.0, 0.0] if input_center is None else list(input_center)
        scale = [1.0, 1.0, 1.0] if input_scale is None else list(input_scale)
        if len(center) != 3 or len(scale) != 3 or any(s <= 0 for s in scale):
            raise ValueError(
                "input_center/input_scale must have length three; "
                "scales must be positive"
            )
        self.register_buffer("input_center", torch.tensor(center, dtype=torch.float32))
        self.register_buffer("input_scale", torch.tensor(scale, dtype=torch.float32))
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 4, 5, 4, 2),
            nn.Tanh(),
            nn.Conv2d(4, 8, 5, 4, 2),
            nn.Tanh(),
            nn.Conv2d(8, 8, 3, 2, 1),
            nn.Tanh(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(8 * 4 * 4, latent_size),
            nn.Tanh(),
        )
        layers: list[nn.Module] = []
        input_size = 3 + latent_size
        for _ in range(10):
            layers.extend([nn.Linear(input_size, 30), nn.Tanh()])
            input_size = 30
        layers.append(nn.Linear(input_size, 2))  # stream function and pressure
        self.net = nn.Sequential(*layers)
        self.lambda1 = nn.Parameter(torch.zeros(()))
        self.lambda2 = nn.Parameter(torch.zeros(()))

    # Coordinates are in space-time
    def forward(
        self, coords: torch.Tensor, latent: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # As in PINN, feature normalization must not replace the outer
        # coordinates used by autograd for the physical derivatives.
        h_coords = (coords - self.input_center) / self.input_scale
        h = torch.cat([h_coords, latent.expand(len(coords), -1)], dim=1)
        psi, pressure = self.net(h).split(1, dim=1)
        dpsi = grad(psi, coords)
        u = dpsi[:, 1:2]
        v = -dpsi[:, 0:1]
        return u, v, pressure

    def encode(self, geometry: torch.Tensor) -> torch.Tensor:
        return self.encoder(geometry)


def configure_physics(
    model: PINN | PINN_SHAPE,
    simulations: Sequence[Simulation],
    learn_lambda: bool,
) -> str:
    """
    Configure fixed known-Re coefficients or learned inverse coefficients.
    This is used when we want to fix lambda_1, lambda_2 in place to improve pressure and velocity learning.
    """
    if not simulations:
        raise ValueError("At least one simulation is required")
    reynolds = [float(simulation.meta["Re"]) for simulation in simulations]
    if learn_lambda and len(set(reynolds)) != 1:
        raise ValueError("--learn-lambda requires all simulations to have the same Re")
    with torch.no_grad():
        model.lambda1.fill_(1.0)
        model.lambda2.fill_(1.0 / reynolds[0])
    model.lambda1.requires_grad_(learn_lambda)
    model.lambda2.requires_grad_(learn_lambda)
    # Fixed mode supplies per-simulation Re through physics_kwargs. The stored
    # parameter values are placeholders for the shared model state.
    mode = "learned" if learn_lambda else "fixed"
    model.physics_mode = mode
    return mode


def physics_kwargs(
    training: dict, simulation: Simulation, device: str | torch.device
) -> dict[str, torch.Tensor]:
    """Return fixed per-simulation coefficients, or use the model parameters."""
    mode = training.get("physics_mode")
    if mode == "learned":
        return {}
    if mode != "fixed":
        raise ValueError(f"Unknown physics mode: {mode}")
    reynolds = float(simulation.meta["Re"])
    return {
        "lambda1": torch.ones((), dtype=torch.float32, device=device),
        "lambda2": torch.tensor(1.0 / reynolds, dtype=torch.float32, device=device),
    }


def physics_log(
    model: PINN | PINN_SHAPE, mode: str, simulations: Sequence[Simulation]
) -> str:
    if mode == "fixed":
        coefficients = ", ".join(
            f"Re={float(s.meta['Re']):g}: lambda2={1.0 / float(s.meta['Re']):.6e}"
            for s in simulations
        )
        return f"lambda1 1.000000e+00 (fixed)  lambda2 1/Re ({coefficients})"
    return f"lambda1 {model.lambda1.item():.6e}  lambda2 {model.lambda2.item():.6e}"


def load_with_metadata(
    checkpoint_path: str | Path, device: str | torch.device = "cuda"
) -> tuple[PINN | PINN_SHAPE, dict]:
    """Load a consistent-unit model and its metadata."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    training = checkpoint.get("training")
    state_dict = checkpoint.get("state_dict", {})
    if (
        not isinstance(training, dict)
        or training.get("units") != "consistent"
        or training.get("physics_mode") not in ("fixed", "learned")
        or not {"input_center", "input_scale"}.issubset(state_dict)
    ):
        raise ValueError(
            f"Unsupported checkpoint format: {checkpoint_path}. "
            "Old checkpoints are not supported; retrain with consistent units."
        )
    if checkpoint["model"] == "baseline":
        model: PINN | PINN_SHAPE = PINN()
    elif checkpoint["model"] == "shape":
        model = PINN_SHAPE()
    else:
        raise ValueError(f"Unknown model type: {checkpoint['model']}")
    # Persistent buffers restore input_center/input_scale directly from state_dict.
    model.load_state_dict(state_dict)
    model.physics_mode = training["physics_mode"]
    if model.physics_mode == "fixed":
        model.lambda1.requires_grad_(False)
        model.lambda2.requires_grad_(False)
    model.to(device)
    model.eval()
    return model, checkpoint
