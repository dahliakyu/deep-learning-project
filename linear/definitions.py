"""Shared model, data, and checkpoint definitions for the PINN scripts."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

# The simulator places the body centre at (x=80, y=50) and the flow moves in +x.
# Training samples only this 100 x 50 near-wake rectangle, using [start, stop)
# indexing. Coordinates remain normalized over the full grid for visualization.
WAKE_X = slice(80, 180)
WAKE_Y = slice(25, 75)


def grad(output: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        output, inputs, torch.ones_like(output), create_graph=True
    )[0]


class PINN(nn.Module):
    """Baseline model mapping normalized (x, y, t) to velocity and pressure."""

    def __init__(self) -> None:
        super().__init__()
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
        psi, pressure = self.net(coords).split(1, dim=1)
        dpsi = grad(psi, coords)
        u = dpsi[:, 1:2]
        v = -dpsi[:, 0:1]
        return u, v, pressure


class PINN_SHAPE(nn.Module):
    """Shape-conditioned model with a CNN geometry encoder."""

    def __init__(self, latent_size: int = 8) -> None:
        super().__init__()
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
        for _ in range(8):
            layers.extend([nn.Linear(input_size, 20), nn.Tanh()])
            input_size = 20
        layers.append(nn.Linear(input_size, 2))  # stream function and pressure
        self.net = nn.Sequential(*layers)
        self.lambda1 = nn.Parameter(torch.zeros(()))
        self.lambda2 = nn.Parameter(torch.zeros(()))

    # Coordinates are in space-time
    def forward(
        self, coords: torch.Tensor, latent: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = torch.cat([coords, latent.expand(len(coords), -1)], dim=1)
        psi, pressure = self.net(h).split(1, dim=1)
        dpsi = grad(psi, coords)
        u = dpsi[:, 1:2]
        v = -dpsi[:, 0:1]
        return u, v, pressure

    def encode(self, geometry: torch.Tensor) -> torch.Tensor:
        return self.encoder(geometry)


class Simulation:
    """NPZ simulation data, kept in NumPy until a batch is requested."""

    u: np.ndarray
    p: np.ndarray
    mask: np.ndarray
    geometry: torch.Tensor | None
    device: torch.device
    nt: int
    ny: int
    nx: int
    x: np.ndarray
    y: np.ndarray
    t: np.ndarray

    def __init__(
        self,
        path: str | Path,
        device: torch.device,
        geometry: str | None = None,
    ) -> None:
        shape: np.ndarray | None = None
        with np.load(path) as data:
            self.u = np.asarray(data["u"], dtype=np.float32)
            self.p = np.asarray(data["rho"], dtype=np.float32) / np.float32(3)
            self.mask = np.asarray(data["mask"], dtype=bool)
            if geometry is not None:
                shape = np.asarray(data[geometry], dtype=np.float32)
        self.p -= self.p.mean(axis=(1, 2), keepdims=True)
        self.geometry = (
            torch.from_numpy(shape).to(device)[None, None]
            if shape is not None
            else None
        )
        self.device = device
        self.nt, _, self.ny, self.nx = self.u.shape
        self.x = np.linspace(-1, 1, self.nx, dtype=np.float32)
        self.y = np.linspace(-1, 1, self.ny, dtype=np.float32)
        self.t = np.linspace(-1, 1, self.nt, dtype=np.float32)

    def sample(self, n: int, rng: np.random.Generator) -> Batch:
        ti = rng.integers(self.nt, size=n)
        yi = rng.integers(WAKE_Y.start, WAKE_Y.stop, size=n)
        xi = rng.integers(WAKE_X.start, WAKE_X.stop, size=n)
        coords = np.stack([self.x[xi], self.y[yi], self.t[ti]], axis=1)
        velocity = np.stack([self.u[ti, 0, yi, xi], self.u[ti, 1, yi, xi]], axis=1)
        pressure = self.p[ti, yi, xi, None]
        fluid = ~self.mask[yi, xi]
        return tuple(
            torch.from_numpy(a).to(self.device)
            for a in (coords, velocity, pressure, fluid)
        )


def masked_mse(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not mask.any():
        return values.sum() * 0
    return values[mask].square().mean()


def load(
    checkpoint_path: str | Path, device: str | torch.device = "cuda"
) -> PINN | PINN_SHAPE:
    """Load a training checkpoint and return its model in evaluation mode."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint["model"] == "baseline":
        model: PINN | PINN_SHAPE = PINN()
    elif checkpoint["model"] == "shape":
        model = PINN_SHAPE()
    else:
        raise ValueError(f"Unknown model type: {checkpoint['model']}")
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model
