"""Shared model, data, and checkpoint definitions for the PINN scripts."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

# All supported simulations use the same 400 x 100 (x, y) grid.
NX, NY = 400, 100
GRID_SHAPE = (NY, NX)

# The body centre is at (x=80, y=50) and the flow moves in +x. Training samples
# only this 100 x 50 near-wake rectangle, using [start, stop) indexing.
WAKE_X = slice(80, 180)
WAKE_Y = slice(25, 75)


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
        self.register_buffer(
            "input_center", torch.tensor(center, dtype=torch.float32)
        )
        self.register_buffer(
            "input_scale", torch.tensor(scale, dtype=torch.float32)
        )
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
        self.register_buffer(
            "input_center", torch.tensor(center, dtype=torch.float32)
        )
        self.register_buffer(
            "input_scale", torch.tensor(scale, dtype=torch.float32)
        )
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


class Simulation:
    """NPZ data in consistent physical coordinate units."""

    u: np.ndarray
    p: np.ndarray
    p_mean: np.ndarray
    p_scale: float
    rho0: float
    mask: np.ndarray
    geometry: torch.Tensor | None
    device: torch.device
    path: Path
    meta: dict
    nt: int
    x: np.ndarray
    y: np.ndarray
    t: np.ndarray

    def __init__(
        self,
        path: str | Path,
        device: torch.device,
        geometry: str | None = None,
        rho0: float = 1.0,
    ) -> None:
        if rho0 <= 0:
            raise ValueError("rho0 must be positive")
        path = Path(path)
        self.path = path
        self.rho0 = float(rho0)
        shape: np.ndarray | None = None
        with np.load(path) as data:
            self.u = np.asarray(data["u"], dtype=np.float32)
            self.p = np.asarray(data["rho"], dtype=np.float32) / np.float32(3)
            self.mask = np.asarray(data["mask"], dtype=bool)
            if geometry is not None:
                shape = np.asarray(data[geometry], dtype=np.float32)
        if self.u.ndim != 4 or self.u.shape[1:] != (2, NY, NX):
            raise ValueError(
                f"u must have shape (nt, 2, {NY}, {NX}); got {self.u.shape}"
            )
        if self.p.shape != (self.u.shape[0], NY, NX):
            raise ValueError(
                f"rho must have shape ({self.u.shape[0]}, {NY}, {NX}); "
                f"got {self.p.shape}"
            )
        if self.mask.shape != GRID_SHAPE:
            raise ValueError(f"mask must have shape {GRID_SHAPE}; got {self.mask.shape}")
        if shape is not None and shape.shape != GRID_SHAPE:
            raise ValueError(
                f"{geometry} must have shape {GRID_SHAPE}; got {shape.shape}"
            )
        with path.with_name("meta.json").open() as f:
            meta = json.load(f)
        self.meta = meta
        if (meta["nx"], meta["ny"]) != (NX, NY):
            raise ValueError(f"meta.json grid must be {NX} x {NY}")
        # rho/3 is lattice pressure with a large background. Remove only its
        # gauge, then divide by fixed rho0*U0**2 so grad p* has the same
        # nondimensional units as acceleration and convection.
        self.p_mean = self.p.mean(axis=(1, 2), keepdims=True)
        self.p_scale = self.rho0 * float(meta["U0"]) ** 2
        self.p -= self.p_mean
        self.p /= self.p_scale
        self.geometry = (
            torch.from_numpy(shape).to(device)[None, None]
            if shape is not None
            else None
        )
        self.device = device
        self.nt = self.u.shape[0]
        # Outer PDE coordinates: one spatial unit is D. Network feature
        # normalization is separate and never replaces these coordinates.
        self.x = np.arange(NX, dtype=np.float32) / float(meta["D"])
        self.y = np.arange(NY, dtype=np.float32) / float(meta["D"])
        # Fixed convective time: one time unit is D/U0, relative to snapshot zero.
        self.t = (
            np.arange(self.nt, dtype=np.float32)
            * float(meta["snapshot_interval"])
            * (float(meta["U0"]) / float(meta["D"]))
        ).astype(np.float32)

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


def make_input_normalization(
    simulations: Sequence[Simulation], enabled: bool = True
) -> dict[str, list[float]]:
    """Return fixed network-feature scaling, separate from PDE coordinates."""
    if not simulations:
        raise ValueError("At least one simulation is required")
    if not enabled:
        return {"center": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]}
    lower = np.array(
        [
            min(float(simulation.x.min()) for simulation in simulations),
            min(float(simulation.y.min()) for simulation in simulations),
            min(float(simulation.t.min()) for simulation in simulations),
        ]
    )
    upper = np.array(
        [
            max(float(simulation.x.max()) for simulation in simulations),
            max(float(simulation.y.max()) for simulation in simulations),
            max(float(simulation.t.max()) for simulation in simulations),
        ]
    )
    center = (lower + upper) / 2
    scale = (upper - lower) / 2
    scale[scale <= 0] = 1.0
    # This scaling is inside forward only. Outer coordinates remain in PDE units,
    # and autograd includes the feature transform in every physical derivative.
    return {"center": center.tolist(), "scale": scale.tolist()}


def configure_physics(
    model: PINN | PINN_SHAPE,
    simulations: Sequence[Simulation],
    learn_lambda: bool,
) -> str:
    """Configure fixed known-Re coefficients or learned inverse coefficients."""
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
        "lambda2": torch.tensor(
            1.0 / reynolds, dtype=torch.float32, device=device
        ),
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
    return (
        f"lambda1 {model.lambda1.item():.6e}  "
        f"lambda2 {model.lambda2.item():.6e}"
    )


def masked_mse(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # A random batch can contain no solid points; an empty mean would be NaN.
    if not mask.any():
        return values[:0].sum()
    return values[mask].square().mean()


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


def load(
    checkpoint_path: str | Path, device: str | torch.device = "cuda"
) -> PINN | PINN_SHAPE:
    """Load a training checkpoint and return its model in evaluation mode."""
    model, _ = load_with_metadata(checkpoint_path, device)
    return model
