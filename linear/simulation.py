import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

# All supported simulations use the same 400 x 100 (x, y) grid.
NX, NY = 400, 100
GRID_SHAPE = (NY, NX)

# The body centre is at (x=80, y=50) and the flow moves in +x. Training samples
# only this 100 x 50 near-wake rectangle, using [start, stop) indexing.
WAKE_X = slice(80, 180)
WAKE_Y = slice(25, 75)

Batch = tuple[torch.Tensor, ...]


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
            raise ValueError(
                f"mask must have shape {GRID_SHAPE}; got {self.mask.shape}"
            )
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
    """
    Return fixed network-feature scaling, separate from PDE coordinates.
    This aims to prevent activation function saturation.
    """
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
