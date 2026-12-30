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
    """NPZ data in consistent physical coordinate units.

    Full arrays remain as NumPy arrays for evaluation. All arrays needed by
    ``sample`` are cached as device tensors, restricted to the training wake to
    keep GPU memory use small.
    """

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

        # Sampling only touches this near-wake rectangle. Caching just this
        # region uses about 29 MiB per 502-snapshot simulation on a GPU, rather
        # than roughly 230 MiB for the full velocity and pressure arrays.
        self._train_u = torch.from_numpy(
            self.u[:, :, WAKE_Y, WAKE_X]
        ).to(device)
        self._train_p = torch.from_numpy(self.p[:, WAKE_Y, WAKE_X]).to(device)
        self._train_mask = torch.from_numpy(self.mask[WAKE_Y, WAKE_X]).to(device)
        self._x = torch.from_numpy(self.x[WAKE_X]).to(device)
        self._y = torch.from_numpy(self.y[WAKE_Y]).to(device)
        self._t = torch.from_numpy(self.t).to(device)

    def sample(
        self, n: int, rng: torch.Generator | None = None
    ) -> Batch:
        """Sample a batch entirely with PyTorch operations on ``self.device``."""
        ti = torch.randint(self.nt, (n,), device=self.device, generator=rng)
        yi = torch.randint(
            WAKE_Y.stop - WAKE_Y.start,
            (n,),
            device=self.device,
            generator=rng,
        )
        xi = torch.randint(
            WAKE_X.stop - WAKE_X.start,
            (n,),
            device=self.device,
            generator=rng,
        )
        coords = torch.stack([self._x[xi], self._y[yi], self._t[ti]], dim=1)
        velocity = torch.stack(
            [
                self._train_u[ti, 0, yi, xi],
                self._train_u[ti, 1, yi, xi],
            ],
            dim=1,
        )
        pressure = self._train_p[ti, yi, xi].unsqueeze(1)
        fluid = ~self._train_mask[yi, xi]
        return coords, velocity, pressure, fluid


def sample_combined(
    simulations: Sequence[Simulation],
    n: int,
    rng: torch.Generator | None = None,
) -> tuple[Batch, torch.Tensor]:
    """Sample ``n`` points per simulation and concatenate into one batch.

    The returned index tensor identifies the source simulation of each point,
    allowing one model forward pass without changing per-simulation weighting.
    """
    if not simulations:
        raise ValueError("At least one simulation is required")
    batches = [simulation.sample(n, rng) for simulation in simulations]
    batch = tuple(torch.cat(tensors, dim=0) for tensors in zip(*batches))
    simulation_index = torch.arange(
        len(simulations), device=simulations[0].device
    ).repeat_interleave(n)
    return batch, simulation_index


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
