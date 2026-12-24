"""Train the shape-conditioned PINN from one or more simulation NPZ files.

Example:
    python PINN_shape.py ../data/train/circle_Re100/data.npz --steps 2000
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from definitions import PINN_SHAPE, Simulation, grad, masked_mse


def residuals(
    model: PINN_SHAPE, coords: torch.Tensor, latent: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return predictions and the two Navier--Stokes residuals."""
    coords = coords.detach().requires_grad_(True)
    u, v, pressure = model(coords, latent)
    dp = grad(pressure, coords)
    residual_values: list[torch.Tensor] = []
    for velocity, dp_component in ((u, dp[:, 0:1]), (v, dp[:, 1:2])):
        dvelocity = grad(velocity, coords)
        wx, wy, wt = (dvelocity[:, i : i + 1] for i in range(3))
        laplacian = grad(wx, coords)[:, 0:1] + grad(wy, coords)[:, 1:2]
        residual_values.append(
            wt
            + model.lambda1 * (u * wx + v * wy)
            + dp_component
            - model.lambda2 * laplacian
        )
    return u, v, pressure, *residual_values


def loss_fn(
    model: PINN_SHAPE,
    simulation: Simulation,
    n_points: int,
    rng: np.random.Generator,
) -> torch.Tensor:
    coords, target_u, target_p, fluid = simulation.sample(n_points, rng)
    if simulation.geometry is None:
        raise ValueError("shape training requires a geometry array")
    latent = model.encode(simulation.geometry)
    u, v, pressure, f, g = residuals(model, coords, latent)
    velocity = torch.cat([u, v], dim=1)
    loss = masked_mse(velocity - target_u, fluid)
    loss = loss + masked_mse(pressure - target_p, fluid)
    loss = loss + masked_mse(velocity, ~fluid)  # no slip inside the object
    loss = loss + masked_mse(f, fluid) + masked_mse(g, fluid)
    return loss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data",
        type=Path,
        nargs="+",
        default=[Path("../data/train/circle_Re100/data.npz")],
    )
    parser.add_argument("--geometry", choices=["mask", "sdf"], default="sdf")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument(
        "--points", type=int, default=1024, help="points per file and step"
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt", default="shape.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    simulations = [
        Simulation(path, device, args.geometry) for path in args.data
    ]
    model = PINN_SHAPE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for step in range(args.steps):
        optimizer.zero_grad()
        loss = sum(
            loss_fn(model, simulation, args.points, rng)
            for simulation in simulations
        ) / len(simulations)
        loss.backward()
        optimizer.step()
        if step % args.log_every == 0:
            print(f"step {step:6d}  loss {loss.item():.6e}", flush=True)

    torch.save(
        {
            "model": "shape",
            "state_dict": model.state_dict(),
            "geometry": args.geometry,
        },
        args.ckpt,
    )
    print(f"saved {args.ckpt}")


if __name__ == "__main__":
    main()
