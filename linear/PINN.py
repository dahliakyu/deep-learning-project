"""Train the baseline PINN from a simulation ``data.npz`` file.

Example:
    python PINN.py ../data/train/circle_Re100/data.npz --steps 2000
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from definitions import PINN, Simulation, grad, masked_mse


def residuals(
    model: PINN, coords: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return predictions and the two Navier--Stokes residuals."""
    coords = coords.detach().requires_grad_(True)
    u, v, pressure = model(coords)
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
    model: PINN, simulation: Simulation, n_points: int, rng: np.random.Generator
) -> torch.Tensor:
    coords, target_u, target_p, fluid = simulation.sample(n_points, rng)
    u, v, pressure, f, g = residuals(model, coords)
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
        nargs="?",
        default=Path("../data/train/circle_Re100/data.npz"),
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--points", type=int, default=1024, help="points per step")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt", default="baseline.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    simulation = Simulation(args.data, device)
    model = PINN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for step in range(args.steps):
        optimizer.zero_grad()
        loss = loss_fn(model, simulation, args.points, rng)
        loss.backward()
        optimizer.step()
        if step % args.log_every == 0:
            print(f"step {step:6d}  loss {loss.item():.6e}", flush=True)

    torch.save(
        {"model": "baseline", "state_dict": model.state_dict()}, args.ckpt
    )
    print(f"saved {args.ckpt}")


if __name__ == "__main__":
    main()
