"""Train the baseline PINN from a simulation ``data.npz`` file.

Example:
    python PINN.py ../data/train/circle_Re100/data.npz --steps 2000

Training uses consistent PDE units and saves baseline_consistent.pt by default.
Use --learn-lambda to train inverse physics coefficients from their physical values.
Old checkpoint formats are not supported.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from definitions import (
    PINN,
    Simulation,
    configure_physics,
    grad,
    make_input_normalization,
    masked_mse,
    physics_kwargs,
    physics_log,
)
from losses import LossBreakdown


def residuals(
    model: PINN,
    coords: torch.Tensor,
    *,
    lambda1: torch.Tensor | None = None,
    lambda2: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return predictions and the two Navier--Stokes residuals."""
    coords = coords.detach().requires_grad_(True)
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
    model: PINN,
    simulation: Simulation,
    n_points: int,
    rng: np.random.Generator,
    *,
    lambda1: torch.Tensor | None = None,
    lambda2: torch.Tensor | None = None,
) -> LossBreakdown:
    """Return each independent loss term for logging and diagnostics."""
    coords, target_u, target_p, fluid = simulation.sample(n_points, rng)
    u, v, pressure, f, g = residuals(
        model, coords, lambda1=lambda1, lambda2=lambda2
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


def loss_fn(
    model: PINN,
    simulation: Simulation,
    n_points: int,
    rng: np.random.Generator,
    *,
    lambda1: torch.Tensor | None = None,
    lambda2: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the total loss (kept for callers of the original API)."""
    return loss_breakdown(
        model, simulation, n_points, rng, lambda1=lambda1, lambda2=lambda2
    ).total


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
    parser.add_argument(
        "--learn-lambda",
        action="store_true",
        help="train lambda1/lambda2 from physical values instead of fixing them",
    )
    parser.add_argument(
        "--no-input-normalization",
        action="store_true",
        help="feed raw consistent coordinates to the network (may saturate tanh)",
    )
    parser.add_argument("--rho0", type=float, default=1.0, help="reference density")
    parser.add_argument("--ckpt", type=Path, default=None)
    args = parser.parse_args()
    ckpt = args.ckpt or Path("baseline_consistent.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    simulation = Simulation(args.data, device, rho0=args.rho0)
    normalization = make_input_normalization(
        [simulation], enabled=not args.no_input_normalization
    )
    model = PINN(
        input_center=normalization["center"],
        input_scale=normalization["scale"],
    ).to(device)
    physics_mode = configure_physics(model, [simulation], args.learn_lambda)
    training = {
        "data": str(args.data),
        "steps": args.steps,
        "units": "consistent",
        "time_convention": "convective_since_first_snapshot",
        "coordinate_convention": (
            "x=index/D,y=index/D,t=convective_since_first_snapshot"
        ),
        "pressure_normalization": "(rho/3-per_snapshot_grid_mean)/(rho0*U0^2)",
        "pressure_weight": 1.0,
        "rho0": simulation.rho0,
        "Re": float(simulation.meta["Re"]),
        "physics_mode": physics_mode,
    }
    physics = physics_kwargs(training, simulation, device)
    optimizer = torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.lr,
    )
    print(
        f"pressure scale {simulation.p_scale:.6g}  physics {physics_mode}",
        flush=True,
    )

    for step in range(args.steps):
        optimizer.zero_grad()
        breakdown = loss_breakdown(
            model, simulation, args.points, rng, **physics
        )
        loss = breakdown.total
        loss.backward()
        if step % args.log_every == 0:
            print(
                f"step {step:6d}  {breakdown.format()}  "
                f"{physics_log(model, physics_mode, [simulation])}",
                flush=True,
            )
        optimizer.step()

    torch.save(
        {
            "model": "baseline",
            "state_dict": model.state_dict(),
            "training": training,
        },
        ckpt,
    )
    print(f"saved {ckpt}")


if __name__ == "__main__":
    main()
