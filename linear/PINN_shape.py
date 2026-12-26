"""Train the shape-conditioned PINN from one or more simulation NPZ files.

Example:
    python PINN_shape.py ../data/train/circle_Re100/data.npz --steps 2000

Training uses consistent PDE units and saves shape_consistent.pt by default.
Fixed physics uses each simulation's Re; --learn-lambda requires one shared Re.
Old checkpoint formats are not supported.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from definitions import (
    Batch,
    PINN_SHAPE,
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
    model: PINN_SHAPE,
    coords: torch.Tensor,
    latent: torch.Tensor,
    *,
    lambda1: torch.Tensor | None = None,
    lambda2: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return predictions and the two Navier--Stokes residuals."""
    coords = coords.detach().requires_grad_(True)
    u, v, pressure = model(coords, latent)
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
    model: PINN_SHAPE,
    simulation: Simulation,
    batch: Batch,
    *,
    lambda1: torch.Tensor | None = None,
    lambda2: torch.Tensor | None = None,
) -> LossBreakdown:
    """Return each independent loss term for an already sampled batch."""
    coords, target_u, target_p, fluid = batch
    if simulation.geometry is None:
        raise ValueError("shape training requires a geometry array")
    latent = model.encode(simulation.geometry)
    u, v, pressure, f, g = residuals(
        model, coords, latent, lambda1=lambda1, lambda2=lambda2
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
    model: PINN_SHAPE,
    simulation: Simulation,
    batch: Batch,
    *,
    lambda1: torch.Tensor | None = None,
    lambda2: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the total loss for an already sampled batch."""
    return loss_breakdown(
        model, simulation, batch, lambda1=lambda1, lambda2=lambda2
    ).total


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
        "--lbfgs",
        type=int,
        default=0,
        help="L-BFGS iterations after Adam (default: disabled)",
    )
    parser.add_argument(
        "--points", type=int, default=1024, help="points per file and step"
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--learn-lambda",
        action="store_true",
        help="train shared lambda1/lambda2 from physical values (requires one Re)",
    )
    parser.add_argument(
        "--no-input-normalization",
        action="store_true",
        help="feed raw consistent coordinates to the network (may saturate tanh)",
    )
    parser.add_argument("--rho0", type=float, default=1.0, help="reference density")
    parser.add_argument("--ckpt", type=Path, default=None)
    args = parser.parse_args()
    ckpt = args.ckpt or Path("shape_consistent.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    simulations = [
        Simulation(path, device, args.geometry, rho0=args.rho0)
        for path in args.data
    ]
    normalization = make_input_normalization(
        simulations, enabled=not args.no_input_normalization
    )
    model = PINN_SHAPE(
        input_center=normalization["center"],
        input_scale=normalization["scale"],
    ).to(device)
    physics_mode = configure_physics(model, simulations, args.learn_lambda)
    training = {
        "data": [str(path) for path in args.data],
        "steps": args.steps,
        "lbfgs_steps": args.lbfgs,
        "units": "consistent",
        "time_convention": "convective_since_first_snapshot",
        "coordinate_convention": (
            "x=index/D,y=index/D,t=convective_since_first_snapshot"
        ),
        "pressure_normalization": "(rho/3-per_snapshot_grid_mean)/(rho0*U0^2)",
        "pressure_weight": 1.0,
        "rho0": args.rho0,
        "Re": [float(simulation.meta["Re"]) for simulation in simulations],
        "physics_mode": physics_mode,
    }
    physics = [
        physics_kwargs(training, simulation, device) for simulation in simulations
    ]
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    adam_optimizer = torch.optim.Adam(parameters, lr=args.lr)
    lbfgs_optimizer = (
        torch.optim.LBFGS(
            parameters,
            max_iter=args.lbfgs,
            history_size=50,
            tolerance_grad=1e-8,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe",
        )
        if args.lbfgs > 0
        else None
    )
    print(
        f"physics {physics_mode}  "
        f"pressure scales {[simulation.p_scale for simulation in simulations]}",
        flush=True,
    )

    for step in range(args.steps):
        adam_optimizer.zero_grad()
        breakdown = LossBreakdown.mean(
            [
                loss_breakdown(
                    model,
                    simulation,
                    simulation.sample(args.points, rng),
                    **simulation_physics,
                )
                for simulation, simulation_physics in zip(simulations, physics)
            ]
        )
        loss = breakdown.total
        loss.backward()
        if step % args.log_every == 0:
            print(
                f"step {step:6d}  {breakdown.format()}  "
                f"{physics_log(model, physics_mode, simulations)}",
                flush=True,
            )
        adam_optimizer.step()

    if lbfgs_optimizer is not None:
        # Keep one batch per simulation fixed across all L-BFGS closures.
        lbfgs_batches = [simulation.sample(args.points, rng) for simulation in simulations]
        closure_count = 0

        def closure() -> torch.Tensor:
            nonlocal closure_count
            lbfgs_optimizer.zero_grad()
            breakdown = LossBreakdown.mean(
                [
                    loss_breakdown(
                        model, simulation, batch, **simulation_physics
                    )
                    for simulation, batch, simulation_physics in zip(
                        simulations, lbfgs_batches, physics
                    )
                ]
            )
            loss = breakdown.total
            loss.backward()
            if closure_count % args.log_every == 0:
                print(
                    f"lbfgs closure {closure_count:6d}  {breakdown.format()}  "
                    f"{physics_log(model, physics_mode, simulations)}",
                    flush=True,
                )
            closure_count += 1
            return loss

        lbfgs_optimizer.step(closure)

    torch.save(
        {
            "model": "shape",
            "state_dict": model.state_dict(),
            "geometry": args.geometry,
            "training": training,
        },
        ckpt,
    )
    print(f"saved {ckpt}")


if __name__ == "__main__":
    main()
