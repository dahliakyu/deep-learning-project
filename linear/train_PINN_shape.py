"""Train the shape-conditioned PINN from one or more simulation NPZ files.

Example:
    python train_PINN_shape.py ../data/train/circle_Re100/data.npz --steps 2000

Training uses consistent PDE units and saves shape_consistent.pt by default.
Fixed physics uses each simulation's Re; --learn-lambda requires one shared Re.
"""

import argparse
from pathlib import Path

import torch
from definitions import (
    PINN_SHAPE,
    configure_physics,
    physics_kwargs,
    physics_log,
)
from losses import LossBreakdown, loss_breakdown
from simulation import (
    Batch,
    Simulation,
    make_input_normalization,
    sample_combined,
)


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
    rng = torch.Generator(device=device).manual_seed(args.seed)
    simulations = [
        Simulation(path, device, args.geometry, rho0=args.rho0) for path in args.data
    ]
    if any(simulation.geometry is None for simulation in simulations):
        raise ValueError("shape training requires a geometry array")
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
    geometry = torch.cat(
        [simulation.geometry for simulation in simulations], dim=0
    )
    combined_physics = {}
    if physics and physics[0]:
        combined_physics = {
            name: torch.stack([item[name] for item in physics])
            .repeat_interleave(args.points)
            .unsqueeze(1)
            for name in ("lambda1", "lambda2")
        }

    def evaluate(batch: Batch, simulation_index: torch.Tensor) -> LossBreakdown:
        # Encode all geometries together and evaluate all points in one forward.
        latent = model.encode(geometry).repeat_interleave(args.points, dim=0)
        return loss_breakdown(
            model,
            batch,
            latent=latent,
            simulation_index=simulation_index,
            num_simulations=len(simulations),
            **combined_physics,
        )

    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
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
        batch, simulation_index = sample_combined(simulations, args.points, rng)
        breakdown = evaluate(batch, simulation_index)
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
        # Keep the combined batch fixed across all L-BFGS closures.
        lbfgs_batch, lbfgs_simulation_index = sample_combined(
            simulations, args.points, rng
        )
        closure_count = 0

        def closure() -> torch.Tensor:
            nonlocal closure_count
            lbfgs_optimizer.zero_grad()
            breakdown = evaluate(lbfgs_batch, lbfgs_simulation_index)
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
