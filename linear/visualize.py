"""Animate PINN predictions at arbitrary convective times.

Example:
    python visualize.py shape_consistent.pt \
        --shape-path ../data/train/circle_Re100/data.npz \
        --geometry sdf --start 20 --stop 30 --eval-dt 0.1 --fps 20 \
        --out visualizations/model.mp4

Start and stop are seconds relative to the first saved snapshot; stop is
exclusive. Evaluation times do not need to coincide with stored NPZ frames:
the network is continuous in time, so times between snapshots are valid
interpolation within the trained time interval. ``--eval-dt`` controls their
spacing and defaults to the dataset snapshot spacing. ``--end`` is an alias for
``--stop``. T_c,physical is one second.

By default, only the near-wake rectangle sampled during training is evaluated
and plotted. Use ``--region full`` to evaluate the complete grid instead.
Only checkpoints from the current consistent-unit trainers are supported; old
checkpoints must be retrained. Internal feature scaling is restored from
state_dict. Pressure is dynamic p* = (rho/3 - snapshot mean)/(rho0*U0**2).
The dataset visualizer shows raw rho/3, so use diagnose.py for metrics after
applying the checkpoint's pressure conversion.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from definitions import (
    PINN,
    PINN_SHAPE,
    load_with_metadata,
)
from matplotlib import animation
from simulation import (
    GRID_SHAPE,
    NX,
    NY,
    WAKE_X,
    WAKE_Y,
)

T_C_PHYSICAL = 1.0  # seconds per convective time unit


def visualize_model(
    checkpoint_path: Path,
    shape_path: Path,
    start: float,
    stop: float,
    fps: int,
    out_file: Path,
    geometry: str = "sdf",
    device: str | torch.device = "cpu",
    eval_dt: float | None = None,
    region: str = "wake",
) -> None:
    """Evaluate a model on a time grid and save the resulting animation."""
    if region not in ("wake", "full"):
        raise ValueError("region must be 'wake' or 'full'")
    device = torch.device(device)
    model, _ = load_with_metadata(checkpoint_path, device)

    with np.load(shape_path) as data:
        mask = np.asarray(data["mask"], dtype=bool)
        sdf = np.asarray(data["sdf"], dtype=np.float32)
    if mask.shape != GRID_SHAPE or sdf.shape != GRID_SHAPE:
        raise ValueError(f"mask and sdf must both have shape {GRID_SHAPE}")
    with shape_path.with_name("meta.json").open() as f:
        meta = json.load(f)
    if (meta["nx"], meta["ny"]) != (NX, NY):
        raise ValueError(f"meta.json grid must be {NX} x {NY}")
    nt = int(meta["n_snapshots"])

    # One convective time unit is D/U0 LB steps.  Training uses this same
    # fixed coordinate, relative to the first saved snapshot.
    convective_dt = (
        float(meta["snapshot_interval"]) * float(meta["U0"]) / float(meta["D"])
    )
    if eval_dt is None:
        eval_dt = convective_dt * T_C_PHYSICAL
    if start < 0 or stop <= start:
        raise ValueError("Expected 0 <= start < stop, with times in seconds")
    if eval_dt <= 0 or fps <= 0:
        raise ValueError("eval_dt and fps must be positive")

    evaluation_times_seconds = np.arange(start, stop, eval_dt, dtype=float)
    if len(evaluation_times_seconds) == 0:
        raise ValueError("The evaluation time grid is empty")
    # Convert seconds to the fixed convective coordinate used in training.
    evaluation_times_convective = evaluation_times_seconds / T_C_PHYSICAL
    saved_t_stop = (nt - 1) * convective_dt
    if evaluation_times_convective[-1] > saved_t_stop:
        print(
            f"WARNING: evaluation extends beyond the supplied dataset's saved "
            f"time range [0, {saved_t_stop:.6g}]; those times are extrapolation."
        )

    latent = None
    if isinstance(model, PINN_SHAPE):
        geometry_array = sdf if geometry == "sdf" else mask.astype(np.float32)
        geometry_tensor = torch.from_numpy(geometry_array).to(device)[None, None]
        with torch.no_grad():
            latent = model.encode(geometry_tensor)
    else:
        print("The baseline model does not use shape conditioning.")

    # Construct the same outer coordinates as Simulation, then select the
    # evaluation region. The model applies its saved feature scaling internally.
    x_indices = WAKE_X if region == "wake" else slice(0, NX)
    y_indices = WAKE_Y if region == "wake" else slice(0, NY)
    x_full = np.arange(NX, dtype=np.float32) / float(meta["D"])
    y_full = np.arange(NY, dtype=np.float32) / float(meta["D"])
    x_model = x_full[x_indices]
    y_model = y_full[y_indices]
    X_model, Y_model = np.meshgrid(x_model, y_model)
    xy = np.stack((X_model.ravel(), Y_model.ravel()), axis=1)
    plot_ny, plot_nx = len(y_model), len(x_model)
    print(f"Evaluating {region} region: {plot_nx} x {plot_ny} points per frame")

    pressure_frames = []
    u_frames = []
    v_frames = []
    for time_convective in evaluation_times_convective:
        t = np.full(xy.shape[0], time_convective, dtype=np.float32)
        coords = np.column_stack((xy, t))
        coords = torch.from_numpy(coords).to(device).requires_grad_(True)
        with torch.enable_grad():
            if isinstance(model, PINN):
                u, v, pressure = model(coords)
            else:
                if latent is None:
                    raise RuntimeError("Shape model has no latent geometry")
                u, v, pressure = model(coords, latent)
        pressure_frames.append(
            pressure.detach().cpu().numpy().reshape(plot_ny, plot_nx)
        )
        u_frames.append(u.detach().cpu().numpy().reshape(plot_ny, plot_nx))
        v_frames.append(v.detach().cpu().numpy().reshape(plot_ny, plot_nx))
        print(f"Computing flow: {time_convective}/{evaluation_times_convective[-1]}")

    # Plot in original pixel coordinates, with evaluation times in the titles.
    x = np.arange(NX)[x_indices]
    y = np.arange(NY)[y_indices]
    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    pressure_field = axes[0].pcolormesh(
        x, y, pressure_frames[0], shading="auto", cmap="RdBu_r"
    )
    u_x = axes[1].pcolormesh(x, y, u_frames[0], shading="auto", cmap="RdBu_r")
    u_y = axes[2].pcolormesh(x, y, v_frames[0], shading="auto", cmap="RdBu_r")
    pressure_title = "Predicted p* (centered dynamic pressure)"
    for ax, field, title in zip(
        axes[:3],
        (pressure_field, u_x, u_y),
        (pressure_title, "u", "v"),
    ):
        ax.set_title(title)
        ax.set_ylabel("y (pixels)")
        fig.colorbar(field, ax=ax)
    axes[3].streamplot(x, y, u_frames[0], v_frames[0])
    axes[3].set_xlabel("x (pixels)")
    axes[3].set_ylabel("y (pixels)")

    def update(index: int):
        pressure_field.set_array(pressure_frames[index])
        u_x.set_array(u_frames[index])
        u_y.set_array(v_frames[index])
        axes[3].clear()
        axes[3].streamplot(x, y, u_frames[index], v_frames[index])
        axes[3].set_title("Streamlines")
        axes[3].set_xlabel("x (pixels)")
        axes[3].set_ylabel("y (pixels)")
        fig.suptitle(f"{region} region | t = {evaluation_times_seconds[index]:.2f} s")
        print(f"Rendered frame {index}/{len(evaluation_times_seconds)}")
        return pressure_field, u_x, u_y

    update(0)
    fig.tight_layout()
    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(evaluation_times_seconds),
        interval=1000 / fps,
        blit=False,
        repeat=False,
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    ani.save(out_file, fps=fps)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", type=Path, help="trained model checkpoint")
    parser.add_argument(
        "--shape-path",
        type=Path,
        required=True,
        help="NPZ supplying the grid and geometry",
    )
    parser.add_argument("--geometry", choices=["mask", "sdf"], default="sdf")
    parser.add_argument(
        "--region",
        choices=("wake", "full"),
        default="wake",
        help="evaluation region (default: trained near-wake rectangle)",
    )
    parser.add_argument("--device", default=None, help="cpu, cuda, or cuda:N")
    parser.add_argument(
        "--start", type=float, default=0.0, help="start time in seconds"
    )
    parser.add_argument(
        "--stop",
        "--end",
        dest="stop",
        type=float,
        default=10.0,
        help="stop time in seconds, exclusive (default: 10)",
    )
    parser.add_argument(
        "--eval-dt",
        type=float,
        default=None,
        help="evaluation time spacing in seconds (default: dataset snapshot spacing)",
    )
    parser.add_argument("--fps", type=int, default=20, help="video playback rate")
    parser.add_argument("--out", type=Path, default=Path("visualizations/viz.mp4"))
    args = parser.parse_args(argv)

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    visualize_model(
        args.input,
        args.shape_path,
        args.start,
        args.stop,
        args.fps,
        args.out,
        geometry=args.geometry,
        device=device,
        eval_dt=args.eval_dt,
        region=args.region,
    )


if __name__ == "__main__":
    main()
