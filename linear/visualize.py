"""Animate complete-grid predictions from a trained PINN checkpoint.

Example:
    python visualize.py shape.pt \
        --shape-path ../data/train/circle_Re100/data.npz \
        --geometry sdf --start 20 --stop 30 --fps 20 \
        --out visualizations/model.mp4

Start and stop are seconds relative to the first saved snapshot; stop is
exclusive.  ``--end`` is an alias for ``--stop``.  The shape NPZ supplies the
grid and geometry, and its sibling meta.json supplies the time conversion.
T_c,physical is set to one second.  Baseline models ignore the geometry.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
import numpy as np
import torch

from definitions import PINN, PINN_SHAPE, load


T_C_PHYSICAL = 1.0  # one convective time unit, in seconds


def visualize_model(
    checkpoint_path: Path,
    shape_path: Path,
    start: float,
    stop: float,
    fps: int,
    out_file: Path,
    geometry: str = "sdf",
    device: str | torch.device = "cpu",
) -> None:
    """Load a model, predict the selected snapshots, and save an animation."""
    device = torch.device(device)
    model = load(checkpoint_path, device)

    with np.load(shape_path) as data:
        mask = np.asarray(data["mask"], dtype=bool)
        sdf = np.asarray(data["sdf"], dtype=np.float32)
        nt = data["u"].shape[0]
    with shape_path.with_name("meta.json").open() as f:
        meta = json.load(f)

    # T_c,lattice = D/U0 LB steps, and T_c,physical = 1 second.
    seconds_per_lb_step = T_C_PHYSICAL * float(meta["U0"]) / float(meta["D"])
    snapshot_dt = float(meta["snapshot_interval"]) * seconds_per_lb_step
    # The NPZ starts at saturation_step, so use its first snapshot as t = 0.
    snapshot_times = np.arange(nt, dtype=float) * snapshot_dt

    if start < 0 or stop <= start:
        raise ValueError("Expected 0 <= start < stop, with times in seconds")
    if fps <= 0:
        raise ValueError("fps must be positive")
    frame_numbers = np.flatnonzero(
        (snapshot_times >= start) & (snapshot_times < stop)
    ).tolist()
    if not frame_numbers:
        raise ValueError(f"No saved snapshots in [{start}, {stop}) seconds")

    ny, nx = mask.shape
    latent = None
    if isinstance(model, PINN_SHAPE):
        geometry_array = sdf if geometry == "sdf" else mask.astype(np.float32)
        geometry_tensor = torch.from_numpy(geometry_array).to(device)[None, None]
        with torch.no_grad():
            latent = model.encode(geometry_tensor)
    else:
        print("The baseline model does not use shape conditioning.")

    # Infer in the normalized coordinates used during training.
    x_model = np.linspace(-1, 1, nx, dtype=np.float32)
    y_model = np.linspace(-1, 1, ny, dtype=np.float32)
    X_model, Y_model = np.meshgrid(x_model, y_model)
    xy = np.stack((X_model.ravel(), Y_model.ravel()), axis=1)
    # Network time coordinate only; this is not physical time in seconds.
    t_values = np.linspace(-1, 1, nt, dtype=np.float32)

    pressure_frames = []
    u_frames = []
    v_frames = []
    for snapshot in frame_numbers:
        t = np.full(xy.shape[0], t_values[snapshot], dtype=np.float32)
        coords = np.column_stack((xy, t))
        coords = torch.from_numpy(coords).to(device).requires_grad_(True)
        with torch.enable_grad():
            if isinstance(model, PINN):
                u, v, pressure = model(coords)
            else:
                if latent is None:
                    raise RuntimeError("Shape model has no latent geometry")
                u, v, pressure = model(coords, latent)
        pressure_frames.append(pressure.detach().cpu().numpy().reshape(ny, nx))
        u_frames.append(u.detach().cpu().numpy().reshape(ny, nx))
        v_frames.append(v.detach().cpu().numpy().reshape(ny, nx))

    # Plot in pixel coordinates, with timestamps in the animation titles.
    x = np.arange(nx)
    y = np.arange(ny)
    first_snapshot = frame_numbers[0]
    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    pressure_field = axes[0].pcolormesh(
        x, y, pressure_frames[0], shading="auto", cmap="RdBu_r"
    )
    u_x = axes[1].pcolormesh(x, y, u_frames[0], shading="auto", cmap="RdBu_r")
    u_y = axes[2].pcolormesh(x, y, v_frames[0], shading="auto", cmap="RdBu_r")
    for ax, field, title in zip(
        axes[:3], (pressure_field, u_x, u_y), ("Pressure", "u", "v")
    ):
        ax.set_title(title)
        ax.set_ylabel("y (pixels)")
        fig.colorbar(field, ax=ax)
    axes[3].streamplot(x, y, u_frames[0], v_frames[0])
    axes[3].set_xlabel("x (pixels)")
    axes[3].set_ylabel("y (pixels)")

    def update(index: int):
        snapshot = frame_numbers[index]
        pressure_field.set_array(pressure_frames[index])
        u_x.set_array(u_frames[index])
        u_y.set_array(v_frames[index])
        axes[3].clear()
        axes[3].streamplot(x, y, u_frames[index], v_frames[index])
        axes[3].set_title(f"Streamlines, snapshot {snapshot}")
        axes[3].set_xlabel("x (pixels)")
        axes[3].set_ylabel("y (pixels)")
        fig.suptitle(f"Snapshot {snapshot}, t = {snapshot_times[snapshot]:.2f} s")
        return pressure_field, u_x, u_y

    update(0)
    fig.tight_layout()
    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(frame_numbers),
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
    )


if __name__ == "__main__":
    main()
