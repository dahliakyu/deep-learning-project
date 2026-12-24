"""Animate pressure and velocity fields stored in a simulator NPZ file.

Example:
    python3 ../visualize_dataset.py ../data/train/circle_Re100/data.npz \
        --start 20 --stop 30 --fps 5 --out forced_blowup.mp4

Start and stop are seconds relative to the first saved snapshot; stop is
exclusive.  ``--end`` is an alias for ``--stop``.  The run's meta.json supplies
the lattice-to-physical time conversion, with T_c,physical set to one second.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
import numpy as np


T_C_PHYSICAL = 1.0  # one convective time unit, in seconds


def visualize_dataset(
    file_path: Path, start: float, stop: float, fps: int, out_file: Path
) -> None:
    """Animate the saved snapshots whose times lie in [start, stop)."""
    with np.load(file_path) as data:
        u = np.asarray(data["u"], dtype=np.float32)
        rho = np.asarray(data["rho"], dtype=np.float32)
    with file_path.with_name("meta.json").open() as f:
        meta = json.load(f)

    nt, _, ny, nx = u.shape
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

    pressure = rho / np.float32(3)
    selected_u = u[frame_numbers]
    selected_pressure = pressure[frame_numbers]
    x = np.arange(nx)
    y = np.arange(ny)

    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    pressure_field = axes[0].pcolormesh(
        x, y, selected_pressure[0], shading="auto", cmap="RdBu_r"
    )
    u_x = axes[1].pcolormesh(
        x, y, selected_u[0, 0], shading="auto", cmap="RdBu_r"
    )
    u_y = axes[2].pcolormesh(
        x, y, selected_u[0, 1], shading="auto", cmap="RdBu_r"
    )
    for ax, field, title in zip(
        axes[:3], (pressure_field, u_x, u_y), ("Pressure", "u", "v")
    ):
        ax.set_title(title)
        ax.set_ylabel("y (pixels)")
        fig.colorbar(field, ax=ax)
    axes[3].streamplot(x, y, selected_u[0, 0], selected_u[0, 1])
    axes[3].set_xlabel("x (pixels)")
    axes[3].set_ylabel("y (pixels)")

    def update(index: int):
        snapshot = frame_numbers[index]
        pressure_field.set_array(selected_pressure[index])
        u_x.set_array(selected_u[index, 0])
        u_y.set_array(selected_u[index, 1])
        axes[3].clear()
        axes[3].streamplot(x, y, selected_u[index, 0], selected_u[index, 1])
        axes[3].set_title(f"Streamlines, snapshot {snapshot}")
        axes[3].set_xlabel("x (pixels)")
        axes[3].set_ylabel("y (pixels)")
        fig.suptitle(
            f"Snapshot {snapshot}, t = {snapshot_times[snapshot]:.2f} s"
        )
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
    parser.add_argument("input", type=Path, help="simulation data.npz")
    parser.add_argument("--start", type=float, default=0.0, help="start time in seconds")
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
    visualize_dataset(args.input, args.start, args.stop, args.fps, args.out)


if __name__ == "__main__":
    main()
