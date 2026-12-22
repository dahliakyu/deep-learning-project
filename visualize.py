"""
Visualizer for a Kármán vortex street solution.
    python3 ./visualize.py  data ./data/train/circle_Re100/data.npz
    python3 ./visualize.py  data ./data/train/circle_Re100/data.npz --start 20 --stop 30 --fps 5
    python3 ./visualize.py  data ./data/train/circle_Re100/data.npz --out forced_blowup.mp4
"""

from sympy.abc import w

import argparse
import io

import matplotlib

from pathlib import Path

# matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import scipy.io
import torch
import torch.nn as nn
from scipy.ndimage import distance_transform_edt


def visualize_dataset(
    file_path: Path, start: float, end: float, fps: int, out_file: Path
):
    """Make a movie from the pressure, and velocity fields of each flow"""
    data = data = np.load(file_path)

    u = data["u"]
    rho = data["rho"]

    mask = data["mask"]
    sdf = data["sdf"]

    X = list(range(400))
    Y = list(range(100))
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    pressure_field = axes[0].pcolormesh(X, Y, rho[0], shading="auto", cmap="RdBu_r")
    fig.colorbar(pressure_field, ax=axes[0])

    # Since we have integer-valued coordinates, we could have used imshow(), but this generalizes better when copied for the model
    # visualizations
    u_x = axes[1].pcolormesh(X, Y, u[0, 0, :, :], shading="auto", cmap="RdBu_r")
    fig.colorbar(
        u_x,
        ax=axes[1],
    )
    u_y = axes[2].pcolormesh(X, Y, u[0, 1, :, :], shading="auto", cmap="RdBu_r")
    fig.colorbar(
        u_y,
        ax=axes[2],
    )
    stream_field = axes[3].streamplot(X, Y, u[0, 0, :, :], u[0, 1, :, :])

    def update(frame, *fargs):
        print(f"Rendering frame:{frame}")
        pressure_field.set_array(rho[frame])
        u_x.set_array(u[frame, 0, :, :])
        u_y.set_array(u[frame, 1, :, :])

        axes[3].clear()
        stream_field = axes[3].streamplot(X, Y, u[frame, 0, :, :], u[frame, 1, :, :])

        return (pressure_field, u_x, u_y, stream_field)

    duration_frames = int((end - start) * fps)
    ani = animation.FuncAnimation(
        fig=fig, func=update, frames=duration_frames, interval=(1 / fps * 1000)
    )
    ani.save(out_file)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("type", choices=["data", "model"])
    ap.add_argument("input", type=Path)

    ap.add_argument("--start", default=0)
    ap.add_argument("--end", default=10)
    ap.add_argument("--fps", default=20)

    ap.add_argument("--out", type=Path, default="visualizations/viz.mp4")
    args = ap.parse_args(argv)

    if args.type == "data":
        print(f"visualizing source:{args.type}")
        visualize_dataset(args.input, args.start, args.end, args.fps, args.out)
    else:
        print(f"Cannot visualze type:{args.type}")


if __name__ == "__main__":
    main()
