"""Navier-Stokes PINN for the cylinder wake: original and geometry-conditioned versions.

baseline : (x, y, t)    -> 8 x 20 tanh -> (psi, p)
geometry : (x, y, t, z) -> 8 x 20 tanh -> (psi, p),  z = CNN(400x100 bitmask or SDF)

Data: cylinder_nektar_wake.mat from github.com/maziarraissi/PINNs (main/Data).

  python pinn_geometry.py train --model baseline --ckpt base.pt
  python pinn_geometry.py train --model geometry --ckpt geo.pt
  python pinn_geometry.py eval  --ckpt base.pt
  python pinn_geometry.py predict --ckpt geo.pt --shape square --time 10

A "case" is a (data file, shape) pair, and --case can be repeated. Use "none" as the
data file for a shape with no simulation (physics + no-slip loss only):
  python pinn_geometry.py train --model geometry \\
      --case cylinder_nektar_wake.mat circle --case none square --fix-lambda
"""

import argparse
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
import torch.nn as nn
from scipy.ndimage import distance_transform_edt

# ---------------------------------------------------------------- geometry
NX, NY = 400, 100
# Mask extent: square pixels (0.04) and it contains the cylinder (D = 1, centred at 0, 0).
# The Nektar data window (x in [1, 8], y in [-2, 2]) does NOT contain the cylinder.
XMIN, XMAX, YMIN, YMAX = -2.0, 14.0, -2.0, 2.0


def pixel_centres():
    dx, dy = (XMAX - XMIN) / NX, (YMAX - YMIN) / NY
    return np.meshgrid(
        XMIN + dx * (np.arange(NX) + 0.5), YMIN + dy * (np.arange(NY) + 0.5)
    )


def make_mask(shape):
    """Return a (NY, NX) array, 1 = object. `shape` is a name or a .npy file."""
    if shape.endswith(".npy"):
        return (
            np.load(shape).reshape(NY, NX).astype(np.float32)
        )  # row 0 = bottom (YMIN)
    X, Y = pixel_centres()
    shapes = {
        "circle": X**2 + Y**2 <= 0.25,
        "square": np.maximum(np.abs(X), np.abs(Y)) <= 0.5,
        "ellipse": (X / 0.75) ** 2 + (Y / 0.35) ** 2 <= 1.0,
        "diamond": np.abs(X) + np.abs(Y) <= 0.6,
    }
    return shapes[shape].astype(np.float32)


def encode_geometry(mask, kind):
    """Network input: the bitmask itself, or a signed distance field (negative inside)."""
    if kind == "mask":
        return mask
    spacing = ((YMAX - YMIN) / NY, (XMAX - XMIN) / NX)
    outside = distance_transform_edt(mask == 0, sampling=spacing)
    inside = distance_transform_edt(mask == 1, sampling=spacing)
    return (outside - inside).astype(np.float32)


# ---------------------------------------------------------------- model
class PINN(nn.Module):
    def __init__(self, lb, ub, conditioned, latent=8):
        super().__init__()
        self.register_buffer("lb", torch.tensor(lb, dtype=torch.float32))
        self.register_buffer("ub", torch.tensor(ub, dtype=torch.float32))
        self.encoder = None
        if conditioned:
            self.encoder = nn.Sequential(  # 1 x 100 x 400
                nn.Conv2d(1, 4, 5, 4, 2),
                nn.Tanh(),  # 4 x  25 x 100
                nn.Conv2d(4, 8, 5, 4, 2),
                nn.Tanh(),  # 8 x   7 x  25
                nn.Conv2d(8, 8, 3, 2, 1),
                nn.Tanh(),  # 8 x   4 x  13
                nn.Flatten(),
                nn.Linear(8 * 4 * 13, latent),
                nn.Tanh(),
            )
        widths = [3 + (latent if conditioned else 0)] + [20] * 8 + [2]
        self.layers = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip(widths[:-1], widths[1:])
        )
        for layer in self.layers:  # Xavier and zero bias, as in the original
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.lambda1 = nn.Parameter(torch.zeros(1))
        self.lambda2 = nn.Parameter(torch.zeros(1))

    def encode(self, geom):
        """geom: flat 40,000-vector (or 100 x 400 array) -> latent vector z."""
        return (
            None if self.encoder is None else self.encoder(geom.reshape(1, 1, NY, NX))
        )

    def forward(self, x, y, t, z=None):
        """Return u, v, p. Inputs are (N, 1) tensors; x and y give u, v via psi."""
        x, y, t = (
            a if a.requires_grad else a.clone().requires_grad_(True) for a in (x, y, t)
        )
        h = 2 * (torch.cat([x, y, t], 1) - self.lb) / (self.ub - self.lb) - 1
        if self.encoder is not None:
            h = torch.cat([h, z.expand(len(h), -1)], 1)
        for layer in self.layers[:-1]:
            h = torch.tanh(layer(h))
        psi, p = self.layers[-1](h).split(1, 1)
        u = grad(psi, y)
        v = -grad(psi, x)
        return u, v, p


def grad(out, inp):
    return torch.autograd.grad(out, inp, torch.ones_like(out), create_graph=True)[0]


def residuals(model, x, y, t, z):
    u, v, p = model(x, y, t, z)
    l1, l2 = model.lambda1, model.lambda2
    out = []
    for w, p_w in ((u, grad(p, x)), (v, grad(p, y))):
        w_x, w_y, w_t = grad(w, x), grad(w, y), grad(w, t)
        lap = grad(w_x, x) + grad(w_y, y)
        out.append(w_t + l1 * (u * w_x + v * w_y) + p_w - l2 * lap)
    return u, v, out[0], out[1]


# ---------------------------------------------------------------- data
def load_mat(path):
    raw = open(path, "rb").read()
    try:
        d = scipy.io.loadmat(io.BytesIO(raw))
    except OSError:
        # cylinder_nektar_wake.mat has one stray byte after its last variable, which
        # scipy reports as "could not read bytes". The variables themselves are intact.
        d = scipy.io.loadmat(io.BytesIO(raw[:-1]))
    X, t, U, p = d["X_star"], d["t"], d["U_star"], d["p_star"]
    N, T = len(X), len(t)
    xyt = np.concatenate([np.repeat(X, T, axis=0), np.tile(t, (N, 1))], 1)
    uvp = np.stack([U[:, 0].reshape(-1), U[:, 1].reshape(-1), p.reshape(-1)], 1)
    return xyt.astype(np.float32), uvp.astype(np.float32)


def columns(a, device):
    return [
        torch.tensor(
            a[:, i : i + 1], dtype=torch.float32, device=device, requires_grad=True
        )
        for i in range(a.shape[1])
    ]


class Case:
    """One object shape plus, optionally, its simulation data."""

    def __init__(self, data_path, shape, args, rng, device):
        mask = make_mask(shape)
        self.geom = torch.tensor(encode_geometry(mask, args.geometry), device=device)
        X, Y = pixel_centres()
        self.solid = np.stack([X[mask == 1], Y[mask == 1]], 1)
        self.fluid = np.stack([X[mask == 0], Y[mask == 0]], 1)
        self.data = None
        if data_path != "none":
            xyt, uvp = load_mat(data_path)
            idx = rng.choice(len(xyt), args.n_train, replace=False)
            self.data = columns(xyt[idx], device), columns(uvp[idx, :2], device)
            self.trange = (
                float(xyt[:, 2].min()),
                float(xyt[:, 2].max()),
            )  # plain floats: saved in ckpt

    def sample(self, pts, n, trange, rng, device):
        """Random pixel centres from `pts`, at random times."""
        xy = pts[rng.integers(len(pts), size=n)]
        return columns(np.concatenate([xy, rng.uniform(*trange, (n, 1))], 1), device)


def loss_fn(model, cases, batches, l2_weight, inlet_u, inlet_v, outlet_p):
    """Original: MSE(u, v) + MSE(f, g) at the data points.
    Geometry model adds: MSE(f, g) at fluid points and u = v = 0 inside the object.
    Inlet/outlet conditions are applied to every case. L2 weight regularization is
    applied to trainable parameters."""
    loss = 0.0
    mse = lambda a: a.pow(2).mean()
    for case, (col, bc, boundary) in zip(cases, batches):
        z = model.encode(case.geom)
        if case.data is not None:
            (x, y, t), (u_d, v_d) = case.data
            u, v, f, g = residuals(model, x, y, t, z)
            loss = loss + mse(u - u_d) + mse(v - v_d) + mse(f) + mse(g)
        if col is not None:
            _, _, f, g = residuals(model, *col, z)
            u, v, _ = model(*bc, z)
            loss = loss + mse(f) + mse(g) + mse(u) + mse(v)
        if boundary is not None:
            inlet_x, inlet_y, inlet_t, outlet_x, outlet_y, outlet_t = boundary
            u_in, v_in, _ = model(inlet_x, inlet_y, inlet_t, z)
            u_out, v_out, p_out = model(outlet_x, outlet_y, outlet_t, z)
            loss = (
                loss
                + mse(u_in - inlet_u)
                + mse(v_in - inlet_v)
                + mse(grad(u_out, outlet_x))
                + mse(grad(v_out, outlet_x))
                + mse(p_out - outlet_p)
            )
    loss = loss / len(cases)
    l2_loss = sum(p.pow(2).sum() for p in model.parameters() if p.requires_grad)
    return loss + l2_weight * l2_loss


# ---------------------------------------------------------------- commands
def train(args, device):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    conditioned = args.model == "geometry"
    specs = args.case or [["cylinder_nektar_wake.mat", "circle"]]
    if not conditioned and (len(specs) != 1 or specs[0][0] == "none"):
        raise SystemExit("baseline takes exactly one case, with data")
    cases = [Case(d, s, args, rng, device) for d, s in specs]

    with_data = [c for c in cases if c.data is not None]
    if not with_data:
        raise SystemExit("at least one case needs data")
    trange = (min(c.trange[0] for c in with_data), max(c.trange[1] for c in with_data))

    if conditioned:  # normalise inputs over the whole mask domain
        lb, ub = [XMIN, YMIN, trange[0]], [XMAX, YMAX, trange[1]]
    else:  # as the original: bounds of the training points
        pts = torch.cat(cases[0].data[0], 1).detach()
        lb, ub = pts.min(0).values.tolist(), pts.max(0).values.tolist()

    model = PINN(lb, ub, conditioned).to(device)
    if args.fix_lambda:  # known physics (Re = 100) instead of identifying it
        with torch.no_grad():
            model.lambda1.fill_(1.0)
            model.lambda2.fill_(0.01)
        model.lambda1.requires_grad_(False)
        model.lambda2.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    print(
        f"{args.model}: {sum(p.numel() for p in params)} trainable parameters, {device}"
    )

    def boundary_points(n):
        y = rng.uniform(lb[1], ub[1], (n, 1))
        t = rng.uniform(trange[0], trange[1], (n, 1))
        inlet = np.concatenate([np.full((n, 1), lb[0]), y, t], 1)
        outlet = np.concatenate([np.full((n, 1), ub[0]), y, t], 1)
        return (
            *columns(inlet, device),
            *columns(outlet, device),
        )

    def draw():
        """Fresh fluid/object and inlet/outlet points for each case."""
        boundary = boundary_points(args.n_boundary)
        if not conditioned:
            return [(None, None, boundary)]
        return [
            (
                c.sample(c.fluid, args.n_col, trange, rng, device),
                c.sample(c.solid, args.n_bc, trange, rng, device),
                boundary,
            )
            for c in cases
        ]

    def save():
        torch.save(
            {
                "state": model.state_dict(),
                "model": args.model,
                "lb": lb,
                "ub": ub,
                "geometry": args.geometry,
                "cases": specs,
                "inlet_u": args.inlet_u,
                "inlet_v": args.inlet_v,
                "outlet_pressure": args.outlet_pressure,
            },
            args.ckpt,
        )

    def report(tag, loss):
        print(
            f"{tag}  loss {loss:.3e}  l1 {model.lambda1.item():.4f}  "
            f"l2 {model.lambda2.item():.5f}",
            flush=True,
        )

    opt = torch.optim.Adam(params, lr=1e-3)
    for it in range(args.adam):
        opt.zero_grad()
        loss = loss_fn(
            model,
            cases,
            draw(),
            args.l2,
            args.inlet_u,
            args.inlet_v,
            args.outlet_pressure,
        )
        loss.backward()
        opt.step()
        if it % args.log_every == 0:
            report(f"adam {it:6d}", loss.item())
            save()

    if args.lbfgs:
        batches, count = draw(), [0]  # L-BFGS needs a fixed set of points
        opt = torch.optim.LBFGS(
            params,
            max_iter=args.lbfgs,
            history_size=50,
            tolerance_grad=1e-8,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe",
        )

        def closure():
            opt.zero_grad()
            loss = loss_fn(
                model,
                cases,
                batches,
                args.l2,
                args.inlet_u,
                args.inlet_v,
                args.outlet_pressure,
            )
            loss.backward()
            if count[0] % args.log_every == 0:
                report(f"lbfgs {count[0]:5d}", loss.item())
            count[0] += 1
            return loss

        opt.step(closure)
    save()
    print("saved", args.ckpt)


def load(args, device):
    ck = torch.load(args.ckpt, map_location=device, weights_only=True)
    model = PINN(ck["lb"], ck["ub"], ck["model"] == "geometry").to(device)
    model.load_state_dict(ck["state"])
    return model.eval(), ck


def run(model, xyt, z, device, batch=20000):
    """Batched inference. Autograd stays on because u, v are derivatives of psi."""
    out = []
    for i in range(0, len(xyt), batch):
        u, v, p = model(*columns(xyt[i : i + batch], device), z)
        out.append(torch.cat([u, v, p], 1).detach().cpu().numpy())
    return np.concatenate(out)


def geometry_latent(model, shape, kind, device):
    if model.encoder is None:
        return None
    geom = torch.tensor(encode_geometry(make_mask(shape), kind), device=device)
    return model.encode(geom).detach()


def evaluate(args, device):
    """Relative L2 error against simulation data (all points, all times)."""
    model, ck = load(args, device)
    data_path, shape = args.case[0] if args.case else ck["cases"][0]
    if data_path == "none":
        raise SystemExit("eval needs a data file: --case FILE SHAPE")
    xyt, true = load_mat(data_path)
    pred = run(
        model, xyt, geometry_latent(model, shape, ck["geometry"], device), device
    )
    for arr in (pred, true):
        arr[:, 2] -= arr[:, 2].mean()  # pressure is only defined up to a constant
    for i, name in enumerate("uvp"):
        print(
            f"{name}: {np.linalg.norm(pred[:, i] - true[:, i]) / np.linalg.norm(true[:, i]):.4e}"
        )
    for name, val, ref in (
        ("lambda1", model.lambda1, 1.0),
        ("lambda2", model.lambda2, 0.01),
    ):
        print(
            f"{name}: {val.item():.5f} ({100 * abs(val.item() - ref) / ref:.2f}% error)"
        )


def predict(args, device):
    """Fields at one time, for any shape. Writes <out>.npz and <out>.png."""
    model, ck = load(args, device)
    conditioned = model.encoder is not None
    if conditioned:
        X, Y = pixel_centres()
    else:
        X, Y = np.meshgrid(
            np.linspace(ck["lb"][0], ck["ub"][0], 200),
            np.linspace(ck["lb"][1], ck["ub"][1], 100),
        )
        if args.shape != "circle":
            print("note: the baseline has no geometry input, so --shape has no effect")
    xyt = np.stack([X.ravel(), Y.ravel(), np.full(X.size, args.time)], 1)
    z = geometry_latent(model, args.shape, ck["geometry"], device)
    fields = run(model, xyt, z, device).T.reshape(3, *X.shape)
    if conditioned:
        fields[:, make_mask(args.shape) == 1] = np.nan  # blank the object
    np.savez(args.out + ".npz", x=X, y=Y, u=fields[0], v=fields[1], p=fields[2])

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, field, name in zip(axes, fields, "uvp"):
        fig.colorbar(ax.pcolormesh(X, Y, field, shading="auto", cmap="RdBu_r"), ax=ax)
        ax.set_title(f"{name}, t = {args.time}")
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=150)
    print("wrote", args.out + ".npz and", args.out + ".png")


def pick_device():
    """CUDA only if this PyTorch build has kernels for the GPU (e.g. sm_61 is not in
    the cu13 wheels), otherwise CPU."""
    if not torch.cuda.is_available():
        return "cpu"
    return "cuda"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("command", choices=["train", "eval", "predict"])
    ap.add_argument("--model", choices=["baseline", "geometry"], default="baseline")
    ap.add_argument("--geometry", choices=["mask", "sdf"], default="mask")
    ap.add_argument(
        "--case",
        nargs=2,
        action="append",
        metavar=("DATA", "SHAPE"),
        help="SHAPE: circle, square, ellipse, diamond or a .npy mask",
    )
    ap.add_argument("--ckpt", default="pinn.pt")
    ap.add_argument("--adam", type=int, default=20000)
    ap.add_argument("--lbfgs", type=int, default=20000)
    ap.add_argument("--n-train", type=int, default=5000, help="data points per case")
    ap.add_argument("--n-col", type=int, default=2000, help="fluid points (geometry)")
    ap.add_argument("--n-bc", type=int, default=500, help="object points (geometry)")
    ap.add_argument("--fix-lambda", action="store_true")
    ap.add_argument(
        "--l2",
        type=float,
        default=1e-6,
        help="L2 penalty coefficient for trainable parameters",
    )
    ap.add_argument("--n-boundary", type=int, default=500)
    ap.add_argument("--inlet-u", type=float, default=1.0)
    ap.add_argument("--inlet-v", type=float, default=0.0)
    ap.add_argument("--outlet-pressure", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--shape", default="circle", help="object for predict")
    ap.add_argument("--time", type=float, default=10.0)
    ap.add_argument("--out", default="prediction")
    args = ap.parse_args()
    device = pick_device()
    {"train": train, "eval": evaluate, "predict": predict}[args.command](args, device)


if __name__ == "__main__":
    main()
