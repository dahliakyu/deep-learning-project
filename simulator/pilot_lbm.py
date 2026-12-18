"""Pilot / data-generation script for the Karman vortex street project (Group 22).

D2Q9 BGK lattice Boltzmann, same scheme as Appendix A of the proposal, plus:
  * a short transverse "kick" at the inlet so shedding starts quickly,
  * the wake probe logged at every step,
  * automatic detection of saturated (periodic) shedding instead of a fixed transient,
  * snapshots kept only after saturation, for a chosen number of shedding periods,
  * circle / ellipse / square bodies, optionally rotated,
  * Bouzidi et al. (2001) interpolated bounce-back on the body (default; --boundary bounceback
    gives the simple bounce-back of Appendix A),
  * BGK collision (default) or MRT (--collision mrt), the backup when tau gets close to 0.5,
  * saved u, rho (p = rho/3 in lattice units), mask, SDF and metadata,
  * a diagnostics figure per run and a summary table over all runs.

Pilot (default: circle at Re 60, 100, 150, diagnostics only):
    python pilot_lbm.py --out pilot_runs

Generate data for one shape (saves the snapshot file too):
    python pilot_lbm.py --shape ellipse --aspect 1.5 --re 60 80 100 120 150 --save-snapshots --out data/train

Rotated test body:
    python pilot_lbm.py --shape ellipse --aspect 1.5 --angle 30 --re 100 --save-snapshots --out data/test

Runs on CuPy (GPU) with --backend cupy, or picks it automatically with --backend auto.
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np

# ----------------------------------------------------------------------------------------
# Lattice constants (same ordering as the proposal)
C = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]])
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
RIGHT = np.array([1, 5, 8])
LEFT = np.array([3, 6, 7])
MID = np.array([0, 2, 4])


# MRT moment basis of Lallemand & Luo (2000) for the velocity ordering above:
# rows = density, energy e, energy squared eps, jx, heat flux qx, jy, qy, stresses pxx, pxy
M_MRT = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1, 1],
    [-4, -1, -1, -1, -1, 2, 2, 2, 2],
    [4, -2, -2, -2, -2, 1, 1, 1, 1],
    [0, 1, 0, -1, 0, 1, -1, -1, 1],
    [0, -2, 0, 2, 0, 1, -1, -1, 1],
    [0, 0, 1, 0, -1, 1, 1, -1, -1],
    [0, 0, -2, 0, 2, 1, 1, -1, -1],
    [0, 1, -1, 1, -1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, -1, 1, -1],
], dtype=float)


def collision_matrix(collision, tau, s_e=1.1, s_eps=1.0, s_q=1.2):
    """Matrix A with f_post = f - A (f - f_eq).

    BGK: A = I / tau.
    MRT: A = M^-1 S M. The shear-viscosity rates s_nu = 1/tau set the same viscosity as BGK; the
    other (non-hydrodynamic) moments relax at fixed rates, which damps the oscillations that make
    BGK unstable as tau -> 0.5. Defaults s_e = 1.1, s_eps = 1.0, s_q = 1.2 are a common stable choice.
    Pass s_q = -1 for the 'magic' rate 8(2 - s_nu)/(8 - s_nu): it makes the simple bounce-back wall
    position viscosity-independent, but goes to 0 as tau -> 0.5 and is then unstable.
    """
    if collision == "bgk":
        return np.eye(9) / tau
    s_nu = 1.0 / tau
    if s_q < 0:
        s_q = 8 * (2 - s_nu) / (8 - s_nu)
    S = np.diag([0, s_e, s_eps, 0, s_q, 0, s_q, s_nu, s_nu])
    return np.linalg.inv(M_MRT) @ S @ M_MRT


def get_backend(name):
    if name in ("cupy", "auto"):
        try:
            import cupy as cp
            cp.zeros(1)  # fails here if no usable GPU
            return cp, "cupy"
        except Exception:
            if name == "cupy":
                raise
    return np, "numpy"


def to_host(xp, a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


# ----------------------------------------------------------------------------------------
# Geometry
def body_mask(shape, nx, ny, cx, cy, D, aspect, angle_deg, size_convention):
    """Boolean mask (nx, ny) of the obstacle, plus the reference length D_ref used for Re and St.

    aspect = a/b with a the streamwise and b the cross-stream semi-axis (before rotation).
    size_convention:
      'height' -> scale the body so its projected cross-stream height equals D (D_ref = D)
      'axes'   -> cross-stream axis b = D/2 (square: side D) regardless of rotation; D_ref = D
    The projected height is stored in the metadata either way.
    """
    th = math.radians(angle_deg)
    cos_t, sin_t = round(math.cos(th), 12), round(math.sin(th), 12)  # exact for multiples of 90 deg
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    if shape == "circle":
        a = b = D / 2
    elif shape == "ellipse":
        b = D / 2
        a = aspect * b
    elif shape == "square":
        a = b = D / 2
    else:
        raise ValueError(shape)
    # projected half-height of the rotated body
    if shape == "square":
        half_h = a * abs(sin_t) + b * abs(cos_t)
    else:
        half_h = math.sqrt((a * sin_t) ** 2 + (b * cos_t) ** 2)
    if size_convention == "height":
        s = (D / 2) / half_h
        a, b, half_h = a * s, b * s, D / 2

    def inside(px, py):
        """True where the (float) points lie inside the body; works on arrays."""
        dx, dy = px - cx, py - cy
        # rotate points into the body frame (body rotated counter-clockwise by angle)
        xr = dx * cos_t + dy * sin_t
        yr = -dx * sin_t + dy * cos_t
        if shape == "square":
            return (np.abs(xr) <= a) & (np.abs(yr) <= b)
        return (xr / a) ** 2 + (yr / b) ** 2 <= 1.0

    mask = inside(X.astype(float), Y.astype(float))
    geom = dict(semi_axis_streamwise=a, semi_axis_crossstream=b,
                projected_height=2 * half_h, angle_deg=angle_deg)
    return mask, geom, inside


def bouzidi_links(mask, inside, n_bisect=40):
    """Boundary links for Bouzidi et al. (2001) interpolated bounce-back.

    For every fluid node x_f and direction i with x_f + c_i inside the body, returns
      dirs  : i
      node  : flat index of x_f
      q     : fraction of the link from x_f to the wall (0 < q <= 1), found by bisection on
              the exact body shape
      back  : flat index of x_f - c_i (the next fluid node away from the wall)
      has_back : False if x_f - c_i is solid; those links fall back to q = 1/2 (half-way bounce-back)
    """
    nx, ny = mask.shape
    dirs, node, qs, back, has_back = [], [], [], [], []
    for i in range(1, 9):
        cx_, cy_ = int(C[i, 0]), int(C[i, 1])
        nb_solid = np.roll(np.roll(mask, -cx_, axis=0), -cy_, axis=1)  # mask at x + c_i
        xs, ys = np.nonzero(~mask & nb_solid)
        if len(xs) == 0:
            continue
        lo, hi = np.zeros(len(xs)), np.ones(len(xs))       # t=0 outside (fluid), t=1 inside (solid)
        for _ in range(n_bisect):
            t = 0.5 * (lo + hi)
            ins = inside(xs + t * cx_, ys + t * cy_)
            hi = np.where(ins, t, hi)
            lo = np.where(ins, lo, t)
        q = 0.5 * (lo + hi)
        bx, by = (xs - cx_) % nx, (ys - cy_) % ny
        hb = ~mask[bx, by]
        q = np.where(hb, q, 0.5)
        dirs.append(np.full(len(xs), i)); node.append(xs * ny + ys); qs.append(q)
        back.append(bx * ny + by); has_back.append(hb)
    return (np.concatenate(dirs), np.concatenate(node), np.concatenate(qs),
            np.concatenate(back), np.concatenate(has_back))


def signed_distance(mask, D):
    """Signed distance to the body surface in units of D (positive in the fluid), shape (nx, ny)."""
    from scipy.ndimage import distance_transform_edt
    outside = distance_transform_edt(~mask)
    inside = distance_transform_edt(mask)
    return ((outside - inside) / D).astype(np.float32)


# ----------------------------------------------------------------------------------------
# Shedding analysis
def cycle_stats(sig, start):
    """Upward zero crossings of the de-meaned signal sig[start:]; returns periods and per-cycle amplitudes."""
    s = sig[start:]
    if len(s) < 100:
        return None
    s = s - s.mean()
    up = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    if len(up) < 4:
        return None
    periods = np.diff(up)
    amps = np.array([np.ptp(s[up[i]:up[i + 1] + 1]) for i in range(len(up) - 1)])
    return periods, amps, up + start


def strouhal(sig, D_ref, U0):
    """St = f D / U from the mean period between upward zero crossings (linearly interpolated).

    More precise than an FFT peak over ~10 periods, whose frequency grid is ~1% coarse.
    """
    s = sig - sig.mean()
    i = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    if len(i) < 2:
        return None, None
    t = i + s[i] / (s[i] - s[i + 1])
    T = (t[-1] - t[0]) / (len(t) - 1)
    return D_ref / (T * U0), T


# ----------------------------------------------------------------------------------------
def run_one(Re, args, xp, backend):
    nx, ny, D, U0 = args.nx, args.ny, args.D, args.U0
    cx, cy = nx // 5, ny // 2
    nu = U0 * D / Re
    tau = 3 * nu + 0.5
    if tau < 0.51 and args.collision == "bgk":
        print(f"  WARNING: tau = {tau:.4f} is close to 0.5; BGK may become unstable (try --collision mrt).")

    tag = f"{args.shape}"
    if args.shape == "ellipse":
        tag += f"_ar{args.aspect:g}"
    if args.angle:
        tag += f"_rot{args.angle:g}"
    tag += f"_Re{Re:g}"
    run_dir = os.path.join(args.out, tag)
    os.makedirs(run_dir, exist_ok=True)

    mask_h, geom, inside = body_mask(args.shape, nx, ny, cx, cy, D, args.aspect, args.angle,
                                     args.size_convention)
    solid = xp.asarray(mask_h)
    if args.boundary == "bouzidi":
        b_dir, b_node, b_q, b_back, _ = bouzidi_links(mask_h, inside)
        b_out = xp.asarray(OPP[b_dir])                 # direction that is unknown after streaming
        b_dir, b_node, b_back = xp.asarray(b_dir), xp.asarray(b_node), xp.asarray(b_back)
        b_q = xp.asarray(b_q)
        b_lo = b_q < 0.5
        # Bouzidi linear interpolation weights
        b_w1 = xp.where(b_lo, 2 * b_q, 1 / (2 * b_q))           # on f_i*(x_f)
        b_w2 = xp.where(b_lo, 1 - 2 * b_q, 0.0)                 # on f_i*(x_f - c_i)
        b_w3 = xp.where(b_lo, 0.0, (2 * b_q - 1) / (2 * b_q))   # on f_opp(i)*(x_f)
        f_rest = xp.asarray(W)[:, None] * xp.ones((1, int(mask_h.sum())))     # solid nodes kept at rest equilibrium
    c = xp.asarray(C)
    w = xp.asarray(W)
    opp = xp.asarray(OPP)
    left_swapped = LEFT[[0, 2, 1]]
    A_coll = xp.asarray(collision_matrix(args.collision, tau, args.mrt_se, args.mrt_seps, args.mrt_sq))

    def feq(rho, u):
        cu = 3 * xp.einsum("qd,dxy->qxy", c, u)
        usq = 1.5 * (u[0] ** 2 + u[1] ** 2)
        return rho * w[:, None, None] * (1 + cu + 0.5 * cu ** 2 - usq)

    Y = xp.arange(ny)[None, :].astype(xp.float64)
    vel = xp.zeros((2, nx, ny))
    vel[0] = U0 * (1 + 1e-4 * xp.sin(2 * math.pi * Y / (ny - 1)))
    kick_profile = args.kick_amp * U0 * xp.sin(math.pi * Y[0] / (ny - 1))
    f = feq(xp.ones((nx, ny)), vel)

    px, py = cx + args.probe_x * D, cy  # probe on the centre line, probe_x diameters behind the body
    probe = xp.zeros(args.max_steps)
    max_speed = 0.0

    status, sat_step, keep_until, T_est = "running", None, None, None
    snaps_u, snaps_rho = [], []
    t0 = time.time()
    it = 0
    while it < args.max_steps:
        # --- one LB step (Appendix A) ---
        f[LEFT, -1, :] = f[LEFT, -2, :]                        # outflow
        rho = f.sum(0)
        u = xp.einsum("qd,qxy->dxy", c, f) / rho
        u[0, 0, :] = vel[0, 0, :]                              # inflow velocity
        u[1, 0, :] = kick_profile if it < args.kick_steps else 0.0
        rho[0, :] = (f[MID, 0, :].sum(0) + 2 * f[LEFT, 0, :].sum(0)) / (1 - u[0, 0, :])
        fe = feq(rho, u)
        f[RIGHT, 0, :] = fe[RIGHT, 0, :] + f[left_swapped, 0, :] - fe[left_swapped, 0, :]
        if args.collision == "bgk":
            fpost = f - (f - fe) / tau
        else:
            fpost = f - xp.einsum("ij,jxy->ixy", A_coll, f - fe)
        if args.boundary == "bounceback":
            fpost[:, solid] = f[opp][:, solid]                 # simple bounce-back (Appendix A)
        else:
            fpost[:, solid] = f_rest                           # solid interior plays no role
        for i in range(9):
            f[i] = xp.roll(xp.roll(fpost[i], int(C[i, 0]), axis=0), int(C[i, 1]), axis=1)
        if args.boundary == "bouzidi":                         # overwrite populations leaving the wall
            fp, fv = fpost.reshape(9, -1), f.reshape(9, -1)
            fv[b_out, b_node] = (b_w1 * fp[b_dir, b_node] + b_w2 * fp[b_dir, b_back]
                                 + b_w3 * fp[b_out, b_node])
        probe[it] = u[1, px, py]

        # --- save snapshots once shedding is saturated ---
        if sat_step is not None and (it - sat_step) % args.snap_every == 0:
            uu = u.copy()
            uu[:, solid] = 0.0
            snaps_u.append(to_host(xp, (uu / U0).astype(xp.float32)).transpose(0, 2, 1))  # (2, ny, nx)
            snaps_rho.append(to_host(xp, rho.astype(xp.float32)).T)                       # (ny, nx)

        it += 1
        if keep_until is not None and it >= keep_until:
            status = "ok"
            break

        # --- periodic checks ---
        if it % args.check_every == 0:
            spd = float(xp.sqrt(u[0] ** 2 + u[1] ** 2)[~solid].max())
            max_speed = max(max_speed, spd)
            if not math.isfinite(spd):
                status = "diverged"
                break
            if sat_step is None and it > args.kick_steps + 2000:
                sig = to_host(xp, probe[:it])
                win_start = max(args.kick_steps, it - args.analysis_window)
                cs = cycle_stats(sig, win_start)
                if cs is not None:
                    periods, amps, _ = cs
                    last = amps[-args.stable_cycles:]
                    if (len(amps) >= args.stable_cycles
                            and last.mean() > args.amp_floor * U0
                            and np.ptp(last) / last.mean() < args.tol):
                        sat_step = it
                        T_est = float(np.median(periods[-args.stable_cycles:]))
                        keep_until = sat_step + int(math.ceil(args.keep_periods * T_est))
                        print(f"  saturated at step {sat_step} (period ~{T_est:.0f} steps); "
                              f"running to {keep_until}")
            if keep_until is not None and it >= keep_until:
                status = "ok"
                break
            if args.verbose:
                print(f"  step {it:6d}  max|u|/U = {spd / U0:.3f}")

    wall = time.time() - t0
    n = it
    sig = to_host(xp, probe[:n])

    if status == "running":
        cs = cycle_stats(sig, max(args.kick_steps, n - args.analysis_window))
        amp_last = float(cs[1][-1]) / U0 if cs is not None else 0.0
        status = "no_shedding" if amp_last < args.amp_floor else "not_saturated"

    St = T_steps = amp_drift = None
    if status == "ok":
        seg = sig[sat_step:n]
        St, T_steps = strouhal(seg, args.D, U0)
        cs = cycle_stats(sig, sat_step)
        if cs is not None and len(cs[1]) > 1:
            amp_drift = float(np.ptp(cs[1]) / cs[1].mean())

    meta = dict(
        shape=args.shape, aspect=args.aspect if args.shape == "ellipse" else 1.0, **geom,
        size_convention=args.size_convention, boundary=args.boundary, collision=args.collision, Re=Re, nu=nu, tau=tau, U0=U0, D=D, nx=nx, ny=ny,
        body_centre=[cx, cy], probe=[px, py], kick_amp=args.kick_amp, kick_steps=args.kick_steps,
        status=status, steps_run=n, saturation_step=sat_step, snapshot_interval=args.snap_every,
        n_snapshots=len(snaps_u), period_steps=T_steps, St=St, amp_drift_over_kept_window=amp_drift,
        max_mach=max_speed * math.sqrt(3), wall_time_s=wall, backend=backend,
        notes="u scaled by U0 and zero inside the body; p = rho/3 in lattice units; arrays are (y, x)",
    )
    with open(os.path.join(run_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    np.save(os.path.join(run_dir, "probe_v.npy"), sig.astype(np.float32))

    if args.save_snapshots and snaps_u:
        np.savez_compressed(
            os.path.join(run_dir, "data.npz"),
            u=np.stack(snaps_u), rho=np.stack(snaps_rho),
            mask=mask_h.T, sdf=signed_distance(mask_h, D).T,
        )

    plot_diagnostics(run_dir, tag, sig, U0, args.kick_steps, sat_step, to_host(xp, u), mask_h, D, meta)
    return meta


def plot_diagnostics(run_dir, tag, sig, U0, kick_steps, sat_step, u, mask, D, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1, figsize=(8, 5.2), gridspec_kw=dict(height_ratios=[1, 1.1]))
    ax[0].plot(sig / U0, lw=0.6, color="0.2")
    ax[0].axvline(kick_steps, color="tab:orange", ls="--", lw=1, label="kick off")
    if sat_step is not None:
        ax[0].axvspan(sat_step, len(sig), color="tab:green", alpha=0.15, label="kept window")
    ax[0].set_xlabel("LB step")
    ax[0].set_ylabel("probe v / U")
    st = f", St = {meta['St']:.3f}" if meta["St"] else ""
    ax[0].set_title(f"{tag}: {meta['status']}{st}", fontsize=10)
    ax[0].legend(fontsize=8, loc="upper right")

    vort = (np.roll(u[1], -1, 0) - np.roll(u[1], 1, 0)) / 2 - (np.roll(u[0], -1, 1) - np.roll(u[0], 1, 1)) / 2
    vort[mask] = np.nan
    v = vort[2:-2]
    lim = np.nanpercentile(np.abs(v[:, 3:-3]), 99)
    nx, ny = u.shape[1:]
    ax[1].imshow(v.T, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim,
                 extent=[2 / D, (nx - 2) / D, 0, ny / D])
    ax[1].contour(np.arange(nx) / D, np.arange(ny) / D, mask.T.astype(float), [0.5], colors="0.3")
    ax[1].plot(meta["probe"][0] / D, meta["probe"][1] / D, "k+", ms=8)
    ax[1].set_xlabel("x/D")
    ax[1].set_ylabel("y/D")
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "diagnostics.png"), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--re", type=float, nargs="+", default=[60, 100, 150])
    p.add_argument("--shape", choices=["circle", "ellipse", "square"], default="circle")
    p.add_argument("--aspect", type=float, default=1.0, help="ellipse a/b (streamwise/cross-stream)")
    p.add_argument("--angle", type=float, default=0.0, help="rotation in degrees (counter-clockwise)")
    p.add_argument("--size-convention", choices=["height", "axes"], default="height")
    p.add_argument("--boundary", choices=["bouzidi", "bounceback"], default="bouzidi",
                   help="wall treatment: Bouzidi interpolated bounce-back or simple bounce-back")
    p.add_argument("--collision", choices=["bgk", "mrt"], default="bgk",
                   help="collision model; mrt (Lallemand & Luo 2000) is more stable when tau is near 0.5")
    p.add_argument("--mrt-se", type=float, default=1.1, help="MRT relaxation rate of the energy moment")
    p.add_argument("--mrt-seps", type=float, default=1.0, help="MRT relaxation rate of the energy-squared moment")
    p.add_argument("--mrt-sq", type=float, default=1.2,
                   help="MRT relaxation rate of the heat-flux moments; -1 = 8(2-s_nu)/(8-s_nu)")
    p.add_argument("--nx", type=int, default=400)
    p.add_argument("--ny", type=int, default=100)
    p.add_argument("--D", type=int, default=20)
    p.add_argument("--U0", type=float, default=0.04)
    p.add_argument("--kick-amp", type=float, default=0.1, help="transverse inlet velocity as a fraction of U0")
    p.add_argument("--kick-steps", type=int, default=3000)
    p.add_argument("--max-steps", type=int, default=80000)
    p.add_argument("--keep-periods", type=float, default=10, help="shedding periods kept after saturation")
    p.add_argument("--snap-every", type=int, default=50)
    p.add_argument("--probe-x", type=int, default=3, help="probe distance behind the body centre, in D")
    p.add_argument("--check-every", type=int, default=500)
    p.add_argument("--analysis-window", type=int, default=15000)
    p.add_argument("--stable-cycles", type=int, default=3)
    p.add_argument("--tol", type=float, default=0.02, help="max relative spread of the last cycle amplitudes")
    p.add_argument("--amp-floor", type=float, default=0.05, help="min probe amplitude (in U0) to count as shedding")
    p.add_argument("--save-snapshots", action="store_true")
    p.add_argument("--backend", choices=["numpy", "cupy", "auto"], default="numpy")
    p.add_argument("--out", default="pilot_runs")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    xp, backend = get_backend(args.backend)
    os.makedirs(args.out, exist_ok=True)
    print(f"backend: {backend}")

    rows = []
    for Re in args.re:
        print(f"Re = {Re:g}")
        m = run_one(Re, args, xp, backend)
        rows.append(m)
        print(f"  -> {m['status']}: steps {m['steps_run']}, saturated at {m['saturation_step']}, "
              f"St {m['St'] if m['St'] is None else round(m['St'], 4)}, "
              f"snapshots {m['n_snapshots']}, max Ma {m['max_mach']:.3f}, {m['wall_time_s']:.0f} s")

    keys = ["shape", "aspect", "angle_deg", "Re", "tau", "status", "steps_run", "saturation_step",
            "period_steps", "St", "amp_drift_over_kept_window", "n_snapshots", "max_mach", "wall_time_s"]
    path = os.path.join(args.out, "summary.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        if new:
            wr.writeheader()
        wr.writerows(rows)
    print(f"summary appended to {path}")


if __name__ == "__main__":
    main()