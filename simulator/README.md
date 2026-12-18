# Kármán vortex street dataset: lattice Boltzmann data generation

Scripts that generate the simulation data for our Deep Learning project (Group 22): 2D incompressible flow past circles, ellipses and squares at Re = 60–150, used to train and test a neural surrogate on unseen obstacle shapes.

The solver is the D2Q9 lattice Boltzmann scheme of Appendix A in the proposal, extended with interpolated (Bouzidi) walls, an optional MRT collision model and automatic detection of periodic shedding.

## Files

| File | What it does |
|---|---|
| `pilot_lbm.py` | Simulates one body at one or more Re values and saves the data, metadata and a diagnostics figure for each run |
| `run_all.sh` | Generates the full dataset (70 runs) in parallel and splits it into train / val / test |
| `check_failed.py` | Diagnoses runs that did not finish `ok`, prints rerun commands, and refreshes `summary.csv` and `splits.json` |

## Requirements

Python 3.9+ with `numpy`, `scipy` and `matplotlib`:

```
pip install numpy scipy matplotlib
```

Optional: `cupy` (for example `pip install cupy-cuda12x`) to run on an NVIDIA GPU with `--backend cupy`. The GPU path has not been tested yet.

## Quick start

```bash
# 1. Pilot check: circle at Re 60, 100, 150 (diagnostics only, about 5 min per run)
python3 pilot_lbm.py --out pilot_runs

# 2. Generate everything (70 runs, all CPU cores but one)
bash run_all.sh

# 3. Diagnose and rerun any run that did not finish ok
python3 check_failed.py            # prints a verdict and a rerun command per failed run
#   ... paste the printed rerun commands ...
python3 check_failed.py            # run again to refresh summary.csv and splits.json
```

On an 8-core machine, step 2 takes roughly 1.5–2 hours.

### Options for `run_all.sh`

| Example | Effect |
|---|---|
| `JOBS=4 bash run_all.sh` | Number of runs at the same time (default: number of cores − 1) |
| `SPLITS="val test" bash run_all.sh` | Generate only some splits |
| `ROT_ASPECT=2 bash run_all.sh` | Aspect ratio of the rotated test ellipses (default 1.5) |
| `DATA=/scratch/data bash run_all.sh` | Output folder (default `data`) |
| `bash run_all.sh --snap-every 100` | Any further flags are passed on to `pilot_lbm.py` |

## Dataset

Each shape is run at Re ∈ {60, 80, 100, 120, 150}. The final dataset has **66 runs: 22 train, 5 val, 39 test**. The 4 runs without shedding are excluded (see below).

| Split | Bodies | Runs (ok / planned) | Purpose |
|---|---|---|---|
| `train` | circle; ellipses a/b = 0.5, 0.75, 1.5, 2 | 22 / 25 | Training |
| `val` | ellipse a/b = 1.25 | 5 / 5 | Model selection (unseen aspect ratio, interpolation) |
| `test` | square | 5 / 5 | Unseen shape with sharp corners |
| `test` | ellipse a/b = 1.5 at 15°, 30°, 45°, 60° | 19 / 20 | Asymmetric bodies (rotation sweep) |
| `test` | ellipse a/b = 1.5 at 90° | 5 / 5 | Control: equals an unrotated a/b ≈ 0.67 ellipse, between training shapes |
| `test` | ellipse a/b = 2 at 45° | 5 / 5 | Hardest case: most elongated and most oblique |
| `test` | ellipse a/b = 2 at 90° | 5 / 5 | Sanity check: identical to the a/b = 0.5 training shape |

All training and validation bodies are mirror-symmetric. Rotation by 15°–60° breaks the symmetry: the wake becomes asymmetric and the body feels a mean lift. The rotated sets therefore test the step from symmetric to asymmetric bodies, with the 90° cases as controls.

**Runs that do not shed (excluded).** Close to the critical Reynolds number, shedding grows very slowly, and elongated bodies only start shedding at a higher Re than a circle. In our set-up these four cases stay steady: their shedding amplitude decays instead of growing, so they are not in `splits.json` and have no `data.npz`:

| Run | Split |
|---|---|
| ellipse a/b = 1.5, Re = 60 | train |
| ellipse a/b = 2, Re = 60 | train |
| ellipse a/b = 2, Re = 80 | train |
| ellipse a/b = 1.5 rotated 15°, Re = 60 | test |

So at Re = 60 the circle and the a/b = 1.25 ellipse shed, the a/b = 1.5 and 2 ellipses do not, and the a/b = 2 ellipse is still steady at Re = 80. The onset of shedding moves to higher Re as the body gets more elongated, as expected. The training set therefore has no a/b = 2 data below Re = 100 and no a/b = 1.5 data at Re = 60.

**Runs that needed a rerun.** Four Re = 60 runs did shed but had not settled within the default 80,000 steps. They were rerun with the commands below, so they took longer to reach saturation than the other runs:

```bash
python3 pilot_lbm.py --shape square --re 60 --max-steps 160000 --save-snapshots --out data/test
python3 pilot_lbm.py --shape ellipse --aspect 1.25 --re 60 --max-steps 230000 --save-snapshots --out data/val
python3 pilot_lbm.py --shape ellipse --aspect 1.5 --angle 30 --re 60 --max-steps 170000 --tol 0.05 --save-snapshots --out data/test
python3 pilot_lbm.py --shape circle --re 60 --max-steps 170000 --tol 0.05 --save-snapshots --out data/train
```

The last two used a looser saturation criterion (`--tol 0.05`): their shedding amplitude was still creeping by under 1% per period. In those two runs the amplitude may drift by up to about 5% over the kept window, against at most 2% for all other runs. The actual value is `amp_drift_over_kept_window` in each run's `meta.json`.

### Folder layout

```
data/
├── splits.json                  # {"train": [...run names...], "val": [...], "test": [...]}, ok runs only
├── train/
│   ├── summary.csv              # one row per run: status, St, period, snapshots, ...
│   ├── logs/                    # stdout of each run
│   ├── circle_Re100/
│   │   ├── data.npz             # snapshots (only for runs with status ok)
│   │   ├── meta.json            # parameters and results of the run
│   │   ├── probe_v.npy          # wake probe signal at every LB step
│   │   └── diagnostics.png      # probe trace + final vorticity field
│   ├── ellipse_ar0.5_Re60/
│   └── ...
├── val/
└── test/
    ├── square_Re60/
    ├── ellipse_ar1.5_rot30_Re100/
    └── ...
```

Run names follow `<shape>[_ar<a/b>][_rot<angle>]_Re<Re>`.

### `data.npz`

| Key | Shape | dtype | Content |
|---|---|---|---|
| `u` | (Ns, 2, 100, 400) | float32 | Velocity (u_x, u_y) divided by U0; zero inside the body |
| `rho` | (Ns, 100, 400) | float32 | Lattice density; pressure p = ρ/3 in lattice units |
| `mask` | (100, 400) | bool | True inside the body |
| `sdf` | (100, 400) | float32 | Signed distance to the body surface in units of D, positive in the fluid |

- Arrays are indexed `[y, x]`: 100 cells across the channel, 400 along the flow, which goes in the +x direction.
- Snapshots are `snapshot_interval` LB steps apart (default 50). They start at `saturation_step` and cover about 10 shedding periods, giving Ns ≈ 450–470 at Re = 150 and ≈ 560–600 at Re = 60, where the period is longer.
- In convective time units, one snapshot step is Δt = 50 · U0/D = **0.1 D/U0**. One convective time D/U0 is 500 LB steps.
- Pressure coefficient: C_p = (ρ − ρ_ref)/3 / (½ U0²) = (ρ − ρ_ref) / 0.0024, with ρ_ref for example the inlet or domain mean.
- Size: about 0.38 MB per snapshot compressed, so about 170–230 MB per run and roughly 13 GB for the 66 runs. `--snap-every 100` halves this.

Loading example: a PyTorch dataset of one-step pairs (u_t → u_{t+1}) with the geometry as extra input channels. It keeps each run's snapshots once and indexes pairs on the fly. Stacking all pairs into one array would need about 12 GB of RAM for the training set.

```python
import json
import numpy as np
import torch

class VortexPairs(torch.utils.data.Dataset):
    def __init__(self, root="data", split="train"):
        runs = json.load(open(f"{root}/splits.json"))[split]
        self.u, self.geom, self.index = [], [], []
        for r, run in enumerate(runs):
            d = np.load(f"{root}/{split}/{run}/data.npz")
            self.u.append(torch.from_numpy(d["u"]))                                  # (Ns, 2, 100, 400)
            self.geom.append(torch.from_numpy(np.stack([d["mask"], d["sdf"]]).astype(np.float32)))
            self.index += [(r, t) for t in range(len(d["u"]) - 1)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        r, t = self.index[i]
        x = torch.cat([self.u[r][t], self.geom[r]])    # (4, 100, 400): u_x, u_y, mask, sdf
        return x, self.u[r][t + 1]                    # target (2, 100, 400)

train = VortexPairs("data", "train")
```

The training split holds about 4 GB of velocity data in memory. If that is too much, generate with `--snap-every 100` or convert `u` to float16 after loading.

### `meta.json`

The most useful fields:

| Field | Meaning |
|---|---|
| `status` | `ok`, `not_saturated` (shedding not settled by `max_steps`), `no_shedding` (probe amplitude < 5% of U0 at the end) or `diverged` |
| `Re`, `nu`, `tau` | Reynolds number, lattice viscosity and BGK relaxation time |
| `shape`, `aspect`, `angle_deg` | Body description (see Geometry below) |
| `semi_axis_streamwise`, `semi_axis_crossstream`, `projected_height` | Actual body dimensions in cells after scaling |
| `St` | Strouhal number f·D/U0 from the probe, measured over the kept window |
| `period_steps` | Shedding period in LB steps |
| `saturation_step` | First step of the kept window |
| `n_snapshots`, `snapshot_interval` | Number of snapshots and their spacing |
| `amp_drift_over_kept_window` | Relative spread of the cycle amplitudes in the kept window (should be ≪ 1%) |
| `max_mach` | Largest local Mach number seen in the fluid |
| `boundary`, `collision` | Wall treatment and collision model used |
| `probe` | Probe position (x, y) in cells |

## Simulation set-up

| Quantity | Value |
|---|---|
| Domain | 400 × 100 cells (20D × 5D), blockage D/H = 0.2 |
| Body | Centre at (80, 50), i.e. 4D from the inlet, on the centre line |
| Reference length | D = 20 cells: the cross-stream height of the body |
| Inlet | Zou–He velocity inlet, U0 = 0.04 (Ma ≈ 0.07), with a 10⁻⁴ perturbation |
| Outlet | Zero-gradient (copies the incoming populations from the neighbouring column) |
| Top / bottom | Periodic, so effectively an infinite row of bodies 5D apart |
| Body walls | Bouzidi interpolated bounce-back (default) or simple bounce-back |
| Collision | BGK (default) or MRT |
| Viscosity | ν = U0·D/Re, giving τ = 3ν + ½ = 0.516–0.540 |

**Start-up.** For the first 3,000 steps a transverse inlet velocity of 0.1·U0 pushes the flow sideways, so shedding starts quickly. Without it, shedding at Re = 100 takes more than 30,000 steps to develop.

**Automatic saturation detection.** Every 500 steps, the script finds the shedding cycles in the probe signal (v at 3D behind the body, on the centre line). Shedding counts as saturated when the last 3 cycle amplitudes agree within 2% and exceed 5% of U0. From then on, snapshots are saved for 10 shedding periods.

**Geometry.**
- `aspect` = a/b, the ratio of the streamwise to the cross-stream semi-axis before rotation.
- `angle` rotates the body counter-clockwise.
- With the default `--size-convention height`, every body, rotated or not, is scaled so that its projected cross-stream height equals D. Re and St are therefore always based on the frontal height.
- With `--size-convention axes`, the cross-stream semi-axis stays D/2 and rotated bodies get taller.
- Rotations by multiples of 90° are exact: a/b = 2 at 90° gives exactly the same cells and wall links as a/b = 0.5 unrotated.

**Bouzidi walls.** For every lattice link that crosses the body surface, the exact crossing point is found on the analytic shape. The returning population is then interpolated linearly (Bouzidi et al. 2001). This removes most of the staircase error of simple bounce-back, which matters especially for rotated bodies.

**MRT.** Lallemand & Luo (2000) moment basis. The shear rates are set by τ, the same as BGK. The other moments relax at s_e = 1.1, s_ε = 1.0 and s_q = 1.2. MRT is a backup for runs where τ gets close to 0.5. At Re ≤ 150 BGK is stable, so BGK is the default.

## Verification

Circle, Re = 100. St is measured from interpolated zero crossings of the probe signal.

| Case | St | vs. D = 40 Bouzidi |
|---|---|---|
| D = 20, simple bounce-back, BGK | 0.1972 | −1.8% |
| D = 20, Bouzidi, BGK (default) | 0.2006 | −0.1% |
| D = 20, Bouzidi, MRT | 0.2003 | −0.2% |
| D = 40, simple bounce-back, BGK | 0.1996 | −0.6% |
| D = 40, Bouzidi, BGK (reference) | 0.2008 | — |

At Re = 150: St = 0.2153 (BGK) and 0.2146 (MRT), both stable at τ = 0.516.

For the circle in the final dataset, St rises with Re as expected: 0.178 at Re = 60, 0.201 at Re = 100 and 0.215 at Re = 150. At Re = 60 the other bodies give St = 0.167 (square), 0.174 (ellipse a/b = 1.25) and 0.176 (ellipse a/b = 1.5 rotated 30°).

- **Resolution:** the Bouzidi walls make D = 20 accurate to about 0.1% in St.
- **Comparison with unconfined values:** St is higher than for an unconfined cylinder (≈ 0.164 at Re = 100, Williamson 1996). This is expected from the 20% blockage of the periodic domain.
- **Compressibility:** the maximum local Mach number is about 0.11, so the compressibility error is of order Ma² ≈ 1%.

## `pilot_lbm.py` options

| Option | Default | Meaning |
|---|---|---|
| `--re` | 60 100 150 | One or more Reynolds numbers |
| `--shape` | circle | `circle`, `ellipse` or `square` |
| `--aspect` | 1.0 | Ellipse a/b (streamwise / cross-stream) |
| `--angle` | 0 | Counter-clockwise rotation in degrees |
| `--size-convention` | height | `height` or `axes` (see Geometry) |
| `--boundary` | bouzidi | `bouzidi` or `bounceback` |
| `--collision` | bgk | `bgk` or `mrt` |
| `--mrt-se`, `--mrt-seps`, `--mrt-sq` | 1.1, 1.0, 1.2 | MRT rates; `--mrt-sq -1` uses 8(2 − s_ν)/(8 − s_ν), which is unstable near τ = 0.5 |
| `--nx`, `--ny`, `--D`, `--U0` | 400, 100, 20, 0.04 | Grid, body size and inlet speed |
| `--kick-amp`, `--kick-steps` | 0.1, 3000 | Start-up push (fraction of U0, number of steps) |
| `--max-steps` | 80000 | Give up after this many steps |
| `--keep-periods` | 10 | Shedding periods saved after saturation |
| `--snap-every` | 50 | Snapshot spacing in LB steps |
| `--probe-x` | 3 | Probe distance behind the body, in D |
| `--tol`, `--stable-cycles`, `--amp-floor` | 0.02, 3, 0.05 | Saturation criterion |
| `--check-every`, `--analysis-window` | 500, 15000 | How often and over how many steps saturation is checked |
| `--save-snapshots` | off | Write `data.npz` (otherwise diagnostics only) |
| `--backend` | numpy | `numpy`, `cupy` or `auto` |
| `--out` | pilot_runs | Output folder |

## Troubleshooting

| Problem | Fix |
|---|---|
| `not_saturated` at Re = 60 | Shedding is still growing. Run `check_failed.py` and use its rerun command, which sets a longer `--max-steps` |
| `no_shedding` for elongated ellipses at low Re | Often real: the flow is steady below the critical Re. `check_failed.py` shows `DECAYING` in that case. Exclude the run |
| `NEAR-SATURATED` verdict | Strong shedding whose amplitude still changes by under 2% per period. Use the printed rerun command, which adds `--tol 0.05` |
| `FLAT at low amplitude` verdict | Unclear case: look at `diagnostics.png` before deciding |
| `diverged` | τ too close to 0.5. Use `--collision mrt`, or a larger `--D` |
| Out of disk space | `--snap-every 100` halves the size |

## References

- Zou, Q. & He, X. (1997). On pressure and velocity boundary conditions for the lattice Boltzmann BGK model. *Physics of Fluids* 9, 1591.
- Bouzidi, M., Firdaouss, M. & Lallemand, P. (2001). Momentum transfer of a Boltzmann-lattice fluid with boundaries. *Physics of Fluids* 13, 3452.
- Lallemand, P. & Luo, L.-S. (2000). Theory of the lattice Boltzmann method: dispersion, dissipation, isotropy, Galilean invariance, and stability. *Physical Review E* 61, 6546.
- Józsa, T. I. et al. (2016). Validation and verification of a 2D lattice Boltzmann solver for incompressible fluid flow. *ECCOMAS Congress 2016*. doi:10.7712/100016.1869.10678
- Williamson, C. H. K. (1996). Vortex dynamics in the cylinder wake. *Annual Review of Fluid Mechanics* 28, 477–539.