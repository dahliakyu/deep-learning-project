"""Diagnose runs that did not finish 'ok': is the shedding still growing (rerun longer) or decaying (steady flow)?

Usage:  python3 check_failed.py [data_dir]        (default: data)

For every run whose meta.json status is not 'ok', it reads probe_v.npy, measures the amplitude of each
shedding cycle over the last part of the run, and fits the growth per period. It prints a verdict and,
for growing runs, a rerun command with an estimated --max-steps.
"""
import glob
import json
import math
import os
import sys

import numpy as np


def cycles(v):
    s = v - v.mean()
    i = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    if len(i) < 4:
        return None, None
    amps = np.array([np.ptp(s[i[k]:i[k + 1] + 1]) for k in range(len(i) - 1)])
    return np.diff(i), amps


def rebuild_index(data):
    """Refresh <split>/summary.csv and splits.json from the meta.json files (picks up reruns)."""
    import csv
    keys = ["run", "status", "shape", "aspect", "angle_deg", "Re", "St", "period_steps", "saturation_step",
            "steps_run", "n_snapshots", "amp_drift_over_kept_window", "boundary", "collision", "wall_time_s"]
    manifest = {}
    for split_dir in sorted(glob.glob(os.path.join(data, "*", ""))):
        split = os.path.basename(os.path.normpath(split_dir))
        metas = sorted(glob.glob(os.path.join(split_dir, "*", "meta.json")))
        if not metas:
            continue
        rows = []
        for m in metas:
            d = json.load(open(m)); d["run"] = os.path.basename(os.path.dirname(m)); rows.append(d)
        with open(os.path.join(split_dir, "summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
        manifest[split] = [r["run"] for r in rows if r["status"] == "ok"]
        print(f"{split:5s}: {len(manifest[split])}/{len(rows)} runs ok")
    json.dump(manifest, open(os.path.join(data, "splits.json"), "w"), indent=2)
    print(f"summaries and {os.path.join(data, 'splits.json')} refreshed\n")


def main():
    data = sys.argv[1] if len(sys.argv) > 1 else "data"
    rebuild_index(data)
    rows = []
    for m in sorted(glob.glob(os.path.join(data, "*", "*", "meta.json"))):
        meta = json.load(open(m))
        if meta["status"] == "ok":
            continue
        run_dir = os.path.dirname(m)
        split = os.path.basename(os.path.dirname(run_dir))
        v = np.load(os.path.join(run_dir, "probe_v.npy")).astype(float)
        U = meta["U0"]
        start = max(meta["kick_steps"] + 2000, len(v) - 40000)    # last ~40k steps, after the kick
        periods, amps = cycles(v[start:])
        name = f"{split}/{os.path.basename(run_dir)}"
        if amps is None or len(amps) < 4:
            rows.append((name, meta["status"], float("nan"), float("nan"), "too few cycles to judge: look at diagnostics.png", None))
            continue
        T = float(np.median(periods))
        k = np.arange(len(amps))
        slope = np.polyfit(k, np.log(amps), 1)[0]
        g = math.exp(slope)                                       # amplitude factor per period
        a_now = amps[-1] / U
        tol = None
        if a_now >= 0.2 and 0.98 < g < 1.02:
            # strong shedding whose amplitude still creeps up or down by < 2% per period:
            # it is shedding, just settling slowly (e.g. after an overshoot)
            need = int(math.ceil((len(v) + 30 * T) / 10000) * 10000)
            tol = 0.05
            verdict = "NEAR-SATURATED: shedding, settling slowly; rerun with --tol 0.05"
        elif g > 1.005:
            # periods to reach ~0.3 U at the probe, then ~10 periods to settle and 10 to keep
            n_grow = max(0.0, math.log(0.3 / a_now) / slope) if a_now < 0.3 else 0.0
            need = int(len(v) + (n_grow + 25) * T)
            need = int(math.ceil(need / 10000) * 10000)
            verdict = "GROWING: rerun with more steps"
        elif g < 0.995:
            need, verdict = None, "DECAYING: steady flow at this Re (no shedding)"
        else:
            need, verdict = None, "FLAT at low amplitude: look at diagnostics.png"
        rows.append((name, meta["status"], a_now, g, verdict, (meta, need, tol)))

    if not rows:
        print("all runs ok")
        return
    print(f"{'run':40s} {'status':14s} {'amp/U':>8s} {'growth/period':>14s}  verdict")
    for name, status, a, g, verdict, _ in rows:
        print(f"{name:40s} {status:14s} {a:8.4f} {g:14.4f}  {verdict}")

    print("\nRerun commands for runs that shed:")
    for name, _, _, _, verdict, extra in rows:
        if extra is None or extra[1] is None:
            continue
        meta, need, tol = extra
        split = name.split("/")[0]
        shape = f"--shape {meta['shape']}"
        if meta["shape"] == "ellipse":
            shape += f" --aspect {meta['aspect']:g}"
        if meta["angle_deg"]:
            shape += f" --angle {meta['angle_deg']:g}"
        tol_flag = f" --tol {tol:g}" if tol else ""
        print(f"python3 pilot_lbm.py {shape} --re {meta['Re']:g} --max-steps {need}{tol_flag} "
              f"--save-snapshots --out {os.path.join(data, split)} &")
    print("wait")


if __name__ == "__main__":
    main()