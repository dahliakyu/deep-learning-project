#!/usr/bin/env bash
# Generate the full dataset of Table 1 in the proposal and split it into train / val / test.
#
#   train : circle + ellipses a/b in {0.5, 0.75, 1.5, 2}            x Re   (25 runs)
#   val   : ellipse a/b = 1.25                                       x Re   ( 5 runs)
#   test  : square                                                   x Re   ( 5 runs)
#           ellipse a/b = ROT_ASPECT rotated 15, 30, 45, 60, 90 deg  x Re   (25 runs)
#           ellipse a/b = 2 rotated 45, 90 deg                       x Re   (10 runs)
#     90 deg of a/b = 1.5 equals an unrotated a/b ~ 0.67 (between training shapes): control case
#     90 deg of a/b = 2 equals the a/b = 0.5 training shape: sanity check
#   Re in {60, 80, 100, 120, 150}
#
# Usage (from the folder that holds pilot_lbm.py):
#   bash run_all.sh                          # all splits, all CPU cores but one
#   JOBS=4 bash run_all.sh                   # number of runs at the same time
#   SPLITS="val test" bash run_all.sh        # only some splits
#   ROT_ASPECT=2 bash run_all.sh             # aspect ratio of the rotated test ellipses (default 1.5)
#   bash run_all.sh --snap-every 100         # extra flags are passed on to pilot_lbm.py
#
# Output: data/<split>/<run>/{data.npz, meta.json, probe_v.npy, diagnostics.png},
#         data/<split>/summary.csv, data/splits.json (which run is in which split).
set -euo pipefail

DATA=${DATA:-data}
JOBS=${JOBS:-$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))}
SPLITS=${SPLITS:-"train val test"}
ROT_ASPECT=${ROT_ASPECT:-1.5}
RES=(60 80 100 120 150)
EXTRA="$*"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one core per run

shapes_for() {   # one line per body: "<pilot_lbm.py shape flags>"
  case $1 in
    train) printf '%s\n' "--shape circle" "--shape ellipse --aspect 0.5" "--shape ellipse --aspect 0.75" \
                         "--shape ellipse --aspect 1.5" "--shape ellipse --aspect 2" ;;
    val)   printf '%s\n' "--shape ellipse --aspect 1.25" ;;
    test)  printf '%s\n' "--shape square"
           for a in 15 30 45 60 90; do echo "--shape ellipse --aspect $ROT_ASPECT --angle $a"; done
           for a in 45 90; do echo "--shape ellipse --aspect 2 --angle $a"; done ;;
    *) echo "unknown split $1" >&2; exit 1 ;;
  esac
}

JOBFILE=$(mktemp)
# Re 60 runs take longest, so they go first to keep all cores busy until the end
for re in "${RES[@]}"; do
  for split in $SPLITS; do
    mkdir -p "$DATA/$split/logs"
    while read -r shape; do
      name=$(echo "$shape" | sed -e 's/--shape //' -e 's/ --aspect /_ar/' -e 's/ --angle /_rot/')_Re${re}
      echo "python3 pilot_lbm.py $shape --re $re --save-snapshots --out $DATA/$split $EXTRA" \
           "> $DATA/$split/logs/$name.log 2>&1; echo \"[\$(date +%H:%M)] finished $split/$name\"" >> "$JOBFILE"
    done < <(shapes_for "$split")
  done
done

echo "Running $(wc -l < "$JOBFILE") runs ($SPLITS), $JOBS at a time. Logs: $DATA/<split>/logs/"
start=$(date +%s)
xargs -d '\n' -P "$JOBS" -I{} bash -c '{}' < "$JOBFILE" || true
rm -f "$JOBFILE"
echo "Finished in $(( ($(date +%s) - start) / 60 )) min"

# Per-split summary tables and a split manifest, built from the per-run meta.json files
python3 - "$DATA" $SPLITS <<'EOF'
import csv, glob, json, os, sys
data, splits = sys.argv[1], sys.argv[2:]
keys = ["run", "status", "shape", "aspect", "angle_deg", "Re", "St", "period_steps", "saturation_step",
        "steps_run", "n_snapshots", "amp_drift_over_kept_window", "boundary", "collision", "wall_time_s"]
manifest_path = os.path.join(data, "splits.json")
manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
bad = []
for split in splits:
    rows = []
    for m in sorted(glob.glob(os.path.join(data, split, "*", "meta.json"))):
        d = json.load(open(m)); d["run"] = os.path.basename(os.path.dirname(m)); rows.append(d)
    with open(os.path.join(data, split, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    ok = [r["run"] for r in rows if r["status"] == "ok"]
    manifest[split] = ok
    bad += [(split, r) for r in rows if r["status"] != "ok"]
    print(f"{split:5s}: {len(ok)}/{len(rows)} runs ok -> {data}/{split}/summary.csv")
json.dump(manifest, open(manifest_path, "w"), indent=2)
print(f"split manifest -> {manifest_path}")
for split, r in bad:
    print(f"  NOT OK: {split}/{r['run']} ({r['status']}): rerun it, e.g. with --kick-amp 0.2 --max-steps 120000")
EOF