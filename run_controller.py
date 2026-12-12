#!/usr/bin/env python3
"""
Run the final controller (network + predictive safety filter) locally and compare with the report.

Everything comes from files in this repository: the reference paths (data/), the calibration,
the trained networks (models_tuned_aug/) and the chosen candidates (results/). No internet,
no online AI service.

    python run_controller.py                         # fold 05, its held-out test drive (~1-2 min)
    python run_controller.py --fold 02 --drive 01    # fold 02 on extra path 01
    python run_controller.py --all                   # all 9 held-out runs (~15-25 min)
    python run_controller.py --method mpc_tuned      # the teacher MPC instead (needs CasADi/IPOPT)
    python run_controller.py --method final_nn       # the final network without the filter

--fold   02 | 04 | 05        (the held-out test drive of that fold)
--drive  test | 01 | 03      (test = the fold's own held-out drive; 01, 03 = extra paths)

For each run it prints completion, max and RMS lateral error, corridor and rate violations,
the controller time, and the same numbers from results/final/main.csv (the report's Table I).
"""
import os
os.environ.setdefault("UGV_TEACHER", "tuned")
os.environ.setdefault("UGV_AUG", "1")

import argparse
import time

import pandas as pd

import final_eval as fe

DRIVES = {"02": "02_13B_Jackal", "04": "04_13D_Jackal", "05": "05_13D_Jackal"}
EXTRA = {"01": "01_13B_Jackal", "03": "03_13B_Jackal"}
COLS = ["completed", "max_ey", "row_rms_ey", "turn_rms_ey", "corridor_violation_pct", "max_excess_m",
        "rate_violation_pct", "ms_median"]


def one(fold, drive, method, ref):
    test = DRIVES[fold]
    d = test if drive == "test" else EXTRA[drive]
    t0 = time.time()
    r = fe.job_main((test, d, method, False))
    print(f"\nfold {fold}, drive {d[:2]} ({r['role']}), method {method}   [{time.time() - t0:.0f} s]")
    print(f"  completed             {r['completed']}")
    print(f"  max |e_y|             {100 * r['max_ey']:.1f} cm")
    print(f"  RMS row / turn        {1000 * r['row_rms_ey']:.1f} / {1000 * r['turn_rms_ey']:.1f} mm")
    print(f"  corridor violation    {r['corridor_violation_pct']} % of steps (max {100 * r['max_excess_m']:.1f} cm beyond)")
    print(f"  rate violation        {r['rate_violation_pct']} % of steps")
    print(f"  controller time       {r['ms_median']:.3f} ms median, {r['ms_p99']:.2f} ms p99")
    if "filter_active_pct" in r:
        print(f"  filter QP active      {r['filter_active_pct']} % of steps, command changed on {r['filter_modified_pct']} %")
    row = ref[(ref.fold == r["fold"]) & (ref.drive == d) & (ref.method == method)]
    if len(row):
        x = row.iloc[0]
        same = all(abs(float(x[c]) - float(r[c])) < 1e-3 for c in COLS if c not in ("ms_median", "completed")) \
            and bool(x["completed"]) == bool(r["completed"])
        print(f"  report (main.csv)     completed {bool(x['completed'])}, max |e_y| {100 * x['max_ey']:.1f} cm, "
              f"RMS {1000 * x['row_rms_ey']:.1f} / {1000 * x['turn_rms_ey']:.1f} mm, "
              f"corridor {x['corridor_violation_pct']} %, {x['ms_median']:.3f} ms")
        print("  -> tracking results identical to the report" if same else
              "  -> tracking results differ from the report (timing always differs by machine)")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", choices=list(DRIVES), default="05")
    ap.add_argument("--drive", choices=["test"] + list(EXTRA), default="test")
    ap.add_argument("--method", default="final", choices=fe.METHODS)
    ap.add_argument("--all", action="store_true", help="all 9 held-out runs of the method")
    a = ap.parse_args()
    fe.OUT_DIR = "/tmp/run_controller"              # job_main may write a log here; results/ is never touched
    os.makedirs(fe.OUT_DIR, exist_ok=True)
    ref = pd.read_csv("results/final/main.csv")
    runs = [(f, d) for f in DRIVES for d in ["test"] + list(EXTRA)] if a.all else [(a.fold, a.drive)]
    rows = [one(f, d, a.method, ref) for f, d in runs]
    if a.all:
        df = pd.DataFrame(rows)
        print(f"\nall runs, {a.method}: completed {int(df.completed.sum())}/{len(df)}, "
              f"worst max |e_y| {100 * df.max_ey.max():.1f} cm, "
              f"mean RMS row/turn {1000 * df.row_rms_ey.mean():.1f}/{1000 * df.turn_rms_ey.mean():.1f} mm, "
              f"corridor violations {df.corridor_violation_pct.max()} %")


if __name__ == "__main__":
    main()
