"""Diagnostic: why does 'Filter-DAgger, real paths' (Table 1) stall on fold 04 while 'DAgger' completes?

Table 1's DAgger row was trained WITH the synthetic paths (models_tuned_aug); the 'Filter-DAgger, real
paths' row WITHOUT them (models_tuned). This script separates the two factors on fold 04 using only
models that already exist (no training):

    A  DAgger round 5,        no synthetic paths   (models_tuned)
    B  DAgger round 5,        synthetic paths      (models_tuned_aug)   = Table 1 'DAgger'
    C  filter-DAgger round 4, no synthetic paths   (models_tuned)       = Table 1 'Filter-DAgger, real paths'
    D  filter-DAgger round 4, synthetic paths      (models_tuned_aug)   = Table 1 '+ synthetic paths'

each run without and with the safety filter, on test drive 04 and extra paths 01, 03. Same plant,
time limit, abort rule and metrics as final_eval.py.

Run:   UGV_TEACHER=tuned UGV_AUG=1 PYTHONPATH=. python diag_fold04.py --workers 6
Smoke: UGV_TEACHER=tuned UGV_AUG=1 PYTHONPATH=. python diag_fold04.py --smoke
Output: results/diag_fold04/runs.csv and summary.md
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import final_eval as fe
import imitation as im
import safety_filter as sfm
import dagger_filter as dfm
import sim

TEST = "04_13D_Jackal"
DRIVES = [TEST] + list(im.EXTRA)
MODELS = {"A": (fe.MODELS_NOAUG, "dagger_{fold}_r5.json", "DAgger, no synthetic"),
          "B": (fe.MODELS_AUG, "dagger_{fold}_r5.json", "DAgger, synthetic (Table 1 'DAgger')"),
          "C": (fe.MODELS_NOAUG, "dagger_filter_{fold}_r4.json", "Filter-DAgger, no synthetic (Table 1 'real paths')"),
          "D": (fe.MODELS_AUG, "dagger_filter_{fold}_r4.json", "Filter-DAgger, synthetic (Table 1 '+ synthetic')")}
OUT = os.path.join("results", "diag_fold04")


def job(a):
    key, filtered, drive, smoke = a
    cal = sim.calibration_table()
    folder, name, _ = MODELS[key]
    net = fe.load(folder, name.format(fold=im.fold_name(TEST)))
    ctrl = sfm.SafeController(net, dfm.make_filter(TEST, cal)) if filtered else net
    tc = fe.Timed(ctrl)
    tc.reset()
    P = sim.Path(drive)
    log = sim.run(P, im.plant(drive, cal), tc, abort_ey=im.ABORT_EY, t_max=40.0 if smoke else None)
    i = int(log.e_y.abs().idxmax())
    return dict(model=key, filter=filtered, drive=drive, **fe.metrics(log, P, full=not smoke),
                s_end=round(float(log.s.iloc[-1]), 1), s_at_max_ey=round(float(log.s[i]), 1),
                **fe.timing(tc), **fe.filter_stats(ctrl))


def summary(df):
    lines = ["# Fold 04 diagnostic: synthetic paths vs output type vs filter", "",
             "| Model | Filter | Path | Completed | Aborted | Progress % | Max abs e_y (m) | at s (m) | "
             "Max excess (m) | Filter changed % |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.sort_values(["model", "filter", "drive"]).iterrows():
        mod = r.get("filter_modified_pct", np.nan)
        lines.append(f"| {r.model} {MODELS[r.model][2]} | {'yes' if r['filter'] else 'no'} | {r.drive[:2]} | "
                     f"{r.completed} | {r.aborted} | {r.progress_pct} | {r.max_ey:.3f} | {r.s_at_max_ey} | "
                     f"{r.max_excess_m:.3f} | {'' if pd.isna(mod) else mod} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    for folder, name, _ in MODELS.values():
        path = os.path.join(folder, name.format(fold=im.fold_name(TEST)))
        assert os.path.exists(path), f"missing model {path}"
    jobs = [(k, f, d, args.smoke) for k in MODELS for f in (False, True) for d in DRIVES]
    if args.smoke:
        jobs = jobs[:2]
    rows = []
    with Pool(args.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(job, jobs), 1):
            rows.append(r)
            print(f"[{n}/{len(jobs)}] {r['model']} filter={r['filter']} {r['drive'][:2]}: completed={r['completed']} "
                  f"aborted={r['aborted']} progress={r['progress_pct']}% max|e_y|={r['max_ey']:.3f} m", flush=True)
    df = pd.DataFrame(rows)
    if not args.smoke:
        os.makedirs(OUT, exist_ok=True)
        df.to_csv(os.path.join(OUT, "runs.csv"), index=False)
        with open(os.path.join(OUT, "summary.md"), "w") as f:
            f.write(summary(df))
        print(summary(df))
