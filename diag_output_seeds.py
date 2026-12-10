"""Diagnostic 2 (fold 04): does the change-of-command output by itself break the tight U-turns of
extra paths 01/03 when the training data has no synthetic paths? Seeds rule out training luck.

Same data as filter-DAgger round 0/1 of fold 04 (BC + DAgger rounds 1-5), no filter data, no new labels:
    output  in {command, change (delta)}
    data    in {real drives only (data/*_tuned), + synthetic paths (data/*_tuned_aug)}
    seed    in 0..4
-> 20 networks, each run ALONE (no filter) on test drive 04 and extra paths 01, 03 (same plant, abort
rule and metrics as final_eval.py). Nothing in the repo's models/ is changed.

Run:   UGV_TEACHER=tuned UGV_AUG=1 PYTHONPATH=. python diag_output_seeds.py --workers 6
Smoke: UGV_TEACHER=tuned UGV_AUG=1 PYTHONPATH=. python diag_output_seeds.py --smoke
Output: results/diag_output_seeds/runs.csv, summary.md, models/*.json
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import final_eval as fe
import imitation as im
import policy
import sim

TEST = "04_13D_Jackal"
FOLD = im.fold_name(TEST)
DRIVES = [TEST] + list(im.EXTRA)
SEEDS = range(5)
OUT = os.path.join("results", "diag_output_seeds")
DAGGER_ROUNDS = 5


def training_data(aug):
    """BC data + DAgger rounds 1-5 of fold 04, exactly as filter-DAgger round 1 used them."""
    sfx = "_tuned_aug" if aug else "_tuned"
    paths = im.train_drives(TEST) + (list(im.SYNTH) if aug else [])
    F, U = [], []
    for d in paths:
        z = np.load(os.path.join(f"data/imitation{sfx}", FOLD, f"mpc_{d}.npz"))
        F.append(z["F"]); U.append(z["U"])
    for r in range(1, DAGGER_ROUNDS + 1):
        for d in paths:
            z = np.load(os.path.join(f"data/dagger{sfx}", FOLD, f"r{r}_{d}.npz"))
            F.append(z["F"]); U.append(z["U"])
    return np.vstack(F), np.vstack(U)


def train(a):
    aug, delta, seed, smoke = a
    F, U = training_data(aug)
    pol = policy.Policy.fit(F, U, seed=seed, delta=delta, max_iter=5 if smoke else 400)
    name = f"{'aug' if aug else 'real'}_{'delta' if delta else 'command'}_s{seed}.json"
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    path = os.path.join(OUT, "models", name)
    pol.save(path)
    return dict(aug=aug, delta=delta, seed=seed, model=path, n_train=len(F), **pol.train_info)


def evaluate(a):
    info, drive, smoke = a
    cal = sim.calibration_table()
    tc = fe.Timed(policy.Policy.load(info["model"]))
    tc.reset()
    P = sim.Path(drive)
    log = sim.run(P, im.plant(drive, cal), tc, abort_ey=im.ABORT_EY, t_max=40.0 if smoke else None)
    return dict(data="synthetic" if info["aug"] else "real only", output="change" if info["delta"] else "command",
                seed=info["seed"], drive=drive, n_train=info["n_train"], best_val_r2=round(info["best_val_r2"], 4),
                **fe.metrics(log, P, full=not smoke), s_end=round(float(log.s.iloc[-1]), 1))


def summary(df):
    ex = df[df.drive != TEST]
    lines = ["# Fold 04, network alone: output form x synthetic paths, 5 seeds", "",
             "Pass = completed path 01 AND path 03 (no abort).", "",
             "| Data | Output | Seeds passing both extra paths | Aborted runs (of 10) | Median max abs e_y on 01 / 03 (m) |",
             "|---|---|---|---|---|"]
    for (data, out), g in ex.groupby(["data", "output"]):
        ok = g.groupby("seed").completed.all()
        m1 = g[g.drive == "01_13B_Jackal"].max_ey.median(); m3 = g[g.drive == "03_13B_Jackal"].max_ey.median()
        lines.append(f"| {data} | {out} | {int(ok.sum())}/{len(ok)} | {int(g.aborted.sum())} | {m1:.3f} / {m3:.3f} |")
    lines += ["", "Test drive 04 completed: "
              + ", ".join(f"{d}/{o}: {int(g.completed.sum())}/{len(g)}"
                          for (d, o), g in df[df.drive == TEST].groupby(["data", "output"])), "",
              "| Data | Output | Seed | Path | Completed | Aborted | Progress % | Max abs e_y (m) |", "|---|---|---|---|---|---|---|---|"]
    for _, r in df.sort_values(["data", "output", "seed", "drive"]).iterrows():
        lines.append(f"| {r.data} | {r.output} | {r.seed} | {r.drive[:2]} | {r.completed} | {r.aborted} | "
                     f"{r.progress_pct} | {r.max_ey:.3f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    combos = [(aug, delta, s, args.smoke) for aug in (False, True) for delta in (False, True) for s in SEEDS]
    if args.smoke:
        combos = [(False, False, 0, True), (False, True, 0, True)]
    with Pool(args.workers) as pool:
        nets = pool.map(train, combos)
        print(f"trained {len(nets)} networks", flush=True)
        jobs = [(n, d, args.smoke) for n in nets for d in DRIVES]
        rows = []
        for k, r in enumerate(pool.imap_unordered(evaluate, jobs), 1):
            rows.append(r)
            print(f"[{k}/{len(jobs)}] {r['data']:9s} {r['output']:7s} seed {r['seed']} {r['drive'][:2]}: "
                  f"completed={r['completed']} aborted={r['aborted']} max|e_y|={r['max_ey']:.3f} m", flush=True)
    df = pd.DataFrame(rows)
    if not args.smoke:
        df.to_csv(os.path.join(OUT, "runs.csv"), index=False)
        with open(os.path.join(OUT, "summary.md"), "w") as f:
            f.write(summary(df))
        print(summary(df))
