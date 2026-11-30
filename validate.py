#!/usr/bin/env python3
"""
Model selection on the synthetic VALIDATION paths (val_00..15, synth_paths.py, seed 777): never part of
any training data, and the test drives and extra paths 01, 03 are never used for a choice.

Why: closed-loop stability of an imitation network changes from round to round, and the training
paths cannot show it (every round tracks them equally well: they were trained on). Example: fold 02,
round 4, path 01: a growing oscillation after a headland U-turn (0.67 m), round 3 0.03 m. Unseen
geometry can show it, so candidates are compared on unseen synthetic paths.

Rule (fixed 2026-11-30, before any run of this script; see PLAN.md):
  every candidate network drives all 16 validation paths with the safety filter (the deployed system);
  plant on a validation path = calibration of one of the fold's training drives (alternating)
  admissible  all 16 completed, 0 % corridor violations
  score       mean over the 16 paths of max |e_y| (m)          -> smaller is better
  tie         within 0.005 m of the best: the earlier candidate (fewer rounds / less change)
  none admissible -> the candidate with the most completed paths, then the score
The network alone is evaluated too and reported, not used for the choice.

    UGV_TEACHER=tuned UGV_AUG=1 python validate.py     # choose among the filter-DAgger rounds 1-4
Outputs: results/validation_tuned_aug/rounds.csv (per candidate x path), summary.csv, chosen.json
"""
import os
os.environ.setdefault("UGV_TEACHER", "tuned")

import argparse
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

import dagger_filter as dfm
import imitation as im
import policy
import safety_filter as sfm
import sim
import teacher

TIE_M = 0.005
OUT = teacher.tag("results/validation")


def run_one(pol, path, test, cal, with_filter):
    P = sim.Path(path)
    if with_filter:
        filt = dfm.make_filter(test, cal)
        ctrl = sfm.SafeController(pol, filt)
    else:
        filt, ctrl = None, pol
    ctrl.reset()
    log = sim.run(P, im.plant(path, cal, test), ctrl, abort_ey=im.ABORT_EY)
    aborted = bool(log.get("aborted", pd.Series(False)).fillna(False).any())
    res = dict(path=path, controller="network+filter" if with_filter else "network",
               completed=bool(log.s.iloc[-1] >= P.length - 0.5) and not aborted,
               max_ey=round(float(log.e_y.abs().max()), 4),
               rms_ey=round(float(np.sqrt((log.e_y ** 2).mean())), 4),
               corridor_violation_pct=round(100 * float((log.e_y.abs() > log.d).mean()), 3),
               time_s=round(float(log.t.iloc[-1]), 1))
    if filt is not None:
        res["filter_modified_pct"] = filt.summary()["filter_modified_pct"]
    return res


def score(rows):
    """Apply the rule to one candidate's network+filter rows. Returns (admissible, n_completed, score)."""
    r = [x for x in rows if x["controller"] == "network+filter"]
    n_ok = sum(x["completed"] for x in r)
    adm = n_ok == len(r) and all(x["corridor_violation_pct"] == 0 for x in r)
    return adm, n_ok, float(np.mean([x["max_ey"] for x in r]))


def choose(summary):
    """summary: DataFrame with candidate, admissible, n_completed, score (one fold). Returns the candidate."""
    adm = summary[summary.admissible]
    if len(adm):
        best = adm.score.min()
        return adm[adm.score <= best + TIE_M].sort_values("candidate").candidate.iloc[0]
    return summary.sort_values(["n_completed", "score"], ascending=[False, True]).candidate.iloc[0]


def _job(a):
    test, cand, model_path, path, with_filter = a
    cal = sim.calibration_table()
    res = run_one(policy.Policy.load(model_path), path, test, cal, with_filter)
    res.update(fold=im.fold_name(test), candidate=cand)
    return res


def evaluate_candidates(cands, workers):
    """cands: list of (test, candidate label, model path). Every validation path, with and without filter."""
    jobs = [(t, c, m, p, wf) for t, c, m in cands for p in im.VAL for wf in (True, False)]
    with Pool(workers) as pool:
        return pool.map(_job, jobs, chunksize=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()
    if teacher.NAME != "tuned" or not teacher.AUG:
        raise SystemExit("run with UGV_TEACHER=tuned UGV_AUG=1 (the final pipeline)")
    os.makedirs(OUT, exist_ok=True)
    cands = [(t, r, os.path.join(im.MODELS, f"dagger_filter_{im.fold_name(t)}_r{r}.json"))
             for t in sim.CALIB_DRIVES for r in range(1, dfm.ROUNDS + 2)]
    print(f"{len(cands)} candidates x {len(im.VAL)} validation paths x 2 controllers", flush=True)
    rows = evaluate_candidates(cands, args.workers)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "rounds.csv"), index=False)

    summ, chosen = [], {}
    for (fold, cand), g in df.groupby(["fold", "candidate"]):
        adm, n_ok, sc = score(g.to_dict("records"))
        nn = g[g.controller == "network"]
        summ.append(dict(fold=fold, candidate=cand, admissible=adm, n_completed=n_ok, score=round(sc, 4),
                         worst_max_ey=g[g.controller == "network+filter"].max_ey.max(),
                         paths_over_0p1=int((g[g.controller == "network+filter"].max_ey > 0.1).sum()),
                         nn_completed=int(nn.completed.sum()), nn_mean_max_ey=round(float(nn.max_ey.mean()), 4),
                         nn_paths_over_0p1=int((nn.max_ey > 0.1).sum())))
    summ = pd.DataFrame(summ)
    for fold, g in summ.groupby("fold"):
        chosen[fold] = int(choose(g))
    summ["chosen"] = summ.apply(lambda r: chosen[r.fold] == r.candidate, axis=1)
    summ.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    json.dump(dict(chosen_round=chosen, rule="mean max|e_y| (network+filter) over 16 validation paths; "
                   "admissible = all completed, 0 corridor; tie 0.005 m -> earlier"),
              open(os.path.join(OUT, "chosen.json"), "w"), indent=2)
    print(summ.to_string(index=False))
    print("\nchosen round per fold:", chosen)


if __name__ == "__main__":
    main()
