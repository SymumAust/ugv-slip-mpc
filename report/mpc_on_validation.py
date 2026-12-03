#!/usr/bin/env python3
"""Reference for the limitation statement: the tuned MPC (each fold's teacher) on the 16 synthetic
validation paths, same plants as validate.py. Writes results/final/mpc_validation.csv.
Run from the repository root: PYTHONPATH=. UGV_TEACHER=tuned UGV_AUG=1 python report/mpc_on_validation.py"""
import os
os.environ.setdefault("UGV_TEACHER", "tuned"); os.environ.setdefault("UGV_AUG", "1")
from multiprocessing import Pool
import pandas as pd
import imitation as im, sim, teacher


def job(a):
    t, v = a
    cal = sim.calibration_table()
    e = teacher.expert(im.controller_model(t, cal), im.fold_name(t), im.TAU)
    P = sim.Path(v)
    log = sim.run(P, im.plant(v, cal, t), e, abort_ey=im.ABORT_EY)
    return dict(fold=im.fold_name(t), path=v, completed=bool(log.s.iloc[-1] >= P.length - 0.5),
                max_ey=round(float(log.e_y.abs().max()), 4),
                corridor_violation_pct=round(100 * float((log.e_y.abs() > log.d).mean()), 3))


if __name__ == "__main__":
    with Pool(4) as p:
        df = pd.DataFrame(p.map(job, [(t, v) for t in sim.CALIB_DRIVES for v in im.VAL]))
    df.to_csv("results/final/mpc_validation.csv", index=False)
    print(df.groupby("fold").agg(done=("completed", "sum"), worst=("max_ey", "max"), mean=("max_ey", "mean")))
