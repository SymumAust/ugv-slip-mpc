"""Re-simulate the trajectories shown in the comparison video (deterministic; same code path as final_eval.py).

Run:  PYTHONPATH=. UGV_TEACHER=tuned UGV_AUG=1 python viz/simulate_scenes.py
Writes viz/data/<scene>_<method>.csv.gz
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import final_eval as fe  # noqa: E402
import imitation as im  # noqa: E402
import sim  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# (scene, test drive of the fold, path driven, methods)
FULL = [("f02p01", "02_13B_Jackal", "01_13B_Jackal", ["mpc_tuned", "dfilt_last", "final"]),
        ("f05p01", "05_13D_Jackal", "01_13B_Jackal", ["mpc_tuned", "dagger_posthoc", "final"])]
ADV = [("adv05", "05_13D_Jackal", ["adversarial", "adversarial+filter"])]


def job_full(a):
    scene, test, path, key = a
    cal, ch = sim.calibration_table(), fe.chosen()
    c = fe.make(key, test, cal, ch)
    if hasattr(c, "reset"):
        c.reset()
    log = sim.run(sim.Path(path), im.plant(path, cal), c, t_max=2000)
    log.to_csv(os.path.join(OUT, f"{scene}_{key}.csv.gz"), index=False)
    return scene, key, float(log.e_y.abs().max())


def job_adv(a):
    """Same set-up as final_eval.job_failure('adversarial')."""
    scene, test, key = a
    cal, ch = sim.calibration_table(), fe.chosen()
    P = sim.Path(test)
    s0 = P.s[np.flatnonzero(P.is_row)[150]]
    X0 = P.offset_pose(s0, 0.0); X0[3] = 1.0
    tc = fe.Timed(fe.make(key, test, cal, ch))
    tc.reset(); tc.set_u_prev([1.0, 0.0])
    log = sim.run(P, im.plant(test, cal), tc, X0=X0, s_init=s0, t_max=10.0, stop_at_end=False)
    log.to_csv(os.path.join(OUT, f"{scene}_{key}.csv.gz"), index=False)
    return scene, key, float(log.e_y.abs().max())


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(s, t, p, k) for s, t, p, ks in FULL for k in ks]
    with Pool(min(8, os.cpu_count() or 2)) as pool:
        res = pool.map(job_adv, [(s, t, k) for s, t, ks in ADV for k in ks]) + pool.map(job_full, jobs)
    for r in res:
        print(f"{r[0]:8s} {r[1]:20s} max|e_y| = {r[2]:.4f} m")
