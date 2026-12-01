#!/usr/bin/env python3
"""
Step 7c: final evaluation. Every controller is run again with the same code, plants, paths and metrics
(after all fixes: arc-length paths, exact rate projection in the filter), and timed the same way
(wall time of the whole controller call, network + filter included).

Final method (declared 2026-12-02, PLAN.md): the RL fine-tuned network with 48 synthetic paths,
candidate chosen per fold on the validation paths (results/rl_tuned_aug_s48/selection.csv), with the
safety filter. Tuning stops here.

Part main     3 folds x (test drive, extra paths 01, 03) x every method:
                pure_pursuit, mpc_current (hand-set weights), mpc_tuned (step 7a teacher),
                bc, dagger (round 5), dagger_posthoc (round 5 + filter afterwards),
                dfilt_noaug (filter-DAgger round 4 without synthetic paths, + filter),
                dfilt_last (with synthetic paths, round 4, + filter), dfilt_val (validation-chosen round, + filter),
                rl12 (first RL run, + filter), final_nn (final network alone), final (final network + filter)
Part robust   test drives, plant changed while every controller keeps its fold's model:
                a x 0.9 / 1.1, b x 0.9 / 1.1, tau 0.15 / 0.30 s, measurement noise (position 2 cm,
                heading 0.01 rad, speeds 0.02, std); controllers mpc_tuned, final_nn, final
Part failure  (1) edge starts on the first row of each test drive: 0.8 m / 0.15 rad outwards
                  (recoverable) and 0.9 m / 0.25 rad (not recoverable within the corridor);
              (2) an adversarial proposer that always commands (1.6, 1.0) rad/s, with and without filter;
              mpc_tuned, final_nn, final (and the adversarial proposer)

    UGV_TEACHER=tuned UGV_AUG=1 python final_eval.py              # all parts (~1 h)
    UGV_TEACHER=tuned UGV_AUG=1 python final_eval.py --part main  # or robust / failure
    ... --smoke                                                   # tiny version in /tmp
Outputs: results/final/{main,robust,failure,timing}.csv, main_table.md, figures *.png, logs/*.csv.gz
"""
import os
os.environ.setdefault("UGV_TEACHER", "tuned")
os.environ.setdefault("UGV_AUG", "1")

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import dagger_filter as dfm
import imitation as im
import mpc
import policy
import safety_filter as sfm
import sim
import teacher

OUT = "results/final"
MODELS_AUG = "models_tuned_aug"
MODELS_NOAUG = "models_tuned"
METHODS = ["pure_pursuit", "mpc_current", "mpc_tuned", "bc", "dagger", "dagger_posthoc", "dfilt_noaug",
           "dfilt_last", "dfilt_val", "rl12", "final_nn", "final"]
LABELS = dict(pure_pursuit="Pure pursuit", mpc_current="MPC (hand-set)", mpc_tuned="MPC (tuned) = teacher",
              bc="BC", dagger="DAgger", dagger_posthoc="DAgger + filter (post hoc)",
              dfilt_noaug="Filter-DAgger, no synthetic paths", dfilt_last="Filter-DAgger, last round",
              dfilt_val="Filter-DAgger, validation-chosen round", rl12="+ RL (12 synthetic paths)",
              final_nn="Final network alone", final="Final: network + filter")
ROBUST = [("nominal", {}), ("a x0.9", dict(a=0.9)), ("a x1.1", dict(a=1.1)), ("b x0.9", dict(b=0.9)),
          ("b x1.1", dict(b=1.1)), ("tau 0.15", dict(tau=0.15)), ("tau 0.30", dict(tau=0.30)),
          ("noise", dict(noise=True))]
NOISE_STD = np.array([0.02, 0.02, 0.01, 0.02, 0.02])     # x, y (m), psi (rad), v (m/s), w (rad/s)
ROBUST_CTRL = ["mpc_tuned", "final_nn", "final"]
EDGE = [("edge 0.8 m / 0.15 rad", 0.8, 0.15), ("edge 0.9 m / 0.25 rad", 0.9, 0.25)]
FAIL_CTRL = ["mpc_tuned", "final_nn", "final", "adversarial", "adversarial+filter"]


# -------------------------------------------------------------------------------- choices made earlier
def chosen():
    val = json.load(open(os.path.join(teacher.tag("results/validation"), "chosen.json")))["chosen_round"]
    out = {}
    for name, d in (("rl12", "results/rl_tuned_aug"), ("rl48", "results/rl_tuned_aug_s48")):
        s = pd.read_csv(os.path.join(d, "selection.csv"))
        out[name] = {r.fold: int(r.candidate) for r in s[s.chosen].itertuples()}
    out["val"] = val
    return out


# -------------------------------------------------------------------------------- controllers
class Timed:
    """Wall time of every controller call; optional measurement noise (the controller sees a noisy pose)."""

    def __init__(self, inner, noise_rng=None):
        self.inner, self.rng, self.times = inner, noise_rng, []

    def reset(self):
        if hasattr(self.inner, "reset"):
            self.inner.reset()
        self.times = []

    def set_u_prev(self, u):
        for obj in (self.inner, getattr(self.inner, "proposer", None)):
            if obj is not None and hasattr(obj, "u_prev"):
                obj.u_prev = np.array(u, float)

    def __call__(self, P, X, info):
        if self.rng is not None:
            Xn = X + self.rng.normal(0.0, NOISE_STD)
            info = P.frame(Xn, info["s"])
            X = Xn
        t0 = time.perf_counter()
        u = self.inner(P, X, info)
        self.times.append(time.perf_counter() - t0)
        return u


def load(models, name):
    return policy.Policy.load(os.path.join(models, name))


def make(key, test, cal, ch):
    """The controller `key` of the fold that tests `test` (models of that fold only)."""
    fold = im.fold_name(test)
    m = im.controller_model(test, cal)
    filt = lambda: dfm.make_filter(test, cal)
    if key == "pure_pursuit":
        return lambda P, X, info: sim.pure_pursuit(P, X, info)
    if key == "mpc_current":
        return mpc.MPC(m["a"], m["b"], im.TAU)
    if key == "mpc_tuned":
        return teacher.expert(m, fold, im.TAU)
    if key == "bc":
        return load(MODELS_AUG, f"bc_{fold}.json")
    if key == "dagger":
        return load(MODELS_AUG, f"dagger_{fold}_r5.json")
    if key == "dagger_posthoc":
        return sfm.SafeController(load(MODELS_AUG, f"dagger_{fold}_r5.json"), filt())
    if key == "dfilt_noaug":
        return sfm.SafeController(load(MODELS_NOAUG, f"dagger_filter_{fold}_r4.json"), filt())
    if key == "dfilt_last":
        return sfm.SafeController(load(MODELS_AUG, f"dagger_filter_{fold}_r4.json"), filt())
    if key == "dfilt_val":
        return sfm.SafeController(load(MODELS_AUG, f"dagger_filter_{fold}_r{ch['val'][fold]}.json"), filt())
    if key == "rl12":
        return sfm.SafeController(load(MODELS_AUG, f"rl_{fold}_k{ch['rl12'][fold]}.json"), filt())
    if key == "final_nn":
        return load(MODELS_AUG, f"rls48_{fold}_k{ch['rl48'][fold]}.json")
    if key == "final":
        return sfm.SafeController(load(MODELS_AUG, f"rls48_{fold}_k{ch['rl48'][fold]}.json"), filt())
    if key == "adversarial":
        return lambda P, X, info: np.array([1.6, 1.0])
    if key == "adversarial+filter":
        return sfm.SafeController(lambda P, X, info: np.array([1.6, 1.0]), filt())
    raise KeyError(key)


def filter_stats(ctrl):
    f = getattr(ctrl, "filt", None)
    if f is None:
        return {}
    s = f.summary()
    return {k: s[k] for k in ("filter_active_pct", "filter_modified_pct", "slack_steps", "max_slack_m",
                              "recovery_steps", "qp_failures") if k in s}


def metrics(log, P, full=True):
    aborted = bool(log.get("aborted", pd.Series(False)).fillna(False).any())
    r, t = log[log.is_row], log[~log.is_row]
    f = lambda x: round(float(x), 4)
    return dict(completed=(bool(log.s.iloc[-1] >= P.length - 0.5) or not full) and not aborted, aborted=aborted,
                progress_pct=round(100 * float(log.s.iloc[-1] / P.length), 1), time_s=round(float(log.t.iloc[-1]), 1),
                row_rms_ey=f(np.sqrt((r.e_y ** 2).mean())) if len(r) else np.nan,
                row_max_ey=f(r.e_y.abs().max()) if len(r) else np.nan,
                turn_rms_ey=f(np.sqrt((t.e_y ** 2).mean())) if len(t) else np.nan,
                turn_max_ey=f(t.e_y.abs().max()) if len(t) else np.nan,
                max_ey=f(log.e_y.abs().max()),
                corridor_violation_pct=round(100 * float((log.e_y.abs() > log.d).mean()), 3),
                max_excess_m=round(float(np.maximum(log.e_y.abs() - log.d, 0).max()), 4),
                rate_violation_pct=round(100 * im.rate_violations(log), 3))


def timing(tc):
    ms = np.array(tc.times) * 1e3
    return dict(ms_median=round(float(np.median(ms)), 4), ms_p99=round(float(np.percentile(ms, 99)), 4),
                ms_max=round(float(ms.max()), 3))


# -------------------------------------------------------------------------------- jobs
def job_main(a):
    test, drive, key, smoke = a
    cal, ch = sim.calibration_table(), chosen()
    ctrl = make(key, test, cal, ch)
    tc = Timed(ctrl)
    tc.reset()
    P = sim.Path(drive)
    log = sim.run(P, im.plant(drive, cal), tc, abort_ey=im.ABORT_EY, t_max=40.0 if smoke else None)
    res = dict(part="main", fold=im.fold_name(test), drive=drive, role="test drive" if drive == test else "extra path",
               method=key, **metrics(log, P, full=not smoke), **timing(tc), **filter_stats(ctrl))
    if (test, drive) == ("05_13D_Jackal", "05_13D_Jackal") and key in ("mpc_tuned", "final", "dagger_posthoc"):
        os.makedirs(os.path.join(OUT_DIR, "logs"), exist_ok=True)
        log.to_csv(os.path.join(OUT_DIR, "logs", f"main_05_{key}.csv.gz"), index=False)
    return res


def job_robust(a):
    test, cond, key, smoke = a
    name, c = cond
    cal, ch = sim.calibration_table(), chosen()
    p = cal["per_drive"][test]
    robot = sim.Robot(p["a"] * c.get("a", 1.0), p["b"] * c.get("b", 1.0), c.get("tau", im.TAU))
    ctrl = make(key, test, cal, ch)
    seed = 1000 + sim.CALIB_DRIVES.index(test)
    tc = Timed(ctrl, np.random.default_rng(seed) if c.get("noise") else None)
    tc.reset()
    P = sim.Path(test)
    log = sim.run(P, robot, tc, abort_ey=im.ABORT_EY, t_max=40.0 if smoke else None)
    return dict(part="robust", fold=im.fold_name(test), drive=test, condition=name, method=key,
                **metrics(log, P, full=not smoke), **timing(tc), **filter_stats(ctrl))


def job_failure(a):
    test, case, key = a
    cal, ch = sim.calibration_table(), chosen()
    P = sim.Path(test)
    i = np.flatnonzero(P.is_row)[150]                     # 15 m into the first row (as test_filter.py)
    s0 = P.s[i]
    if case == "adversarial":
        X0 = P.offset_pose(s0, 0.0); X0[3] = 1.0
        u0, tmax = [1.0, 0.0], 10.0
    else:
        _, off, head = next(e for e in EDGE if e[0] == case)
        X0 = P.offset_pose(s0, off); X0[2] += head; X0[3] = 1.4
        u0, tmax = [1.4, 0.0], 10.0
    ctrl = make(key, test, cal, ch)
    tc = Timed(ctrl)
    tc.reset(); tc.set_u_prev(u0)
    log = sim.run(P, im.plant(test, cal), tc, X0=X0, s_init=s0, t_max=tmax, stop_at_end=False)
    inside = log.e_y.abs() <= log.d
    os.makedirs(os.path.join(OUT_DIR, "logs"), exist_ok=True)
    log.to_csv(os.path.join(OUT_DIR, "logs", f"failure_{test[:2]}_{case.split()[0]}{case.split()[1] if case != 'adversarial' else ''}_{key}.csv.gz"), index=False)
    return dict(part="failure", fold=im.fold_name(test), drive=test, case=case, method=key,
                max_ey=round(float(log.e_y.abs().max()), 4), final_ey=round(float(log.e_y.iloc[-1]), 4),
                corridor_violation_pct=round(100 * float((~inside).mean()), 2),
                max_excess_m=round(float(np.maximum(log.e_y.abs() - log.d, 0).max()), 4),
                time_outside_s=round(float((~inside).sum() * sim.DT_CTRL), 1),
                last_outside_t_s=(round(float(log.t[~inside].iloc[-1]), 1) if (~inside).any() else np.nan),
                progress_m=round(float(log.s.iloc[-1] - s0), 1),
                **filter_stats(ctrl))


# -------------------------------------------------------------------------------- tables and figures
def main_table(df):
    """Markdown: per method, the worst case over the 3 folds for test drives and extra paths."""
    lines = ["| Method | Completed | Test row / turn max (m) | Extra row / turn max (m) | RMS all (m) | Corridor viol. % (max excess m) | Rate viol. % | Time vs MPC | ms median / p99 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    ref = df[df.method == "mpc_tuned"].set_index(["fold", "drive"]).time_s
    for key in METHODS:
        g = df[df.method == key]
        if not len(g):
            continue
        te, ex = g[g.role == "test drive"], g[g.role == "extra path"]
        rms = float(np.sqrt(((g.row_rms_ey ** 2 + g.turn_rms_ey ** 2) / 2).mean()))
        tr = (g.set_index(["fold", "drive"]).time_s / ref).max()
        lines.append(f"| {LABELS[key]} | {int(g.completed.sum())}/{len(g)} | {te.row_max_ey.max():.3f} / {te.turn_max_ey.max():.3f} | "
                     f"{ex.row_max_ey.max():.3f} / {ex.turn_max_ey.max():.3f} | {rms:.4f} | {g.corridor_violation_pct.max():.3f} ({g.max_excess_m.max():.3f}) | "
                     f"{g.rate_violation_pct.max():.3f} | {tr:.2f} | {g.ms_median.median():.3f} / {g.ms_p99.max():.2f} |")
    return "\n".join(lines)


def figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if os.path.exists(os.path.join(out, "main.csv")):
        df = pd.read_csv(os.path.join(out, "main.csv"))
        keys = [k for k in METHODS if k in set(df.method)]
        fig, ax = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
        for a, role in zip(ax, ("test drive", "extra path")):
            g = df[df.role == role]
            worst = [max(g[g.method == k].row_max_ey.max(), g[g.method == k].turn_max_ey.max()) for k in keys]
            col = ["tab:red" if g[g.method == k].corridor_violation_pct.max() > 0 or not g[g.method == k].completed.all()
                   else "tab:blue" for k in keys]
            a.barh(range(len(keys)), worst, color=col)
            a.set_yticks(range(len(keys))); a.set_yticklabels([LABELS[k] for k in keys])
            a.set_xscale("log"); a.invert_yaxis(); a.grid(alpha=0.3, axis="x")
            a.set_title(f"worst max |e_y| over the 3 folds, {role}s (red = violation or not completed)")
            a.set_xlabel("m (log scale)")
        fig.tight_layout(); fig.savefig(os.path.join(out, "main.png"), dpi=110); plt.close(fig)
    if os.path.exists(os.path.join(out, "robust.csv")):
        r = pd.read_csv(os.path.join(out, "robust.csv"))
        conds = [c for c, _ in ROBUST]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for k in ROBUST_CTRL:
            g = r[r.method == k].groupby("condition").max_ey.max().reindex(conds)
            ax.plot(conds, g.values, "o-", label=LABELS[k])
        ax.set_yscale("log"); ax.set_ylabel("worst max |e_y| over the 3 test drives (m)"); ax.grid(alpha=0.3)
        ax.legend(); ax.set_title("Robustness: plant changed, controllers keep their fold's model")
        fig.tight_layout(); fig.savefig(os.path.join(out, "robust.png"), dpi=110); plt.close(fig)
    lg = os.path.join(out, "logs")
    if os.path.exists(os.path.join(lg, "main_05_final.csv.gz")) and os.path.exists(os.path.join(lg, "main_05_mpc_tuned.csv.gz")):
        P = sim.Path("05_13D_Jackal")
        i = int(np.argmax(np.abs(P.kappa))); s_lo, s_hi = P.s[i] - 15, P.s[i] + 15
        fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
        for name, lab in (("mpc_tuned", "MPC (tuned)"), ("final", "network + filter"), ("dagger_posthoc", "DAgger + filter (post hoc)")):
            f = os.path.join(lg, f"main_05_{name}.csv.gz")
            if not os.path.exists(f):
                continue
            L = pd.read_csv(f); w = L[(L.s > s_lo) & (L.s < s_hi)]
            ax[0].plot(w.s, w.e_y, label=lab); ax[1].plot(w.s, w.v, label=lab)
        ax[0].set(xlabel="s (m)", ylabel="e_y (m)", title="Sharpest turn of drive 05 (fold 05)")
        ax[1].set(xlabel="s (m)", ylabel="speed v (m/s)", title="Speed through the turn")
        for a in ax:
            a.grid(alpha=0.3); a.legend()
        fig.tight_layout(); fig.savefig(os.path.join(out, "sharpest_turn.png"), dpi=110); plt.close(fig)


# -------------------------------------------------------------------------------- main
OUT_DIR = OUT


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "main", "robust", "failure", "figures"], default="all")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()
    if teacher.NAME != "tuned" or not teacher.AUG:
        raise SystemExit("run with UGV_TEACHER=tuned UGV_AUG=1")
    OUT_DIR = "/tmp/final_smoke" if args.smoke else OUT
    os.makedirs(OUT_DIR, exist_ok=True)
    folds = list(sim.CALIB_DRIVES)[:1] if args.smoke else list(sim.CALIB_DRIVES)
    ch = chosen()
    print("final candidates:", json.dumps(ch), flush=True)
    json.dump(ch, open(os.path.join(OUT_DIR, "candidates.json"), "w"), indent=2)

    def pool_map(fn, jobs, name):
        print(f"{name}: {len(jobs)} runs, {args.workers} workers", flush=True)
        rows = []
        with Pool(args.workers, initializer=_set_out, initargs=(OUT_DIR,)) as pool:
            for i, r in enumerate(pool.imap_unordered(fn, jobs), 1):
                rows.append(r)
                print(f"  [{i}/{len(jobs)}] {r['fold'][5:7]} {r['drive'][:2]} {r.get('condition', r.get('case', ''))} "
                      f"{r['method']}: max |e_y| {r['max_ey']:.3f} m"
                      + (f", corridor {r['corridor_violation_pct']} %" if 'corridor_violation_pct' in r else ""), flush=True)
        return pd.DataFrame(rows)

    if args.part in ("all", "main"):
        methods = ["mpc_tuned", "final", "dagger_posthoc"] if args.smoke else METHODS
        jobs = [(t, d, k, args.smoke) for t in folds for d in [t] + list(im.EXTRA) for k in methods]
        df = pool_map(job_main, jobs, "main")
        df.to_csv(os.path.join(OUT_DIR, "main.csv"), index=False)
        tab = main_table(df)
        open(os.path.join(OUT_DIR, "main_table.md"), "w").write(tab + "\n")
        print(tab, flush=True)
        t = df.groupby("method")[["ms_median", "ms_p99", "ms_max"]].agg({"ms_median": "median", "ms_p99": "max", "ms_max": "max"})
        t.reindex([m for m in METHODS if m in t.index]).to_csv(os.path.join(OUT_DIR, "timing.csv"))
    if args.part in ("all", "robust"):
        conds = ROBUST[:2] + ROBUST[-1:] if args.smoke else ROBUST
        jobs = [(t, c, k, args.smoke) for t in folds for c in conds for k in ROBUST_CTRL]
        df = pool_map(job_robust, jobs, "robust")
        df.to_csv(os.path.join(OUT_DIR, "robust.csv"), index=False)
        print(df.pivot_table(index="condition", columns="method", values="max_ey", aggfunc="max").round(3), flush=True)
    if args.part in ("all", "failure"):
        cases = [(e[0], k) for e in EDGE for k in FAIL_CTRL[:3]] + [("adversarial", k) for k in FAIL_CTRL[3:]]
        jobs = [(t, c, k) for t in folds for c, k in cases]
        df = pool_map(job_failure, jobs, "failure")
        df.to_csv(os.path.join(OUT_DIR, "failure.csv"), index=False)
        print(df.drop(columns=["part"]).to_string(index=False), flush=True)
    figures(OUT_DIR)
    print(f"done -> {OUT_DIR}", flush=True)


def _set_out(d):
    global OUT_DIR
    OUT_DIR = d


if __name__ == "__main__":
    main()
