#!/usr/bin/env python3
"""
Step 7b: fine-tuning the imitation network with reinforcement learning through a differentiable
simulator (analytic policy gradient / backpropagation through time), per leave-one-drive-out fold.

Start   the fold's last filter-in-the-loop DAgger network trained with the tuned teacher
        (models_tuned/dagger_filter_<fold>_r4.json, change output).
Model   path-frame kinematics with the training drive's own a, b and the lag tau (the same equations
        as the simulator, RK4 at 0.02 s), the same curvature and corridor preview the network sees.
        Written in PyTorch, so the cost can be differentiated through a whole closed-loop rollout.
Starts  states the network + filter really visit on the fold's TRAINING paths (simulator rollouts;
        with UGV_AUG=1 the synthetic paths as well),
        half of them perturbed (e_y +- 5 cm, e_psi +- 0.03 rad std) so recovery is trained as well.
Loss    J_rl / J_rl,0 + LAMBDA * J_im / J_im,0
          J_rl  the tuned MPC's own stage cost for the fold (q_y e_y^2 + q_psi e_psi^2 + q_v (v_c - v_ref)^2
                + r_dv dv^2 + r_dw dw^2) plus RHO_CORR * max(|e_y| - d, 0)^2, averaged over H = 40 steps
                (4 s, twice the MPC's horizon)
          J_im  squared error to the teacher's labels on the fold's aggregated imitation data
                (standardised), so the policy does not forget what it imitated
          both normalised by their values for the starting network (scale-free)
Rounds  OUTER rounds x ITERS gradient steps; after each round the network + filter drive both training
        drives in the simulator: new starts, and the selection metric.
Start   the filter-DAgger round chosen per fold on the validation paths (validate.py, chosen.json).
Select  candidates: the start network and the network after each round, chosen with validate.py's rule
        on the 16 synthetic VALIDATION paths (network + filter: all completed with 0 corridor violations;
        smallest mean max |e_y|; tie within 0.005 m -> the earlier candidate). Amended 2026-11-30 (PLAN.md):
        the training drives cannot show closed-loop instability on unseen geometry. The test drive and
        the extra paths are never used for the choice.
Report  chosen network vs start network vs tuned MPC on the test drive and extra paths 01, 03,
        network alone and network + filter.

    python rl_finetune.py --check      # torch network == numpy network; torch rollout vs simulator
    python rl_finetune.py --smoke      # one fold, 1 round x 20 steps, short runs, output in /tmp
    python rl_finetune.py              # all folds
Outputs: models_tuned/rl_<fold>_k<i>.json, results/rl_tuned/progress.csv, selection.csv, eval.csv, rl.png
"""
import os
os.environ.setdefault("UGV_TEACHER", "tuned")

import argparse
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

import dagger_filter as dfm
import imitation as im
import mpc
import policy
import safety_filter as sfm
import sim
import teacher
import validate

H = 40                 # rollout length (steps of 0.1 s) -> 4 s
BATCH = 128
OUTER = 4
ITERS = 200
LR = 1e-4
LAMBDA = 0.5           # weight of the (normalised) imitation term
RHO_CORR = 1e4         # corridor penalty
NOISE = (0.05, 0.03)   # std of the start perturbation on e_y (m), e_psi (rad)
SUB = int(round(sim.DT_CTRL / sim.DT_SIM))
TIE_M = 0.005
# 2026-11-30: RL uses 48 synthetic paths (synth_00..47) and alternates real / synthetic starts; outputs
# carry "_s48" so the first RL run (12 synthetic paths, results/rl_tuned_aug) stays for comparison
RL_TAG = "s48"
OUT = teacher.tag("results/rl") + f"_{RL_TAG}"
MODELS = im.MODELS
L = sim.LIMITS
RATE = torch.tensor(policy.RATE, dtype=torch.float64)
U_LO = torch.tensor([L["v_c_min"], -L["w_c_max"]], dtype=torch.float64)
U_HI = torch.tensor([L["v_c_max"], L["w_c_max"]], dtype=torch.float64)
PD = torch.tensor(sim.PREVIEW_DIST, dtype=torch.float64)


# -------------------------------------------------------------------------------- network
class TorchPolicy(torch.nn.Module):
    """The numpy Policy (change output) as a torch module with the same parameters."""

    def __init__(self, pol):
        super().__init__()
        p = pol.p
        assert float(p.get("delta", 0.0)), "RL fine-tuning expects a change-output network"
        self.n = sum(1 for k in p if k.startswith("W"))
        for k in ("xm", "xs", "um", "us"):
            self.register_buffer(k, torch.tensor(p[k], dtype=torch.float64))
        self.W = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(p[f"W{i}"], dtype=torch.float64))
                                         for i in range(self.n)])
        self.b = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(p[f"b{i}"], dtype=torch.float64))
                                         for i in range(self.n)])

    def raw(self, f):
        """Network output in physical units (the change du, before clipping)."""
        h = (f - self.xm) / self.xs
        for i in range(self.n):
            h = h @ self.W[i] + self.b[i]
            if i < self.n - 1:
                h = torch.tanh(h)
        return h * self.us + self.um

    def forward(self, f, u_prev):
        u = u_prev + torch.clamp(self.raw(f), -RATE, RATE)
        return torch.max(torch.min(u, U_HI), U_LO)

    def to_policy(self):
        params = dict(xm=self.xm.numpy(), xs=self.xs.numpy(), um=self.um.numpy(), us=self.us.numpy(), delta=1.0)
        for i in range(self.n):
            params[f"W{i}"] = self.W[i].detach().numpy().copy()
            params[f"b{i}"] = self.b[i].detach().numpy().copy()
        return policy.Policy(params)


# -------------------------------------------------------------------------------- differentiable model
class TorchPath:
    def __init__(self, P):
        self.s = torch.tensor(P.s, dtype=torch.float64)
        self.kappa = torch.tensor(P.kappa, dtype=torch.float64)
        self.d = torch.tensor(P.d, dtype=torch.float64)
        self.ds, self.length, self.N = P.ds, P.length, len(P.s)

    def kap(self, s):
        """Linear interpolation of the curvature, differentiable in s."""
        s = torch.clamp(s, 0.0, self.length)
        i = torch.clamp(torch.searchsorted(self.s, s.detach()), 1, self.N - 1)
        s0, s1 = self.s[i - 1], self.s[i]
        w = (s - s0) / (s1 - s0)
        return self.kappa[i - 1] * (1 - w) + self.kappa[i] * w

    def dd(self, s):
        """Corridor half-width at the nearest sample (piecewise constant, as in sim.Path)."""
        i = torch.clamp(torch.round(s.detach() / self.ds).long(), 0, self.N - 1)
        return self.d[i]

    def features(self, z, u_prev):
        s, ey, epsi, v, w = z.unbind(-1)
        ahead = torch.clamp(s[:, None] + PD, max=self.length)
        return torch.cat([torch.stack([ey, epsi, v, w, self.kap(s)], -1), self.kap(ahead),
                          self.dd(s)[:, None], self.dd(ahead), u_prev], -1)


def fdyn(z, u, kap_fn, a, b, tau):
    s, ey, epsi, v, w = z.unbind(-1)
    k = kap_fn(s)
    sdot = a * v * torch.cos(epsi) / (1 - k * ey)
    return torch.stack([sdot, a * v * torch.sin(epsi), b * w - k * sdot, (u[:, 0] - v) / tau, (u[:, 1] - w) / tau], -1)


def step(z, u, TP, a, b, tau):
    h = sim.DT_SIM
    for _ in range(SUB):
        k1 = fdyn(z, u, TP.kap, a, b, tau)
        k2 = fdyn(z + h / 2 * k1, u, TP.kap, a, b, tau)
        k3 = fdyn(z + h / 2 * k2, u, TP.kap, a, b, tau)
        k4 = fdyn(z + h * k3, u, TP.kap, a, b, tau)
        z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return z


def rollout_cost(net, TP, z, u_prev, a, b, tau, W, v_ref, horizon=H):
    """Average closed-loop stage cost over the horizon (the tuned MPC's stage cost + corridor penalty)."""
    cost = 0.0
    for _ in range(horizon):
        u = net(TP.features(z, u_prev), u_prev)
        du = u - u_prev
        z = step(z, u, TP, a, b, tau)
        ey, epsi = z[:, 1], z[:, 2]
        viol = torch.relu(ey.abs() - TP.dd(z[:, 0]))
        cost = cost + (W["q_y"] * ey ** 2 + W["q_psi"] * epsi ** 2 + W["q_v"] * (u[:, 0] - v_ref) ** 2
                       + W["r_dv"] * du[:, 0] ** 2 + W["r_dw"] * du[:, 1] ** 2 + RHO_CORR * viol ** 2)
        u_prev = u
    return (cost / horizon).mean()


# -------------------------------------------------------------------------------- simulator side
def drive_with_filter(pol, drive, test, cal, t_max=None):
    """Network + filter on a full path in the simulator. Returns the metrics and the visited states."""
    filt = dfm.make_filter(test, cal)
    safe = sfm.SafeController(pol, filt)
    safe.reset()
    states = []

    def ctrl(P_, X, info):
        states.append([info["s"], info["e_y"], info["e_psi"], X[3], X[4], *safe.u_prev])
        return safe(P_, X, info)

    P = sim.Path(drive)
    log = sim.run(P, im.plant(drive, cal, test), ctrl, t_max=t_max, abort_ey=im.ABORT_EY)
    aborted = bool(log.get("aborted", pd.Series(False)).fillna(False).any())
    full = t_max is None
    res = dict(drive=drive, completed=(bool(log.s.iloc[-1] >= P.length - 0.5) or not full) and not aborted,
               max_ey=round(float(log.e_y.abs().max()), 4),
               corridor_violation_pct=round(100 * float((log.e_y.abs() > log.d).mean()), 3),
               filter_modified_pct=filt.summary()["filter_modified_pct"])
    return res, np.array(states)


def sample_starts(states, P, rng, n):
    keep = states[states[:, 0] < P.length - 10.0]
    z = keep[rng.integers(0, len(keep), n)].copy()
    half = n // 2
    z[:half, 1] += rng.normal(0, NOISE[0], half)
    z[:half, 2] += rng.normal(0, NOISE[1], half)
    return torch.tensor(z[:, :5]), torch.tensor(z[:, 5:])


def imitation_data(test):
    """All imitation data of the fold with the tuned teacher: BC, DAgger r1-5, filter-DAgger r2-4."""
    F, U = dfm.all_previous_data(test)
    fold = im.fold_name(test)
    for r in range(2, dfm.ROUNDS + 2):
        for d in im.train_paths(test):
            z = np.load(os.path.join(dfm.DATA, fold, f"r{r}_{d}.npz"))
            F, U = np.vstack([F, z["F"]]), np.vstack([U, z["U"]])
    return torch.tensor(F), torch.tensor(U)


def imitation_loss(net, F, U, idx):
    f, u = F[idx], U[idx]
    up = f[:, policy.UPREV]
    pred = up + torch.clamp(net.raw(f), -RATE, RATE)
    return (((pred - u) / net.us) ** 2).mean()


# -------------------------------------------------------------------------------- one fold
def run_fold(args):
    test, cfg = args
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    cal = sim.calibration_table()
    fold = im.fold_name(test)
    model = im.controller_model(test, cal)
    W = dict(mpc.WEIGHTS, **teacher.weights(fold))
    real_drives = im.train_drives(test)
    synth_drives = list(im.SYNTH_RL) if teacher.AUG else []
    drives = real_drives + synth_drives        # starts for the gradient steps
    val_paths = list(im.VAL)[: cfg.get("n_val", len(im.VAL))]   # selection: the synthetic validation paths
    paths = {d: sim.Path(d) for d in drives}
    TPs = {d: TorchPath(paths[d]) for d in drives}
    plants = {d: im.plant(d, cal, test) for d in drives}
    Fim, Uim = imitation_data(test)

    start_round = cfg["start_rounds"][fold]   # the filter-DAgger round chosen on the validation paths
    pol0 = policy.Policy.load(os.path.join(MODELS, f"dagger_filter_{fold}_r{start_round}.json"))
    net = TorchPolicy(pol0)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    progress, selection = [], []

    def evaluate_candidate(k, pol):
        """Training paths with the filter: the next starts. Validation paths with the filter: the selection score."""
        states, train_max = {}, []
        for d in drives:
            res, st = drive_with_filter(pol, d, test, cal, t_max=cfg["t_max"])
            states[d] = st
            train_max.append(res["max_ey"])
        vrows = [validate.run_one(pol, v, test, cal, True) for v in val_paths]
        ok, n_ok, sc = validate.score(vrows)
        sel = dict(fold=fold, candidate=k, start_round=start_round, admissible=ok, n_completed=n_ok, score=round(sc, 4),
                   val_worst_max_ey=max(r["max_ey"] for r in vrows),
                   val_paths_over_0p1=sum(r["max_ey"] > 0.1 for r in vrows),
                   train_worst_max_ey=max(train_max))
        selection.append(sel)
        print(f"[{fold}] candidate k{k}: validation admissible {ok} ({n_ok}/{len(vrows)} completed), "
              f"mean max |e_y| {sc:.4f} m, worst {sel['val_worst_max_ey']:.3f} m, "
              f"{sel['val_paths_over_0p1']} paths over 0.1 m | training worst {sel['train_worst_max_ey']:.3f} m", flush=True)
        return states

    pol0.save(os.path.join(cfg["models"], f"rl{RL_TAG}_{fold}_k0.json"))
    states = evaluate_candidate(0, pol0)

    # normalisers: the starting network's own losses on a fixed batch
    with torch.no_grad():
        j0 = []
        for d in real_drives + synth_drives[:12]:
            z, up = sample_starts(states[d], paths[d], np.random.default_rng(1), BATCH)
            j0.append(float(rollout_cost(net, TPs[d], z, up, plants[d].a, plants[d].b, im.TAU, W, mpc.V_REF,
                                         cfg["horizon"])))
        J_RL0 = float(np.mean(j0))
        J_IM0 = float(imitation_loss(net, Fim, Uim, torch.arange(0, len(Fim), max(1, len(Fim) // 4096))))
    print(f"[{fold}] start: J_rl {J_RL0:.4f}, J_im {J_IM0:.5f}", flush=True)

    for k in range(1, cfg["outer"] + 1):
        for it in range(cfg["iters"]):
            # alternate: even steps a real training drive, odd steps a random synthetic path
            if it % 2 == 0 or not synth_drives:
                d = real_drives[(it // 2) % len(real_drives)]
            else:
                d = synth_drives[rng.integers(len(synth_drives))]
            z, up = sample_starts(states[d], paths[d], rng, cfg["batch"])
            jrl = rollout_cost(net, TPs[d], z, up, plants[d].a, plants[d].b, im.TAU, W, mpc.V_REF, cfg["horizon"])
            jim = imitation_loss(net, Fim, Uim, torch.from_numpy(rng.integers(0, len(Fim), 1024)))
            loss = jrl / J_RL0 + LAMBDA * jim / J_IM0
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if it % 20 == 0 or it == cfg["iters"] - 1:
                progress.append(dict(fold=fold, round=k, iter=it, drive=d, loss=float(loss.detach()),
                                     j_rl=float(jrl.detach()) / J_RL0, j_im=float(jim.detach()) / J_IM0))
                print(f"[{fold}] round {k} iter {it:3d}: loss {float(loss.detach()):.4f}  J_rl/J_rl0 {float(jrl.detach()) / J_RL0:.4f}  "
                      f"J_im/J_im0 {float(jim.detach()) / J_IM0:.4f}", flush=True)
        pol = net.to_policy()
        pol.save(os.path.join(cfg["models"], f"rl{RL_TAG}_{fold}_k{k}.json"))
        states = evaluate_candidate(k, pol)

    sel = pd.DataFrame(selection)
    chosen = int(validate.choose(sel))
    sel["chosen"] = sel.candidate == chosen
    print(f"[{fold}] chosen candidate k{chosen}", flush=True)

    # held-out evaluation: start network (k0) and chosen network, alone and with the filter
    rows = []
    eval_drives = [(test, "test drive")] + ([] if cfg.get("smoke") else [(e, "extra path") for e in im.EXTRA])
    for label, kk in (("start", 0), ("rl_chosen", chosen)):
        pol = policy.Policy.load(os.path.join(cfg["models"], f"rl{RL_TAG}_{fold}_k{kk}.json"))
        for drive, role in eval_drives:
            for name in ("network", "network+filter"):
                filt = dfm.make_filter(test, cal)
                ctrl = pol if name == "network" else sfm.SafeController(pol, filt)
                if cfg.get("smoke"):
                    P = sim.Path(drive); ctrl.reset()
                    log = sim.run(P, im.plant(drive, cal), ctrl, t_max=cfg["t_max"], abort_ey=im.ABORT_EY)
                    res = dict(drive=drive, max_ey=float(log.e_y.abs().max()))
                else:
                    res, _ = im.evaluate(ctrl, drive, cal, name)
                    if name != "network":
                        res.update(filt.summary())
                res.update(fold=fold, role=role, policy=label, candidate=kk, controller=name)
                rows.append(res)
                print(f"[{fold}] {label:9s} {drive[:2]} {name:15s}: "
                      + (f"row max {res['row_max_ey']}, turn max {res['turn_max_ey']}, corridor "
                         f"{res['corridor_violation_pct']} %, rate {res['rate_violation_pct']} %"
                         if "row_max_ey" in res else f"max {res['max_ey']:.3f}"), flush=True)
    return progress, sel.to_dict("records"), rows


# -------------------------------------------------------------------------------- checks
def check():
    """(1) torch network equals the numpy network; (2) a torch rollout matches the simulator."""
    cal = sim.calibration_table()
    test, drive = "05_13D_Jackal", "04_13D_Jackal"
    fold = im.fold_name(test)
    pol = policy.Policy.load(os.path.join(MODELS, f"dagger_filter_{fold}_r4.json"))
    net = TorchPolicy(pol)
    F, _ = imitation_data(test)
    idx = np.random.default_rng(0).integers(0, len(F), 500)
    f = F[idx].numpy()
    a = np.array([sim.clip_command(pol.predict(x)) for x in f])
    with torch.no_grad():
        b = net(torch.tensor(f), torch.tensor(f[:, policy.UPREV])).numpy()
    print(f"check 1 network: max |numpy - torch| = {np.abs(a - b).max():.2e}")

    P, robot = sim.Path(drive), im.plant(drive, cal, test)
    i = np.flatnonzero(np.abs(P.kappa) > 0.3)[0]
    s0 = max(P.s[i] - 6.0, 0)
    X0 = P.offset_pose(s0, 0.1); X0[3] = 1.4
    pol.reset(); pol.u_prev = np.array([1.6, 0.0])
    log = sim.run(P, robot, pol, X0=X0, t_max=H * sim.DT_CTRL, stop_at_end=False, s_init=s0)
    info0 = P.frame(X0, s0)
    TP = TorchPath(P)
    z = torch.tensor([[info0["s"], info0["e_y"], info0["e_psi"], X0[3], X0[4]]])
    up = torch.tensor([[1.6, 0.0]])
    eys = []
    with torch.no_grad():
        for _ in range(len(log)):
            eys.append(float(z[0, 1]))
            u = net(TP.features(z, up), up)
            z = step(z, u, TP, robot.a, robot.b, im.TAU)
            up = u
    diff = np.abs(np.array(eys) - log.e_y.to_numpy())
    print(f"check 2 rollout through a turn ({len(log)} steps): max |e_y| sim {log.e_y.abs().max():.3f} m, "
          f"max |sim - torch| = {diff.max():.4f} m")

    TP2 = TorchPath(P)
    z = torch.tensor([[info0["s"], info0["e_y"], info0["e_psi"], X0[3], X0[4]]] * 4, requires_grad=False)
    W = dict(mpc.WEIGHTS, **teacher.weights(fold))
    c = rollout_cost(net, TP2, z, torch.tensor([[1.6, 0.0]] * 4), robot.a, robot.b, im.TAU, W, mpc.V_REF, 10)
    c.backward()
    g = sum(float(p.grad.abs().sum()) for p in net.parameters())
    print(f"check 3 gradient: cost {float(c.detach()):.4f}, sum |grad| {g:.3e} (must be finite and > 0)")


def figures(progress, sel, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for fold, g in progress.groupby("fold"):
        x = (g["round"] - 1) * g["iter"].max() + g["iter"]
        ax[0].plot(x, g.j_rl, label=fold[5:7]); ax[1].plot(x, g.j_im, label=fold[5:7])
    for fold, g in sel.groupby("fold"):
        ax[2].plot(g.candidate, g.score, "o-", label=fold[5:7])
    ax[0].set(title="tracking cost / start network's", xlabel="gradient step")
    ax[1].set(title="imitation error / start network's", xlabel="gradient step")
    ax[2].set(title="worst max |e_y| on training drives (m), network+filter", xlabel="candidate (round)")
    for a in ax:
        a.grid(alpha=0.3); a.legend(title="fold")
    fig.tight_layout(); fig.savefig(os.path.join(out, "rl.png"), dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1))
    args = ap.parse_args()
    if teacher.NAME != "tuned":
        raise SystemExit("RL fine-tuning starts from the tuned-teacher networks: run with UGV_TEACHER=tuned")
    if args.check:
        return check()
    chosen_file = os.path.join(validate.OUT, "chosen.json")
    if not os.path.exists(chosen_file):
        raise SystemExit(f"{chosen_file} missing: run validate.py first (it chooses the starting round per fold)")
    start_rounds = json.load(open(chosen_file))["chosen_round"]
    cfg = dict(outer=OUTER, iters=ITERS, batch=BATCH, horizon=H, t_max=None, models=MODELS, out=OUT,
               start_rounds=start_rounds,
               folds=list(sim.CALIB_DRIVES), threads=max(1, (os.cpu_count() or 1) // args.workers))
    if args.smoke:
        cfg.update(outer=1, iters=20, batch=32, t_max=40.0, models="/tmp/rl_smoke_models", out="/tmp/rl_smoke",
                   folds=["05_13D_Jackal"], smoke=True, n_val=2)
    os.makedirs(cfg["out"], exist_ok=True)
    os.makedirs(cfg["models"], exist_ok=True)
    jobs = [(t, cfg) for t in cfg["folds"]]
    if len(jobs) == 1:
        results = [run_fold(jobs[0])]
    else:
        with Pool(min(args.workers, len(jobs))) as pool:
            results = pool.map(run_fold, jobs)
    progress = pd.DataFrame([r for res in results for r in res[0]])
    sel = pd.DataFrame([r for res in results for r in res[1]])
    ev = pd.DataFrame([r for res in results for r in res[2]])
    progress.to_csv(os.path.join(cfg["out"], "progress.csv"), index=False)
    sel.to_csv(os.path.join(cfg["out"], "selection.csv"), index=False)
    ev.to_csv(os.path.join(cfg["out"], "eval.csv"), index=False)
    print("\nSelection (training drives only):")
    print(sel.to_string(index=False))
    if not args.smoke:
        m = pd.read_csv("results/mpc_tuning/test.csv")
        m = m[m.controller == "mpc_tuned"][["fold", "drive", "row_max_ey", "turn_max_ey", "row_rms_ey", "turn_rms_ey"]]
        m = m.rename(columns={c: "mpc_" + c for c in ["row_max_ey", "turn_max_ey", "row_rms_ey", "turn_rms_ey"]})
        t = ev.merge(m, on=["fold", "drive"])
        cols = ["fold", "drive", "policy", "controller", "completed", "row_max_ey", "mpc_row_max_ey", "turn_max_ey",
                "mpc_turn_max_ey", "row_rms_ey", "mpc_row_rms_ey", "corridor_violation_pct", "rate_violation_pct"]
        t2 = t[cols].copy(); t2["fold"], t2["drive"] = t2.fold.str[5:7], t2.drive.str[:2]
        print("\nHeld-out evaluation (vs the tuned MPC):")
        print(t2.to_string(index=False))
    figures(progress, sel, cfg["out"])


if __name__ == "__main__":
    main()
