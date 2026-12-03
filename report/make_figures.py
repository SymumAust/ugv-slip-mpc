#!/usr/bin/env python3
"""
Figures of the report (vector PDF, Times-like fonts). Run from the repository root:
    UGV_TEACHER=tuned UGV_AUG=1 python report/make_figures.py
fig_paths.pdf     real reference path (drive 01) and synthetic training / validation paths
fig_behaviour.pdf (a) sharpest turn of drive 05: tuned MPC vs final network + filter (logs of final_eval.py)
                  (b) first headland U-turn of path 01, fold 02: filter-DAgger last round vs final
                      (re-simulated here with the same models, plants and filter as final_eval.py)
"""
import os
os.environ.setdefault("UGV_TEACHER", "tuned")
os.environ.setdefault("UGV_AUG", "1")

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import dagger_filter as dfm
import imitation as im
import policy
import safety_filter as sfm
import sim

OUT = "report"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
C_ROW, C_TURN, C_MPC, C_NN, C_BAD = "#2b6cb0", "#dd6b20", "#2f855a", "#c53030", "#718096"


def fig_paths():
    fig = plt.figure(figsize=(3.5, 1.95))
    ax = fig.add_axes([0.01, 0.53, 0.98, 0.36])
    P = pd.read_csv("data/paths/01_13B_Jackal.csv")
    X, Y = P.y.to_numpy(), -P.x.to_numpy()          # rotated by 90 degrees: rows run vertically
    r = (P.seg == "row").to_numpy()
    ax.plot(np.where(r, X, np.nan), np.where(r, Y, np.nan), color=C_ROW, lw=0.6)
    ax.plot(np.where(~r, X, np.nan), np.where(~r, Y, np.nan), color=C_TURN, lw=0.6)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    x0, y0 = np.nanmin(X), np.nanmin(Y) - 5
    ax.plot([x0, x0 + 20], [y0, y0], "k-", lw=1.1)
    ax.text(x0 + 24, y0, "20 m", va="center", fontsize=6.5)
    fig.text(0.5, 0.955, "(a) Real reference path, drive 01: 1.5 km, 35 rows (blue) and headland turns (orange)",
             ha="center", va="top", fontsize=7)
    names = ["synth_03", "synth_17", "synth_29", "val_04"]
    tags = ["train", "train", "train", "validation"]
    for i, (n, t) in enumerate(zip(names, tags)):
        a2 = fig.add_axes([0.01 + i * 0.25, 0.02, 0.23, 0.33])
        S = pd.read_csv(f"data/paths/{n}.csv"); rr = S.seg == "row"
        a2.plot(S.x.where(rr), S.y.where(rr), color=C_ROW, lw=0.8)
        a2.plot(S.x.where(~rr), S.y.where(~rr), color=C_TURN, lw=0.8)
        a2.plot(S.x.iloc[0], S.y.iloc[0], "o", color="k", ms=2)
        a2.set_aspect("equal", adjustable="datalim"); a2.set_xticks([]); a2.set_yticks([])
        for sp in a2.spines.values():
            sp.set_visible(False)
        a2.text(0.5, -0.02, f"{n.replace('_', ' ')} ({t})", transform=a2.transAxes, ha="center", va="top", fontsize=6)
    fig.text(0.5, 0.47, "(b) Synthetic orchard-like paths: U-turns, headland transits, S-bends",
             ha="center", va="top", fontsize=7)
    fig.savefig(f"{OUT}/fig_paths.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)


def run_window(model_file, test, drive, t_max):
    cal = sim.calibration_table()
    ctrl = sfm.SafeController(policy.Policy.load(model_file), dfm.make_filter(test, cal))
    ctrl.reset()
    return sim.run(sim.Path(drive), im.plant(drive, cal), ctrl, t_max=t_max, abort_ey=im.ABORT_EY)


def full_log(name):
    """Drive 05, fold 05, whole path: the log final_eval.py keeps (results/final/logs, not in git), or the
    same run re-simulated (deterministic) and checked against results/final/main.csv."""
    f = f"results/final/logs/main_05_{name}.csv.gz"
    if os.path.exists(f):
        return pd.read_csv(f)
    import final_eval as fe
    cal, ch = sim.calibration_table(), fe.chosen()
    ctrl = fe.make(name, "05_13D_Jackal", cal, ch)
    ctrl.reset()
    L = sim.run(sim.Path("05_13D_Jackal"), im.plant("05_13D_Jackal", cal), ctrl, abort_ey=im.ABORT_EY)
    ref = pd.read_csv("results/final/main.csv")
    ref = ref[(ref.method == name) & (ref.fold == "test_05_13D_Jackal") & (ref.drive == "05_13D_Jackal")].iloc[0]
    mx = round(float(L.e_y.abs().max()), 4)
    assert abs(mx - ref.max_ey) < 1e-4, (name, mx, ref.max_ey)
    print(f"re-simulated {name}: max |e_y| {mx} m == results/final/main.csv {ref.max_ey} m")
    return L


VMIN = {}


def fig_behaviour():
    cand = json.load(open("results/final/candidates.json"))
    fig, ax = plt.subplots(2, 2, figsize=(7.16, 2.9), gridspec_kw=dict(hspace=0.55, wspace=0.22))
    # (a) sharpest turn of drive 05
    P = sim.Path("05_13D_Jackal")
    i = int(np.argmax(np.abs(P.kappa))); lo, hi = P.s[i] - 12, P.s[i] + 12
    for name, lab, col, ls in (("mpc_tuned", "tuned MPC (teacher)", C_MPC, "-"), ("final", "final network + filter", C_NN, "--")):
        L = full_log(name)
        w = L[(L.s > lo) & (L.s < hi)]
        ax[0, 0].plot(w.s, w.e_y * 100, color=col, ls=ls, label=lab)
        ax[1, 0].plot(w.s, w.v, color=col, ls=ls, label=lab)
        VMIN[name] = float(w.v.min())
    k = (P.s > lo) & (P.s < hi)
    a3 = ax[0, 0].twinx(); a3.fill_between(P.s[k], np.abs(P.kappa[k]), color="0.85", lw=0, zorder=0)
    a3.set_ylim(0, 4); a3.set_yticks([]); a3.spines["right"].set_visible(False); ax[0, 0].set_zorder(a3.get_zorder() + 1)
    ax[0, 0].patch.set_visible(False)
    ax[0, 0].set_ylabel("$e_y$ (cm)"); ax[1, 0].set_ylabel("$v$ (m/s)"); ax[1, 0].set_xlabel("arc length $s$ (m)")
    ax[0, 0].set_title(f"(a) Sharpest turn of test drive 05, fold 05 (grey: $|\\kappa|$, peak {np.abs(P.kappa).max():.2f} m$^{{-1}}$)", loc="left")
    ax[1, 0].legend(loc="lower left", frameon=False)
    # (b) first headland U-turn of path 01, fold 02
    test = "02_13B_Jackal"; fold = im.fold_name(test)
    last = run_window(f"models_tuned_aug/dagger_filter_{fold}_r4.json", test, "01_13B_Jackal", 75.0)
    fin = run_window(f"models_tuned_aug/rls48_{fold}_k{cand['rl48'][fold]}.json", test, "01_13B_Jackal", 75.0)
    for L, lab, col, ls in ((last, "filter-DAgger, last round", C_BAD, "-"), (fin, "final network + filter", C_NN, "--")):
        w = L[(L.s > 25) & (L.s < 70)]
        ax[0, 1].plot(w.s, w.e_y * 100, color=col, ls=ls, label=lab)
        ax[1, 1].plot(w.s, w.v, color=col, ls=ls, label=lab)
    P1 = sim.Path("01_13B_Jackal"); k = (P1.s > 25) & (P1.s < 70)
    for a in (ax[0, 1], ax[1, 1]):
        a.axvspan(P1.s[k][~P1.is_row[k]].min(), P1.s[k][~P1.is_row[k]].max(), color="0.92", lw=0, zorder=0)
    ax[0, 1].set_title("(b) First headland U-turn of extra path 01, fold 02 (turn shaded)", loc="left")
    ax[1, 1].legend(loc="lower left", frameon=False, bbox_to_anchor=(0.0, 0.08))
    with open(f"{OUT}/fig_numbers.tex", "w") as f:
        f.write("% generated by report/make_figures.py -- do not edit\n")
        f.write(f"\\newcommand{{\\NUturnLast}}{{{100 * last.e_y.abs()[(last.s > 25) & (last.s < 70)].max():.0f}}}\n")
        f.write(f"\\newcommand{{\\NUturnFinal}}{{{100 * fin.e_y.abs()[(fin.s > 25) & (fin.s < 70)].max():.1f}}}\n")
        f.write(f"\\newcommand{{\\NKappaFive}}{{{np.abs(P.kappa).max():.2f}}}\n")
        f.write(f"\\newcommand{{\\NVminMPC}}{{{VMIN['mpc_tuned']:.2f}}}\n")
        f.write(f"\\newcommand{{\\NVminNN}}{{{VMIN['final']:.2f}}}\n")
    ax[1, 1].set_xlabel("arc length $s$ (m)")
    for a in ax.ravel():
        a.grid(alpha=0.25, lw=0.4)
    fig.savefig(f"{OUT}/fig_behaviour.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)
    return float(last.e_y.abs()[(last.s > 25) & (last.s < 70)].max()), float(fin.e_y.abs()[(fin.s > 25) & (fin.s < 70)].max())


if __name__ == "__main__":
    fig_paths()
    a, b = fig_behaviour()
    print(f"path-01 U-turn window, fold 02: last round max |e_y| {a:.3f} m, final {b:.3f} m")
