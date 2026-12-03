#!/usr/bin/env python3
"""
Every number in the report comes from here: reads the result files of the repository and writes
  report/numbers.tex      \\newcommand macros used in the text
  report/numbers.json     the same values (for checking)
  report/tab_main.tex     Table: all methods (results/final/main.csv)
  report/tab_robust.tex   Table: robustness and failure cases (results/final/robust.csv, failure.csv)
Run from the repository root:  python report/make_numbers.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd

R = "results"
OUT = "report"
V = {}          # macro name -> string


def put(name, value, fmt=None):
    V[name] = (fmt.format(value) if fmt else str(value))


# ---------------------------------------------------------------- data, paths, calibration
paths = json.load(open(f"{R}/paths/summary.json"))["per_drive"]
put("RealPathKm", sum(p["path_length_m"] for p in paths.values()) / 1000, "{:.1f}")
put("RealRows", sum(p["n_rows"] for p in paths.values()))
cal = json.load(open("config/calibration.json"))["per_drive"]
a = [c["a"] for c in cal.values()]; b = [c["b"] for c in cal.values()]
put("CalAmin", min(a), "{:.3f}"); put("CalAmax", max(a), "{:.3f}")
put("CalBmin", min(b), "{:.3f}"); put("CalBmax", max(b), "{:.3f}")

syn = pd.read_csv(f"{R}/paths/synth_summary.csv")
val = pd.read_csv(f"{R}/paths/val_summary.csv")
nman = lambda d: int(d.manoeuvres.str.split().str.len().sum())
put("SynDaggerN", 12); put("SynDaggerKm", syn.length_m[:12].sum() / 1000, "{:.1f}"); put("SynDaggerMan", nman(syn[:12]))
put("SynRLN", len(syn)); put("SynRLKm", syn.length_m.sum() / 1000, "{:.1f}"); put("SynRLMan", nman(syn))
put("ValN", len(val)); put("ValKm", val.length_m.sum() / 1000, "{:.1f}"); put("ValMan", nman(val))

# imitation data per fold (final aggregated set: BC + DAgger r1-5 + filter-DAgger r2-4, synthetic incl.)
sizes = []
for fold in ("test_02_13B_Jackal", "test_04_13D_Jackal", "test_05_13D_Jackal"):
    n = 0
    for pat in (f"data/imitation_tuned_aug/{fold}/mpc_*.npz", f"data/dagger_tuned_aug/{fold}/r*_*.npz",
                f"data/dagger_filter_tuned_aug/{fold}/r*_*.npz"):
        for f in glob.glob(pat):
            n += len(np.load(f)["U"])
    sizes.append(n)
put("ImitSamplesK", round(min(sizes) / 1000), "{:d}"); put("ImitSamplesKmax", round(max(sizes) / 1000), "{:d}")

# ---------------------------------------------------------------- MPC tuning
g = pd.read_csv(f"{R}/mpc_tuning/grid_runs.csv")
put("TuneSets", g.key.nunique()); put("TuneRuns", len(g))
w = json.load(open("config/mpc_weights.json"))["per_fold"]
put("TunedQy", int(w["test_02_13B_Jackal"]["q_y"]))

# ---------------------------------------------------------------- main comparison
m = pd.read_csv(f"{R}/final/main.csv")
mt = m[m.method == "mpc_tuned"].set_index(["fold", "drive"])
fi = m[m.method == "final"].set_index(["fold", "drive"])
nn = m[m.method == "final_nn"].set_index(["fold", "drive"])
assert len(fi) == 9 and len(mt) == 9
put("FinalDone", int(fi.completed.sum()))
put("FinalViol", fi.corridor_violation_pct.max(), "{:.0f}")
put("FinalRateViol", fi.rate_violation_pct.max(), "{:.0f}")
te = fi[fi.role == "test drive"]; tm = mt[mt.role == "test drive"]
ex = fi[fi.role == "extra path"]; xm = mt[mt.role == "extra path"]
put("FinalTestMax", te[["row_max_ey", "turn_max_ey"]].max().max() * 100, "{:.1f}")
put("MPCTestMax", tm[["row_max_ey", "turn_max_ey"]].max().max() * 100, "{:.1f}")
put("FinalExtraMax", ex[["row_max_ey", "turn_max_ey"]].max().max() * 100, "{:.1f}")
put("MPCExtraMax", xm[["row_max_ey", "turn_max_ey"]].max().max() * 100, "{:.1f}")
put("FinalRowRMSmm", fi.row_rms_ey.mean() * 1000, "{:.1f}"); put("MPCRowRMSmm", mt.row_rms_ey.mean() * 1000, "{:.1f}")
put("FinalTurnRMSmm", fi.turn_rms_ey.mean() * 1000, "{:.1f}"); put("MPCTurnRMSmm", mt.turn_rms_ey.mean() * 1000, "{:.1f}")
tr = (fi.time_s / mt.time_s)
put("TimeRatioMaxPct", (tr.max() - 1) * 100, "{:.1f}")
med_f, med_m, med_n = fi.ms_median.median(), mt.ms_median.median(), nn.ms_median.median()
p99_f, p99_m = fi.ms_p99.max(), mt.ms_p99.max()
put("FinalMed", med_f, "{:.2f}"); put("MPCMed", med_m, "{:.1f}"); put("NetMed", med_n * 1000, "{:.0f}")
put("FinalPnn", p99_f, "{:.1f}"); put("MPCPnn", p99_m, "{:.1f}")
put("SpeedMed", med_m / med_f, "{:.1f}"); put("SpeedPnn", p99_m / p99_f, "{:.1f}"); put("SpeedNN", med_m / med_n, "{:.0f}")
put("FiltActiveMax", fi.filter_active_pct.max(), "{:.2f}"); put("FiltModMax", fi.filter_modified_pct.max(), "{:.0f}")
put("FinalMaxMSmax", fi.ms_max.max(), "{:.0f}"); put("MPCMaxMSmax", mt.ms_max.max(), "{:.0f}")
# 05 sharpest turn and fold-05 path-01 row outlier
put("FoldFivePathOne", fi.loc[("test_05_13D_Jackal", "01_13B_Jackal")].row_max_ey * 100, "{:.1f}")
put("FoldFivePathOneMPC", mt.loc[("test_05_13D_Jackal", "01_13B_Jackal")].row_max_ey * 100, "{:.1f}")
# ablation highlights
def worst(key, role=None, col=("row_max_ey", "turn_max_ey")):
    d = m[m.method == key]
    if role:
        d = d[d.role == role]
    return d[list(col)].max().max()
put("BCDone", int(m[m.method == "bc"].completed.sum()))
put("DaggerExtra", worst("dagger", "extra path"), "{:.2f}")
put("PosthocExtra", worst("dagger_posthoc", "extra path"), "{:.3f}")
put("PosthocExcessMM", m[m.method == "dagger_posthoc"].max_excess_m.max() * 1000, "{:.0f}")
put("PosthocPnn", m[m.method == "dagger_posthoc"].ms_p99.max(), "{:.1f}")
put("NoAugDone", int(m[m.method == "dfilt_noaug"].completed.sum()))
put("LastExtra", worst("dfilt_last", "extra path"), "{:.2f}")
put("ValExtra", worst("dfilt_val", "extra path"), "{:.2f}")
put("RLtwelveExtra", worst("rl12", "extra path"), "{:.2f}")
put("ValPnn", m[m.method == "dfilt_val"].ms_p99.max(), "{:.0f}")

# ---------------------------------------------------------------- validation and RL
vs = pd.read_csv(f"{R}/validation_tuned_aug/summary.csv")
r12 = pd.read_csv(f"{R}/rl_tuned_aug/selection.csv"); r48 = pd.read_csv(f"{R}/rl_tuned_aug_s48/selection.csv")
for tag, f in (("A", "test_02_13B_Jackal"), ("B", "test_04_13D_Jackal"), ("C", "test_05_13D_Jackal")):
    s0 = r48[(r48.fold == f) & (r48.candidate == 0)].iloc[0]
    s48 = r48[(r48.fold == f) & r48.chosen].iloc[0]
    s12 = r12[(r12.fold == f) & r12.chosen].iloc[0]
    put(f"ValStart{tag}", s0.score * 100, "{:.1f}"); put(f"ValRLt{tag}", s12.score * 100, "{:.1f}")
    put(f"ValRLf{tag}", s48.score * 100, "{:.1f}")
    put(f"ValWorstStart{tag}", s0.val_worst_max_ey, "{:.2f}"); put(f"ValWorstRL{tag}", s48.val_worst_max_ey, "{:.2f}")
    put(f"ValOver{tag}", int(s48.val_paths_over_0p1))
    put(f"ChosenRound{tag}", int(vs[(vs.fold == f) & vs.chosen].candidate.iloc[0]))
    put(f"ChosenK{tag}", int(s48.candidate))
impr = [1 - r48[(r48.fold == f) & r48.chosen].score.iloc[0] / r48[(r48.fold == f) & (r48.candidate == 0)].score.iloc[0]
        for f in ("test_02_13B_Jackal", "test_04_13D_Jackal", "test_05_13D_Jackal")]
put("ValImpMin", min(impr) * 100, "{:.0f}"); put("ValImpMax", max(impr) * 100, "{:.0f}")
put("ValOverMin", int(r48[r48.chosen].val_paths_over_0p1.min())); put("ValOverMax", int(r48[r48.chosen].val_paths_over_0p1.max()))

# ---------------------------------------------------------------- robustness and failure
rb = pd.read_csv(f"{R}/final/robust.csv")
assert rb.completed.all() and (rb.corridor_violation_pct == 0).all()
put("RobustRuns", len(rb))
fl = pd.read_csv(f"{R}/final/failure.csv")
e9 = fl[fl.case.str.startswith("edge 0.9")]
put("EdgeExcFinalMin", e9[e9.method == "final"].max_excess_m.min() * 100, "{:.1f}")
put("EdgeExcFinalMax", e9[e9.method == "final"].max_excess_m.max() * 100, "{:.1f}")
put("EdgeExcMPCMin", e9[e9.method == "mpc_tuned"].max_excess_m.min() * 100, "{:.1f}")
put("EdgeExcMPCMax", e9[e9.method == "mpc_tuned"].max_excess_m.max() * 100, "{:.1f}")
put("EdgeExcNNMin", e9[e9.method == "final_nn"].max_excess_m.min() * 100, "{:.1f}")
put("EdgeExcNNMax", e9[e9.method == "final_nn"].max_excess_m.max() * 100, "{:.1f}")
e8 = fl[fl.case.str.startswith("edge 0.8")]
assert (e8.corridor_violation_pct == 0).all()
adv = fl[fl.method == "adversarial"]; advf = fl[fl.method == "adversarial+filter"]
put("AdvExcMin", adv.max_excess_m.min(), "{:.1f}"); put("AdvExcMax", adv.max_excess_m.max(), "{:.1f}")
put("AdvFiltExcMM", advf.max_excess_m.max() * 1000, "{:.1f}")
put("AdvFiltProg", advf.progress_m.min(), "{:.1f}")


# ---------------------------------------------------------------- extra checks used in the text
dg = m[m.method == "dagger"]
put("DaggerRateMin", dg.rate_violation_pct.min(), "{:.2f}"); put("DaggerRateMax", dg.rate_violation_pct.max(), "{:.2f}")
more = [1 - r48[(r48.fold == f) & r48.chosen].score.iloc[0] / r12[(r12.fold == f) & r12.chosen].score.iloc[0]
        for f in ("test_02_13B_Jackal", "test_04_13D_Jackal", "test_05_13D_Jackal")]
put("MoreGeoMin", min(more) * 100, "{:.0f}"); put("MoreGeoMax", max(more) * 100, "{:.0f}")
mv = pd.read_csv(f"{R}/final/mpc_validation.csv")
assert mv.completed.all() and (mv.corridor_violation_pct == 0).all()
put("MPCValWorst", mv.max_ey.max() * 100, "{:.1f}")
hm = m[m.method == "mpc_current"]
ratios = [hm[hm.role == r][c].max() / mt[mt.role == r][c].max() for r in ("test drive", "extra path") for c in ("row_max_ey", "turn_max_ey")]
put("TuneGainMin", min(ratios), "{:.0f}"); put("TuneGainMax", max(ratios), "{:.0f}")
rbm = rb.pivot_table(index="condition", columns="method", values="max_ey", aggfunc="max")
put("RobFiltDiff", (rbm.final - rbm.final_nn).abs().max() * 100, "{:.1f}")
put("RobWorstRatio", (rbm.final / rbm.mpc_tuned).max(), "{:.1f}")
put("RobARatio", max(rbm.loc[c, "final"] / rbm.loc[c, "mpc_tuned"] for c in ("a x0.9", "a x1.1", "tau 0.15")) * 100 - 100, "{:.0f}")
lens = {d: p["path_length_m"] for d, p in paths.items()}
put("PathKmMin", min(lens.values()) / 1000, "{:.1f}"); put("PathKmMax", max(lens.values()) / 1000, "{:.1f}")

# ---------------------------------------------------------------- write macros
with open(f"{OUT}/numbers.tex", "w") as f:
    f.write("% generated by report/make_numbers.py from the result files -- do not edit\n")
    for k, v in V.items():
        f.write(f"\\newcommand{{\\N{k}}}{{{v}}}\n")
json.dump(V, open(f"{OUT}/numbers.json", "w"), indent=1)

# ---------------------------------------------------------------- Table: main comparison
ORDER = [("pure_pursuit", "Pure pursuit", "B"), ("mpc_current", "MPC, hand-set weights", "B"),
         ("mpc_tuned", "MPC, tuned (teacher)", "B"), ("bc", "Behaviour cloning", "L"), ("dagger", "DAgger", "L"),
         ("dagger_posthoc", "DAgger + filter (post hoc)", "L"), ("dfilt_noaug", "Filter-DAgger, real paths only", "L"),
         ("dfilt_last", "+ synthetic paths, last round", "L"), ("dfilt_val", "+ validation-selected round", "L"),
         ("rl12", "+ RL, 12 synthetic paths", "L"), ("final_nn", "Final network alone", "O"),
         ("final", "\\textbf{Final: network + filter}", "O")]


def cm(x):
    return f"{x * 100:.1f}" if x < 10 else f"{x * 100:.0f}"


rows = []
for key, label, grp in ORDER:
    d = m[m.method == key]
    t, e = d[d.role == "test drive"], d[d.role == "extra path"]
    viol = d.corridor_violation_pct.max()
    exc = d.max_excess_m.max()
    vtxt = "0" if viol == 0 else f"{viol:.2f}\\,({exc * 100:.1f})"
    ratio = (d.set_index(["fold", "drive"]).time_s / mt.time_s).max()
    rt = f"{ratio:.2f}"
    med, p99 = d.ms_median.median(), d.ms_p99.max()
    ms = (f"{med * 1000:.0f}\\,\\textmu s" if med < 0.1 else f"{med:.2f}") + " / " + (f"{p99 * 1000:.0f}\\,\\textmu s" if p99 < 0.1 else f"{p99:.1f}")
    done = int(d.completed.sum())
    dtxt = f"{done}/9" if done == 9 else f"\\textcolor{{bad}}{{{done}/9}}"
    rr = f"{d.row_rms_ey.mean() * 1000:.1f} / {d.turn_rms_ey.mean() * 1000:.1f}"
    line = (f"{label} & {dtxt} & {cm(t.row_max_ey.max())} / {cm(t.turn_max_ey.max())} & "
            f"{cm(e.row_max_ey.max())} / {cm(e.turn_max_ey.max())} & {rr} & {vtxt} & {rt} & {ms} \\\\")
    if key == "final":
        line = "\\rowcolor{hl}" + line
    rows.append((grp, line))
with open(f"{OUT}/tab_main.tex", "w") as f:
    f.write("% generated by report/make_numbers.py -- do not edit\n")
    prev = None
    for grp, line in rows:
        if prev is not None and grp != prev:
            f.write("\\midrule\n")
        f.write(line + "\n")
        prev = grp

# ---------------------------------------------------------------- Table: robustness
CONDS = ["nominal", "a x0.9", "a x1.1", "b x0.9", "b x1.1", "tau 0.15", "tau 0.30", "noise"]
LAB = {"nominal": "nominal", "a x0.9": "$a\\times0.9$", "a x1.1": "$a\\times1.1$", "b x0.9": "$b\\times0.9$",
       "b x1.1": "$b\\times1.1$", "tau 0.15": "$\\tau=0.15$\\,s", "tau 0.30": "$\\tau=0.30$\\,s", "noise": "noise"}
pv = rb.pivot_table(index="condition", columns="method", values="max_ey", aggfunc="max")
with open(f"{OUT}/tab_robust.tex", "w") as f:
    f.write("% generated by report/make_numbers.py -- do not edit\n")
    for c in CONDS:
        x, y, z = pv.loc[c, "mpc_tuned"], pv.loc[c, "final_nn"], pv.loc[c, "final"]
        f.write(f"{LAB[c]} & {x * 100:.1f} & {y * 100:.1f} & {z * 100:.1f} \\\\\n")

print(json.dumps(V, indent=1))
