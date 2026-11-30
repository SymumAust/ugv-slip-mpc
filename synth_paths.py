#!/usr/bin/env python3
"""
Synthetic orchard-like reference paths for training-data augmentation (domain randomisation of the
reference geometry). The networks see the path only through the curvature and corridor preview a few
metres ahead, and two training drives contain few distinct turn shapes (fold 04 failed on the tight
headland U-turns of path 01/03). The synthetic paths add many turn shapes to the TRAINING data of
every fold. They are never used for evaluation.

The ranges are fixed from the robot and from generic orchard geometry, NOT from the test paths
(fixed before any run; see PLAN.md):
  row                   straight, 8-40 m                                     (label row,  d = d_row)
  manoeuvre, one of     (label turn, d = d_turn)
    U-turn              two 90-degree arcs to a lane 3-10 m to the left or right, radius 0.8-3 m
                        (limited to half the lane offset), straight between them if any
    headland transit    90-degree arc, straight 10-35 m, 90-degree arc back (same direction = U,
                        opposite = shifted row direction), radius 0.8-3 m
    S-bend              arc +theta then -theta, theta 20-60 degrees, radius 1-4 m
  every change of curvature is a linear ramp (clothoid) of 1-3 m
  minimum radius 0.8 m: the robot can follow it at ~0.8 m/s with |w| <= 1 rad/s
Each path alternates row, manoeuvre, row, ... until it is at least LENGTH_M long and ends on a row.
Geometry is built from kappa(s), integrated to x, y, then passed through paths.arclength_geometry,
so s, psi and kappa are computed exactly like the real paths.

    python synth_paths.py      -> data/paths/synth_00.csv ... synth_11.csv, results/paths/synth.png
"""
import os

import numpy as np
import pandas as pd

import paths

N_PATHS = 12
LENGTH_M = 150.0
SEED = 2026
DS = paths.DS
ROW_M = (8.0, 40.0)
LANE_M = (3.0, 10.0)
TRANSIT_M = (10.0, 35.0)
RADIUS_M = (0.8, 3.0)
S_ANGLE_DEG = (20.0, 60.0)
S_RADIUS_M = (1.0, 4.0)
RAMP_M = (1.0, 3.0)
NAMES = [f"synth_{i:02d}" for i in range(N_PATHS)]


def arc(kappa, angle, ramp):
    """kappa profile (list of (length, k_start, k_end)) turning 'angle' rad at curvature kappa, with
    linear ramps of 'ramp' m in and out; the ramps turn as well, so the constant part is shortened."""
    ramp = min(ramp, abs(angle / kappa))          # a ramp pair alone turns |kappa| * ramp
    const = abs(angle / kappa) - ramp
    return [(ramp, 0.0, kappa), (const, kappa, kappa), (ramp, kappa, 0.0)]


def manoeuvre(rng):
    kind = rng.choice(["uturn", "transit", "sbend"], p=[0.5, 0.25, 0.25])
    side = rng.choice([-1.0, 1.0])
    ramp = rng.uniform(*RAMP_M)
    if kind == "uturn":
        lane = rng.uniform(*LANE_M)
        r = rng.uniform(RADIUS_M[0], min(RADIUS_M[1], lane / 2))
        k = side / r
        prof = arc(k, np.pi / 2, ramp)
        gap = max(lane - 2 * r, 0.0)
        if gap > 0:
            prof.append((gap, 0.0, 0.0))
        prof += arc(k, np.pi / 2, ramp)
    elif kind == "transit":
        r1, r2 = rng.uniform(*RADIUS_M), rng.uniform(*RADIUS_M)
        second = side * rng.choice([-1.0, 1.0])
        prof = arc(side / r1, np.pi / 2, ramp) + [(rng.uniform(*TRANSIT_M), 0.0, 0.0)] + arc(second / r2, np.pi / 2, ramp)
    else:
        th = np.radians(rng.uniform(*S_ANGLE_DEG))
        r = rng.uniform(*S_RADIUS_M)
        prof = arc(side / r, th, ramp) + arc(-side / r, th, ramp)
    return kind, prof


def build(rng):
    segs = [("row", [(rng.uniform(*ROW_M), 0.0, 0.0)])]
    kinds = []
    while sum(L for _, p in segs for L, _, _ in p) < LENGTH_M:
        kind, prof = manoeuvre(rng)
        kinds.append(kind)
        segs.append(("turn", prof))
        segs.append(("row", [(rng.uniform(*ROW_M), 0.0, 0.0)]))
    # kappa and label at a fine step
    h = DS / 10
    k_all, lab = [], []
    for label, prof in segs:
        for L, k0, k1 in prof:
            n = max(int(round(L / h)), 1)
            k_all.append(np.linspace(k0, k1, n, endpoint=False))
            lab += [label] * n
    k = np.concatenate(k_all)
    psi = np.r_[0.0, np.cumsum(k[:-1] * h)]
    x = np.r_[0.0, np.cumsum(np.cos(psi[:-1]) * h)]
    y = np.r_[0.0, np.cumsum(np.sin(psi[:-1]) * h)]
    xs, ys = x[::10], y[::10]
    lab = np.array(lab)[::10]
    s, xf, yf, psif, kappaf, l = paths.arclength_geometry(xs, ys)
    j = np.clip(np.searchsorted(l, s), 0, len(lab) - 1)
    seg = lab[j]
    seg_id = np.r_[0, np.cumsum(seg[1:] != seg[:-1])]
    df = pd.DataFrame(dict(s=np.round(s, 4), x=np.round(xf, 6), y=np.round(yf, 6), psi=np.round(psif, 7),
                           kappa=np.round(kappaf, 6), seg=seg, seg_id=seg_id))
    return df, kinds


def main():
    rng = np.random.default_rng(SEED)
    os.makedirs(paths.OUT_PATHS, exist_ok=True)
    os.makedirs(paths.OUT_RES, exist_ok=True)
    rows, dfs = [], {}
    for name in NAMES:
        df, kinds = build(rng)
        df.to_csv(os.path.join(paths.OUT_PATHS, f"{name}.csv"), index=False)
        dfs[name] = df
        dk = np.gradient(df.kappa.to_numpy(), df.s.to_numpy())
        rows.append(dict(path=name, length_m=round(float(df.s.iloc[-1]), 1), manoeuvres=" ".join(kinds),
                         row_fraction=round(float((df.seg == "row").mean()), 3),
                         kappa_abs_max=round(float(df.kappa.abs().max()), 3),
                         dkappa_ds_abs_max=round(float(np.abs(dk).max()), 3)))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(paths.OUT_RES, "synth_summary.csv"), index=False)
    print(summ.to_string(index=False))
    print(f"total {summ.length_m.sum():.0f} m, {sum(len(r['manoeuvres'].split()) for r in rows)} manoeuvres")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 4, figsize=(16, 11))
    for ax, (name, df) in zip(axs.ravel(), dfs.items()):
        r = df.seg == "row"
        ax.plot(df.x, df.y, color="0.8", lw=4)
        ax.plot(df.x.where(r), df.y.where(r), "b-", lw=1.2, label="row")
        ax.plot(df.x.where(~r), df.y.where(~r), "r-", lw=1.2, label="turn")
        ax.plot(df.x.iloc[0], df.y.iloc[0], "ko", ms=4)
        ax.set_aspect("equal"); ax.set_title(f"{name}  ({df.s.iloc[-1]:.0f} m, max|κ| {df.kappa.abs().max():.2f})", fontsize=9)
        ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=8)
    fig.suptitle("Synthetic training paths (rows blue, turns red; black dot = start)")
    fig.tight_layout(); fig.savefig(os.path.join(paths.OUT_RES, "synth.png"), dpi=100); plt.close(fig)


if __name__ == "__main__":
    main()
