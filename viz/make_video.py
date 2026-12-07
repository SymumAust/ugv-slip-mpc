"""Comparison video (1280x720, 30 fps, H.264) from the re-simulated logs in viz/data/.

Run (after viz/simulate_scenes.py):
    python viz/make_video.py                 # full render -> viz/ugv_comparison.mp4
    python viz/make_video.py --preview       # a few full-size PNG frames -> viz/preview/
Every number on screen is read from viz/data/*.csv.gz or results/final/*.csv at render time.
"""
import argparse
import os
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
DATA, TMP = os.path.join(HERE, "data"), os.path.join(HERE, "_scenes")
W, H, FPS = 1280, 720, 30
ENC = ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", str(FPS)]

for f in font_manager.findSystemFonts():
    if "Inter" in os.path.basename(f):
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 13})

BG, PANEL, FG, MUTED, GRID = "#0f1720", "#16212d", "#e8edf2", "#8a99a8", "#243241"
BAND = "#1d3a2c"
COL = {"mpc_tuned": "#e8edf2", "final": "#2ed3b7", "dfilt_last": "#ff8a3d", "dagger_posthoc": "#ff8a3d",
       "adversarial": "#ff5d6c", "adversarial+filter": "#2ed3b7"}
LAB = {"mpc_tuned": "MPC (teacher, IPOPT)", "final": "Final: network + safety filter",
       "dfilt_last": "Filter-DAgger, last round", "dagger_posthoc": "DAgger + filter (post hoc)",
       "adversarial": "Adversarial command, no filter", "adversarial+filter": "Adversarial command + filter"}
ROBOT_L, ROBOT_W = 0.508, 0.430          # Clearpath Jackal footprint (m)


# ------------------------------------------------------------------ helpers
def load(scene, key):
    L = pd.read_csv(os.path.join(DATA, f"{scene}_{key}.csv.gz"))
    L["psi_u"] = np.unwrap(L.psi.to_numpy())
    return L


def at(L, t, col):
    return float(np.interp(t, L.t.to_numpy(), L[col].to_numpy()))


def robot_xy(x, y, psi, k=1.0):
    c, s = np.cos(psi), np.sin(psi)
    pts = k * np.array([[ROBOT_L / 2, ROBOT_W / 2], [ROBOT_L / 2, -ROBOT_W / 2], [-ROBOT_L / 2, -ROBOT_W / 2],
                        [-ROBOT_L / 2, ROBOT_W / 2], [ROBOT_L / 2 + 0.12, 0.0]])
    pts = pts[[0, 4, 1, 2, 3]]
    return np.c_[x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1]]


def corridor(path):
    import sim
    P = sim.Path(path)
    nx, ny = -np.sin(P.psi), np.cos(P.psi)
    return P, (P.x + P.d * nx, P.y + P.d * ny), (P.x - P.d * nx, P.y - P.d * ny)


def new_fig():
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    return fig


def grab(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:, :, :3]


class Writer:
    """One encoded file per scene; written to a temporary .mp4, renamed when ffmpeg exits 0."""

    def __init__(self, name):
        self.final = os.path.join(TMP, f"{name}.mp4")
        self.tmp = os.path.join(TMP, f"{name}.part.mp4")
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", *ENC, self.tmp],
                                  stdin=subprocess.PIPE)
        self.n = 0

    def add(self, frame):
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.n += 1

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {self.final}")
        os.replace(self.tmp, self.final)
        return self.final


def fade(frame, i, n, k=12):
    a = min(1.0, (i + 1) / k, (n - i) / k)
    return frame if a >= 1 else (frame * a).astype(np.uint8)


def header(fig, title, sub, tag):
    fig.text(0.03, 0.935, title, color=FG, fontsize=24, weight="bold", va="center")
    fig.text(0.03, 0.885, sub, color=MUTED, fontsize=13, va="center")
    fig.text(0.97, 0.935, tag, color=BG, fontsize=12, weight="bold", ha="right", va="center",
             bbox=dict(boxstyle="round,pad=0.45", fc="#2ed3b7", ec="none"))


# ------------------------------------------------------------------ driving scenes
class DriveScene:
    """Race view: all robots on one map (camera on `follow`), readout cards on the right, a minimap with
    every robot, edge arrows for robots outside the view, and name tags (merged when robots overlap)."""

    def __init__(self, name, scene, path, keys, t0, t1, speed, title, sub, tag, view=(11.0, 5.65),
                 follow="final", fixed=None, ey_lim=1.15, note=None, **_):
        self.name, self.keys, self.t0, self.t1, self.speed = name, keys, t0, t1, speed
        self.logs = {k: load(scene, k) for k in keys}
        self.s0 = {k: at(L, t0, "s") for k, L in self.logs.items()}
        self.P, self.left, self.right = corridor(path)
        self.view, self.follow = view, follow
        self.n = int(round((t1 - t0) / speed * FPS))
        fig = self.fig = new_fig()
        header(fig, title, sub, tag)
        ax = self.ax = fig.add_axes([0.03, 0.30, 0.62, 0.54], facecolor=PANEL)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ss = np.concatenate([L.s[(L.t >= t0) & (L.t <= t1)].to_numpy() for L in self.logs.values()])
        seg = (self.P.s >= ss.min() - 25) & (self.P.s <= ss.max() + 25)
        lx, ly, rx, ry = self.left[0][seg], self.left[1][seg], self.right[0][seg], self.right[1][seg]
        quads = [[(lx[j], ly[j]), (lx[j + 1], ly[j + 1]), (rx[j + 1], ry[j + 1]), (rx[j], ry[j])] for j in range(len(lx) - 1)]
        ax.add_collection(PolyCollection(quads, facecolors=BAND, edgecolors=BAND, linewidths=0.6, zorder=0))
        row = self.P.is_row[seg]
        for bx_, by_ in ((lx, ly), (rx, ry)):
            ax.plot(np.where(row, bx_, np.nan), np.where(row, by_, np.nan), color="#3f7d5c", lw=1.2, zorder=1)
        ax.plot(self.P.x[seg], self.P.y[seg], color=MUTED, lw=0.9, ls=(0, (4, 4)), zorder=1)
        if fixed == "auto":
            xs = np.concatenate([L.x[(L.t >= t0) & (L.t <= t1)] for L in self.logs.values()])
            ys = np.concatenate([L.y[(L.t >= t0) & (L.t <= t1)] for L in self.logs.values()])
            fixed = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2)
        self.fixed = fixed
        self.trail, self.body, self.tags, self.arrows = {}, {}, [], {}
        for k in keys:
            mpc = k == "mpc_tuned"
            z = 6 if mpc else (5 if k in ("final", "adversarial+filter") else 4)
            self.trail[k], = ax.plot([], [], color=COL[k], lw=1.5 if mpc else 2.4, zorder=z - 2,
                                     ls=(0, (3, 2)) if mpc else "-")
            self.body[k] = ax.add_patch(Polygon(robot_xy(0, 0, 0), closed=True, zorder=z,
                                                fc="none" if mpc else COL[k], ec=COL[k] if mpc else BG,
                                                lw=2.0 if mpc else 1.0))
            self.arrows[k] = ax.text(0, 0, "", color=COL[k], fontsize=11, weight="bold", zorder=12, visible=False,
                                     bbox=dict(boxstyle="round,pad=0.3", fc=BG, ec=COL[k], lw=1.2))
        for _ in keys:
            self.tags.append(ax.text(0, 0, "", color=FG, fontsize=10.5, weight="bold", ha="center", va="bottom",
                                     zorder=11, visible=False, bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec=GRID, lw=1.2)))
        ax.text(0.012, 0.03, "green = allowed corridor (±1 m rows, ±2 m headlands)  ·  dashed = reference path"
                + ("  ·  MPC drawn as outline" if "mpc_tuned" in keys else ""),
                transform=ax.transAxes, color=MUTED, fontsize=9.5, zorder=9)
        self.sbar, = ax.plot([], [], color=FG, lw=2, zorder=9, solid_capstyle="butt")
        self.sbar_t = ax.text(0, 0, "2 m", color=FG, fontsize=10, ha="center", zorder=9)
        self.mm = None
        if fixed is None:          # minimap only when the camera moves
            mm = self.mm = fig.add_axes([0.495, 0.655, 0.15, 0.18], facecolor=BG)
            mm.set_aspect("equal", adjustable="datalim"); mm.set_xticks([]); mm.set_yticks([])
            for sp in mm.spines.values():
                sp.set_color(GRID)
            mm.plot(self.P.x[seg], self.P.y[seg], color="#3f7d5c", lw=1.0)
            allx = np.concatenate([L.x[(L.t >= t0) & (L.t <= t1)] for L in self.logs.values()])
            ally = np.concatenate([L.y[(L.t >= t0) & (L.t <= t1)] for L in self.logs.values()])
            pad = 2.0
            mm.set_xlim(allx.min() - pad, allx.max() + pad); mm.set_ylim(ally.min() - pad, ally.max() + pad)
            self.mdot = {k: mm.plot([], [], "o", ms=5 if k != "mpc_tuned" else 7, mfc=COL[k] if k != "mpc_tuned" else "none",
                                    mec=COL[k], mew=1.5, zorder=4 if k == "mpc_tuned" else 3)[0] for k in keys}
            self.mview = mm.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec=MUTED, lw=1.0, zorder=2))
            mm.text(0.04, 0.9, "overview", transform=mm.transAxes, color=MUTED, fontsize=8.5, va="top")
        # readout cards
        self.read = {}
        y = 0.80
        for k in keys:
            fig.patches.append(Rectangle((0.675, y - 0.135), 0.295, 0.15, transform=fig.transFigure, fc=PANEL, ec=GRID, lw=1))
            fig.patches.append(Rectangle((0.675, y - 0.135), 0.006, 0.15, transform=fig.transFigure, fc=COL[k], ec="none"))
            fig.text(0.692, y - 0.005, LAB[k], color=FG, fontsize=13, weight="bold", va="top")
            vals = []
            for cx, lab in ((0.692, "error now"), (0.785, "worst so far"), (0.878, "progress")):
                fig.text(cx, y - 0.058, lab, color=MUTED, fontsize=10, va="top")
                vals.append(fig.text(cx, y - 0.080, "", color=COL[k] if cx < 0.7 else FG, fontsize=18, weight="bold", va="top"))
            self.read[k] = vals
            y -= 0.17
        self.clock = fig.text(0.97, 0.885, "", color=MUTED, fontsize=13, ha="right", va="center")
        # e_y strip
        bx = fig.add_axes([0.07, 0.065, 0.90, 0.19], facecolor=PANEL)
        Lr = self.logs[keys[0]]
        m = (Lr.t >= t0) & (Lr.t <= t1)
        bx.fill_between(Lr.t[m], -Lr.d[m], Lr.d[m], color=BAND, step="mid", lw=0)
        bx.axhline(0, color=GRID, lw=1)
        bx.set_xlim(t0, t1); bx.set_ylim(-ey_lim, ey_lim)
        bx.tick_params(colors=MUTED, labelsize=10)
        for sp in bx.spines.values():
            sp.set_color(GRID)
        bx.set_ylabel("lateral error (m)", color=MUTED, fontsize=10)
        bx.set_xlabel("simulation time (s)", color=MUTED, fontsize=10, labelpad=1)
        self.line = {}
        for k in keys:
            mpc = k == "mpc_tuned"
            self.line[k], = bx.plot([], [], color=COL[k], lw=1.3 if mpc else 1.9, ls=(0, (2, 1.5)) if mpc else "-",
                                    zorder=4 if mpc else 3)
        self.cursor = bx.axvline(t0, color=MUTED, lw=1)
        full = {}
        for k, L in self.logs.items():                 # whole-run figures from the logs, for the notes
            i_ = int(L.e_y.abs().idxmax())
            full[f"full_{k}"] = fmt(float(L.e_y.abs().max())); full[f"tfull_{k}"] = f"{float(L.t[i_]):.0f}"
        self.note_spec = [(ta, s_.format(**full)) for ta, s_ in (note or [])]
        self.note = ax.text(0.015, 0.965, "", transform=ax.transAxes, color=FG, fontsize=12.5, va="top", zorder=10,
                            linespacing=1.4, bbox=dict(boxstyle="round,pad=0.5", fc=BG, ec=GRID, alpha=0.92))
        self.offscreen_frames = 0

    def frame(self, i):
        t = self.t0 + (self.t1 - self.t0) * i / max(1, self.n - 1)
        pos, prog = {}, {}
        for k, L in self.logs.items():
            tk = min(t, float(L.t.iloc[-1]))
            x, y, p = at(L, tk, "x"), at(L, tk, "y"), at(L, tk, "psi_u")
            pos[k] = (x, y); prog[k] = at(L, tk, "s") - self.s0[k]
            self.body[k].set_xy(robot_xy(x, y, p, 1.35 if k == "mpc_tuned" else 1.0))   # MPC: ring around its spot
            m = (L.t >= max(self.t0, tk - 20)) & (L.t <= tk)
            self.trail[k].set_data(np.r_[L.x[m], x], np.r_[L.y[m], y])
            mm = (L.t >= self.t0) & (L.t <= tk)
            ey = np.r_[L.e_y[mm], at(L, tk, "e_y")]
            self.line[k].set_data(np.r_[L.t[mm], tk], ey)
            now, mx, pr = self.read[k]
            now.set_text(fmt(abs(ey[-1]))); mx.set_text(fmt(np.abs(ey).max())); pr.set_text(f"{prog[k]:.1f} m")
            if self.mm is not None:
                self.mdot[k].set_data([x], [y])
        if self.fixed is not None:
            cx, cy = self.fixed
        else:
            L = self.logs[self.follow]
            ts = np.linspace(t - 1.0, t + 1.0, 21)
            cx = float(np.mean(np.interp(ts, L.t, L.x))); cy = float(np.mean(np.interp(ts, L.t, L.y)))
        vw, vh = self.view
        x0, x1, y0, y1 = cx - vw / 2, cx + vw / 2, cy - vh / 2, cy + vh / 2
        self.ax.set_xlim(x0, x1); self.ax.set_ylim(y0, y1)
        if self.mm is not None:
            self.mview.set_bounds(x0, y0, vw, vh)
        sx, sy = x1 - 0.6 - 2.0, y0 + 0.55
        self.sbar.set_data([sx, sx + 2.0], [sy, sy]); self.sbar_t.set_position((sx + 1.0, sy + 0.18))
        # tags (merged when robots are within 0.6 m) and edge arrows for robots outside the view
        inside = {k: (x0 + 0.3 < x < x1 - 0.3 and y0 + 0.3 < y < y1 - 0.3) for k, (x, y) in pos.items()}
        groups = []
        for k in self.keys:
            if not inside[k]:
                continue
            for g in groups:
                if np.hypot(pos[k][0] - pos[g[0]][0], pos[k][1] - pos[g[0]][1]) < 0.6:
                    g.append(k); break
            else:
                groups.append([k])
        short = {"mpc_tuned": "MPC", "final": "Final", "dfilt_last": "Filter-DAgger", "dagger_posthoc": "DAgger post hoc",
                 "adversarial": "No filter", "adversarial+filter": "With filter"}
        for tg in self.tags:
            tg.set_visible(False)
        ref = self.follow if self.fixed is None else None
        for k, (x, y) in pos.items():
            a = self.arrows[k]
            if inside[k]:
                a.set_visible(False); continue
            self.offscreen_frames += 1
            ang = np.arctan2(y - cy, x - cx)
            ch = "→←↑↓"[[abs(ang) < np.pi / 4, abs(ang) > 3 * np.pi / 4, np.pi / 4 <= ang <= 3 * np.pi / 4, True].index(True)]
            m_ = 0.06
            ax_ = np.clip((x - x0) / vw, m_, 1 - m_); ay_ = np.clip((y - y0) / vh, 0.14, 0.60)   # clear of the note, minimap and legend
            ha = "left" if ax_ < 0.3 else "right" if ax_ > 0.7 else "center"
            lab = short[k]
            if ref is not None:
                dprog = prog[ref] - prog[k]
                lab += f" · {abs(dprog):.0f} m {'behind' if dprog > 0 else 'ahead'}"
            a.set_text(f"{ch} {lab}" if ch in "←↑↓" else f"{lab} {ch}")
            a.set_transform(self.ax.transAxes); a.set_position((ax_, ay_)); a.set_ha(ha)
            a.set_va("center"); a.set_visible(True)
        rend = self.fig.canvas.get_renderer()
        placed = [self.body[k].get_window_extent(rend).padded(3) for k in self.keys if inside[k]]
        placed += [self.arrows[k].get_window_extent(rend).padded(4) for k in self.keys if self.arrows[k].get_visible()]
        inv = self.ax.transData.inverted()
        for tg, g in zip(self.tags, groups):
            gx = np.mean([pos[k][0] for k in g]); gy = max(pos[k][1] for k in g)
            txt = " + ".join(short[k] for k in g) + (" (overlapping)" if len(g) > 1 else "")
            tg.set_text(txt); tg.set_position((gx, gy + 0.45)); tg.set_visible(True)
            tg.get_bbox_patch().set_edgecolor(COL[g[-1]])
            for _ in range(6):                       # lift a tag until it no longer touches an earlier one
                bb = tg.get_window_extent(rend).expanded(1.0, 1.0).padded(6)
                hit = next((q for q in placed if bb.overlaps(q)), None)
                if hit is None:
                    break
                _, ytop = inv.transform((0, hit.y1 + 8)); _, ybot = inv.transform((0, bb.y0))
                x_, y_ = tg.get_position(); tg.set_position((x_, y_ + (ytop - ybot)))
            placed.append(tg.get_window_extent(rend).padded(6))
        self.cursor.set_xdata([t, t])
        self.clock.set_text(f"t = {t:5.1f} s   ·   {self.speed:g}× real time")
        txt = ""
        for (ta, s_) in self.note_spec:
            if t >= ta:
                txt = s_
        self.note.set_text(txt); self.note.set_visible(bool(txt))
        return grab(self.fig)

    def render(self, w):
        for i in range(self.n):
            w.add(fade(self.frame(i), i, self.n))


def fmt(v):
    return f"{v * 100:.1f} cm" if v < 0.995 else f"{v:.3f} m"


# ------------------------------------------------------------------ cards
def text_card(name, lines, seconds, w):
    n = int(seconds * FPS)
    fig = new_fig()
    arts = []
    for (y, s, size, color, weight, t_in) in lines:
        arts.append((fig.text(0.5, y, s, color=color, fontsize=size, weight=weight, ha="center", va="center"), t_in))
    for i in range(n):
        t = i / FPS
        for a, t_in in arts:
            a.set_alpha(float(np.clip((t - t_in) / 0.5, 0, 1)))
        w.add(fade(grab(fig), i, n))
    plt.close(fig)


def end_card(w, seconds=9.0):
    import json
    N = json.load(open(os.path.join(ROOT, "report/numbers.json")))   # the report's own numbers, same definitions
    g = pd.read_csv(os.path.join(ROOT, "results/final/main.csv")).query("method == 'final'")
    done = f"{int(g.completed.sum())}/{len(g)}"
    viol = g.corridor_violation_pct.max() + g.rate_violation_pct.max()
    tiles = [(done, "runs completed\n(3 folds × 3 paths)"),
             ("0" if viol == 0 else f"{viol:.2f}%", "corridor + rate-limit\nviolations"),
             (f"{N['FinalRowRMSmm']} vs {N['MPCRowRMSmm']} mm", "mean RMS lateral error on rows\n(final vs MPC)"),
             (f"{N['SpeedMed']}×", "faster than the MPC\n(median per step)")]
    n = int(seconds * FPS)
    fig = new_fig()
    fig.text(0.5, 0.86, "What the final controller achieves", color=FG, fontsize=28, weight="bold", ha="center")
    arts = []
    for j, (big, small) in enumerate(tiles):
        x = 0.05 + j * 0.23
        r = Rectangle((x, 0.40), 0.21, 0.32, transform=fig.transFigure, fc=PANEL, ec=GRID, lw=1)
        fig.patches.append(r)
        a1 = fig.text(x + 0.105, 0.60, big, color="#2ed3b7", fontsize=27 if len(big) < 8 else 19, weight="bold",
                      ha="center", va="center")
        a2 = fig.text(x + 0.105, 0.48, small, color=MUTED, fontsize=12, ha="center", va="center", linespacing=1.4)
        arts += [(r, 0.3 + 0.35 * j), (a1, 0.3 + 0.35 * j), (a2, 0.3 + 0.35 * j)]
    lim = fig.text(0.5, 0.27, f"Honest limit: hardest unseen run (fold 05, path 01): worst error {N['FoldFivePathOne']} cm vs "
                   f"MPC {N['FoldFivePathOneMPC']} cm, still well inside the ±1 m corridor.",
                   color=FG, fontsize=13, ha="center")
    src = fig.text(0.5, 0.12, "Simulation of a Clearpath Jackal with slip and actuator lag identified from CitrusFarm data · "
                   "leave-one-drive-out evaluation\nMO89905 term project · MD SYMUM HOSSAIN · KAIST",
                   color=MUTED, fontsize=11, ha="center", linespacing=1.5)
    arts += [(lim, 2.0), (src, 2.4)]
    for i in range(n):
        t = i / FPS
        for a, t_in in arts:
            a.set_alpha(float(np.clip((t - t_in) / 0.5, 0, 1)))
        w.add(fade(grab(fig), i, n))
    plt.close(fig)


def timing_scene(w, seconds=9.0):
    tim = pd.read_csv(os.path.join(ROOT, "results/final/timing.csv")).set_index("method")
    rows = [("mpc_tuned", "MPC (IPOPT, N = 20)", "#e8edf2"), ("final", "Network + safety filter", "#2ed3b7"),
            ("final_nn", "Network alone", "#7fb3ff")]
    n = int(seconds * FPS)
    fig = new_fig()
    header(fig, "Compute time per control step", "Same machine, same Python stack · median and 99th percentile over all test runs",
           "SPEED")
    axes = [fig.add_axes([0.24, 0.47, 0.70, 0.30], facecolor=BG), fig.add_axes([0.24, 0.10, 0.70, 0.30], facecolor=BG)]
    stat = [("ms_median", "median"), ("ms_p99", "99th percentile")]
    bars = []
    for ax, (col, nm) in zip(axes, stat):
        vmax = tim.loc[[r[0] for r in rows], col].max()
        ax.set_xlim(0, vmax * 1.32); ax.set_ylim(-0.6, len(rows) - 0.4); ax.invert_yaxis()
        ax.axis("off")
        ax.text(-0.02, 1.08, nm, transform=ax.transAxes, color=MUTED, fontsize=13, ha="right")
        for j, (k, lab, c) in enumerate(rows):
            v = float(tim.loc[k, col])
            b = ax.barh(j, 0, height=0.62, color=c)[0]
            fig.text(0.225, 0, "", alpha=0)
            ax.text(-vmax * 0.02, j, lab, color=FG, fontsize=13, ha="right", va="center")
            t = ax.text(0, j, "", color=FG, fontsize=13, weight="bold", va="center")
            bars.append((b, t, v, vmax, k, col))
    ref = {c: float(tim.loc["mpc_tuned", c]) for c, _ in stat}
    for i in range(n):
        tt = i / FPS
        g = float(np.clip((tt - 0.6) / 1.6, 0, 1)); g = 1 - (1 - g) ** 3
        for b, t, v, vmax, k, col in bars:
            b.set_width(v * g)
            if g > 0.02:
                lab = f"{v * g:.2f} ms" if v >= 0.1 else f"{v * g * 1000:.0f} µs"
                if g >= 1 and k != "mpc_tuned":
                    lab += f"   ({ref[col] / v:.1f}× faster)" if ref[col] / v < 100 else f"   ({ref[col] / v:.0f}× faster)"
                t.set_text(lab); t.set_x(v * g + vmax * 0.015)
        w.add(fade(grab(fig), i, n))
    plt.close(fig)


def title_card(w):
    text_card("s0", [(0.60, "Fast approximate MPC with a safety filter", 30, FG, "bold", 0.2),
                     (0.52, "for orchard-row tracking of a skid-steer UGV", 22, FG, "normal", 0.5),
                     (0.38, "What the comparison shows: accuracy close to the MPC, 7× less compute per step, and a safety filter that keeps the corridor",
                      13, "#2ed3b7", "normal", 1.2),
                     (0.30, "MO89905 term project · MD SYMUM HOSSAIN · KAIST", 12, MUTED, "normal", 1.5)], 5.0, w)


# ------------------------------------------------------------------ assembly
def scenes():
    return [
        ("s1", lambda: DriveScene(
            "s1", "f02p01", "01_13B_Jackal", ["mpc_tuned", "dfilt_last", "final"], 24.0, 72.0, 2.0,
            "Same path, three controllers",
            "Fold 02 (trained without this drive) · reference path 01 · identical plant, start and speed limits",
            "1 / 3  IMITATION ALONE IS NOT ENOUGH", view=(11.0, 5.65),
            note=[(24.0, "All three start together on the same row."),
                  (31.0, "After the first headland the last filter-DAgger\nround starts to oscillate and falls behind."),
                  (50.0, "The final network (validation selection + RL)\nstays on the MPC's line: the two overlap."),
                  (62.0, "Filter-DAgger's worst on this path, {full_dfilt_last},\ncomes later (t = {tfull_dfilt_last} s), beyond this clip.")])),
        ("s2", lambda: DriveScene(
            "s2", "f05p01", "01_13B_Jackal", ["mpc_tuned", "dagger_posthoc", "final"], 26.0, 44.0, 1.0,
            "Leaving a headland turn",
            "Fold 05 · reference path 01 · the hardest unseen case for every learned controller",
            "2 / 3  THE HARDEST CASE", view=(11.0, 5.65),
            note=[(26.0, "Leaving the headland onto a row\n(corridor ±1 m)."),
                  (32.0, "DAgger with a filter added afterwards is\npushed to the corridor edge (≈1 m)."),
                  (37.0, "Final controller: 11 cm worst case here,\nits largest error anywhere.")])),
        ("s3", lambda: DriveScene(
            "s3", "adv05", "05_13D_Jackal", ["adversarial", "adversarial+filter"], 0.0, 10.0, 1.0,
            "What if the network goes wrong?",
            "A deliberately bad proposer always commands v = 1.6 m/s, ω = 1.0 rad/s · drive 05, 15 m into a row",
            "3 / 3  SAFETY FILTER", view=(13.0, 6.68), fixed="auto", ey_lim=3.2,
            note=[(0.0, "Both robots get the same bad command."), (1.5, "Without the filter the robot turns\nstraight out of the row."),
                  (3.0, "With the filter it is held at the corridor\nedge (at most 2.6 mm beyond).")])),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--only", choices=["s0", "s5"], help="re-render only a card scene and re-join")
    args = ap.parse_args()
    if args.preview:
        out = os.path.join(HERE, "preview"); os.makedirs(out, exist_ok=True)
        picks = {"s1": [0.02, 0.3, 0.6, 0.97], "s2": [0.2, 0.45, 0.8], "s3": [0.3, 0.9]}
        for name, mk in scenes():
            sc = mk()
            for f in picks[name]:
                i = int(f * (sc.n - 1))
                plt.imsave(os.path.join(out, f"{name}_{int(f * 100)}.png"), sc.frame(i))
            plt.close(sc.fig)
        os.makedirs(TMP, exist_ok=True)
        print("preview frames in", out)
        return
    if args.only:
        w = Writer(args.only); (title_card if args.only == "s0" else end_card)(w); w.close()
        files = [os.path.join(TMP, f"s{i}.mp4") for i in range(6)]
        return join(files)
    if os.path.isdir(TMP):
        shutil.rmtree(TMP)
    os.makedirs(TMP)
    files = []
    w = Writer("s0")
    title_card(w)
    files.append(w.close())
    for name, mk in scenes():
        sc = mk(); w = Writer(name); sc.render(w); files.append(w.close()); plt.close(sc.fig)
        print(name, "done", w.n, "frames", flush=True)
    w = Writer("s4"); timing_scene(w); files.append(w.close())
    w = Writer("s5"); end_card(w); files.append(w.close())
    join(files)


def join(files):
    lst = os.path.join(TMP, "list.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{p}'\n" for p in files)
    out = os.path.join(HERE, "ugv_comparison.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                    "-movflags", "+faststart", out], check=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
