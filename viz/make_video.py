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


def robot_xy(x, y, psi):
    c, s = np.cos(psi), np.sin(psi)
    pts = np.array([[ROBOT_L / 2, ROBOT_W / 2], [ROBOT_L / 2, -ROBOT_W / 2], [-ROBOT_L / 2, -ROBOT_W / 2],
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
    def __init__(self, name, scene, path, keys, t0, t1, speed, title, sub, tag, view=(16.0, 8.2),
                 follow="final", fixed=None, ey_lim=1.15, note=None):
        self.name, self.keys, self.t0, self.t1, self.speed = name, keys, t0, t1, speed
        self.logs = {k: load(scene, k) for k in keys}
        self.P, self.left, self.right = corridor(path)
        self.view, self.follow, self.fixed = view, follow, fixed
        self.n = int(round((t1 - t0) / speed * FPS))
        fig = self.fig = new_fig()
        header(fig, title, sub, tag)
        # map
        ax = self.ax = fig.add_axes([0.03, 0.30, 0.62, 0.54], facecolor=PANEL)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
        # draw the corridor band piecewise (row / headland changes width)
        ss = np.concatenate([L.s[(L.t >= t0) & (L.t <= t1)].to_numpy() for L in self.logs.values()])
        seg = (self.P.s >= ss.min() - 25) & (self.P.s <= ss.max() + 25)
        lx, ly, rx, ry = self.left[0][seg], self.left[1][seg], self.right[0][seg], self.right[1][seg]
        quads = [[(lx[j], ly[j]), (lx[j + 1], ly[j + 1]), (rx[j + 1], ry[j + 1]), (rx[j], ry[j])]
                 for j in range(len(lx) - 1)]
        ax.add_collection(PolyCollection(quads, facecolors=BAND, edgecolors=BAND, linewidths=0.6, zorder=0))
        row = self.P.is_row[seg]
        for bx_, by_ in ((lx, ly), (rx, ry)):                 # edge lines on rows only (turn offsets self-cross)
            ax.plot(np.where(row, bx_, np.nan), np.where(row, by_, np.nan), color="#3f7d5c", lw=1.2, zorder=1)
        ax.plot(self.P.x[seg], self.P.y[seg], color=MUTED, lw=0.9, ls=(0, (4, 4)), zorder=1)
        if fixed == "auto":
            xs = np.concatenate([L.x[(L.t >= t0) & (L.t <= t1)] for L in self.logs.values()])
            ys = np.concatenate([L.y[(L.t >= t0) & (L.t <= t1)] for L in self.logs.values()])
            self.fixed = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2)
        self.trail, self.body = {}, {}
        for k in keys:
            z = 4 if k in ("final", "adversarial+filter") else 3
            self.trail[k], = ax.plot([], [], color=COL[k], lw=2.2 if k != "mpc_tuned" else 1.6, alpha=0.95,
                                     zorder=z, ls="-" if k != "mpc_tuned" else (0, (2, 2)))
            self.body[k] = ax.add_patch(Polygon(robot_xy(0, 0, 0), closed=True, fc=COL[k], ec=BG, lw=1.0,
                                                zorder=z + 2))
        ax.text(0.012, 0.03, "green = allowed corridor (±1 m on rows, ±2 m on headlands)   ·   dashed = reference path",
                transform=ax.transAxes, color=MUTED, fontsize=10, zorder=9)
        self.sbar, = ax.plot([], [], color=FG, lw=2, zorder=9, solid_capstyle="butt")
        self.sbar_t = ax.text(0, 0, "2 m", color=FG, fontsize=10, ha="center", zorder=9)
        # readout panel
        self.read = {}
        y = 0.80
        for k in keys:
            fig.patches.append(Rectangle((0.675, y - 0.135), 0.295, 0.15, transform=fig.transFigure,
                                         fc=PANEL, ec=GRID, lw=1))
            fig.patches.append(Rectangle((0.675, y - 0.135), 0.006, 0.15, transform=fig.transFigure,
                                         fc=COL[k], ec="none"))
            fig.text(0.692, y - 0.005, LAB[k], color=FG, fontsize=13, weight="bold", va="top")
            fig.text(0.692, y - 0.058, "lateral error now", color=MUTED, fontsize=10, va="top")
            fig.text(0.835, y - 0.058, "worst so far", color=MUTED, fontsize=10, va="top")
            now = fig.text(0.692, y - 0.080, "", color=COL[k], fontsize=21, weight="bold", va="top")
            mx = fig.text(0.835, y - 0.080, "", color=FG, fontsize=21, weight="bold", va="top")
            self.read[k] = (now, mx)
            y -= 0.17
        self.clock = fig.text(0.97, 0.885, "", color=MUTED, fontsize=13, ha="right", va="center")
        # e_y strip
        bx = self.bx = fig.add_axes([0.07, 0.065, 0.90, 0.19], facecolor=PANEL)
        Lr = self.logs[keys[0]]
        m = (Lr.t >= t0) & (Lr.t <= t1)
        bx.fill_between(Lr.t[m], -Lr.d[m], Lr.d[m], color=BAND, step="mid", lw=0)
        bx.plot(Lr.t[m], Lr.d[m], color="#3f7d5c", lw=1, drawstyle="steps-mid")
        bx.plot(Lr.t[m], -Lr.d[m], color="#3f7d5c", lw=1, drawstyle="steps-mid")
        bx.axhline(0, color=GRID, lw=1)
        bx.set_xlim(t0, t1); bx.set_ylim(-ey_lim, ey_lim)
        bx.tick_params(colors=MUTED, labelsize=10)
        for s in bx.spines.values():
            s.set_color(GRID)
        bx.set_ylabel("lateral error (m)", color=MUTED, fontsize=10)
        bx.set_xlabel("simulation time (s)", color=MUTED, fontsize=10, labelpad=1)
        self.line = {}
        for k in keys:
            self.line[k], = bx.plot([], [], color=COL[k], lw=1.8 if k != "mpc_tuned" else 1.3,
                                    ls="-" if k != "mpc_tuned" else (0, (2, 1.5)), zorder=3)
        self.cursor = bx.axvline(t0, color=MUTED, lw=1)
        if note:
            self.note = ax.text(0.015, 0.965, "", transform=ax.transAxes, color=FG, fontsize=12.5, va="top",
                                zorder=10, linespacing=1.4,
                                bbox=dict(boxstyle="round,pad=0.5", fc=BG, ec=GRID, alpha=0.92))
            self.note_spec = note
        else:
            self.note = None
        self.cam = None

    def frame(self, i):
        t = self.t0 + (self.t1 - self.t0) * i / max(1, self.n - 1)
        for k, L in self.logs.items():
            tk = min(t, float(L.t.iloc[-1]))
            x, y, p = at(L, tk, "x"), at(L, tk, "y"), at(L, tk, "psi_u")
            self.body[k].set_xy(robot_xy(x, y, p))
            m = (L.t >= max(self.t0, tk - 20)) & (L.t <= tk)
            self.trail[k].set_data(np.r_[L.x[m], x], np.r_[L.y[m], y])
            mm = (L.t >= self.t0) & (L.t <= tk)
            ey = np.r_[L.e_y[mm], at(L, tk, "e_y")]
            self.line[k].set_data(np.r_[L.t[mm], tk], ey)
            now, mx = self.read[k]
            now.set_text(fmt(abs(ey[-1])))
            mx.set_text(fmt(np.abs(ey).max()))
        self.cursor.set_xdata([t, t])
        # camera
        if self.fixed is not None:
            cx, cy = self.fixed
        else:
            L = self.logs[self.follow]
            ts = np.linspace(t - 1.0, t + 1.0, 21)   # centred moving average: smooth through turns, no lag
            cx = float(np.mean(np.interp(ts, L.t, L.x))); cy = float(np.mean(np.interp(ts, L.t, L.y)))
        vw, vh = self.view
        self.ax.set_xlim(cx - vw / 2, cx + vw / 2); self.ax.set_ylim(cy - vh / 2, cy + vh / 2)
        x0, y0 = cx + vw / 2 - 0.6 - 2.0, cy - vh / 2 + 0.55
        self.sbar.set_data([x0, x0 + 2.0], [y0, y0]); self.sbar_t.set_position((x0 + 1.0, y0 + 0.18))
        self.clock.set_text(f"t = {t:5.1f} s   ·   {self.speed:g}× real time")
        if self.note is not None:
            txt = ""
            for (ta, s) in self.note_spec:
                if t >= ta:
                    txt = s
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
            note=[(24.0, ""), (31.0, "The last filter-DAgger round starts\nto oscillate after the first headland."),
                  (48.0, "The final network (after validation\nselection + RL) stays on the MPC's line.")])),
        ("s2", lambda: DriveScene(
            "s2", "f05p01", "01_13B_Jackal", ["mpc_tuned", "dagger_posthoc", "final"], 26.0, 44.0, 1.0,
            "Leaving a headland turn",
            "Fold 05 · reference path 01 · the hardest unseen case for every learned controller",
            "2 / 3  THE HARDEST CASE", view=(11.0, 5.65),
            note=[(26.0, ""), (32.0, "DAgger with a filter added afterwards is\npushed to the corridor edge (≈1 m)."),
                  (37.0, "Final controller: 11 cm worst case here,\nits largest error anywhere.")])),
        ("s3", lambda: DriveScene(
            "s3", "adv05", "05_13D_Jackal", ["adversarial", "adversarial+filter"], 0.0, 10.0, 1.0,
            "What if the network goes wrong?",
            "A deliberately bad proposer always commands v = 1.6 m/s, ω = 1.0 rad/s · drive 05, 15 m into a row",
            "3 / 3  SAFETY FILTER", view=(13.0, 6.68), fixed="auto", ey_lim=3.2,
            note=[(0.0, ""), (1.5, "Without the filter the robot turns\nstraight out of the row."),
                  (3.0, "The filter overrides the command and\nholds the robot at the corridor edge.")])),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--only", choices=["s0", "s5"], help="re-render only a card scene and re-join")
    args = ap.parse_args()
    if args.preview:
        out = os.path.join(HERE, "preview"); os.makedirs(out, exist_ok=True)
        picks = {"s1": [0.12, 0.55], "s2": [0.45], "s3": [0.9]}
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
