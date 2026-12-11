"""Render the friction-probe demonstration run as an mp4 (revision, Dec 2026).

Reads the log written by ``probe_demo`` and draws, in real time: a strip map of the
road with its friction zones, a top view of the vehicle (wheel loads, tire forces,
utilisation) and four time histories. Text is in English.

Run::

    python -m risk_aware_active_suspension.review.probe_demo_video [--frame 12.3]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

from risk_aware_active_suspension.review.brake_bound import REPO

FPS = 30
INK, INK2, MUTED, GRID, AXIS = "#1a1a1a", "#666666", "#878787", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]     # FL, FR, RL, RR (validated categorical order)
NAMES = ["FL", "FR", "RL", "RR"]
ZONE_FILL = ["#8d8c86", "#5d7f9c", "#c9dff0"]             # dry, wet, snow / ice (road surface in the views)
ZONE_TINT = ["#f3f2ee", "#e8eff5", "#f2f7fc"]             # the same zones as plot backgrounds
UTIL = LinearSegmentedColormap.from_list("util", ["#ece9e1", "#f5c4b3", "#e8704a", "#a32d2d"])
WHEEL_X = np.array([1.433, 1.433, -1.433, -1.433])
WHEEL_Y = np.array([0.775, -0.775, 0.775, -0.775])
STATE = {0: "idle", 1: "torque", 2: "baseline", 3: "ramp", 4: "retreat", 5: "dwell", 6: "release"}

plt.rcParams.update({"font.family": "Segoe UI", "font.size": 13, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "text.color": INK})


def load(run_dir: Path):
    log = dict(np.load(run_dir / "demo_log.npz"))
    meta = json.loads((run_dir / "demo_meta.json").read_text(encoding="utf-8"))
    return log, meta


class Scene:
    def __init__(self, log: dict, meta: dict):
        self.L, self.meta = log, meta
        self.t = log["t"]
        self.t_end = float(self.t[-1])
        self.zones = meta["zones"]
        self.x_end = float(log["x"][-1])
        self.zone_t = [float(np.interp(z[0], log["x"], self.t)) for z in self.zones]
        k = np.ones(40) / 40.0
        self.ax_s = np.convolve(log["ax"], k, mode="same")
        self.util = np.abs(log["fx"]) / np.maximum(log["mu"] * log["fz"], 1.0)
        self.util_veh = np.abs(self.ax_s) / (log["mu"][:, 0] * 9.81)
        self.results = meta["results"]
        self.fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor="white")
        self._header()
        self._strip()
        self._car()
        self._tiles()
        self._plots()

    # ------------------------------------------------------------------ static layout
    def _header(self):
        f = self.fig
        f.text(0.025, 0.955, "Friction probing with the active suspension", fontsize=27, fontweight="semibold", va="center")
        f.text(0.025, 0.915, "CarSim co-simulation, 80 km/h. The controller only sees wheel speeds, suspension travel and motor torque (with noise).",
               fontsize=14, color=INK2, va="center")
        self.clock = f.text(0.975, 0.955, "", fontsize=20, ha="right", va="center", color=INK2)

    def _strip(self):
        ax = self.fig.add_axes([0.025, 0.815, 0.50, 0.05])
        ax.set_xlim(0, self.x_end)
        ax.set_ylim(0, 1)
        ax.axis("off")
        edges = [z[0] for z in self.zones] + [self.x_end]
        for i, z in enumerate(self.zones):
            ax.add_patch(Rectangle((edges[i], 0.0), edges[i + 1] - edges[i], 1.0, facecolor=ZONE_FILL[i], edgecolor="white", linewidth=2))
            ax.text(0.5 * (edges[i] + edges[i + 1]), -0.2, f"{z[2]},  μ = {z[1]:.2f}", ha="center", va="top", fontsize=13.5, color=INK, clip_on=False)
        self.fig.text(0.025, 0.882, "The road and its true friction (unknown to the controller)", fontsize=13, color=INK2, va="center")
        self.marker, = ax.plot([0], [0.5], marker=">", markersize=17, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.6, clip_on=False)
        self.strip = ax

    def _car(self):
        ax = self.fig.add_axes([0.025, 0.345, 0.50, 0.43])
        ax.set_xlim(-6.6, 6.6)
        ax.set_ylim(-3.85, 3.85)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        self.car = ax
        self.road = [ax.add_patch(Rectangle((-7, -1.95), 14, 3.9, facecolor=ZONE_FILL[i], edgecolor="none", zorder=0)) for i in range(3)]
        self.dashes = [ax.plot([0, 0], [0, 0], color="white", linewidth=2.6, alpha=0.8, zorder=1, solid_capstyle="butt")[0] for _ in range(12)]
        ax.add_patch(FancyBboxPatch((-2.25, -0.86), 4.5, 1.72, boxstyle="round,pad=0.0,rounding_size=0.42", facecolor="#fbfaf7", edgecolor=INK, linewidth=1.6, zorder=3))
        ax.add_patch(FancyBboxPatch((-1.0, -0.66), 1.75, 1.32, boxstyle="round,pad=0.0,rounding_size=0.22", facecolor="#dfe6ec", edgecolor=AXIS, linewidth=1.0, zorder=4))
        ax.annotate("", xy=(2.05, 0.0), xytext=(1.05, 0.0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.6), zorder=5)
        self.wheels, self.gauges, self.gauge_txt, self.util_txt, self.shift_txt = [], [], [], [], []
        for i in range(4):
            self.wheels.append(ax.add_patch(FancyBboxPatch((WHEEL_X[i] - 0.36, WHEEL_Y[i] - 0.16), 0.72, 0.32, boxstyle="round,pad=0.0,rounding_size=0.08",
                                                           facecolor="#ece9e1", edgecolor=INK, linewidth=1.5, zorder=6)))
            side = 1.0 if WHEEL_Y[i] > 0 else -1.0
            gx = WHEEL_X[i] + (1.25 if WHEEL_X[i] > 0 else -1.25)
            g0 = side * 2.22 - (0.0 if side > 0 else 1.45)      # bottom of the gauge
            ax.add_patch(Rectangle((gx - 0.2, g0), 0.4, 1.45, facecolor="white", edgecolor=AXIS, linewidth=1.0, zorder=5))
            self.gauges.append(ax.add_patch(Rectangle((gx - 0.2, g0), 0.4, 0.5, facecolor=SERIES[i], edgecolor="none", zorder=6)))
            static = self.meta["static_load_N"][i] / 8000.0 * 1.45
            ax.plot([gx - 0.3, gx + 0.3], [g0 + static, g0 + static], color=INK, linewidth=1.2, zorder=7)
            tx = gx + (0.42 if WHEEL_X[i] > 0 else -0.42)
            ha = "left" if WHEEL_X[i] > 0 else "right"
            ax.text(tx, g0 + 1.22, NAMES[i], fontsize=15, fontweight="semibold", ha=ha, va="center", zorder=8)
            self.gauge_txt.append(ax.text(tx, g0 + 0.78, "", fontsize=14, ha=ha, va="center", zorder=8))
            self.shift_txt.append(ax.text(tx, g0 + 0.34, "", fontsize=13, ha=ha, va="center", color=INK2, zorder=8))
            self.util_txt.append(ax.text(WHEEL_X[i], WHEEL_Y[i] + side * 0.47, "", fontsize=12.5, ha="center", va="center", zorder=8,
                                         bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85)))
        self.arrows = ax.quiver(WHEEL_X, WHEEL_Y, np.zeros(4), np.zeros(4), angles="xy", scale_units="xy", scale=1.0, width=0.005,
                                headwidth=3.4, headlength=3.8, color=INK, zorder=7)
        self.fig.text(0.275, 0.335, "Bars: wheel load (tick = static load).   Arrows: tire force from the motor torque.   Wheel colour and %: share of the friction limit in use.",
                      fontsize=11.5, color=INK2, va="center", ha="center")
        self.status = self.fig.text(0.275, 0.292, "", fontsize=19, fontweight="semibold", ha="center", va="center")
        self.status2 = self.fig.text(0.275, 0.258, "", fontsize=14.5, color=INK2, ha="center", va="center")

    def _tiles(self):
        labels = ["Estimated friction μ", "Speed", "Long. acceleration", "Body roll", "Lane offset"]
        self.tiles = []
        x0, w, gap = 0.025, 0.094, 0.0075
        for i, lab in enumerate(labels):
            ax = self.fig.add_axes([x0 + i * (w + gap), 0.045, w, 0.175])
            ax.axis("off")
            ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.0,rounding_size=0.06", facecolor="#f4f3ef", edgecolor="none", transform=ax.transAxes))
            ax.text(0.08, 0.80, lab, fontsize=12.5, color=INK2, va="center", transform=ax.transAxes)
            big = ax.text(0.08, 0.42, "", fontsize=30 if i == 0 else 24, fontweight="semibold" if i == 0 else "normal", va="center", transform=ax.transAxes)
            sub = ax.text(0.08, 0.13, "", fontsize=11.5, color=INK2, va="center", transform=ax.transAxes)
            self.tiles.append((big, sub))

    def _plots(self):
        titles = ["Wheel load  [kN]", "Tire utilisation  |Fx| / (μ Fz)", "Wheel slip measured from wheel speeds  [%]", "Road friction μ"]
        ylims = [(0, 8.2), (0, 1.25), (0, 12.5), (0, 1.0)]
        yticks = [[0, 2, 4, 6, 8], [0, 0.5, 1.0], [0, 4, 8, 12], [0, 0.25, 0.5, 0.75, 1.0]]
        left, width, height, gap, bottom = 0.585, 0.39, 0.158, 0.047, 0.065
        self.axp, self.cursors = [], []
        for i in range(4):
            ax = self.fig.add_axes([left, bottom + (3 - i) * (height + gap), width, height])
            ax.set_xlim(0, self.t_end)
            ax.set_ylim(*ylims[i])
            ax.set_yticks(yticks[i])
            edges = self.zone_t + [self.t_end]
            for z in range(3):
                ax.axvspan(edges[z], edges[z + 1], color=ZONE_TINT[z], zorder=0)
            ax.grid(axis="y", color=GRID, linewidth=1.0, zorder=1)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(length=0, labelsize=12)
            ax.set_title(titles[i], loc="left", fontsize=14.5, color=INK, pad=6)
            if i < 3:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("time  [s]", fontsize=12.5)
            self.cursors.append(ax.axvline(0, color=AXIS, linewidth=1.2, zorder=2))
            self.axp.append(ax)
        edges = self.zone_t + [self.t_end]
        for z, name in enumerate(("dry", "wet", "snow / ice")):
            self.axp[0].text(0.5 * (edges[z] + edges[z + 1]), 7.55, name, fontsize=11.5, color=MUTED, ha="center", va="center")
        self.lines = [[ax.plot([], [], color=SERIES[w], linewidth=2.0, solid_capstyle="round", zorder=4)[0] for w in range(4)] for ax in self.axp[:3]]
        self.axp[1].axhline(1.0, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
        self.axp[1].text(self.t_end, 1.06, "friction limit", fontsize=11.5, color=INK2, ha="right", va="bottom")
        self.veh, = self.axp[1].plot([], [], color=INK, linewidth=2.4, zorder=5)
        self.axp[1].plot([0.4, 1.3], [1.12, 1.12], color=INK, linewidth=2.4, zorder=5)
        self.axp[1].text(1.6, 1.12, "whole vehicle (stays near zero)", fontsize=11.5, color=INK2, va="center")
        handles = [plt.Line2D([0], [0], color=SERIES[w], linewidth=3) for w in range(4)]
        self.fig.legend(handles, ["FL  front left", "FR  front right", "RL  rear left", "RR  rear right"], loc="upper left", bbox_to_anchor=(0.578, 0.918),
                        ncol=4, frameon=False, fontsize=12.5, handlelength=1.4, columnspacing=1.6, labelcolor=INK2)
        axm = self.axp[3]
        tt = np.array([0.0] + [v for zt in self.zone_t[1:] for v in (zt, zt)] + [self.t_end])
        mm = np.repeat([z[1] for z in self.zones], 2)
        axm.plot(tt, mm, color=MUTED, linewidth=2.0, linestyle=(0, (5, 3)), zorder=3)
        axm.text(0.3, self.zones[0][1] + 0.06, "true friction", fontsize=11.5, color=INK2, va="bottom")
        self.est_line, = axm.plot([], [], color=SERIES[0], linewidth=2.4, zorder=4, drawstyle="steps-post")
        self.est_pts = axm.scatter([], [], s=90, facecolor=SERIES[0], edgecolor="white", linewidth=2, zorder=6)
        self.try_pts = axm.scatter([], [], s=70, facecolor="white", edgecolor=SERIES[0], linewidth=2, zorder=5)
        self.est_lab = [axm.text(0, 0, "", fontsize=12.5, color=INK, ha="left", va="bottom", zorder=7) for _ in self.results]
        axm.scatter([0.022 * self.t_end], [0.09], s=90, facecolor=SERIES[0], edgecolor="white", linewidth=2, zorder=6)
        axm.text(0.04 * self.t_end, 0.09, "accepted estimate", fontsize=11.5, color=INK2, va="center")
        axm.scatter([0.31 * self.t_end], [0.09], s=70, facecolor="white", edgecolor=SERIES[0], linewidth=2, zorder=5)
        axm.text(0.328 * self.t_end, 0.09, "probe not yet accepted", fontsize=11.5, color=INK2, va="center")

    # ------------------------------------------------------------------ per frame
    def draw(self, t: float) -> None:
        L = self.L
        i = int(min(np.searchsorted(self.t, t), len(self.t) - 1))
        x = float(L["x"][i])
        self.clock.set_text(f"t = {t:4.1f} s")
        self.marker.set_data([x], [0.5])

        # road under the car
        edges = [z[0] for z in self.zones] + [1e9]
        for z in range(3):
            a, b = max(edges[z] - x, -7.0), min(edges[z + 1] - x, 7.0)
            self.road[z].set_x(a)
            self.road[z].set_width(max(b - a, 0.0))
        off = -(x % 3.0)                     # moving dashes along both road edges give the sense of speed
        for k, d in enumerate(self.dashes):
            x0 = -9.0 + off + (k // 2) * 3.0
            y0 = 1.62 if k % 2 == 0 else -1.62
            d.set_data([x0, x0 + 1.2], [y0, y0])

        fz, fx, util, force = L["fz"][i], L["fx"][i], self.util[i], L["force"][i]
        for w in range(4):
            self.wheels[w].set_facecolor(UTIL(float(np.clip(util[w], 0.0, 1.0))))
            self.gauges[w].set_height(float(np.clip(fz[w] / 8000.0, 0.0, 1.0)) * 1.45)
            self.gauge_txt[w].set_text(f"{fz[w] / 1000.0:.1f} kN")
            self.shift_txt[w].set_text("" if abs(force[w]) < 150.0 else ("load added" if force[w] > 0 else "load removed"))
            self.util_txt[w].set_text(f"{100.0 * min(util[w], 1.0):.0f} %")
        self.arrows.set_UVC(fx / 1000.0 * 1.25, np.zeros(4))

        # status line
        state = STATE[int(L["state"][i])]
        level = float(L["level"][i])
        recent = [r for r in self.results if r["accepted"] and 0.0 <= t - r["t"] <= 2.6]
        if recent:
            r = recent[-1]
            mu_true = float(L["mu"][int(np.searchsorted(self.t, r["t"])) - 1, 0])
            self.status.set_text(f"Result:  μ ≈ {r['mu_hat']:.2f}     (true value {mu_true:.2f})")
            self.status2.set_text("Torques released. The vehicle never left its lane or changed speed.")
        elif state == "idle":
            self.status.set_text("Cruising: tire forces are tiny, so the road friction cannot be observed")
            self.status2.set_text("Every wheel uses only a few percent of the friction limit.")
        elif state in ("torque", "baseline"):
            self.status.set_text(f"Step 1   Opposing torques: front axle drives, rear axle brakes ({level / 1000.0:.1f} kN each)")
            self.status2.set_text("The two forces cancel, so the vehicle feels no net force.")
        elif state in ("ramp", "retreat", "dwell"):
            pair = "FR and RL" if force[0] >= 0 else "FL and RR"
            if state == "ramp":
                self.status.set_text(f"Step 2   Diagonal load shift: the suspension unloads {pair}")
                self.status2.set_text("Same tire force on less load: these two wheels approach the friction limit and start to slip.")
            else:
                self.status.set_text("Step 3   Slip rises faster than a linear tire predicts: stop and restore the loads")
                self.status2.set_text("The extra slip fixes the friction coefficient. The body stays level throughout.")
        else:
            self.status.set_text("Releasing the torques")
            self.status2.set_text("")

        # tiles
        acc = [r for r in self.results if r["accepted"] and r["t"] <= t]
        self.tiles[0][0].set_text(f"{acc[-1]['mu_hat']:.2f}" if acc else "?")
        self.tiles[0][1].set_text(f"true value {float(L['mu'][i, 0]):.2f}")
        self.tiles[1][0].set_text(f"{L['vx'][i]:.1f}")
        self.tiles[1][1].set_text("km/h")
        self.tiles[2][0].set_text(f"{self.ax_s[i] / 9.81:.2f}".replace("-0.00", "0.00"))
        self.tiles[2][1].set_text("g")
        self.tiles[3][0].set_text(f"{L['roll'][i] - L['roll'][300]:.2f}".replace("-0.00", "0.00"))
        self.tiles[3][1].set_text("degrees")
        self.tiles[4][0].set_text(f"{100.0 * L['lat'][i]:.0f}".replace("-0", "0"))
        self.tiles[4][1].set_text("cm")

        # plots
        sl = slice(0, i + 1, 2)
        tt = self.t[sl]
        slip = 100.0 * np.clip(L["slip_hat"][sl], 0.0, None)
        slip[tt < 1.5] = 0.0       # the wheel-speed ratios are calibrated before the first torque is applied
        data = [L["fz"][sl] / 1000.0, np.minimum(self.util[sl], 1.3), slip]
        for p in range(3):
            for w in range(4):
                self.lines[p][w].set_data(tt, data[p][:, w])
        self.veh.set_data(tt, self.util_veh[sl])
        for c in self.cursors:
            c.set_xdata([t, t])
        done = [r for r in self.results if r["t"] <= t]
        accd = [r for r in done if r["accepted"]]
        tent = [r for r in done if not r["accepted"] and r["mu_hat"] < 1.0]
        self.est_pts.set_offsets(np.array([[r["t"], r["mu_hat"]] for r in accd]).reshape(-1, 2))
        self.try_pts.set_offsets(np.array([[r["t"], r["mu_hat"]] for r in tent]).reshape(-1, 2))
        if accd:
            self.est_line.set_data([r["t"] for r in accd] + [t], [r["mu_hat"] for r in accd] + [accd[-1]["mu_hat"]])
        for lab, r in zip(self.est_lab, self.results):
            if r["accepted"] and r["t"] <= t:
                lab.set_position((r["t"] + 0.35, r["mu_hat"] + 0.05))
                lab.set_text(f"{r['mu_hat']:.2f}")


def card(fig_size, lines: list[tuple[str, float, str, str]]):
    fig = plt.figure(figsize=fig_size, dpi=100, facecolor="white")
    y = 0.80
    for text, size, weight, color in lines:
        fig.text(0.09, y, text, fontsize=size, fontweight=weight, color=color, va="center")
        y -= 0.034 + size / 520.0
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="")
    parser.add_argument("--frame", type=float, nargs="*", default=None, help="write single frames (times in s) instead of the video")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    run_dir = Path(args.run) if args.run else sorted((REPO / "results").glob("probe_demo_*"))[-1]
    log, meta = load(run_dir)
    scene = Scene(log, meta)
    if args.frame is not None:
        for t in args.frame:
            scene.draw(t)
            scene.fig.savefig(run_dir / f"frame_{t:05.1f}.png")
            print(run_dir / f"frame_{t:05.1f}.png")
        return

    acc = [r for r in meta["results"] if r["accepted"]]
    zone_of = lambda r: next(z for z in reversed(meta["zones"]) if z[0] <= float(np.interp(r["t"], log["t"], log["x"])) - 3.0)   # noqa: E731
    k = np.ones(40) / 40.0
    i0 = int(np.searchsorted(log["t"], 1.5))
    intro = card((19.2, 10.8), [
        ("Friction probing with the active suspension", 40, "semibold", INK),
        ("", 10, "normal", INK),
        ("A car cannot tell how slippery the road is until a tire is close to its friction limit.", 23, "normal", INK),
        ("In normal driving the tires use only a few percent of it.", 23, "normal", INK),
        ("", 10, "normal", INK),
        ("Idea: the friction limit of a wheel is  μ × wheel load.", 23, "normal", INK),
        ("The active suspension can take load off two diagonal wheels without moving the body.", 23, "normal", INK),
        ("A small motor torque is then enough to bring those two wheels to their limit,", 23, "normal", INK),
        ("and their slip reveals μ, while the vehicle as a whole stays far from the limit.", 23, "normal", INK),
        ("", 10, "normal", INK),
        ("Next: one continuous CarSim run over dry, wet and icy road.", 19, "normal", INK2),
    ])
    rows = [("Results of this run", 36, "semibold", INK), ("", 10, "normal", INK)]
    for r in acc:
        z = zone_of(r)
        rows.append((f"{z[2]}:   estimated μ = {r['mu_hat']:.2f}    true μ = {z[1]:.2f}    (motor force {r['level_N'] / 1000.0:.1f} kN per axle)", 23, "normal", INK))
    rows += [
        ("", 10, "normal", INK),
        (f"Vehicle disturbance during the whole run:  longitudinal acceleration below {np.ceil(np.abs(log['ax'][i0:]).max() / 9.81 * 100) / 100:.2f} g,", 21, "normal", INK),
        (f"yaw rate below {np.abs(log['r'][i0:]).max():.1f} deg/s,  lane offset below {100 * np.abs(log['lat'][i0:]).max():.0f} cm,  body roll below {np.abs(log['roll'][i0:] - log['roll'][i0]).max():.2f} deg.", 21, "normal", INK),
        ("", 10, "normal", INK),
        ("Simulation only (CarSim vehicle model, flat road, sensor noise included). Wheel loads and utilisation shown", 17, "normal", INK2),
        ("in the plots are simulation ground truth; the controller works from its own estimates. Not yet tested on a vehicle.", 17, "normal", INK2),
    ]
    outro = card((19.2, 10.8), rows)

    out = Path(args.out) if args.out else run_dir / "friction_probe_demo.mp4"
    writer = FFMpegWriter(fps=FPS, codec="libx264", bitrate=-1, extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium"])
    with writer.saving(scene.fig, str(out), dpi=100):
        for fig, seconds in ((intro, 9.0),):
            buf = _rgba(fig)
            _hold(writer, scene.fig, buf, int(seconds * FPS))
        n = int(scene.t_end * FPS)
        for f in range(n):
            scene.draw(f / FPS)
            writer.grab_frame()
            if f % 150 == 0:
                print(f"frame {f}/{n}", flush=True)
        _hold(writer, scene.fig, _rgba(outro), int(9.0 * FPS))
    print(f"wrote {out}")


def _rgba(fig) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def _hold(writer, fig, image: np.ndarray, n: int) -> None:
    """Show a still image (same pixel size as the main figure) for n frames."""
    ax = fig.add_axes([0, 0, 1, 1], zorder=100)
    ax.axis("off")
    ax.imshow(image, aspect="auto")
    for _ in range(n):
        writer.grab_frame()
    ax.remove()


if __name__ == "__main__":
    main()
