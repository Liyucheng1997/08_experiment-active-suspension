"""Demonstration video of the straight-then-curve scenarios (revision, Dec 2026).

Left: the 3D animation of the CarSim runs, rendered by CarSim's VS Visualizer
(``vsv_export``): the run with friction probing as the main view and the run without
probing as a small view. Right: time histories from the same runs. Each scenario is
played at a constant speed-up so that the three uniform roads take 10 s each and the
mixed road 15 s. Text is in English.

Runs made with ``probe_curve --method track`` (limit-tracking probe, ``probe_track``) get
their own texts and, after the intro, one probe in slow motion (``CloseUp``).

Run::

    python -m risk_aware_active_suspension.review.probe_curve_video [--frame dry 6.0]
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import FancyBboxPatch, Rectangle

from risk_aware_active_suspension.review.brake_bound import REPO
from risk_aware_active_suspension.review.probe_curve import ETA_Y, R_CURVE, Track, V_SET, curve_speed

FPS = 30
W, H = 1920, 1080
INK, INK2, MUTED, GRID, AXIS = "#1a1a1a", "#666666", "#878787", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]     # FL, FR, RL, RR (validated categorical order)
WHEELS = ["FL", "FR", "RL", "RR"]
OURS, REF = INK, "#9a9a9a"                                # with probing / without probing (and true value)
GOOD, WARN, CRIT = "#1e8e3e", "#b26a00", "#c5221f"
ZONE_TINT = {0.80: "#f3f2ee", 0.50: "#e6edf4", 0.25: "#f4f8fc"}
ZONE_FILL = {0.80: "#8d8c86", 0.50: "#56718a", 0.25: "#dfe8f1"}
ZONE_SHORT = {0.80: "dry", 0.50: "wet", 0.25: "snow"}
CLIP_SECONDS = {"dry": 10.0, "wet": 10.0, "snow": 10.0, "mixed": 15.0}
TITLE = {"dry": "Dry asphalt,  μ = 0.80", "wet": "Wet asphalt,  μ = 0.50", "snow": "Packed snow / ice,  μ = 0.25",
         "mixed": "Mixed road:  dry → wet → snow, then the curve"}
MAIN = (16, 78, 1216, 684)        # x, y, w, h of the main CarSim view, px from the top-left corner
INSET = (16, 806, 448, 252)

plt.rcParams.update({"font.family": "Segoe UI", "font.size": 13, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "text.color": INK})


def box(x: float, y: float, w: float, h: float) -> list[float]:
    return [x / W, 1.0 - (y + h) / H, w / W, h / H]


def load(run_dir: Path, name: str) -> tuple[dict, dict]:
    return dict(np.load(run_dir / f"{name}.npz")), json.loads((run_dir / f"{name}.json").read_text(encoding="utf-8"))


def friction_use(log: dict) -> np.ndarray:
    """Share of the available friction used by the whole vehicle."""
    return np.hypot(log["fx"].sum(axis=1), log["fy"].sum(axis=1)) / np.maximum((log["mu"] * log["fz"]).sum(axis=1), 1.0)


class Panel:
    """Everything except the two CarSim views (those are laid over the rendered panel afterwards)."""

    def __init__(self, name: str, index: int, run_dir: Path):
        self.name = name
        self.a, self.meta = load(run_dir, f"{name}_probe")       # with probing
        self.b, _ = load(run_dir, f"{name}_none")                # without probing
        self.track = Track(self.meta["straight"])
        self.zones = self.meta["zones"]
        self.tracking = self.meta.get("method") == "track"
        self.t_end = float(self.a["t"][-1])
        self.speed = self.t_end / CLIP_SECONDS[name]
        self.use_a, self.use_b = friction_use(self.a), friction_use(self.b)
        self.results = self.meta["results"]
        self.t_curve = float(np.interp(self.track.s_curve, self.a["s"], self.a["t"]))
        self.zone_t = [float(np.interp(z[0], self.a["s"], self.a["t"])) for z in self.zones]
        k = np.ones(21) / 21.0
        self.fz = np.column_stack([np.convolve(self.a["fz"][:, w], k, mode="same") for w in range(4)]) / 1000.0
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
        f = self.fig
        f.text(16 / W, 1 - 26 / H, f"Scenario {index} of 4", fontsize=15, color=INK2, va="center")
        f.text(176 / W, 1 - 26 / H, TITLE[name], fontsize=24, fontweight="semibold", va="center")
        f.text(16 / W, 1 - 58 / H, "A straight, then a 100 m curve, approached at 80 km/h.  Vehicle and 3D view: CarSim (VS Visualizer).  "
               "The controller only sees wheel speeds, suspension travel and motor torque.", fontsize=12.5, color=INK2, va="center")
        self.clock = f.text((MAIN[0] + MAIN[2]) / W, 1 - 26 / H, "", fontsize=15, color=INK2, va="center", ha="right")
        for (x, y, w, h) in (MAIN, INSET):       # placeholders under the CarSim views
            ax = f.add_axes(box(x, y, w, h))
            ax.axis("off")
            ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="#dddddd", edgecolor="none", transform=ax.transAxes))
        f.text(MAIN[0] / W, 1 - (MAIN[1] + MAIN[3] + 17) / H,
               "With friction probing.   Upright arrows: wheel load (height) and friction in use (green < 50 %, amber, red > 80 %).   Flat blue arrows: drive / brake force of each wheel.",
               fontsize=12, color=INK2, va="center")
        x0 = INSET[0] + INSET[2] + 20
        f.text(x0 / W, 1 - (INSET[1] + 10) / H, "Small view: the same road without probing. The planner assumes a dry road (\u03bc = 0.8).", fontsize=13, color=INK2, va="center")
        self.other = f.text(x0 / W, 1 - (INSET[1] + 38) / H, "", fontsize=17, fontweight="semibold", va="center")
        self.status = f.text(x0 / W, 1 - (INSET[1] + 84) / H, "", fontsize=18, fontweight="semibold", va="center")
        self.status2 = f.text(x0 / W, 1 - (INSET[1] + 112) / H, "", fontsize=13, color=INK2, va="center")
        self._tiles(x0, INSET[1] + 136)
        self._plots()

    def _tiles(self, x0: float, y0: float) -> None:
        labels = ["Estimated friction μ", "Speed", "Friction in use", "Lane offset"]
        self.tiles = []
        w, gap, h = 176, 10, 116
        for i, lab in enumerate(labels):
            ax = self.fig.add_axes(box(x0 + i * (w + gap), y0, w, h))
            ax.axis("off")
            ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.0,rounding_size=0.07", facecolor="#f4f3ef", edgecolor="none", transform=ax.transAxes))
            ax.text(0.08, 0.82, lab, fontsize=12, color=INK2, va="center", transform=ax.transAxes)
            big = ax.text(0.08, 0.47, "", fontsize=27, fontweight="semibold" if i == 0 else "normal", va="center", transform=ax.transAxes)
            sub = ax.text(0.08, 0.14, "", fontsize=11.5, color=INK2, va="center", transform=ax.transAxes)
            self.tiles.append((big, sub))

    def _plots(self) -> None:
        titles = ["Road friction μ", "Speed  [km/h]", "Wheel loads with probing  [kN]", "Friction in use  (share of the limit)"]
        ylims = [(0, 1.0), (0, 95), (0, 9.5), (0, 1.2)]
        yticks = [[0, 0.25, 0.5, 0.75, 1.0], [0, 20, 40, 60, 80], [0, 3, 6, 9], [0, 0.5, 1.0]]
        left, width, top, height, gap = 1300, 596, 104, 180, 62
        self.axp, self.cursors = [], []
        for i in range(4):
            ax = self.fig.add_axes(box(left, top + i * (height + gap), width, height))
            ax.set_xlim(0, self.t_end)
            ax.set_ylim(*ylims[i])
            ax.set_yticks(yticks[i])
            edges = self.zone_t + [self.t_end]
            for z, zone in enumerate(self.zones):
                ax.axvspan(edges[z], edges[z + 1], color=ZONE_TINT[zone[1]], zorder=0)
            ax.axvline(self.t_curve, color=AXIS, linewidth=1.0, linestyle=(0, (2, 3)), zorder=1)
            ax.grid(axis="y", color=GRID, linewidth=1.0, zorder=1)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(length=0, labelsize=11.5)
            ax.set_title(titles[i], loc="left", fontsize=14, color=INK, pad=7)
            if i < 3:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("time  [s]", fontsize=12)
            self.cursors.append(ax.axvline(0, color=INK2, linewidth=1.0, zorder=6))
            self.axp.append(ax)
        a0, a1, a2, a3 = self.axp
        edges = self.zone_t + [self.t_end]
        if len(self.zones) > 1:
            for z, zone in enumerate(self.zones):
                a0.text(0.5 * (edges[z] + min(edges[z + 1], self.t_curve)), 0.93, ZONE_SHORT[zone[1]], fontsize=11.5, color=MUTED, ha="center", va="center")
        a0.text(self.t_curve + 0.012 * self.t_end, 0.93, "curve", fontsize=11.5, color=MUTED, ha="left", va="center")
        # friction: true value under the car and the planner's value
        a0.plot(self.a["t"], self.a["mu"][:, 0], color=REF, linewidth=2.0, linestyle=(0, (5, 3)), zorder=3)
        self.belief, = a0.plot([], [], color=OURS, linewidth=2.2, zorder=4)
        self.acc = a0.scatter([], [], s=70, facecolor=OURS, edgecolor="white", linewidth=1.8, zorder=6)
        self.rej = a0.scatter([], [], s=55, facecolor="white", edgecolor=OURS, linewidth=1.8, zorder=5)
        self.fig.legend([plt.Line2D([0], [0], color=REF, linewidth=2, linestyle=(0, (5, 3))), plt.Line2D([0], [0], color=OURS, linewidth=2.2),
                         plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=OURS, markeredgecolor="white", markersize=9),
                         plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=OURS, markersize=8)],
                        ["true", "planner", "accepted", "not accepted"], loc="upper right",
                        bbox_to_anchor=(1904 / W, 1 - 72 / H), ncol=4, frameon=False, fontsize=11, handlelength=1.4, columnspacing=1.0, handletextpad=0.5, labelcolor=INK2)
        # speed and friction use: with and without probing
        self.va, = a1.plot([], [], color=OURS, linewidth=2.2, zorder=5)
        self.vb, = a1.plot([], [], color=REF, linewidth=2.2, zorder=4)
        self.ua, = a3.plot([], [], color=OURS, linewidth=2.2, zorder=5)
        self.ub, = a3.plot([], [], color=REF, linewidth=2.2, zorder=4)
        a3.axhline(1.0, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
        a3.text(0.01 * self.t_end, 1.03, "friction limit", fontsize=11, color=INK2, ha="left", va="bottom")
        for ax, where in ((a1, "lower left"), (a3, "upper right")):
            ax.legend([plt.Line2D([0], [0], color=OURS, linewidth=2.2), plt.Line2D([0], [0], color=REF, linewidth=2.2)], ["with probing", "without probing"],
                      loc=where, ncol=2, frameon=False, fontsize=11, handlelength=1.5, columnspacing=1.2, labelcolor=INK2, borderaxespad=0.2)
        self.wl = [a2.plot([], [], color=SERIES[w], linewidth=1.8, zorder=4)[0] for w in range(4)]
        a2.legend([plt.Line2D([0], [0], color=SERIES[w], linewidth=3) for w in range(4)], ["front left", "front right", "rear left", "rear right"],
                  loc="upper left", ncol=4, frameon=False, fontsize=11, handlelength=1.2, columnspacing=1.0, labelcolor=INK2, borderaxespad=0.1)

    def draw(self, t: float) -> None:
        a, b = self.a, self.b
        i = int(min(np.searchsorted(a["t"], t), len(a["t"]) - 1))
        j = int(min(np.searchsorted(b["t"], t), len(b["t"]) - 1))
        ended_b = t >= b["t"][-1]
        self.clock.set_text(f"t = {t:4.1f} s     playback ×{self.speed:.1f}")
        state = int(a["state"][i])
        s = float(a["s"][i])
        v = float(a["v"][i]) * 3.6
        accepted = [r for r in self.results if r["accepted"] and r["t"] <= t]
        recent = [r for r in accepted if t - r["t"] <= 0.9 * self.speed]
        in_curve = s >= self.track.s_curve
        braking = a["v_target"][i] < V_SET - 0.05 and not in_curve
        if in_curve:
            self.status.set_text(f"In the curve at {v:.0f} km/h: {100 * self.use_a[i]:.0f} % of the friction limit in use")
            self.status2.set_text(f"The entry speed was planned so that the curve needs {100 * ETA_Y:.0f} % of the estimated friction.")
        elif recent and state in (0, 6):
            self.status.set_text(f"Estimate accepted:  μ ≈ {recent[-1]['mu_hat']:.2f}   (true {a['mu'][int(np.searchsorted(a['t'], recent[-1]['t'])) - 1, 0]:.2f})")
            self.status2.set_text(f"Safe curve speed for this friction: {curve_speed(recent[-1]['mu_hat']) * 3.6:.0f} km/h." if curve_speed(recent[-1]["mu_hat"]) < V_SET - 0.05
                                  else "This friction allows the curve at the full 80 km/h.")
        elif self.tracking and (state != 0 or accepted) and not braking:
            # one probe lasts 0.85 s and passes in a fraction of a second at this playback speed: one text for the whole cycle
            if accepted:
                self.status.set_text(f"Probing every {self.meta['period']:g} s.  Latest estimate:  μ ≈ {accepted[-1]['mu_hat']:.2f}   (true {a['mu'][int(np.searchsorted(a['t'], accepted[-1]['t'])) - 1, 0]:.2f})")
            else:
                self.status.set_text("First probe: one rear wheel is unloaded and braked to its friction limit")
            self.status2.set_text("Each probe: unload one rear wheel, hold it at its friction limit, let the load return.")
        elif state in (1, 2):
            self.status.set_text(f"Probe, step 1: front axle drives, rear axle brakes ({a['level'][i] / 1000:.1f} kN each)")
            self.status2.set_text("The two forces cancel: no net force on the vehicle.")
        elif state in (3, 4, 5):
            self.status.set_text("Probe, step 2: the suspension shifts load between the diagonals")
            self.status2.set_text("The two unloaded wheels approach their friction limit; their slip gives μ. The body stays level.")
        elif braking:
            self.status.set_text(f"Braking for the curve: target {a['v_target'][i] * 3.6:.0f} km/h")
            self.status2.set_text("Braking rate and entry speed follow the estimated friction.")
        else:
            self.status.set_text("Cruising at 80 km/h" + ("" if accepted else ": friction still unknown"))
            self.status2.set_text("Tire forces are a few percent of the limit: friction cannot be observed without a probe.")
        # the run without probing
        off_b = float(np.abs(b["lat"][:j + 1][b["s"][:j + 1] >= self.track.s_curve]).max()) if b["s"][j] >= self.track.s_curve else 0.0
        if off_b > 3.0:
            self.other.set_text("Off the road: entered the curve at 80 km/h")
            self.other.set_color(CRIT)
        elif off_b > 1.0:
            self.other.set_text(f"Leaves its lane by {off_b:.1f} m: too fast for this road")
            self.other.set_color(WARN)
        elif ended_b or (b["s"][j] >= self.track.s_curve_end):
            self.other.set_text("Stays in lane: the road is as assumed")
            self.other.set_color(GOOD)
        else:
            self.other.set_text(f"{b['v'][j] * 3.6:.0f} km/h, no information about the road")
            self.other.set_color(INK)
        # tiles
        self.tiles[0][0].set_text(f"{accepted[-1]['mu_hat']:.2f}" if accepted else "?")
        self.tiles[0][1].set_text(f"true value {a['mu'][i, 0]:.2f}")
        self.tiles[1][0].set_text(f"{v:.0f}")
        self.tiles[1][1].set_text(f"km/h   (without: {b['v'][j] * 3.6:.0f})")
        self.tiles[2][0].set_text(f"{100 * min(self.use_a[i], 1.0):.0f} %")
        self.tiles[2][1].set_text(f"without: {100 * min(self.use_b[j], 1.0):.0f} %")
        self.tiles[3][0].set_text(f"{abs(a['lat'][i]):.2f} m")
        self.tiles[3][1].set_text(f"without: {min(abs(b['lat'][j]), 25.0):.1f} m")
        # plots
        sa, sb = slice(0, i + 1, 2), slice(0, j + 1, 2)
        self.belief.set_data(a["t"][sa], a["belief"][sa] if accepted or self.name == "x" else np.full(len(a["t"][sa]), np.nan))
        if accepted:
            k0 = int(np.searchsorted(a["t"], accepted[0]["t"]))
            self.belief.set_data(a["t"][k0:i + 1:2], a["belief"][k0:i + 1:2])
        done = [r for r in self.results if r["t"] <= t and r["mu_hat"] < 1.0]
        self.acc.set_offsets(np.array([[r["t"], r["mu_hat"]] for r in done if r["accepted"]]).reshape(-1, 2))
        self.rej.set_offsets(np.array([[r["t"], r["mu_hat"]] for r in done if not r["accepted"]]).reshape(-1, 2))
        self.va.set_data(a["t"][sa], a["v"][sa] * 3.6)
        self.vb.set_data(b["t"][sb], b["v"][sb] * 3.6)
        self.ua.set_data(a["t"][sa], np.minimum(self.use_a[sa], 1.2))
        self.ub.set_data(b["t"][sb], np.minimum(self.use_b[sb], 1.2))
        for w in range(4):
            self.wl[w].set_data(a["t"][sa], self.fz[sa, w])
        for c in self.cursors:
            c.set_xdata([t, t])


class CloseUp:
    """One probe of the limit-tracking method in slow motion: the CarSim view and four plots of the probe wheel."""

    STEPS = [("1", "Unload", "The suspension shifts load to the\nother diagonal. One rear wheel keeps\nabout 0.8 kN. The body stays level."),
             ("2", "Hold at the limit", "A wheel motor brakes that wheel\nuntil it slips near the peak of its\ntire curve. A slip controller finds\nthe torque."),
             ("3", "Sweep the load", "The load returns while the slip is\nheld. The force follows μ × load:\nthe slope of force against load\nis μ."),
             ("", "Result", "The other rear wheel brakes equally\nand the front wheels drive: no net\nforce, no yaw moment.")]

    def __init__(self, run_dir: Path, name: str = "wet", slow: float = 0.15, lead: float = 0.25, tail: float = 0.40):
        self.a, self.meta = load(run_dir, f"{name}_probe")
        a, r = self.a, self.meta["results"][0]
        self.r, self.slow = r, slow
        self.t0, self.t1 = r["t_start"] - lead, r["t"] + tail
        self.seconds = (self.t1 - self.t0) / slow
        win = (a["t"] >= r["t_start"]) & (a["t"] <= r["t"])
        self.w = 2 + int(np.argmin(a["fz"][win][:, 2:].min(axis=0)))          # the rear wheel this probe unloads
        self.mu = float(a["mu"][np.flatnonzero(win)[0], 0])
        self.edges = {}
        for code, key in ((1, "unload"), (2, "engage"), (3, "sweep"), (6, "release")):
            k = np.flatnonzero(win & (a["state"] == code))
            self.edges[key] = (float(a["t"][k[0]]), float(a["t"][k[-1]]) + 0.005) if len(k) else (r["t"], r["t"])
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
        f = self.fig
        f.text(16 / W, 1 - 26 / H, "One probe in slow motion", fontsize=24, fontweight="semibold", va="center")
        f.text(16 / W, 1 - 58 / H, f"Wet asphalt, μ = {self.mu:.2f}, straight road at 80 km/h.  Vehicle and 3D view: CarSim (VS Visualizer).  "
               f"The whole probe takes {r['t'] - r['t_start']:.2f} s.", fontsize=12.5, color=INK2, va="center")
        self.clock = f.text((MAIN[0] + MAIN[2]) / W, 1 - 26 / H, "", fontsize=15, color=INK2, va="center", ha="right")
        ax = f.add_axes(box(*MAIN))
        ax.axis("off")
        ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="#dddddd", edgecolor="none", transform=ax.transAxes))
        f.text(MAIN[0] / W, 1 - (MAIN[1] + MAIN[3] + 17) / H,
               "Upright arrows: wheel load (height) and friction in use (green < 50 %, amber, red > 80 %).   Flat blue arrows: drive / brake force of each wheel.",
               fontsize=12, color=INK2, va="center")
        self.cards = []
        gap, y0, h = 12, 806, 252
        w = (MAIN[2] - 3 * gap) / 4
        for i, (num, title, text) in enumerate(self.STEPS):
            ax = f.add_axes(box(MAIN[0] + i * (w + gap), y0, w, h))
            ax.axis("off")
            bg = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.0,rounding_size=0.05", facecolor="#f4f3ef", edgecolor="none", transform=ax.transAxes)
            ax.add_patch(bg)
            head = ax.text(0.07, 0.84, f"{num}   {title}" if num else title, fontsize=17, fontweight="semibold", va="center", transform=ax.transAxes)
            body = ax.text(0.07, 0.66, text, fontsize=11.5, va="top", linespacing=1.5, transform=ax.transAxes, wrap=True)
            big = ax.text(0.07, 0.25, "", fontsize=30, fontweight="semibold", va="center", transform=ax.transAxes)
            sub = ax.text(0.07, 0.09, "", fontsize=12, va="center", transform=ax.transAxes)
            self.cards.append((bg, head, body, big, sub))
        self._plots()

    def _plots(self) -> None:
        a = self.a
        titles = ["Wheel loads  [kN]", "Probe wheel: braking force and its friction limit  [kN]", "Probe wheel: slip  [%]   (time in s)",
                  "Probe wheel during the sweep: force  [kN]  against load  [kN]"]
        ylims = [(0, 9.5), (0, 1.8), (0, 10), (0, 1.25)]
        yticks = [[0, 3, 6, 9], [0, 0.5, 1.0, 1.5], [0, 5, 10], [0, 0.5, 1.0]]
        left, width, top, height, gap = 1300, 596, 104, 180, 62
        self.axp, self.cursors = [], []
        for i in range(4):
            ax = self.fig.add_axes(box(left, top + i * (height + gap), width, height))
            ax.set_ylim(*ylims[i])
            ax.set_yticks(yticks[i])
            ax.grid(axis="y", color=GRID, linewidth=1.0, zorder=1)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(length=0, labelsize=11.5)
            ax.set_title(titles[i], loc="left", fontsize=14, color=INK, pad=7)
            if i < 3:
                ax.set_xlim(self.t0, self.t1)
                for key, tint in (("unload", "#f1f1ee"), ("engage", "#e6edf4"), ("sweep", "#d9e6f5")):
                    ax.axvspan(*self.edges[key], color=tint, zorder=0)
                if i < 2:
                    ax.set_xticklabels([])
                self.cursors.append(ax.axvline(self.t0, color=INK2, linewidth=1.0, zorder=6))
            self.axp.append(ax)
        a0, a1, a2, a3 = self.axp
        for key, lab in (("unload", "unload"), ("engage", "hold"), ("sweep", "sweep")):
            a0.text(0.5 * sum(self.edges[key]), 8.8, lab, fontsize=11, color=MUTED, ha="center", va="center")
        self.wl = [a0.plot([], [], color=SERIES[w], linewidth=2.6 if w == self.w else 1.6, zorder=5 if w == self.w else 4)[0] for w in range(4)]
        self.fig.legend([plt.Line2D([0], [0], color=SERIES[w], linewidth=3) for w in range(4)],
                        [n + (" (probe)" if w == self.w else "") for w, n in enumerate(["front L", "front R", "rear L", "rear R"])],
                        loc="upper right", bbox_to_anchor=(1904 / W, 1 - 72 / H), ncol=4, frameon=False, fontsize=11, handlelength=1.2, columnspacing=1.0,
                        handletextpad=0.5, labelcolor=INK2)
        self.limit, = a1.plot([], [], color=REF, linewidth=2.0, linestyle=(0, (5, 3)), zorder=3)
        self.force, = a1.plot([], [], color=OURS, linewidth=2.4, zorder=4)
        a1.text(self.t0 + 0.01, 1.68, "friction limit  μ × load", fontsize=11, color=INK2, va="center")       # direct labels: both lines start at the left edge
        a1.text(self.t0 + 0.01, 0.17, "braking force", fontsize=11, color=INK2, va="center")
        self.slip, = a2.plot([], [], color=OURS, linewidth=2.4, zorder=4)
        a3.set_xlim(0, 2.4)
        a3.set_xlabel("load  [kN]", fontsize=12)
        self.pts = a3.scatter([], [], s=34, facecolor=SERIES[self.w], edgecolor="white", linewidth=0.8, zorder=4)
        self.fit, = a3.plot([], [], color=OURS, linewidth=1.6, zorder=3)
        self.fit_text = a3.text(0.95, 0.14, "", fontsize=12.5, fontweight="semibold", va="center")

    def draw(self, t: float) -> None:
        a, r, w = self.a, self.r, self.w
        i = int(min(np.searchsorted(a["t"], t), len(a["t"]) - 1))
        i0 = int(np.searchsorted(a["t"], self.t0))
        sl = slice(i0, i + 1)
        self.clock.set_text(f"t = {t:5.2f} s     slow motion ×{self.slow:g}")
        phase = next((k for k, key in enumerate(("unload", "engage", "sweep")) if self.edges[key][0] <= t < self.edges[key][1]), 3 if t >= r["t"] else -1)
        for k, (bg, head, body, big, sub) in enumerate(self.cards):
            on = k == phase
            bg.set_facecolor("#1a1a1a" if on else "#f4f3ef")
            for txt in (head, body, big, sub):
                txt.set_color("white" if on else INK)
        done = t >= r["t"]
        self.cards[3][3].set_text(f"μ ≈ {r['mu_hat']:.2f}" if done else "")
        self.cards[3][4].set_text(f"true value {self.mu:.2f}" if done else "")
        for q in range(4):
            self.wl[q].set_data(a["t"][sl], a["fz"][sl, q] / 1000.0)
        self.force.set_data(a["t"][sl], np.abs(a["fx"][sl, w]) / 1000.0)
        self.limit.set_data(a["t"][sl], a["mu"][sl, 0] * a["fz"][sl, w] / 1000.0)
        self.slip.set_data(a["t"][sl], 100.0 * np.abs(a["kappa"][sl, w]))
        sweep = np.flatnonzero((a["t"] >= self.edges["sweep"][0]) & (a["t"] < self.edges["sweep"][1]) & (a["t"] <= t))[::3]
        self.pts.set_offsets(np.column_stack([a["fz"][sweep, w], np.abs(a["fx"][sweep, w])]) / 1000.0 if len(sweep) else np.empty((0, 2)))
        if t >= self.edges["sweep"][1] and len(sweep) > 3:
            slope, cut = np.polyfit(a["fz"][sweep, w], np.abs(a["fx"][sweep, w]), 1)
            x = np.array([0.0, 2.4])
            self.fit.set_data(x, (slope * 1000.0 * x + cut) / 1000.0)
            self.fit_text.set_text(f"slope = μ:   {slope:.2f} in the plant,   {r['mu_hat']:.2f} estimated from the sensors")
        else:
            self.fit.set_data([], [])
            self.fit_text.set_text("")
        for c in self.cursors:
            c.set_xdata([t, t])


def render_closeup(cu: CloseUp, clip: Path, work: Path) -> Path:
    """The close-up panel with the slow-motion CarSim clip laid over it."""
    writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "14", "-preset", "medium"])
    n = int(round(cu.seconds * FPS))
    with writer.saving(cu.fig, str(work / "panel_closeup.mp4"), dpi=100):
        for f in range(n):
            cu.draw(min(cu.t0 + f / FPS * cu.slow, cu.t1))
            writer.grab_frame()
    graph = (f"[1:v]fps={FPS},scale={MAIN[2]}:{MAIN[3]}:flags=lanczos,tpad=stop_mode=clone:stop_duration=30[m];"
             f"[0:v][m]overlay={MAIN[0]}:{MAIN[1]},trim=duration={cu.seconds:.3f}[out]")
    out = work / "segment_closeup.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(work / "panel_closeup.mp4"), "-i", str(clip), "-filter_complex", graph, "-map", "[out]", "-r", str(FPS),
                    "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


def card(lines: list[tuple[str, float, str, str]]):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
    y = 0.84
    for text, size, weight, color in lines:
        fig.text(0.075, y, text, fontsize=size, fontweight=weight, color=color, va="center")
        y -= 0.030 + size / 520.0
    return fig


def render_panel(panel: Panel, out: Path) -> None:
    writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "14", "-preset", "medium"])
    n = int(round(CLIP_SECONDS[panel.name] * FPS))
    with writer.saving(panel.fig, str(out), dpi=100):
        for f in range(n):
            panel.draw(min(f / FPS * panel.speed, panel.t_end))
            writer.grab_frame()


def overlay(panel_mp4: Path, clips: Path, name: str, speed: float, out: Path) -> None:
    """Lay the two CarSim views, sped up by ``speed``, over the rendered panel."""
    n = CLIP_SECONDS[name]
    graph = (f"[1:v]setpts=PTS/{speed:.6f},fps={FPS},scale={MAIN[2]}:{MAIN[3]}:flags=lanczos,tpad=stop_mode=clone:stop_duration=30[m];"
             f"[2:v]setpts=PTS/{speed:.6f},fps={FPS},scale={INSET[2]}:{INSET[3]}:flags=lanczos,tpad=stop_mode=clone:stop_duration=30[i];"
             f"[0:v][m]overlay={MAIN[0]}:{MAIN[1]}[a];[a][i]overlay={INSET[0]}:{INSET[1]},trim=duration={n}[out]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(panel_mp4), "-i", str(clips / f"{name}_probe.mp4"), "-i", str(clips / f"{name}_none.mp4"),
                    "-filter_complex", graph, "-map", "[out]", "-r", str(FPS), "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", str(out)], check=True)


def still(fig, seconds: float, out: Path) -> None:
    png = out.with_suffix(".png")
    fig.savefig(png, dpi=100)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(png), "-t", f"{seconds}", "-r", str(FPS), "-c:v", "libx264", "-crf", "17",
                    "-pix_fmt", "yuv420p", str(out)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="")
    parser.add_argument("--clips", default=str(REPO / "results" / "probe_curve_clips"))
    parser.add_argument("--frame", nargs=2, default=None, metavar=("SCENARIO", "CLIP_TIME"), help="write one composed frame instead of the video")
    parser.add_argument("--out", default="")
    parser.add_argument("--closeup", default="", help="slow-motion CarSim clip of the first probe of the wet run (vsv_export.slow_copy), for runs with --method track")
    parser.add_argument("--closeup-frame", type=float, default=None, metavar="TIME", help="write one composed close-up frame at this simulation time and stop")
    args = parser.parse_args()
    run_dir = Path(args.run).resolve() if args.run else sorted((REPO / "results").glob("probe_curve_video_*"))[-1]      # the part list needs absolute paths
    clips = Path(args.clips)
    work = run_dir / "video"
    work.mkdir(exist_ok=True)
    order = ["dry", "wet", "snow", "mixed"]
    tracking = json.loads((run_dir / "wet_probe.json").read_text(encoding="utf-8")).get("method") == "track"
    if args.closeup_frame is not None:
        cu = CloseUp(run_dir)
        cu.draw(args.closeup_frame)
        cu.fig.savefig(work / "_closeup.png", dpi=100)
        png = work / f"closeup_{args.closeup_frame:05.2f}.png"
        graph = f"[1:v]setpts=PTS-STARTPTS,scale={MAIN[2]}:{MAIN[3]}[m];[0:v][m]overlay={MAIN[0]}:{MAIN[1]}"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(work / "_closeup.png"), "-ss", f"{(args.closeup_frame - cu.t0) / cu.slow:.3f}", "-i", args.closeup,
                        "-filter_complex", graph, "-frames:v", "1", str(png)], check=True)
        print(png)
        return
    if args.frame:
        name, tau = args.frame[0], float(args.frame[1])
        panel = Panel(name, order.index(name) + 1, run_dir)
        panel.draw(min(tau * panel.speed, panel.t_end))
        png = work / f"frame_{name}_{tau:04.1f}.png"
        panel.fig.savefig(work / "_panel.png", dpi=100)
        t_sim = tau * panel.speed
        graph = (f"[1:v]setpts=PTS-STARTPTS,scale={MAIN[2]}:{MAIN[3]}[m];[2:v]setpts=PTS-STARTPTS,scale={INSET[2]}:{INSET[3]}[i];"
                 f"[0:v][m]overlay={MAIN[0]}:{MAIN[1]}[a];[a][i]overlay={INSET[0]}:{INSET[1]}")
        t_b = min(t_sim, float(panel.b["t"][-1]) - 0.05)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(work / "_panel.png"), "-ss", f"{min(t_sim, panel.t_end - 0.05):.3f}", "-i", str(clips / f"{name}_probe.mp4"),
                        "-ss", f"{t_b:.3f}", "-i", str(clips / f"{name}_none.mp4"), "-filter_complex", graph, "-frames:v", "1", str(png)], check=True)
        print(png)
        return
    parts = []
    rows = {name: (load(run_dir, f"{name}_probe"), load(run_dir, f"{name}_none")) for name in order}
    intro = card([
        ("Friction probing with the active suspension", 40, "semibold", INK),
        ("", 8, "normal", INK),
        ("A car cannot tell how slippery the road is while it drives straight: the tires use only a few percent of their grip.", 21, "normal", INK),
        ("Here the active suspension takes load off two diagonal wheels while a small motor torque is applied.", 21, "normal", INK),
        ("Those two wheels reach their friction limit and reveal μ. The vehicle as a whole stays far from the limit.", 21, "normal", INK),
        ("", 8, "normal", INK),
        ("Four CarSim scenarios: a straight, then a curve. Dry, wet, snow, and all three in a row.", 21, "normal", INK),
        ("Main view: the car probes the road and plans its curve speed from the estimate.", 21, "normal", INK),
        ("Small view: the same car without probing, which assumes a dry road.", 21, "normal", INK),
    ] if not tracking else [
        ("Friction probing with the active suspension", 40, "semibold", INK),
        ("", 8, "normal", INK),
        ("A car cannot tell how slippery the road is while it drives straight: the tires use only a few percent of their grip.", 21, "normal", INK),
        ("Here the active suspension takes the load off one rear wheel, and a wheel motor brakes that wheel to its friction limit.", 21, "normal", INK),
        ("While the load returns, the wheel stays at the limit: its force follows μ × load, and the slope gives μ.", 21, "normal", INK),
        ("The other wheels cancel the force. The vehicle as a whole stays far from the limit. One probe takes less than a second.", 21, "normal", INK),
        ("", 8, "normal", INK),
        ("First: one probe in slow motion.", 21, "normal", INK),
        ("Then four CarSim scenarios: a straight, then a curve. Dry, wet, snow, and all three in a row.", 21, "normal", INK),
        ("Main view: the car probes the road every 2 s and plans its curve speed from the estimate.", 21, "normal", INK),
        ("Small view: the same car without probing, which assumes a dry road.", 21, "normal", INK),
    ])
    still(intro, 7.0 if tracking else 6.0, work / "intro.mp4")
    parts.append(work / "intro.mp4")
    if tracking and args.closeup:
        cu = CloseUp(run_dir)
        parts.append(render_closeup(cu, Path(args.closeup), work))
        plt.close(cu.fig)
        print(f"close-up: {cu.t1 - cu.t0:.2f} s of simulation in {cu.seconds:.1f} s", flush=True)
    for index, name in enumerate(order, start=1):
        panel = Panel(name, index, run_dir)
        render_panel(panel, work / f"panel_{name}.mp4")
        overlay(work / f"panel_{name}.mp4", clips, name, panel.speed, work / f"segment_{name}.mp4")
        parts.append(work / f"segment_{name}.mp4")
        plt.close(panel.fig)
        print(f"{name}: {panel.t_end:.1f} s of simulation in {CLIP_SECONDS[name]:.0f} s (x{panel.speed:.2f})", flush=True)
    lines = [("Results of these four runs", 36, "semibold", INK), ("", 8, "normal", INK)]
    track_of = {name: Track(rows[name][0][1]["straight"]) for name in order}
    for name in order:
        (a, meta), (b, _) = rows[name]
        tr = track_of[name]
        acc = [r for r in meta["results"] if r["accepted"]]
        ia, ib = int(np.argmax(a["s"] >= tr.s_curve)), int(np.argmax(b["s"] >= tr.s_curve))
        off_a = float(np.abs(a["lat"][a["s"] >= tr.s_curve]).max())
        off_b = float(np.abs(b["lat"][b["s"] >= tr.s_curve]).max())
        out_b = "stays in lane" if off_b <= 1.0 else f"leaves its lane by {off_b:.1f} m" if off_b <= 3.0 else "leaves the road"
        lines.append((f"{TITLE[name].split(',')[0].split(':')[0]}:   estimated μ {acc[-1]['mu_hat']:.2f} (true {a['mu'][ia, 0]:.2f}),  enters the curve at {a['v'][ia] * 3.6:.0f} km/h,  "
                      f"stays within {off_a:.1f} m of the lane centre.", 20, "normal", INK))
        lines.append((f"        Without probing: enters at {b['v'][ib] * 3.6:.0f} km/h and {out_b}.", 20, "normal", INK2))
    errs = []
    for name in order:
        (a, meta), _ = rows[name]
        for r in meta["results"]:
            if r["accepted"]:      # true friction under the front axle halfway through the probe
                errs.append(r["mu_hat"] / float(a["mu"][int(np.searchsorted(a["t"], 0.5 * (r["t_start"] + r["t"]))), 0]) - 1.0)
    lines += [("", 8, "normal", INK),
              ("Simulation only: CarSim D-class sedan, flat road, sensor noise included, one noise seed. The accepted friction estimates of these runs", 16, "normal", INK2),
              (f"lie between {100 * min(errs):+.0f} % and {100 * max(errs):+.0f} % of the true value. In the curve the suspension is passive. Not yet tested on a vehicle.", 16, "normal", INK2)]
    if tracking:
        lines.append(("Friction is taken as a property of the road that does not change with wheel load. The probe needs wheel motors fast enough for slip control.", 16, "normal", INK2))
    still(card(lines), 8.0, work / "outro.mp4")
    parts.append(work / "outro.mp4")
    listing = work / "parts.txt"
    listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
    out = Path(args.out) if args.out else run_dir / "friction_probe_scenarios.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
