"""Figures and summary tables for the four experiment groups of ``paper_experiments``.

Run::

    python -m risk_aware_active_suspension.review.paper_report [e1 e2 e3 e4]
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from risk_aware_active_suspension.review.paper_experiments import FOLDER, OUT_ROOT, ROUTE, ROUTE_ZONES, write_csv
from risk_aware_active_suspension.review import probe_curve as cv

INK, INK2, MUTED, GRID, AXIS = "#1a1a1a", "#666666", "#878787", "#e7e7e7", "#c2c2c2"
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"       # validated categorical order
REF = "#8a8a8a"
SURF_COLOR = {"dry": C1, "wet": C2, "snow": C3}
POLICY_COLOR = {"probing": C1, "fixed mu 0.80": C2, "fixed mu 0.50": C3, "fixed mu 0.25": C4}
ZONE_TINT = {0.80: "#f3f2ee", 0.50: "#e6edf4", 0.25: "#f4f8fc"}
BASE_KW = None

plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.labelcolor": INK2, "text.color": INK, "axes.titlesize": 12, "axes.titlelocation": "left", "legend.frameon": False,
                     "savefig.dpi": 160, "figure.facecolor": "white"})


def read(path: Path) -> list[dict]:
    def conv(v: str):
        if v in ("True", "False"):
            return v == "True"
        try:
            return float(v)
        except ValueError:
            return v

    with open(path, newline="", encoding="utf-8") as fh:
        return [{k: conv(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def style(ax, xlabel: str | None = None) -> None:
    ax.grid(axis="y", color=GRID, linewidth=1.0, zorder=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if xlabel:
        ax.set_xlabel(xlabel)


# ---------------------------------------------------------------------------


def e1(out: Path) -> None:
    rows = read(out / "comfort_by_speed.csv")
    speeds = sorted({r["speed_kmh"] for r in rows})
    series = [("no probing", "dry", "no probing (flat road)", REF, "o", "-"), ("probing", "dry", "probing, dry", C1, "o", "-"),
              ("probing", "wet", "probing, wet", C2, "o", "-"), ("probing", "snow", "probing, snow", C3, "o", "-")]
    fast = any(r["case"] == "probing, fast cycle" for r in rows)
    panels = [("run_pitch_peak_deg", "Pitch angle, peak change  [deg]"), ("run_roll_peak_deg", "Roll angle, peak change  [deg]"),
              ("run_aw_total_m_s2", "Weighted acceleration (ISO 2631-1), r.m.s.  [m/s²]"), ("run_ax_peak_m_s2", "Longitudinal acceleration, peak  [m/s²]"),
              ("run_yaw_rate_peak_deg_s", "Yaw rate, peak  [deg/s]"), ("run_lane_offset_peak_m", "Lane offset, peak  [m]")]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.4))
    for ax, (key, title) in zip(axes.ravel(), panels):
        for case, surf, label, color, marker, ls in series:
            ys = [next((r[key] for r in rows if r["speed_kmh"] == v and r["case"] == case and r["surface"] == surf), np.nan) for v in speeds]
            ax.plot(speeds, ys, color=color, linewidth=2.0, marker=marker, markersize=6.5, markeredgecolor="white", markeredgewidth=1.2, linestyle=ls, label=label, zorder=4)
        if fast:      # the shorter probe sequence: worst of the three surfaces
            ys = [max((r[key] for r in rows if r["speed_kmh"] == v and r["case"] == "probing, fast cycle"), default=np.nan) for v in speeds]
            ax.plot(speeds, ys, color=INK, linewidth=1.6, marker="s", markersize=5.5, markeredgecolor="white", markeredgewidth=1.0, linestyle=(0, (4, 2)),
                    label="fast cycle, worst surface", zorder=5)
        ax.set_title(title)
        ax.set_xticks(speeds)
        ax.set_ylim(bottom=0)
        style(ax, "speed  [km/h]")
    axes[0, 2].axhline(0.315, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
    axes[0, 2].text(speeds[0], 0.315, "0.315: below this ISO 2631-1 rates a ride as not uncomfortable", fontsize=10, color=INK2, va="bottom")
    axes[0, 2].set_ylim(0, 0.36)
    axes[0, 0].legend(loc="upper left", fontsize=10.5)
    fig.tight_layout(w_pad=2.0, h_pad=1.6)
    fig.savefig(out / "fig_comfort_vs_speed.png")
    plt.close(fig)

    # summary table: probing (worst surface) against no probing and against an ordinary road
    table = []
    for v in speeds:
        sel = lambda case, surf=None: [r for r in rows if r["speed_kmh"] == v and r["case"] == case and (surf is None or r["surface"] == surf)]   # noqa: E731
        probing, flat, rough = sel("probing"), sel("no probing")[0], sel("no probing, ISO class B road")[0]
        row = {"speed_kmh": v}
        for key, short in (("pitch_peak_deg", "pitch_deg"), ("roll_peak_deg", "roll_deg"), ("aw_total_m_s2", "aw_m_s2"), ("ax_peak_m_s2", "ax_peak_m_s2"),
                           ("az_rms_m_s2", "az_rms_m_s2"), ("yaw_rate_peak_deg_s", "yaw_rate_deg_s"), ("lane_offset_peak_m", "lane_offset_m"), ("speed_dev_peak_kmh", "speed_dev_kmh")):
            row[f"{short}_probing_worst"] = max(r[f"run_{key}"] for r in probing)
            if sel("probing, fast cycle"):
                row[f"{short}_fast_cycle_worst"] = max(r[f"run_{key}"] for r in sel("probing, fast cycle"))
            row[f"{short}_no_probing"] = flat[f"run_{key}"]
            row[f"{short}_isoB_road_no_probing"] = rough[f"run_{key}"]
        row["extra_power_kW_worst"] = max(r["power_kW"] for r in probing) - flat["power_kW"]
        table.append(row)
    write_csv(out / "comfort_summary.csv", table)

    # one probe cycle at 80 km/h on the wet road
    log = dict(np.load(out / "logs" / "v080_wet_probe.npz"))
    t = log["t"]
    busy = np.flatnonzero(log["state"] > 0)
    t0 = t[busy[0]] - 0.6
    m = (t >= t0) & (t <= t0 + 5.5)
    fig, axes = plt.subplots(4, 1, figsize=(9.5, 9.4), sharex=True)
    for w, (name, color) in enumerate(zip(("front left", "front right", "rear left", "rear right"), (C1, C2, C3, C4))):
        axes[0].plot(t[m] - t0, log["fz"][m, w] / 1000.0, color=color, linewidth=1.8, label=name)
    axes[0].set_title("Wheel loads  [kN]")
    axes[0].legend(ncol=4, loc="upper right", fontsize=10)
    axes[0].set_ylim(0, 9.5)
    ref = (t > 4.0) & (log["state"] == 0)
    axes[1].plot(t[m] - t0, log["pitch"][m] - log["pitch"][ref].mean(), color=C1, linewidth=1.8, label="pitch")
    axes[1].plot(t[m] - t0, log["roll"][m] - log["roll"][ref].mean(), color=C2, linewidth=1.8, label="roll")
    axes[1].set_title("Body angles, change from cruising  [deg]")
    axes[1].set_ylim(-0.5, 0.5)
    axes[1].legend(ncol=2, loc="upper right", fontsize=10)
    for key, name, color in (("ax", "longitudinal", C1), ("ay", "lateral", C2), ("az", "vertical", C3)):
        axes[2].plot(t[m] - t0, log[key][m] - (log[key][ref].mean() if key == "az" else 0.0), color=color, linewidth=1.6, label=name)
    axes[2].set_title("Body acceleration  [m/s²]")
    axes[2].set_ylim(-1.0, 1.0)
    axes[2].legend(ncol=3, loc="upper right", fontsize=10)
    axes[3].plot(t[m] - t0, log["r"][m], color=C1, linewidth=1.8)
    axes[3].set_title("Yaw rate  [deg/s]")
    axes[3].set_ylim(-1.5, 1.5)
    for ax in axes:
        style(ax)
    axes[3].set_xlabel("time from the start of the probe cycle  [s]")
    fig.tight_layout(h_pad=1.2)
    fig.savefig(out / "fig_probe_cycle_80kmh_wet.png")
    plt.close(fig)
    print("E1 summary (probing: worst of the three surfaces)")
    for r in table:
        print(f"  {r['speed_kmh']:5.0f} km/h: pitch {r['pitch_deg_probing_worst']:.3f} deg, roll {r['roll_deg_probing_worst']:.3f} deg, aw {r['aw_m_s2_probing_worst']:.3f} m/s2 "
              f"(ISO B road without probing: pitch {r['pitch_deg_isoB_road_no_probing']:.2f}, roll {r['roll_deg_isoB_road_no_probing']:.2f}, aw {r['aw_m_s2_isoB_road_no_probing']:.2f}), "
              f"ax peak {r['ax_peak_m_s2_probing_worst']:.2f} m/s2, yaw {r['yaw_rate_deg_s_probing_worst']:.2f} deg/s, lane {r['lane_offset_m_probing_worst']:.3f} m, +{r['extra_power_kW_worst']:.1f} kW")


def e2(out: Path) -> None:
    runs, changes = read(out / "delay_runs.csv"), read(out / "delay_changes.csv")
    curve = read(out / "curve_outcome.csv") if (out / "curve_outcome.csv").exists() else []
    base_kw = 7.7
    table = []
    for cycle in ("standard", "fast"):
        for T in sorted({r["period_s"] for r in runs if r["cycle"] == cycle}):
            rs = [r for r in runs if r["cycle"] == cycle and r["period_s"] == T]
            d = np.array([float(c["delay_s"]) for c in changes if c["cycle"] == cycle and c["period_s"] == T], dtype=float)
            cu = [c for c in curve if c["cycle"] == cycle and c["period_s"] == T]
            table.append({"cycle": cycle, "period_s": T, "cycle_every_s": float(np.mean([r["cycle_every_s"] for r in rs])),
                          "cycle_time_s": float(np.nanmean([r["cycle_time_mean_s"] for r in rs])),
                          "probe_time_share": float(np.mean([r["probe_time_share"] for r in rs])), "extra_power_kW": float(np.mean([r["power_kW"] for r in rs])) - base_kw,
                          "delay_median_s": float(np.nanmedian(d)), "delay_p90_s": float(np.nanpercentile(d, 90)), "delay_max_s": float(np.nanmax(d)),
                          "blind_distance_p90_m": float(np.nanpercentile(d, 90)) * cv.V_SET, "missed": int(np.isnan(d).sum()), "changes": len(d),
                          "aw_total_m_s2": float(np.mean([r["cruise_aw_total_m_s2"] for r in rs])), "ax_rms_m_s2": float(np.mean([r["cruise_ax_rms_m_s2"] for r in rs])),
                          "pitch_peak_deg": float(np.max([r["cruise_pitch_peak_deg"] for r in rs])), "roll_peak_deg": float(np.max([r["cruise_roll_peak_deg"] for r in rs])),
                          "curve_in_lane": sum(c["outcome"] == "stays in lane" for c in cu), "curve_runs": len(cu)})
    write_csv(out / "period_summary.csv", table)
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.3))
    for cycle, color, label in (("standard", C1, "standard cycle (both diagonals)"), ("fast", C2, "fast cycle (one diagonal)")):
        rs = [r for r in table if r["cycle"] == cycle]
        x = [r["period_s"] for r in rs]
        med, p90 = np.array([r["delay_median_s"] for r in rs]), np.array([r["delay_p90_s"] for r in rs])
        off = -0.12 if cycle == "standard" else 0.12
        axes[0].vlines(np.array(x) + off, med, p90, color=color, linewidth=2.0, zorder=3)
        axes[0].scatter(np.array(x) + off, p90, marker="_", s=50, color=color, linewidth=2.0, zorder=4)
        axes[0].scatter(np.array(x) + off, med, s=58, facecolor=color, edgecolor="white", linewidth=1.4, zorder=5, label=label)
        axes[1].plot(x, [r["extra_power_kW"] for r in rs], color=color, linewidth=2.0, marker="o", markersize=6.5, markeredgecolor="white", label=label, zorder=4)
        axes[2].plot(x, [100 * r["probe_time_share"] for r in rs], color=color, linewidth=2.0, marker="o", markersize=6.5, markeredgecolor="white", label=label, zorder=4)
        if rs and rs[0]["curve_runs"]:
            axes[3].plot(x, [100 * r["curve_in_lane"] / r["curve_runs"] if r["curve_runs"] else np.nan for r in rs], color=color, linewidth=2.0, marker="o", markersize=6.5, markeredgecolor="white", label=label, zorder=4)
    axes[0].set_title("Time until a friction change is known  [s]\ndot: median, bar: up to the 90th percentile")
    axes[1].set_title("Extra drive power while cruising  [kW]\n(no probing: 7.7 kW)")
    axes[2].set_title("Share of time spent probing  [%]")
    axes[3].set_title("Mixed road: runs that take the curve in lane  [%]\n(snow starts 290 to 410 m before the curve)")
    axes[3].set_ylim(0, 105)
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.set_xticks(sorted({r["period_s"] for r in table}))
        style(ax, "probing period  [s]")
    axes[0].legend(loc="upper left", fontsize=10)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(out / "fig_period_tradeoff.png")
    plt.close(fig)
    print("E2 summary")
    for r in table:
        print(f"  {r['cycle']:8s} T {r['period_s']:4.0f} s: cycle {r['cycle_time_s']:.1f} s every {r['cycle_every_s']:.1f} s, probing {100 * r['probe_time_share']:.0f} %, +{r['extra_power_kW']:.1f} kW, "
              f"delay median {r['delay_median_s']:.1f} / p90 {r['delay_p90_s']:.1f} / max {r['delay_max_s']:.1f} s, missed {r['missed']}/{r['changes']}, aw {r['aw_total_m_s2']:.3f}, "
              f"curve {r['curve_in_lane']}/{r['curve_runs']}")


def e3(out: Path) -> None:
    rows = read(out / "accuracy.csv")
    table = []
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for k, (cycle, color) in enumerate((("standard", C1), ("fast", C2))):
        acc = [r for r in rows if r["cycle"] == cycle and r["accepted"]]
        ax = axes[k]
        ax.plot([0, 1.1], [0, 1.1], color=INK2, linewidth=1.0, zorder=2)
        ax.fill_between([0, 1.1], [0, 0.99], [0, 1.21], color="#ececec", zorder=1)
        rng = np.random.default_rng(0)
        ax.scatter([r["mu_true"] + rng.uniform(-0.018, 0.018) for r in acc], [r["mu_hat"] for r in acc], s=14, color=color, alpha=0.55, linewidth=0, zorder=4)
        ax.set_xlim(0.1, 1.1)
        ax.set_ylim(0.1, 1.25)
        ax.set_title(f"{cycle.capitalize()} cycle: accepted estimates against the true value\n(grey band: within 10 %)")
        ax.set_ylabel("estimated μ")
        style(ax, "true μ")
        for mu in sorted({r["mu_true"] for r in rows}):
            every = [r for r in rows if r["cycle"] == cycle and r["mu_true"] == mu]
            e = np.array([r["rel_error"] for r in every if r["accepted"]])
            seeds_ok = len({r["seed"] for r in every if r["accepted"]})
            first = [min(r["t"] for r in every if r["seed"] == s and r["accepted"]) for s in {r["seed"] for r in every if r["accepted"]}]
            table.append({"cycle": cycle, "mu_true": mu, "accepted": len(e), "probes": len(every), "seeds_with_estimate": seeds_ok, "seeds": len({r["seed"] for r in every}),
                          "error_mean": float(e.mean()) if len(e) else np.nan, "error_sd": float(e.std()) if len(e) else np.nan,
                          "within_10pct": float(np.mean(np.abs(e) <= 0.10)) if len(e) else np.nan, "within_15pct": float(np.mean(np.abs(e) <= 0.15)) if len(e) else np.nan,
                          "error_max_abs": float(np.abs(e).max()) if len(e) else np.nan, "time_to_first_estimate_s": float(np.mean(first) - 1.5) if first else np.nan,
                          "cycle_time_s": float(np.mean([r["duration_s"] for r in every if r["accepted"]])) if len(e) else np.nan})
    ax = axes[2]
    for cycle, color, off in (("standard", C1, -0.008), ("fast", C2, 0.008)):
        rs = [r for r in table if r["cycle"] == cycle]
        x = np.array([r["mu_true"] for r in rs]) + off
        ax.errorbar(x, [100 * r["error_mean"] for r in rs], yerr=[100 * r["error_sd"] for r in rs], color=color, linewidth=0, elinewidth=1.8, marker="o", markersize=6,
                    markeredgecolor="white", label=f"{cycle} cycle", zorder=4)
    ax.axhline(0, color=INK2, linewidth=1.0, zorder=2)
    ax.set_title("Error of the accepted estimates  [%]\ndot: mean, bar: one standard deviation")
    ax.set_ylim(-25, 15)
    ax.legend(loc="upper left", fontsize=10)
    style(ax, "true μ")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(out / "fig_accuracy.png")
    plt.close(fig)
    for cycle in ("standard", "fast"):
        e = np.array([r["rel_error"] for r in rows if r["cycle"] == cycle and r["accepted"]])
        table.append({"cycle": cycle, "mu_true": "all", "accepted": len(e), "probes": sum(r["cycle"] == cycle for r in rows), "error_mean": float(e.mean()), "error_sd": float(e.std()),
                      "within_10pct": float(np.mean(np.abs(e) <= 0.10)), "within_15pct": float(np.mean(np.abs(e) <= 0.15)), "error_max_abs": float(np.abs(e).max())})
    write_csv(out / "accuracy_summary.csv", table)

    e1_est = OUT_ROOT / FOLDER["e1"] / "estimates_by_speed.csv"
    if e1_est.exists():
        est = [r for r in read(e1_est) if r["accepted"] and r["road"] == "flat" and r.get("cycle", "standard") == "standard"]
        fig, ax = plt.subplots(figsize=(6.6, 4.3))
        speeds = sorted({r["speed_kmh"] for r in est})
        by_speed = []
        for surf, color in SURF_COLOR.items():
            ys = [100 * np.mean([r["mu_hat"] / r["mu_true"] - 1 for r in est if r["speed_kmh"] == v and r["surface"] == surf] or [np.nan]) for v in speeds]
            ax.plot(speeds, ys, color=color, linewidth=2.0, marker="o", markersize=6.5, markeredgecolor="white", label=surf, zorder=4)
            by_speed += [{"surface": surf, "speed_kmh": v, "error_mean": y / 100.0, "estimates": sum(r["speed_kmh"] == v and r["surface"] == surf for r in est)} for v, y in zip(speeds, ys)]
        ax.axhline(0, color=INK2, linewidth=1.0, zorder=2)
        ax.set_title("Error of the estimate against speed  [%]\n(one noise seed, mean of the accepted estimates of a 32 s run)")
        ax.set_xticks(speeds)
        ax.set_ylim(-25, 15)
        ax.legend(ncol=3, loc="upper left", fontsize=10)
        style(ax, "speed  [km/h]")
        fig.tight_layout()
        fig.savefig(out / "fig_accuracy_vs_speed.png")
        plt.close(fig)
        write_csv(out / "accuracy_by_speed.csv", by_speed)

    budget_csv = out / "error_budget.csv"
    if budget_csv.exists():
        bud = read(budget_csv)
        cases = list(dict.fromkeys(r["case"] for r in bud))
        short = ["assumed sensor\nerrors", "half of the\nassumed errors", "no gain errors\n(noise only)", "assumed errors,\nload floor 1.2 kN", "assumed errors,\nload floor 1.6 kN"]
        btable = []
        fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.6))
        for mu, color, off in ((0.3, C3, -0.2), (0.5, C2, 0.0), (0.8, C1, 0.2)):
            means, sds, share = [], [], []
            for case in cases:
                every = [r for r in bud if r["case"] == case and r["mu_true"] == mu]
                e = np.array([r["rel_error"] for r in every if r["accepted"]])
                btable.append({"case": case, "mu_true": mu, "accepted": len(e), "probes": len(every), "seeds_with_estimate": len({r["seed"] for r in every if r["accepted"]}),
                               "error_mean": float(e.mean()) if len(e) else np.nan, "error_sd": float(e.std()) if len(e) else np.nan,
                               "within_10pct": float(np.mean(np.abs(e) <= 0.10)) if len(e) else np.nan, "within_15pct": float(np.mean(np.abs(e) <= 0.15)) if len(e) else np.nan,
                               "error_max_abs": float(np.abs(e).max()) if len(e) else np.nan, "accepted_level_N_mean": float(np.mean([r["level_N"] for r in every if r["accepted"]])) if len(e) else np.nan,
                               "power_kW": float(np.mean([r["power_kW"] for r in every]))})
                means.append(100 * btable[-1]["error_mean"]); sds.append(100 * btable[-1]["error_sd"]); share.append(100 * btable[-1]["within_10pct"])
            x = np.arange(len(cases))
            axes[0].errorbar(x + off, means, yerr=sds, color=color, linewidth=0, elinewidth=1.8, marker="o", markersize=6.5, markeredgecolor="white", label=f"true \u03bc {mu:g}", zorder=4)
            axes[1].bar(x + off, share, width=0.18, color=color, label=f"true \u03bc {mu:g}", zorder=3)
        axes[0].axhline(0, color=INK2, linewidth=1.0, zorder=2)
        axes[0].set_title("Error of the accepted estimates  [%]   dot: mean, bar: one standard deviation")
        axes[1].set_title("Accepted estimates within 10 % of the true value  [%]")
        axes[1].set_ylim(0, 105)
        for ax in axes:
            ax.set_xticks(np.arange(len(cases)))
            ax.set_xticklabels(short[:len(cases)], fontsize=10)
            style(ax)
        axes[0].legend(ncol=3, loc="lower right", fontsize=10)
        fig.tight_layout(w_pad=2.0)
        fig.savefig(out / "fig_error_budget.png")
        plt.close(fig)
        write_csv(out / "error_budget_summary.csv", btable)
        print("E3 error budget")
        for case in cases:
            rs = [r for r in btable if r["case"] == case]
            print(f"  {case:68s}: " + "; ".join(f"mu {r['mu_true']:g}: {100 * r['error_mean']:+.0f} +- {100 * r['error_sd']:.0f} %, in10 {100 * r['within_10pct']:.0f} %, worst {100 * r['error_max_abs']:.0f} %, {r['power_kW']:.1f} kW" for r in rs))

    sens = read(out / "sensitivity.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    for surf, color in SURF_COLOR.items():
        rs = sorted([r for r in sens if r["surface"] == surf], key=lambda r: r["belief_error"])
        x = [100 * r["belief_error"] for r in rs]
        axes[0].plot(x, [min(r["friction_use_max"], 1.05) for r in rs], color=color, linewidth=2.0, marker="o", markersize=6.5, markeredgecolor="white", label=surf, zorder=4)
        axes[1].plot(x, [min(r["max_lane_offset_m"], 5.0) for r in rs], color=color, linewidth=2.0, marker="o", markersize=6.5, markeredgecolor="white", label=surf, zorder=4)
        axes[2].plot(x, [r["entry_speed_kmh"] for r in rs], color=color, linewidth=2.0, marker="o", markersize=6.5, markeredgecolor="white", label=surf, zorder=4)
    axes[0].axhline(1.0, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
    axes[0].axhline(cv.ETA_Y, color=INK2, linewidth=1.0, linestyle=(0, (1, 3)), zorder=2)
    axes[0].text(-40, cv.ETA_Y + 0.01, "planned: 70 %", fontsize=10, color=INK2, va="bottom")
    axes[0].set_title("Peak friction in use in the curve  (share of the limit)")
    axes[1].axhline(1.0, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
    axes[1].text(-40, 1.03, "lane edge", fontsize=10, color=INK2, va="bottom")
    axes[1].set_title("Largest lane offset in the curve  [m]  (capped at 5)")
    axes[2].set_title("Speed at the curve entry  [km/h]")
    for ax in axes:
        ax.set_ylim(bottom=0)
        style(ax, "error of the friction value given to the planner  [%]")
    axes[0].legend(ncol=3, loc="lower right", fontsize=10)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(out / "fig_sensitivity.png")
    plt.close(fig)
    print("E3 summary")
    for r in table:
        if r["mu_true"] == "all":
            print(f"  {r['cycle']:8s} all: {r['accepted']} accepted of {r['probes']} probes, error mean {100 * r['error_mean']:+.1f} %, sd {100 * r['error_sd']:.1f} %, "
                  f"within 10 % {100 * r['within_10pct']:.0f} %, within 15 % {100 * r['within_15pct']:.0f} %, worst {100 * r['error_max_abs']:.0f} %")


def e4(out: Path) -> None:
    rows = read(out / "single_curve.csv")
    scenarios = ["dry", "wet", "snow", "mixed"]
    policies = ["probing", "fixed mu 0.80", "fixed mu 0.50", "fixed mu 0.25"]
    table = []
    for sc in scenarios:
        for po in policies:
            rs = [r for r in rows if r["scenario"] == sc and r["policy"] == po]
            if not rs:
                continue
            table.append({"scenario": sc, "policy": po, "runs": len(rs), "in_lane": sum(r["outcome"] == "stays in lane" for r in rs),
                          "entry_speed_kmh": float(np.mean([r["entry_speed_kmh"] for r in rs])), "friction_use_max": float(np.max([r["friction_use_max"] for r in rs])),
                          "avail_fx_min_g": float(np.min([r["avail_fx_min_g"] for r in rs])), "avail_fy_min_g": float(np.min([r["avail_fy_min_g"] for r in rs])),
                          "max_lane_offset_m": float(np.max([r["max_lane_offset_m"] for r in rs])), "time_s": float(np.mean([r["time_s"] for r in rs])),
                          "outcome": sorted({r["outcome"] for r in rs}, key=["stays in lane", "leaves lane", "leaves road"].index)[-1]})
    write_csv(out / "single_curve_summary.csv", table)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2))
    x = np.arange(len(scenarios))
    width = 0.2
    panels = [("friction_use_max", "Peak friction in use in the curve  (share of the limit)", 1.1), ("avail_fy_min_g", "Lateral force still available in the curve, minimum  [g]", None),
              ("avail_fx_min_g", "Longitudinal force still available in the curve, minimum  [g]", None), ("time_s", "Time for the scenario  [s]", None)]
    for ax, (key, title, top) in zip(axes.ravel(), panels):
        for i, po in enumerate(policies):
            vals = [next((r[key] for r in table if r["scenario"] == sc and r["policy"] == po), np.nan) for sc in scenarios]
            bars = ax.bar(x + (i - 1.5) * width, np.maximum(vals, 0.0), width=width * 0.9, color=POLICY_COLOR[po], label=po, zorder=3)
            for sc, b_, v in zip(scenarios, bars, vals):
                res = next((r["outcome"] for r in table if r["scenario"] == sc and r["policy"] == po), "")
                if key == "friction_use_max" and res != "stays in lane":
                    ax.text(b_.get_x() + b_.get_width() / 2, min(v, 1.0) + 0.02, "off" if res == "leaves road" else "out", fontsize=9, color=INK, ha="center", va="bottom")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(["dry", "wet", "snow", "mixed (curve on snow)"])
        if top:
            ax.set_ylim(0, top)
            ax.axhline(1.0, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
        style(ax)
    axes[0, 0].legend(ncol=4, loc="upper left", fontsize=9.5, bbox_to_anchor=(0.0, 1.22))
    fig.text(0.012, 0.005, '"out": leaves its lane (offset above 1 m).  "off": leaves the road (above 3 m).', fontsize=10, color=INK2)
    fig.tight_layout(h_pad=2.2, w_pad=2.0)
    fig.savefig(out / "fig_single_curve.png")
    plt.close(fig)

    if (out / "route_totals.csv").exists():
        totals, per = read(out / "route_totals.csv"), read(out / "route_curves.csv")
        track = cv.Track(segments=ROUTE, exit_length=150.0)
        fig, axes = plt.subplots(3, 1, figsize=(12.5, 9.2), sharex=True)
        edges = [z[0] for z in ROUTE_ZONES] + [track.length]
        for ax in axes:
            for k, z in enumerate(ROUTE_ZONES):
                ax.axvspan(edges[k], edges[k + 1], color=ZONE_TINT[z[1]], zorder=0)
            for a, b_ in track.curves:
                ax.axvspan(a, b_, facecolor="none", edgecolor=AXIS, hatch="////", linewidth=0.0, zorder=1)
        for po in policies:
            f = out / "logs" / f"route_{po.replace(' ', '_')}_seed0.npz"
            if not f.exists():
                continue
            log = dict(np.load(f))
            use = np.hypot(log["fx"].sum(axis=1), log["fy"].sum(axis=1)) / np.maximum((log["mu"] * log["fz"]).sum(axis=1), 1.0)
            axes[0].plot(log["s"], log["v"] * 3.6, color=POLICY_COLOR[po], linewidth=2.0, label=po, zorder=4)
            axes[1].plot(log["s"], np.minimum(use, 1.1), color=POLICY_COLOR[po], linewidth=1.6, zorder=4)
            axes[2].plot(log["s"], np.clip(np.abs(log["lat"]), 0, 5.0), color=POLICY_COLOR[po], linewidth=1.8, zorder=4)
        axes[0].set_title("Speed  [km/h]      (shading: dry, wet, snow, dry;  hatched: curves)")
        axes[0].set_ylim(0, 95)
        axes[0].legend(ncol=4, loc="lower left", fontsize=10)
        axes[1].set_title("Friction in use  (share of the limit)")
        axes[1].axhline(1.0, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
        axes[1].set_ylim(0, 1.15)
        axes[2].set_title("Distance from the lane centre  [m]  (capped at 5; a run ends when the car is 25 m off)")
        axes[2].axhline(1.0, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
        axes[2].set_ylim(0, 5.2)
        for ax in axes:
            style(ax)
        axes[2].set_xlabel("distance along the route  [m]")
        fig.tight_layout(h_pad=1.2)
        fig.savefig(out / "fig_route.png")
        plt.close(fig)
        summary = []
        for po in policies:
            ts = [r for r in totals if r["policy"] == po]
            if not ts:
                continue
            summary.append({"policy": po, "runs": len(ts), "finished": sum(bool(r["finished"]) for r in ts), "curves_in_lane": f"{int(min(r['curves_in_lane'] for r in ts))}/{int(ts[0]['curves'])}",
                            "time_s": float(np.mean([r["time_s"] for r in ts if r["finished"]] or [np.nan])), "mean_speed_kmh": float(np.mean([r["mean_speed_kmh"] for r in ts])),
                            "max_lane_offset_m": float(np.max([r["max_lane_offset_m"] for r in ts])), "energy_kWh": float(np.mean([r["energy_kWh"] for r in ts])),
                            **{f"curve{k}_entry_kmh": float(np.mean([r["entry_speed_kmh"] for r in per if r["policy"] == po and r["curve"] == k and r["reached"]] or [np.nan])) for k in (1, 2, 3)},
                            **{f"curve{k}_use_max": float(np.max([r["friction_use_max"] for r in per if r["policy"] == po and r["curve"] == k and r["reached"]] or [np.nan])) for k in (1, 2, 3)}})
        write_csv(out / "route_summary.csv", summary)
        print("E4 route")
        for r in summary:
            print(f"  {r['policy']:14s}: finished {r['finished']}/{r['runs']}, curves in lane {r['curves_in_lane']}, time {r['time_s']:.1f} s, max offset {r['max_lane_offset_m']:.2f} m, "
                  f"entries {r['curve1_entry_kmh']:.0f}/{r['curve2_entry_kmh']:.0f}/{r['curve3_entry_kmh']:.0f} km/h, energy {r['energy_kWh']:.3f} kWh")

    req = out / "method_load_shift_vs_torque" / "required.csv"
    if req.exists():
        need = [{k: (np.nan if v == "" else v) for k, v in r.items()} for r in read(req) if r["estimator"] == "brush"]      # empty: not identified within the tested levels
        configs = ["front", "rear", "opposing"]
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), sharey=True)
        ratio = []
        for ax, cfg in zip(axes, configs):
            mus = sorted({r["mu"] for r in need if r["config"] == cfg})
            for method, color, label, off in (("load", C1, "load shift (this work)", -0.2), ("torque", C2, "torque only", 0.2)):
                vals = [next((r["axle_force_N"] / 1000.0 for r in need if r["config"] == cfg and r["method"] == method and r["mu"] == m), np.nan) for m in mus]
                ax.bar(np.arange(len(mus)) + off, vals, width=0.36, color=color, label=label, zorder=3)
            for m in mus:
                a = next((r["axle_force_N"] for r in need if r["config"] == cfg and r["method"] == "load" and r["mu"] == m), np.nan)
                b_ = next((r["axle_force_N"] for r in need if r["config"] == cfg and r["method"] == "torque" and r["mu"] == m), np.nan)
                ratio.append({"config": cfg, "mu": m, "load_shift_N": a, "torque_only_N": b_, "ratio": b_ / a if a == a and b_ == b_ else np.nan})
            ax.set_title({"front": "Braking the front axle", "rear": "Braking the rear axle", "opposing": "Front drives, rear brakes"}[cfg])
            ax.set_xticks(np.arange(len(mus)))
            ax.set_xticklabels([f"{m:g}" for m in mus])
            style(ax, "true μ")
        axes[0].set_ylabel("axle force needed to identify μ  [kN]")
        axes[0].legend(loc="upper left", fontsize=10)
        fig.tight_layout(w_pad=1.5)
        fig.savefig(out / "fig_method_required_force.png")
        plt.close(fig)
        write_csv(out / "method_load_shift_vs_torque" / "required_force_ratio.csv", ratio)
        print("E4 method: torque-only force / load-shift force:", ", ".join(f"{r['config']} mu {r['mu']:g}: {r['ratio']:.2f}" for r in ratio))
    print("E4 single curve")
    for r in table:
        print(f"  {r['scenario']:6s} {r['policy']:14s}: {r['in_lane']}/{r['runs']} in lane, entry {r['entry_speed_kmh']:.0f} km/h, use {r['friction_use_max']:.2f}, "
              f"Fx avail {r['avail_fx_min_g']:.2f} g, Fy avail {r['avail_fy_min_g']:.2f} g, offset {r['max_lane_offset_m']:.2f} m, {r['time_s']:.1f} s")


def e5(out: Path) -> None:
    rows = read(out / "curve_suspension.csv")
    flat = [r for r in rows if r["road"] == "flat"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)
    table = []
    for ax, surf in zip([None, axes[0], axes[1]], ("dry", "wet", "snow")):      # dry: the speed limit gives one operating point only (table)
        rs = lambda label: sorted([r for r in flat if r["surface"] == surf and r["suspension"] == label], key=lambda r: r["planned_use"])   # noqa: E731
        pas, bal = rs("passive"), rs("balance, true mu")
        for a_, b_, c_ in zip(pas, bal, rs("balance, mu assumed 0.8")):
            table.append({"surface": surf, "planned_use": a_["planned_use"], "speed_kmh": a_["speed_arc_kmh"], "vehicle_use": a_["use_vehicle_arc"],
                          "wheel_max_passive": a_["use_wheel_max_arc"], "wheel_max_balance": b_["use_wheel_max_arc"], "wheel_max_balance_mu_0.8": c_["use_wheel_max_arc"],
                          "change_pct": 100 * (b_["use_wheel_max_arc"] / a_["use_wheel_max_arc"] - 1), "lane_passive_m": a_["max_lane_offset_m"], "lane_balance_m": b_["max_lane_offset_m"],
                          "min_wheel_load_passive_N": a_["fz_min_curve_N"], "min_wheel_load_balance_N": b_["fz_min_curve_N"], "actuator_force_rms_N": b_["actuator_force_rms_N"]})
        if ax is None:
            continue
        x = [r["use_vehicle_arc"] for r in pas]
        ax.plot(x, x, color=INK2, linewidth=1.0, linestyle=(0, (2, 3)), zorder=2, label="whole vehicle (floor for any load shift)")
        ax.plot(x, [r["use_wheel_max_arc"] for r in pas], color=REF, linewidth=2.0, marker="o", markersize=6.5, markeredgecolor="white", label="passive", zorder=4)
        ax.plot([r["use_vehicle_arc"] for r in bal], [r["use_wheel_max_arc"] for r in bal], color=C1, linewidth=2.0, marker="o", markersize=6.5, markeredgecolor="white",
                label="active: diagonal load shift balancing the axles", zorder=5)
        ax.set_title({"wet": "Wet road", "snow": "Snow"}[surf])
        style(ax, "friction in use, whole vehicle")
    axes[0].set_ylabel("largest friction use of a wheel (mean over the arc)")
    axes[0].legend(loc="upper left", fontsize=9.5)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out / "fig_flat_road_balance.png")
    plt.close(fig)
    write_csv(out / "flat_road_summary.csv", table)
    rough = [r for r in rows if r["road"] != "flat"]
    rtable = []
    for r in rough:
        base = next(q for q in rough if q["road"] == r["road"] and q["surface"] == r["surface"] and q["planned_use"] == r["planned_use"] and q["suspension"] == "passive")
        rtable.append({"road": r["road"], "surface": r["surface"], "planned_use": r["planned_use"], "suspension": r["suspension"], "load_fluctuation_rms_N": r["fz_fluct_rms_N"],
                       "load_fluctuation_change_pct": 100 * (r["fz_fluct_rms_N"] / base["fz_fluct_rms_N"] - 1), "wheel_use_p99": r["use_wheel_p99_curve"],
                       "vehicle_use_mean": r["use_vehicle_arc"], "lane_offset_m": r["max_lane_offset_m"], "az_rms_m_s2": r["az_rms_m_s2"]})
    write_csv(out / "rough_road_summary.csv", rtable)
    print("E5 flat road: change of the largest wheel friction use with the balancing law")
    for r in table:
        print(f"  {r['surface']:5s} vehicle use {r['vehicle_use']:.2f}: {r['wheel_max_passive']:.3f} -> {r['wheel_max_balance']:.3f} ({r['change_pct']:+.1f} %), "
              f"min wheel load {r['min_wheel_load_passive_N']:.0f} -> {r['min_wheel_load_balance_N']:.0f} N")


def e3tire(out: Path) -> None:
    """Load-sensitive tire: the estimate against the tire's friction at the load of the probe wheel and against the
    friction of the whole vehicle at its static wheel loads; the curve check."""
    from risk_aware_active_suspension.review import build_probe_fmu as fmu

    tires = [("ls00", fmu.DST_RUN, "original\n(3 % per 4 kN,\nnone below 1.6 kN)"), ("ls10", "Run_probe_ls10", "10 % per 4 kN"), ("ls20", "Run_probe_ls20", "20 % per 4 kN")]
    cal = read_json(OUT_ROOT / "_calibration" / "calibration.json")
    static = np.array(cal["static_load_N"])
    table, curves = [], []
    for tire, run, _ in tires:
        peak = fmu.tire_peak(run)
        vehicle = float((peak(static) * static).sum() / static.sum())
        rows = [r for r in read(out / f"accuracy_{tire}.csv") if r["accepted"]]
        for case in ("no gain errors", "assumed errors"):
            for mu in sorted({r["mu_road"] for r in rows}) + ["all"]:
                g = [r for r in rows if r["case"] == case and (mu == "all" or r["mu_road"] == mu)]
                road, hat, load = (np.array([r[k] for r in g]) for k in ("mu_road", "mu_hat", "rear_load_min_N"))
                e_probe, e_veh = hat / (road * peak(load)) - 1.0, hat / (road * vehicle) - 1.0
                table.append({"tire": tire, "case": case, "mu_road": mu, "accepted": len(g), "probe_wheel_load_N": float(load.mean()),
                              "peak_over_mu_at_800N": float(peak(800.0)), "peak_over_mu_vehicle_static": vehicle, "peak_over_mu_at_6kN": float(peak(6000.0)),
                              "error_vs_probe_load_mean": float(e_probe.mean()), "error_vs_probe_load_sd": float(e_probe.std()),
                              "error_vs_vehicle_mean": float(e_veh.mean()), "error_vs_vehicle_sd": float(e_veh.std()),
                              "error_vs_6kN_wheel_mean": float((hat / (road * peak(6000.0)) - 1.0).mean()),
                              "within_10pct_of_vehicle": float(np.mean(np.abs(e_veh) <= 0.10)), "above_vehicle_by_10pct": float(np.mean(e_veh > 0.10)),
                              "error_vs_vehicle_max": float(e_veh.max())})
        if (out / f"curve_{tire}.csv").exists():
            for r in read(out / f"curve_{tire}.csv"):
                curves.append({k: r[k] for k in ("tire", "surface", "mu_road", "policy", "seed", "belief_at_entry", "entry_speed_kmh", "friction_use_max",
                                                 "max_lane_offset_m", "outcome")})
    write_csv(out / "accuracy_summary.csv", table)
    if curves:
        write_csv(out / "curve_summary.csv", curves)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, case in zip(axes, ("no gain errors", "assumed errors")):
        for (key, label, color), off in zip((("probe_load", "against the tire's friction at the load of the probe wheel", C1),
                                             ("vehicle", "against the vehicle's friction at static wheel loads", C2)), (-0.09, 0.09)):
            rs = [next(r for r in table if r["tire"] == t and r["case"] == case and r["mu_road"] == "all") for t, _, _ in tires]
            y, sd = [100 * r[f"error_vs_{key}_mean"] for r in rs], [100 * r[f"error_vs_{key}_sd"] for r in rs]
            ax.errorbar(np.arange(3) + off, y, yerr=sd, color=color, linewidth=0, elinewidth=2.0, marker="o", markersize=8, markeredgecolor="white",
                        markeredgewidth=2.0, label=label, zorder=4)
            for x, v in zip(np.arange(3) + off, y):
                ax.annotate(f"{v:+.0f}", (x, v), xytext=(9 if off > 0 else -9, 0), textcoords="offset points", ha="left" if off > 0 else "right", va="center",
                            fontsize=10, color=INK)
        ax.axhline(0, color=INK2, linewidth=1.0, zorder=2)
        ax.set_xticks(np.arange(3), [lab for _, _, lab in tires])
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(f"{case.capitalize()}: error of the accepted estimates  [%]\ndot: mean, bar: one standard deviation")
        style(ax, "fall of the tire's peak friction with load")
    axes[0].legend(loc="upper left", fontsize=10)
    axes[0].set_ylim(-30, 35)
    fig.tight_layout()
    fig.savefig(out / "fig_load_sensitive_tire.png")
    plt.close(fig)


def track(new_root: Path, old_root: Path = OUT_ROOT) -> None:
    """Tables of the runs with the limit-tracking probe (``--cycles track``) next to the earlier sequences."""
    q = lambda v, p: float(np.nanpercentile(np.asarray(v, dtype=float), p))   # noqa: E731

    # --- E1: body motion and ride on a straight road, worst of the three surfaces per speed
    keys = (("pitch_peak_deg", "pitch_deg"), ("roll_peak_deg", "roll_deg"), ("aw_total_m_s2", "aw_m_s2"), ("ax_peak_m_s2", "ax_peak_m_s2"),
            ("yaw_rate_peak_deg_s", "yaw_rate_deg_s"), ("lane_offset_peak_m", "lane_offset_m"))
    rows = []
    for root, case, name in ((old_root, "probing", "standard"), (old_root, "probing, fast cycle", "fast"), (new_root, "probing, track cycle", "track")):
        data = [r for r in read(root / FOLDER["e1"] / "comfort_by_speed.csv") if r["case"] == case]
        ref = {r["speed_kmh"]: r["power_kW"] for r in read(root / FOLDER["e1"] / "comfort_by_speed.csv") if r["case"] == "no probing"}
        for v in sorted({r["speed_kmh"] for r in data}):
            g = [r for r in data if r["speed_kmh"] == v]
            rows.append({"sequence": name, "speed_kmh": v, **{short: max(r[f"run_{k}"] for r in g) for k, short in keys},
                         "probe_time_share": float(np.mean([r["probe_time_share"] for r in g])), "extra_power_kW": float(np.mean([r["power_kW"] for r in g]) - ref[v])})
    write_csv(new_root / FOLDER["e1"] / "comfort_vs_previous.csv", rows)

    # --- E2: probing period
    rows = []
    for root, cycles in ((old_root, ("standard", "fast")), (new_root, ("track",))):
        runs, changes = read(root / FOLDER["e2"] / "delay_runs.csv"), read(root / FOLDER["e2"] / "delay_changes.csv")
        curve = read(root / FOLDER["e2"] / "curve_outcome.csv") if (root / FOLDER["e2"] / "curve_outcome.csv").exists() else []
        for cycle in cycles:
            for T in sorted({r["period_s"] for r in runs if r["cycle"] == cycle}):
                rs = [r for r in runs if r["cycle"] == cycle and r["period_s"] == T]
                d = [c["delay_s"] for c in changes if c["cycle"] == cycle and c["period_s"] == T]
                cu = [c for c in curve if c["cycle"] == cycle and c["period_s"] == T]
                rows.append({"sequence": cycle, "period_s": T, "probe_every_s": float(np.mean([r["cycle_every_s"] for r in rs])),
                             "probe_time_s": float(np.nanmean([r["cycle_time_mean_s"] for r in rs])), "probe_time_share": float(np.mean([r["probe_time_share"] for r in rs])),
                             "extra_power_kW": float(np.mean([r["power_kW"] for r in rs]) - 7.7), "delay_median_s": q(d, 50), "delay_p90_s": q(d, 90),
                             "delay_max_s": float(np.nanmax(d)), "missed": int(np.isnan(np.asarray(d, dtype=float)).sum()), "changes": len(d),
                             "aw_m_s2": float(np.mean([r["cruise_aw_total_m_s2"] for r in rs])),
                             "curve_in_lane": sum(c["outcome"] == "stays in lane" for c in cu), "curve_runs": len(cu)})
    write_csv(new_root / FOLDER["e2"] / "period_vs_previous.csv", rows)

    # --- E3: accuracy
    rows = []
    for root, cycles in ((old_root, ("standard", "fast")), (new_root, ("track",))):
        data = read(root / FOLDER["e3"] / "accuracy.csv")
        for cycle in cycles:
            for mu in sorted({r["mu_true"] for r in data}) + ["all"]:
                every = [r for r in data if r["cycle"] == cycle and (mu == "all" or r["mu_true"] == mu)]
                e = np.array([r["rel_error"] for r in every if r["accepted"]])
                first = []
                for m_, sd_ in sorted({(r["mu_true"], r["seed"]) for r in every}):
                    t = [r["t"] for r in every if r["mu_true"] == m_ and r["seed"] == sd_ and r["accepted"]]
                    first.append(min(t) - 1.5 if t else np.nan)
                rows.append({"sequence": cycle, "mu_true": mu, "probes": len(every), "accepted": len(e), "error_mean": float(e.mean()), "error_sd": float(e.std()),
                             "within_10pct": float(np.mean(np.abs(e) <= 0.10)), "within_15pct": float(np.mean(np.abs(e) <= 0.15)),
                             "error_min": float(e.min()), "error_max": float(e.max()), "probe_time_s": float(np.mean([r["duration_s"] for r in every if r["accepted"]])),
                             "first_estimate_mean_s": float(np.nanmean(first)), "first_estimate_max_s": float(np.nanmax(first)), "runs_without_estimate": int(np.isnan(first).sum())})
    write_csv(new_root / FOLDER["e3"] / "accuracy_vs_previous.csv", rows)
    rows = []
    for root, name in ((old_root, "fast"), (new_root, "track")):
        data = read(root / FOLDER["e3"] / "error_budget.csv")
        for case in dict.fromkeys(r["case"] for r in data):
            for mu in sorted({r["mu_true"] for r in data}):
                g = [r for r in data if r["case"] == case and r["mu_true"] == mu]
                e = np.array([r["rel_error"] for r in g if r["accepted"]])
                rows.append({"sequence": name, "case": case, "mu_true": mu, "probes": len(g), "accepted": len(e), "error_mean": float(e.mean()) if len(e) else np.nan,
                             "error_sd": float(e.std()) if len(e) else np.nan, "within_10pct": float(np.mean(np.abs(e) <= 0.10)) if len(e) else np.nan})
    write_csv(new_root / FOLDER["e3"] / "error_budget_vs_previous.csv", rows)

    # --- E4: curves
    rows = []
    for root, name in ((old_root, "standard"), (new_root, "track")):
        for r in read(root / FOLDER["e4"] / "single_curve.csv"):
            if r["policy"] == "probing" or root == new_root:
                rows.append({"sequence": name if r["policy"] == "probing" else "-", **{k: r.get(k) for k in ("scenario", "policy", "seed", "belief_at_entry", "entry_speed_kmh",
                             "friction_use_max", "avail_fx_min_g", "avail_fy_min_g", "max_lane_offset_m", "outcome", "time_s", "power_kW", "probe_time_share")}})
    write_csv(new_root / FOLDER["e4"] / "single_curve_vs_previous.csv", rows)
    rows = []
    for root, name in ((old_root, "standard"), (new_root, "track")):
        totals, curves = read(root / FOLDER["e4"] / "route_totals.csv"), read(root / FOLDER["e4"] / "route_curves.csv")
        for r in totals:
            if r["policy"] == "probing" or root == new_root:
                cu = [c for c in curves if c["policy"] == r["policy"] and c["seed"] == r["seed"]]
                rows.append({"sequence": name if r["policy"] == "probing" else "-", "policy": r["policy"], "seed": r["seed"], "finished": r["finished"], "time_s": r["time_s"],
                             "curves_in_lane": r["curves_in_lane"], "max_lane_offset_m": r["max_lane_offset_m"], "energy_kWh": r["energy_kWh"],
                             "belief_at_entry": " / ".join(f"{c['belief_at_entry']:.2f}" for c in cu if c.get("reached")),
                             "entry_speed_kmh": " / ".join(f"{c['entry_speed_kmh']:.0f}" for c in cu if c.get("reached")),
                             "friction_use_max": " / ".join(f"{c['friction_use_max']:.2f}" for c in cu if c.get("reached")),
                             "probe_time_share": r.get("probe_time_share"), "power_kW": r.get("power_kW")})
    write_csv(new_root / FOLDER["e4"] / "route_vs_previous.csv", rows)


def read_json(path: Path) -> dict:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


SPEED_RAMP = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e")      # one hue, light to dark: 40 to 120 km/h (validated as an ordinal ramp)
WINTER_PANELS = [("run_aw_total_m_s2", "Weighted acceleration (ISO 2631-1), r.m.s.  [m/s²]", 1.0), ("run_ax_peak_m_s2", "Longitudinal acceleration, peak  [m/s²]", 1.0),
                 ("run_yaw_rate_peak_deg_s", "Yaw rate, peak  [deg/s]", 1.0), ("run_lane_offset_peak_m", "Lane offset, peak  [m]", 1.0),
                 ("ax_peak_share_of_grip", "Longitudinal acceleration peak, share of the road's grip  [%]", 100.0),
                 ("lateral_reserve_min", "Side force still available, lowest value  [% of the road's grip]", 100.0)]


def e6(out: Path) -> None:
    """Winter roads: collects the rows of the runs, writes the tables and two figures per probe sequence."""
    from risk_aware_active_suspension.review.paper_experiments import WINTER

    data = [read_json(f) for f in sorted((out / "rows").glob("*.json"))]
    rows, est = [d["row"] for d in data], [e for d in data for e in d["estimates"]]
    write_csv(out / "winter_runs.csv", rows)
    write_csv(out / "winter_estimates.csv", est)
    speeds = sorted({r["speed_kmh"] for r in rows})
    cycles = [c for c in ("track", "fast", "standard") if any(r["cycle"] == c for r in rows)]
    uniform = sorted((n for n, (mu, _) in WINTER.items() if isinstance(mu, float)), key=lambda n: WINTER[n][0])
    mixed = [n for n in WINTER if n not in uniform]
    get = lambda cycle, name, v, key: next((r[key] for r in rows if r["cycle"] == cycle and r["scenario"] == name and r["speed_kmh"] == v), np.nan)   # noqa: E731

    # table: per road and sequence, the worst value over the speeds
    table = []
    for cycle in cycles:
        for name in WINTER:
            sel = [r for r in rows if r["cycle"] == cycle and r["scenario"] == name]
            if not sel:
                continue
            worst = lambda key, f=max: f(r[key] for r in sel)       # noqa: E731
            err = [r["error_mean"] for r in sel if np.isfinite(r["error_mean"])]
            table.append({"cycle": cycle, "scenario": name, "road": WINTER[name][1], "mu_low": sel[0]["mu_low"], "mu_high": sel[0]["mu_high"], "speeds": len(sel),
                          "aw_m_s2": worst("run_aw_total_m_s2"), "ax_peak_m_s2": worst("run_ax_peak_m_s2"), "ax_peak_share_of_grip": worst("ax_peak_share_of_grip"),
                          "pitch_deg": worst("run_pitch_peak_deg"), "roll_deg": worst("run_roll_peak_deg"), "yaw_rate_deg_s": worst("run_yaw_rate_peak_deg_s"),
                          "lane_offset_m": worst("run_lane_offset_peak_m"), "speed_dev_kmh": worst("run_speed_dev_peak_kmh"),
                          "slip_peak_front": worst("slip_peak_front"), "slip_peak_rear": worst("slip_peak_rear"), "backstop_ms": worst("backstop_ms"),
                          "lateral_reserve_min": worst("lateral_reserve_min", min), "lateral_reserve_idle_min": worst("lateral_reserve_idle", min),
                          "cycles": sum(r["cycles"] for r in sel), "aborted": sum(r["aborted"] for r in sel), "accepted": sum(r["accepted"] for r in sel),
                          "error_mean_low": min(err) if err else np.nan, "error_mean_high": max(err) if err else np.nan,
                          "belief_low": worst("belief_low", min), "belief_high": worst("belief_high")})
    write_csv(out / "winter_summary.csv", table)

    for cycle in cycles:
        # uniform roads: each measure against the road friction, one line per speed
        fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.8))
        xs = np.arange(len(uniform))
        for ax, (key, title, scale) in zip(axes.ravel(), WINTER_PANELS):
            for v, color in zip(speeds, SPEED_RAMP):
                ax.plot(xs, [scale * get(cycle, n, v, key) for n in uniform], color=color, linewidth=2.0, marker="o", markersize=6.5, markeredgecolor="white",
                        markeredgewidth=1.2, label=f"{v:.0f} km/h", zorder=4)
            ax.set_title(title, fontsize=11.5)
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{WINTER[n][0]:.2f}\n" + WINTER[n][1].lower().replace(" ", "\n") for n in uniform], fontsize=9.5)
            ax.set_ylim(bottom=0)
            style(ax, "road friction")
        axes[0, 0].axhline(0.315, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
        axes[0, 0].text(xs[0], 0.315, "0.315: below this ISO 2631-1 rates a ride as not uncomfortable", fontsize=9.5, color=INK2, va="bottom")
        axes[0, 0].set_ylim(0, 0.36)
        axes[1, 2].set_ylim(0, 105)
        axes[0, 1].legend(loc="upper left", fontsize=10, ncol=2)
        fig.tight_layout(w_pad=2.0, h_pad=1.6)
        fig.savefig(out / f"fig_winter_vs_friction_{cycle}.png")
        plt.close(fig)

        # roads that are not uniform, against the uniform wet road and the uniform ice
        series = [("wet", "wet asphalt (uniform)", REF, "o"), ("ice010", "smooth ice (uniform)", C1, "o"), ("split_snow_wet", "packed snow left, wet asphalt right", C2, "s"),
                  ("split_ice_wet", "ice left, wet asphalt right", C3, "D"), ("patches", "wet asphalt with ice patches", C4, "^")]
        panels = WINTER_PANELS[:4] + [("backstop_ms", "Time with a wheel beyond 15 % slip  [ms in 28 s]", 1.0), ("lateral_reserve_min", WINTER_PANELS[5][1], 100.0)]
        fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.8))
        for ax, (key, title, scale) in zip(axes.ravel(), panels):
            for name, label, color, marker in series:
                ax.plot(speeds, [scale * get(cycle, name, v, key) for v in speeds], color=color, linewidth=2.0, marker=marker, markersize=6.5, markeredgecolor="white",
                        markeredgewidth=1.2, label=label, zorder=4)
            ax.set_title(title, fontsize=11.5)
            ax.set_xticks(speeds)
            ax.set_ylim(bottom=0)
            style(ax, "speed  [km/h]")
        axes[0, 0].axhline(0.315, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
        axes[0, 0].text(speeds[0], 0.315, "0.315: ISO 2631-1 \"not uncomfortable\" limit", fontsize=9.5, color=INK2, va="bottom")
        axes[0, 0].set_ylim(0, max(0.36, axes[0, 0].get_ylim()[1]))
        axes[1, 2].set_ylim(0, 105)
        axes[0, 1].legend(loc="upper left", fontsize=9.5)
        fig.tight_layout(w_pad=2.0, h_pad=1.6)
        fig.savefig(out / f"fig_winter_mixed_roads_{cycle}.png")
        plt.close(fig)

    # two consecutive probes at 80 km/h (one per rear wheel): uniform ice, and ice under the left wheels only
    names = ("front left", "front right", "rear left", "rear right")
    for cycle in cycles:
        logs = [(n, title, out / "logs" / f"v080_{n}_{cycle}.npz") for n, title in (("ice010", "smooth ice, friction 0.10"), ("split_ice_wet", "ice left (0.10), wet asphalt right (0.50)"))]
        if not all(f.exists() for _, _, f in logs):
            continue
        fig, axes = plt.subplots(4, 2, figsize=(14.5, 10.0), sharex=True, sharey="row")
        for col, (name, title, f) in enumerate(logs):
            log = dict(np.load(f))
            t = log["t"]
            t0 = t[np.flatnonzero(log["state"] > 0)[0]] - 0.4
            m = (t >= t0) & (t <= t0 + (4.6 if cycle == "track" else 7.0))
            for w, color in enumerate((C1, C2, C3, C4)):
                axes[0, col].plot(t[m] - t0, log["fz"][m, w] / 1e3, color=color, linewidth=1.7, label=names[w])
                axes[1, col].plot(t[m] - t0, log["fx"][m, w] / 1e3, color=color, linewidth=1.7)
                axes[1, col].plot(t[m] - t0, log["mu"][m, w] * log["fz"][m, w] / 1e3 * np.where(w < 2, 1.0, -1.0), color=color, linewidth=0.9, linestyle=(0, (2, 2)))
                axes[2, col].plot(t[m] - t0, 100.0 * np.abs(log["kappa"][m, w]), color=color, linewidth=1.7)
            axes[3, col].plot(t[m] - t0, log["r"][m], color=C1, linewidth=1.7, label="yaw rate  [deg/s]")
            axes[3, col].plot(t[m] - t0, log["ax"][m], color=C2, linewidth=1.7, label="longitudinal acceleration  [m/s²]")
            axes[0, col].set_title(f"{title}\nWheel loads  [kN]")
            axes[1, col].set_title("Longitudinal tire forces  [kN]   (dotted: friction limit of each wheel, drive up, brake down)")
            axes[2, col].set_title("Wheel slip, magnitude  [%]")
            axes[3, col].set_title("Vehicle response")
            axes[3, col].set_xlabel("time from the start of the first probe  [s]")
            for ax in axes[:, col]:
                style(ax)
        axes[0, 0].set_ylim(0, 9.5)
        axes[1, 0].set_ylim(-1.3, 1.3)
        axes[2, 0].axhline(15.0, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
        axes[2, 1].axhline(15.0, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
        axes[2, 0].text(0.0, 15.0, "15 %: the backstop takes the torque away", fontsize=9.5, color=INK2, va="bottom")
        axes[0, 0].legend(ncol=4, loc="upper right", fontsize=9.5)
        axes[3, 0].legend(ncol=2, loc="upper right", fontsize=9.5)
        fig.tight_layout(h_pad=1.2, w_pad=1.5)
        fig.savefig(out / f"fig_probe_on_ice_80kmh_{cycle}.png")
        plt.close(fig)

    print("E6 summary (worst value over the speeds)")
    for r in table:
        print(f"  {r['cycle']:6s} {r['scenario']:15s}: aw {r['aw_m_s2']:.3f} m/s2, ax peak {r['ax_peak_m_s2']:.2f} m/s2 ({100 * r['ax_peak_share_of_grip']:.0f} % of grip), roll {r['roll_deg']:.3f} deg, "
              f"yaw {r['yaw_rate_deg_s']:.2f} deg/s, lane {r['lane_offset_m']:.3f} m, slip f/r {100 * r['slip_peak_front']:.1f}/{100 * r['slip_peak_rear']:.1f} %, backstop {r['backstop_ms']:.0f} ms, "
              f"lateral reserve {r['lateral_reserve_min']:.2f} (idle {r['lateral_reserve_idle_min']:.2f}), accepted {r['accepted']}/{r['cycles']} ({r['aborted']} aborted), "
              f"error {100 * r['error_mean_low']:+.0f} to {100 * r['error_mean_high']:+.0f} %, belief {r['belief_low']:.2f}-{r['belief_high']:.2f}")


ROAD_STYLE = {"dry": (C1, "o"), "wet": (C2, "s"), "snow": (C3, "D"), "ice": (C4, "^")}


def e7(out: Path) -> None:
    """Friction error in the curve: tables, the response to a given error, and the runs with the probe in the loop."""
    from risk_aware_active_suspension.review.paper_experiments import E7_PROBES, E7_ROADS

    rows = [read_json(f)["row"] for f in sorted((out / "rows").glob("*.json"))]
    sweep = sorted((r for r in rows if r["part"] == "given value"), key=lambda r: (list(E7_ROADS).index(r["road"]), r["ratio_given"]))
    probe = [r for r in rows if r["part"] == "probing"]
    roads = [n for n in E7_ROADS if any(r["road"] == n for r in rows)]
    base = {n: next(r for r in sweep if r["road"] == n and abs(r["ratio_given"] - 1.0) < 1e-6) for n in roads if any(r["road"] == n for r in sweep)}
    for r in rows:
        if r["road"] in base:
            r["time_vs_accurate_s"] = r["time_s"] - base[r["road"]]["time_s"]
            r["entry_speed_vs_accurate"] = r["entry_speed_kmh"] / base[r["road"]]["entry_speed_kmh"] - 1.0
    write_csv(out / "curve_vs_friction_error.csv", sweep)
    write_csv(out / "curve_with_probing.csv", probe)

    # per road: where the response to an overestimate turns into leaving the lane, and what an underestimate costs
    table = []
    for n in base:
        sel = [r for r in sweep if r["road"] == n]
        at = lambda ratio, key: next((r[key] for r in sel if abs(r["ratio_given"] - ratio) < 1e-6), np.nan)       # noqa: E731
        bad = [r["ratio_given"] for r in sel if r["result"] != "stays in lane"]
        off = [r["ratio_given"] for r in sel if r["result"] == "leaves road"]
        row = {"road": n, "mu_true": E7_ROADS[n][0], "approach_kmh": E7_ROADS[n][2], "entry_speed_accurate_kmh": base[n]["entry_speed_kmh"],
               "friction_use_accurate": base[n]["friction_use_max"], "offset_outside_accurate_m": base[n]["offset_outside_m"],
               "largest_ratio_in_lane": max(r["ratio_given"] for r in sel if r["result"] == "stays in lane" and (not bad or r["ratio_given"] < min(bad))),
               "smallest_ratio_out_of_lane": min(bad) if bad else np.nan, "smallest_ratio_off_road": min(off) if off else np.nan}
        for ratio in (0.6, 0.8, 1.2, 1.4):
            tag = f"x{ratio:.1f}"
            row.update({f"friction_use_{tag}": at(ratio, "friction_use_max"), f"offset_outside_m_{tag}": at(ratio, "offset_outside_m"),
                        f"time_vs_accurate_s_{tag}": at(ratio, "time_vs_accurate_s"), f"entry_speed_vs_accurate_{tag}": at(ratio, "entry_speed_vs_accurate")})
        for cycle, _ in E7_PROBES:
            pr = [r for r in probe if r["road"] == n and r["cycle"] == cycle]
            if pr:
                q = lambda key, f: f(r[key] for r in pr)       # noqa: E731
                row.update({f"{cycle}_runs": len(pr), f"{cycle}_in_lane": sum(r["result"] == "stays in lane" for r in pr),
                            f"{cycle}_ratio_min": q("ratio_at_entry", min), f"{cycle}_ratio_mean": float(np.mean([r["ratio_at_entry"] for r in pr])), f"{cycle}_ratio_max": q("ratio_at_entry", max),
                            f"{cycle}_friction_use_min": q("friction_use_max", min), f"{cycle}_friction_use_max": q("friction_use_max", max),
                            f"{cycle}_offset_outside_max_m": q("offset_outside_m", max), f"{cycle}_time_vs_accurate_mean_s": float(np.mean([r["time_vs_accurate_s"] for r in pr])),
                            f"{cycle}_time_vs_accurate_max_s": q("time_vs_accurate_s", max)})
        table.append(row)
    write_csv(out / "summary_by_road.csv", table)

    # figure 1: response to the ratio given to the planner; the band is where the probe put the planner (new sequence, all roads and seeds)
    ticks = [0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 8.0]
    band = [r["ratio_at_entry"] for r in probe if r["cycle"] == E7_PROBES[0][0]]
    panels = [("friction_use_max", "Friction in use in the curve, peak  [share of the road's grip]", 1.0, (0.0, 1.05)),
              ("offset_outside_m", "Lane offset towards the outside of the curve, peak  [m]", 1.0, None),
              ("entry_speed_vs_accurate", "Speed at the curve entry, against the accurate value  [%]", 100.0, None),
              ("lateral_reserve_min", "Side force still available in the curve, lowest  [% of the road's grip]", 100.0, (0.0, 62.0))]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    for ax, (key, title, scale, ylim) in zip(axes.ravel(), panels):
        if band:
            ax.axvspan(min(band), max(band), color="#eef0f2", zorder=0)
        ax.axvline(1.0, color=AXIS, linewidth=1.0, zorder=1)
        for n in base:
            sel = [r for r in sweep if r["road"] == n]
            color, marker = ROAD_STYLE[n]
            xs, ys = [r["ratio_given"] for r in sel], [min(scale * r[key], 6.0) if key == "offset_outside_m" else scale * r[key] for r in sel]
            ax.plot(xs, ys, color=color, linewidth=2.0, marker=marker, markersize=6.5, markeredgecolor="white", markeredgewidth=1.2, zorder=4,
                    label=f"{E7_ROADS[n][1].lower()}, friction {E7_ROADS[n][0]:.2f}")
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(title, fontsize=11.5)
        if ylim:
            ax.set_ylim(*ylim)
        style(ax, "friction value given to the planner / true friction")
    axes[0, 0].axhline(cv.ETA_Y, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
    axes[0, 0].text(8.0, cv.ETA_Y, "planned: 0.70", fontsize=9.5, color=INK2, va="bottom", ha="right")
    axes[0, 1].axhline(1.0, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
    axes[0, 1].text(0.6, 1.0, "1 m: edge of the lane", fontsize=9.5, color=INK2, va="bottom")
    axes[0, 1].set_ylim(0.0, 6.3)
    axes[0, 1].set_yticks([0, 1, 2, 3, 4, 5, 6])
    axes[0, 1].set_yticklabels(["0", "1", "2", "3", "4", "5", "6 or more"])
    if band:
        axes[1, 0].text(float(np.sqrt(min(band) * max(band))), axes[1, 0].get_ylim()[1], "planner's value\nwith probing", fontsize=9.5, color=INK2, va="top", ha="center")
    axes[0, 0].legend(loc="lower right", fontsize=10)
    fig.tight_layout(w_pad=2.0, h_pad=1.8)
    fig.savefig(out / "fig_curve_vs_friction_error.png")
    plt.close(fig)

    # figure 2: the probe in the loop, ten seeds per road and sequence
    if probe:
        panels = [("ratio_at_entry", "Planner's friction value at the curve entry / true friction", 1.0, 1.0), ("friction_use_max", "Friction in use in the curve, peak", 1.0, cv.ETA_Y),
                  ("time_vs_accurate_s", "Time for straight and curve, against a planner with the true value  [s]", 1.0, 0.0)]
        fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
        for ax, (key, title, scale, ref) in zip(axes, panels):
            ax.axhline(ref, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
            for k, ((cycle, name), color, marker) in enumerate(zip(E7_PROBES, (C1, C2), ("o", "s"))):
                for i, n in enumerate(roads):
                    ys = sorted(scale * r[key] for r in probe if r["road"] == n and r["cycle"] == cycle)
                    x = i + (k - 0.5) * 0.32
                    ax.scatter(np.full(len(ys), x) + np.linspace(-0.09, 0.09, len(ys)) if ys else [], ys, s=46, color=color, marker=marker, edgecolor="white", linewidth=1.0,
                               zorder=4, label=name if i == 0 else None)
            ax.set_xticks(range(len(roads)))
            ax.set_xticklabels([f"{E7_ROADS[n][1].lower()}\n{E7_ROADS[n][0]:.2f}" for n in roads])
            ax.set_title(title, fontsize=11.5)
            style(ax)
        axes[2].legend(loc="upper left", fontsize=10)
        fig.tight_layout(w_pad=2.0)
        fig.savefig(out / "fig_curve_with_probing.png")
        plt.close(fig)

    print("E7 summary")
    for r in table:
        print(f"  {r['road']:5s} mu {r['mu_true']:.2f}: accurate entry {r['entry_speed_accurate_kmh']:.1f} km/h, use {r['friction_use_accurate']:.2f}, outside {r['offset_outside_accurate_m']:.2f} m | "
              f"in lane up to x{r['largest_ratio_in_lane']:.2f}, out of lane from x{r['smallest_ratio_out_of_lane']:.2f}, off the road from x{r['smallest_ratio_off_road']:.2f} | "
              f"x0.6: use {r['friction_use_x0.6']:.2f}, {r['time_vs_accurate_s_x0.6']:+.1f} s; x0.8: use {r['friction_use_x0.8']:.2f}, {r['time_vs_accurate_s_x0.8']:+.1f} s; "
              f"x1.2: use {r['friction_use_x1.2']:.2f}, outside {r['offset_outside_m_x1.2']:.2f} m; x1.4: use {r['friction_use_x1.4']:.2f}, outside {r['offset_outside_m_x1.4']:.2f} m")
        for cycle, name in E7_PROBES:
            if f"{cycle}_runs" in r:
                print(f"        {name:17s}: {r[f'{cycle}_in_lane']}/{r[f'{cycle}_runs']} in lane, planner x{r[f'{cycle}_ratio_min']:.2f}-{r[f'{cycle}_ratio_max']:.2f} (mean {r[f'{cycle}_ratio_mean']:.2f}), "
                      f"use {r[f'{cycle}_friction_use_min']:.2f}-{r[f'{cycle}_friction_use_max']:.2f}, outside up to {r[f'{cycle}_offset_outside_max_m']:.2f} m, "
                      f"time {r[f'{cycle}_time_vs_accurate_mean_s']:+.1f} s (worst {r[f'{cycle}_time_vs_accurate_max_s']:+.1f} s)")


def e8(out: Path) -> None:
    """Estimator comparison: error of the estimate and time until it is available, per method and friction value."""
    from risk_aware_active_suspension.review.paper_experiments import E8_BRAKE, E8_OURS, E8_TORQUE

    rows = [read_json(f)["row"] for f in sorted((out / "rows").glob("*.json"))]
    for r in rows:      # rows written before the speed reference of the probe runs was fixed (it was the first sample, which is zero)
        if abs(r["dv_kmh"]) > 60.0:
            r["dv_kmh"] = float("nan")
    order = [label for _, label in E8_OURS] + [label for label, _ in E8_TORQUE] + [label for label, _ in E8_BRAKE]
    methods = [m for m in order if any(r["method"] == m for r in rows)]
    mus = sorted({r["mu_true"] for r in rows})
    probes = [{"method": r["method"], "mu_true": r["mu_true"], "seed": r["seed"], "rel_error": e} for r in rows for e in r.get("all_rel_errors", [])]
    write_csv(out / "runs.csv", [{k: v for k, v in r.items() if k != "all_rel_errors"} for r in rows])
    write_csv(out / "probe_estimates.csv", probes)

    def stats(sel: list[dict]) -> dict:
        acc = [r for r in sel if r["accepted"]]
        e = np.array([r["rel_error"] for r in acc])
        t = np.array([r["time_s"] for r in acc])
        mean = lambda key, grp=sel: float(np.nanmean([r[key] for r in grp])) if grp and np.isfinite([r[key] for r in grp]).any() else np.nan       # noqa: E731
        return {"runs": len(sel), "with_estimate": len(acc), "share_with_estimate": len(acc) / max(len(sel), 1),
                "error_mean": float(e.mean()) if len(e) else np.nan, "error_sd": float(e.std()) if len(e) else np.nan,
                "abs_error_mean": float(np.abs(e).mean()) if len(e) else np.nan, "error_min": float(e.min()) if len(e) else np.nan, "error_max": float(e.max()) if len(e) else np.nan,
                "within_10pct_of_estimates": float(np.mean(np.abs(e) <= 0.10)) if len(e) else np.nan, "within_15pct_of_estimates": float(np.mean(np.abs(e) <= 0.15)) if len(e) else np.nan,
                "within_10pct_of_runs": float(np.sum(np.abs(e) <= 0.10)) / max(len(sel), 1), "within_15pct_of_runs": float(np.sum(np.abs(e) <= 0.15)) / max(len(sel), 1),
                "time_median_s": float(np.median(t)) if len(t) else np.nan, "time_p90_s": float(np.percentile(t, 90)) if len(t) else np.nan, "time_max_s": float(t.max()) if len(t) else np.nan,
                "axle_force_kN": mean("axle_force_max_N") / 1e3, "side_force_left": mean("lateral_reserve_min"), "rear_side_force_left": mean("rear_reserve_min"),
                "energy_kJ": mean("energy_kJ", acc), "power_peak_kW": mean("power_peak_kW"), "speed_change_kmh": mean("dv_kmh"),
                "ax_peak_m_s2": mean("ax_peak_m_s2"), "yaw_rate_peak_deg_s": mean("yaw_rate_peak_deg_s")}

    by_mu = [{"method": m, "mu_true": mu, **stats([r for r in rows if r["method"] == m and r["mu_true"] == mu])} for m in methods for mu in mus
             if any(r["method"] == m and r["mu_true"] == mu for r in rows)]
    overall = [{"method": m, "mu_range": rng, **stats([r for r in rows if r["method"] == m and lo <= r["mu_true"] <= hi])}
               for rng, lo, hi in (("0.1-1.0", 0.0, 2.0), ("0.2-1.0", 0.15, 2.0)) for m in methods]
    write_csv(out / "summary_by_friction.csv", by_mu)
    write_csv(out / "summary.csv", overall)
    get = lambda m, mu, key: next((r[key] for r in by_mu if r["method"] == m and r["mu_true"] == mu), np.nan)       # noqa: E731

    # figure 1: the two probes against the quicker torque ramp and the strongest braking event
    shown = [m for m in (order[0], order[1], E8_TORQUE[-1][0], E8_BRAKE[-1][0]) if m in methods]
    look = dict(zip(shown, zip((C1, C2, C3, C4), ("o", "s", "D", "^"))))
    panels = [("error_mean", "Error of the estimate, mean and standard deviation  [%]", 100.0), ("within_10pct_of_runs", "Runs with an estimate within 10 % of the truth  [%]", 100.0),
              ("time_median_s", "Time until the estimate is available, median  [s]", 1.0), ("axle_force_kN", "Largest axle force of the excitation  [kN]", 1.0),
              ("rear_side_force_left", "Side force the rear axle can still give during the excitation, lowest  [%]", 100.0), ("energy_kJ", "Electrical energy for one estimate  [kJ]", 1.0)]
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.4))
    for ax, (key, title, scale) in zip(axes.ravel(), panels):
        for k, m in enumerate(shown):
            color, marker = look[m]
            ys = np.array([scale * get(m, mu, key) for mu in mus])
            xs = np.array(mus) + (k - 1.5) * 0.012 * (key == "error_mean")
            if key == "error_mean":
                ax.errorbar(xs, ys, yerr=[scale * get(m, mu, "error_sd") for mu in mus], color=color, linewidth=1.2, capsize=2.5, fmt="none", zorder=3)
            ax.plot(xs, ys, color=color, linewidth=2.0, marker=marker, markersize=6.5, markeredgecolor="white", markeredgewidth=1.2, label=m, zorder=4)
        ax.set_title(title, fontsize=11.5)
        ax.set_xticks(mus)
        style(ax, "true road friction")
    axes[0, 0].axhline(0.0, color=AXIS, linewidth=1.0, zorder=1)
    axes[0, 1].set_ylim(0, 105)
    axes[1, 1].set_ylim(0, 105)
    for ax in (axes[0, 2], axes[1, 0], axes[1, 2]):
        ax.set_ylim(bottom=0)
    axes[0, 2].legend(loc="center right", fontsize=9.5, bbox_to_anchor=(1.0, 0.58))
    fig.tight_layout(w_pad=2.0, h_pad=1.8)
    fig.savefig(out / "fig_estimators_vs_friction.png")
    plt.close(fig)

    # figure 2: all methods, time against error (friction 0.2 to 1.0)
    ov = [r for r in overall if r["mu_range"] == "0.2-1.0"]
    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    for r in ov:
        ours = r["method"] in order[:2]
        ax.scatter(r["time_median_s"], 100.0 * r["abs_error_mean"], s=40.0 + 260.0 * r["share_with_estimate"], color=C1 if ours else C2 if r["method"].startswith("torque") else C4,
                   edgecolor="white", linewidth=1.2, zorder=4)
        below = r["method"] == E8_TORQUE[-1][0]       # this label would run into the one of the slower ramp
        ax.annotate(f"{r['method']}\n{100 * r['share_with_estimate']:.0f} % of the runs give an estimate", (r["time_median_s"], 100.0 * r["abs_error_mean"]),
                    xytext=(0, -14) if below else (9, 0), textcoords="offset points", fontsize=9.5, color=INK, va="top" if below else "center", ha="center" if below else "left")
    ax.set_xlim(0.0, max(r["time_median_s"] for r in ov if np.isfinite(r["time_median_s"])) * 1.45)
    ax.set_ylim(bottom=0)
    ax.set_title("Estimate of the road friction: time against error (friction 0.2 to 1.0, ten noise seeds each)", fontsize=11.5)
    ax.set_ylabel("mean absolute error of the estimates  [%]")
    style(ax, "time until the estimate is available, median  [s]")
    fig.tight_layout()
    fig.savefig(out / "fig_time_vs_error.png")
    plt.close(fig)

    print("E8 summary")
    for r in overall:
        print(f"  mu {r['mu_range']} {r['method']:32s}: estimate in {r['with_estimate']:3d}/{r['runs']:3d} runs, error {100 * r['error_mean']:+5.1f} ± {100 * r['error_sd']:4.1f} % "
              f"(|e| mean {100 * r['abs_error_mean']:4.1f} %, range {100 * r['error_min']:+.0f} to {100 * r['error_max']:+.0f} %), within 10 % {100 * r['within_10pct_of_estimates']:3.0f} % of estimates "
              f"/ {100 * r['within_10pct_of_runs']:3.0f} % of runs, time median {r['time_median_s']:.2f} s (p90 {r['time_p90_s']:.2f}, max {r['time_max_s']:.2f}), "
              f"axle force {r['axle_force_kN']:.1f} kN, side force left {100 * r['side_force_left']:.0f} % (rear axle {100 * r['rear_side_force_left']:.0f} %), "
              f"{r['energy_kJ']:.1f} kJ, peak {r['power_peak_kW']:.0f} kW, speed {r['speed_change_kmh']:+.1f} km/h")


def main() -> None:
    groups = sys.argv[1:] or ["e1", "e2", "e3", "e4", "e5"]
    if groups[0] == "track":       # python -m ...paper_report track <folder of the runs with --cycles track>
        track(Path(groups[1]))
        return
    if groups[0] in ("e6", "e7", "e8"):  # python -m ...paper_report e6 [folder that holds E6_winter_roads]
        {"e6": e6, "e7": e7, "e8": e8}[groups[0]]((Path(groups[1]) if len(groups) > 1 else OUT_ROOT) / FOLDER[groups[0]])
        return
    for g in groups:
        {"e1": e1, "e2": e2, "e3": e3, "e3tire": e3tire, "e4": e4, "e5": e5}[g](OUT_ROOT / FOLDER[g])


if __name__ == "__main__":
    main()
