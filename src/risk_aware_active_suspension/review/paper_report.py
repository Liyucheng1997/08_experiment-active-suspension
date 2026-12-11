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


def main() -> None:
    groups = sys.argv[1:] or ["e1", "e2", "e3", "e4", "e5"]
    for g in groups:
        {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5}[g](OUT_ROOT / FOLDER[g])


if __name__ == "__main__":
    main()
