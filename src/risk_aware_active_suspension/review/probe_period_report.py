"""Probing period: detection delay against cost (tables and one figure).

Reads ``delay.csv`` (long straight, friction changes every 300 m) and ``sweep.csv``
(mixed road with the curve, friction boundaries shifted) written by ``probe_curve``.

Run::

    python -m risk_aware_active_suspension.review.probe_period_report
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from risk_aware_active_suspension.review.brake_bound import REPO

INK, INK2, GRID, AXIS, BLUE = "#1a1a1a", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
BASE_KW = 7.7        # kW on the straight without probing (same runs, policy "none")
V = 80.0 / 3.6


def read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [{k: (float(v) if v not in ("", "nan", "True", "False") and k != "outcome" else v) for k, v in row.items()} for row in csv.DictReader(fh)]


def main() -> None:
    delay_dir = sorted((REPO / "results").glob("probe_curve_delay_*"))[-1]
    sweep_dir = sorted((REPO / "results").glob("probe_curve_sweep_*"))[-1]
    delay, sweep = read(delay_dir / "delay.csv"), read(sweep_dir / "sweep.csv")
    periods = sorted({r["period_s"] for r in delay})
    table = []
    for T in periods:
        rows = [r for r in delay if r["period_s"] == T]
        d = np.array([float(r["delay_s"]) if r["delay_s"] != "nan" else np.nan for r in rows])
        runs = {r["shift_m"]: r for r in rows}.values()
        sw = [r for r in sweep if r["period_s"] == T]
        table.append({
            "period_s": T,
            "cycle_every_s": float(np.mean([r["time_s"] / r["probe_cycles"] for r in runs])),
            "probing_time_share": float(np.mean([r["probe_time_share"] for r in runs])),
            "extra_power_kW": float(np.mean([r["power_straight_kW"] for r in runs])) - BASE_KW,
            "delay_median_s": float(np.nanmedian(d)), "delay_p90_s": float(np.nanpercentile(d, 90)), "delay_max_s": float(np.nanmax(d)),
            "delay_max_m": float(np.nanmax(d)) * V, "missed": int(np.isnan(d).sum()), "changes": len(d),
            "ax_rms_g": float(np.mean([r["ax_rms_straight_g"] for r in runs])), "az_rms_g": float(np.mean([r["az_rms_straight_g"] for r in runs])),
            "yaw_rate_max_deg_s": float(np.max([r["yaw_rate_max_straight_deg_s"] for r in runs])),
            "lane_offset_max_m": float(np.max([r["lane_offset_max_straight_m"] for r in runs])),
            "curve_ok": sum(r["outcome"] == "stays in lane" for r in sw), "curve_runs": len(sw),
        })
    out = delay_dir / "period_summary.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"{'T [s]':>6} {'cycle every':>11} {'probing':>8} {'extra kW':>8} {'delay med':>9} {'p90':>5} {'max':>5} {'max [m]':>8} {'missed':>6} {'curve ok':>8}")
    for r in table:
        print(f"{r['period_s']:6.0f} {r['cycle_every_s']:10.1f}s {100 * r['probing_time_share']:7.0f}% {r['extra_power_kW']:8.1f} {r['delay_median_s']:8.1f}s "
              f"{r['delay_p90_s']:4.1f}s {r['delay_max_s']:4.1f}s {r['delay_max_m']:8.0f} {r['missed']:3d}/{r['changes']:<3d} {r['curve_ok']:3d}/{r['curve_runs']}")
    print(f"comfort (all periods): ax rms {max(r['ax_rms_g'] for r in table):.3f} g, az rms {max(r['az_rms_g'] for r in table):.3f} g, "
          f"yaw rate max {max(r['yaw_rate_max_deg_s'] for r in table):.2f} deg/s, lane offset max {max(r['lane_offset_max_m'] for r in table):.2f} m")

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 12, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.labelcolor": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150, facecolor="white")
    x = np.arange(len(table))
    labels = ["back to\nback" if r["period_s"] == 0 else f"{r['period_s']:.0f}" for r in table]
    med, p90, mx = (np.array([r[k] for r in table]) for k in ("delay_median_s", "delay_p90_s", "delay_max_s"))
    ax = axes[0]
    ax.vlines(x, med, p90, color=BLUE, linewidth=2.0, zorder=3)      # the worst case of the longest period (one missed change) would hide the rest
    ax.scatter(x, p90, s=42, marker="_", color=BLUE, linewidth=2.0, zorder=4)
    ax.scatter(x, med, s=64, facecolor=BLUE, edgecolor="white", linewidth=1.6, zorder=5)
    for xi, m, top in zip(x, med, p90):
        ax.text(xi + 0.16, m, f"{m:.1f}", fontsize=10.5, color=INK, va="center")
        ax.text(xi + 0.16, top, f"{top:.1f}", fontsize=10.5, color=INK2, va="center")
    ax.set_title("Time until a friction change is known  [s]\ndot: median, bar: up to the 90th percentile", loc="left", fontsize=12.5)
    ax.set_ylim(0, max(p90) * 1.15)
    for ax, key, title, fmt, scale in ((axes[1], "extra_power_kW", "Extra drive power while cruising  [kW]\n(without probing: 7.7 kW)", "{:.1f}", 1.0),
                                       (axes[2], "probing_time_share", "Share of time spent probing  [%]\n(suspension and wheel torques occupied)", "{:.0f}", 100.0)):
        vals = np.array([r[key] for r in table]) * scale
        ax.bar(x, vals, width=0.55, color=BLUE, zorder=3)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.02 * vals.max(), fmt.format(v), fontsize=10.5, color=INK, ha="center", va="bottom")
        ax.set_title(title, loc="left", fontsize=12.5)
        ax.set_ylim(0, vals.max() * 1.18)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("probing period  [s]")
        ax.grid(axis="y", color=GRID, linewidth=1.0, zorder=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(delay_dir / "period_tradeoff.png")
    print(f"wrote {out} and {delay_dir / 'period_tradeoff.png'}")


if __name__ == "__main__":
    main()
