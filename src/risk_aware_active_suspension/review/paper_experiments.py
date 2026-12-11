"""The four experiment groups of the revised paper (Dec 2026). CarSim co-simulation.

E1  comfort    probing on a straight road: body motion and ride comfort, at five speeds
E2  period     probing period: detection delay against cost, two probe sequences
E3  accuracy   accuracy of the friction estimate, and what an estimation error does in a curve
E4  baselines  against fixed-friction planners (single curve, mixed road, three-curve route)
               and against torque-only excitation (``probe_compare``)

Results go to ``<paper repo>/experiments/E?_*``: one csv per table, logs as npz
(decimated), figures and a README per group are written by ``paper_report``.

Run (CarSim GUI must be open)::

    python -m risk_aware_active_suspension.review.paper_experiments e1 [e2 e3 e4]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import signal

from risk_aware_active_suspension.plants.carsim_fmu import CarSimFmuPlant
from risk_aware_active_suspension.review import build_probe_fmu, probe_compare as pc
from risk_aware_active_suspension.review import probe_curve as cv
from risk_aware_active_suspension.review.brake_bound import DT, G, REPO, iso_road

OUT_ROOT = Path(r"F:\我的编程项目\430_主动悬架论文\experiments")
FOLDER = {"e1": "E1_comfort_on_straight", "e2": "E2_probing_period", "e3": "E3_estimation_accuracy", "e4": "E4_baseline_comparison",
          "e5": "E5_active_suspension_in_curve"}
# probe sequences: "standard" shifts load to both diagonals in one cycle; "fast" to one diagonal per cycle (alternating), with quicker ramps
CYCLES = {"standard": {}, "fast": {"double": False, "rate": 6000.0, "retreat": 12000.0, "torque_rate": 6000.0, "settle": 0.2, "baseline": 0.25, "dwell": 0.1}}
SURFACES = {"dry": cv.MU_DRY, "wet": cv.MU_WET, "snow": cv.MU_SNOW}
LABEL = {cv.MU_DRY: "Dry asphalt", cv.MU_WET: "Wet asphalt", cv.MU_SNOW: "Packed snow / ice"}
FAR = 20000.0        # m: a "straight road" is a track whose curve is never reached


class Bench:
    def __init__(self):
        if not pc.DST_FMU.exists():
            pc.build()
        self.cs = CarSimFmuPlant(pc.DST_FMU)
        self.cal = pc.calibrate(self.cs, OUT_ROOT / "_calibration")
        self.noise = pc.Noise()
        self.mass = float(self.cal.static.sum() / G)
        self._plants = {80.0: self.cs}

    def plant(self, speed_kmh: float) -> CarSimFmuPlant:
        if speed_kmh not in self._plants:
            self._plants[speed_kmh] = CarSimFmuPlant(build_probe_fmu.build(speed=speed_kmh))
        return self._plants[speed_kmh]

    def run(self, zones, track, seed=0, policy="probe", period=6.0, cycle="standard", speed_kmh=80.0, belief0=None, duration=120.0, stop_at=None, road=None,
            t_first=None, noise=None, **pilot_kw):
        noise = noise or self.noise

        def make():
            pilot = cv.Pilot(track, self.cal, noise, seed, policy, period, self.mass, v_set=speed_kmh / 3.6, belief0=belief0, **{**CYCLES[cycle], **pilot_kw})
            if t_first is not None:
                pilot.t_next = t_first
            return pilot

        return cv.run(self.plant(speed_kmh), zones, make, track, noise, seed, self.cal.static, duration=duration, stop_at=stop_at, road=road)


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def save_log(path: Path, log: dict, pilot, zones, extra: dict, every: int = 10) -> None:
    """Decimated log (default 100 Hz, single precision) and the probe results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_name(path.name + ".npz"), **{k: v[::every].astype(np.float32) for k, v in log.items()})      # names may contain dots
    path.with_name(path.name + ".json").write_text(json.dumps({"zones": zones, "results": pilot.results, "events": pilot.events, **extra}, indent=1, default=float), encoding="utf-8")


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------


def _iso_weight(x: np.ndarray, kind: str) -> np.ndarray:
    """ISO 2631-1 frequency weighting: Wk (vertical) or Wd (horizontal), 1 kHz input."""
    w1 = 2 * np.pi * 0.4
    hp = ([1.0, 0.0, 0.0], [1.0, np.sqrt(2.0) * w1, w1 ** 2])
    f3, f4, q4 = (12.5, 12.5, 0.63) if kind == "k" else (2.0, 2.0, 0.63)
    w3, w4 = 2 * np.pi * f3, 2 * np.pi * f4
    trans = ([1.0 / w3, 1.0], [1.0 / w4 ** 2, 1.0 / (q4 * w4), 1.0])
    stages = [hp, trans]
    if kind == "k":
        w5, w6, q5, q6 = 2 * np.pi * 2.37, 2 * np.pi * 3.35, 0.91, 0.91
        stages.append(([1.0 / w5 ** 2, 1.0 / (q5 * w5), 1.0], [1.0 / w6 ** 2, 1.0 / (q6 * w6), 1.0]))
    y = x - np.mean(x)
    for num, den in stages:
        b, a = signal.bilinear(num, den, fs=1.0 / DT)
        y = signal.lfilter(b, a, y)
    return y


def comfort(log: dict, mask: np.ndarray, ref: np.ndarray | None = None) -> dict:
    """Body motion and ride measures over ``mask`` (full-rate log). Angles relative to the mean over ``ref`` (default: the mask)."""
    ref = mask if ref is None else ref
    out = {}
    for key, name in (("pitch", "pitch"), ("roll", "roll")):
        d = log[key][mask] - np.mean(log[key][ref])
        out[f"{name}_peak_deg"], out[f"{name}_rms_deg"] = float(np.abs(d).max()), float(np.sqrt(np.mean(d ** 2)))
    out["pitch_rate_peak_deg_s"] = float(np.abs(log["pitch_rate"][mask]).max())
    out["roll_rate_peak_deg_s"] = float(np.abs(log["roll_rate"][mask]).max())
    for key in ("ax", "ay", "az"):
        d = log[key][mask] - (np.mean(log[key][ref]) if key == "az" else 0.0)
        out[f"{key}_rms_m_s2"], out[f"{key}_peak_m_s2"] = float(np.sqrt(np.mean(d ** 2))), float(np.abs(d).max())
    wz, wx, wy = _iso_weight(log["az"], "k")[mask], _iso_weight(log["ax"], "d")[mask], _iso_weight(log["ay"], "d")[mask]
    out["awz_m_s2"], out["awx_m_s2"], out["awy_m_s2"] = (float(np.sqrt(np.mean(q ** 2))) for q in (wz, wx, wy))
    out["aw_total_m_s2"] = float(np.sqrt(out["awz_m_s2"] ** 2 + out["awx_m_s2"] ** 2 + out["awy_m_s2"] ** 2))
    out["yaw_rate_peak_deg_s"] = float(np.abs(log["r"][mask]).max())
    out["lane_offset_peak_m"] = float(np.abs(log["lat"][mask]).max())
    out["speed_dev_peak_kmh"] = float(np.abs(log["v"][mask] - np.mean(log["v"][ref])).max() * 3.6)
    return out


def reserves(log: dict, mass: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Friction in use (vehicle level) and the force still available along and across the wheels, in g."""
    cap = log["mu"] * log["fz"]
    use = np.hypot(log["fx"].sum(axis=1), log["fy"].sum(axis=1)) / np.maximum(cap.sum(axis=1), 1.0)
    avail_x = (np.sqrt(np.maximum(cap ** 2 - log["fy"] ** 2, 0.0)) - np.abs(log["fx"])).sum(axis=1) / (mass * G)
    avail_y = (np.sqrt(np.maximum(cap ** 2 - log["fx"] ** 2, 0.0)) - np.abs(log["fy"])).sum(axis=1) / (mass * G)
    return use, avail_x, avail_y


def curve_rows(log: dict, pilot, track, zones, mass: float) -> list[dict]:
    """One row per curve of the track: entry speed, lane keeping, friction use and reserves."""
    use, avail_x, avail_y = reserves(log, mass)
    rows = []
    for k, (s_in, s_out) in enumerate(track.curves):
        m = (log["s"] >= s_in) & (log["s"] < s_out)
        if not m.any():
            rows.append({"curve": k + 1, "reached": False})
            continue
        i = int(np.argmax(m))
        off = float(np.abs(log["lat"][m]).max())
        done = bool(log["s"][-1] >= s_out - 1.0)
        rows.append({"curve": k + 1, "reached": True, "mu_true": float(log["mu"][i, 0]), "belief_at_entry": float(log["belief"][i]),
                     "entry_speed_kmh": float(log["v"][i] * 3.6), "max_lane_offset_m": off, "friction_use_max": float(use[m].max()),
                     "friction_use_mean": float(use[m].mean()), "avail_fx_min_g": float(avail_x[m].min()), "avail_fy_min_g": float(avail_y[m].min()),
                     "slip_angle_max_deg": float(np.abs(log["beta"][m]).max()), "time_in_curve_s": float(m.sum() * DT),
                     "outcome": "stays in lane" if done and off <= 1.0 else "leaves lane" if done and off <= 3.0 else "leaves road"})
    return rows


def straight_costs(log: dict, pilot) -> dict:
    """Energy and occupancy while cruising at the set speed (no braking, no curve)."""
    m = (log["t"] > 1.5) & (log["v_target"] >= pilot.v_set - 0.05) & ~pilot.track.in_curve(log["s"]) & (np.abs(log["v"] - pilot.v_set) < 1.0)
    if not m.any():
        return {}
    probing = log["state"] > 0
    row = {"cruise_time_s": float(m.sum() * DT), "probe_time_share": float(probing[m].mean()), "power_kW": float(cv.electric_power(log)[m].mean() / 1e3),
           "probe_cycles": int(pilot.probe_id)}
    row.update({f"cruise_{k}": v for k, v in comfort(log, m).items()})
    return row


# ---------------------------------------------------------------------------
# E1  comfort on a straight road, speed dependence
# ---------------------------------------------------------------------------


def e1(bench: Bench, out: Path, speeds=(40.0, 60.0, 80.0, 100.0, 120.0), duration: float = 32.0) -> None:
    track = cv.Track(straight=FAR)
    rows, est = [], []
    for speed in speeds:
        rough = iso_road("B", seed=3, total=speed / 3.6 * duration + 60.0)
        # (label, surface, policy, road, probe sequence, period)
        cases = [("no probing", "dry", "none", None, "standard", 6.0), ("no probing, ISO class B road", "dry", "none", rough, "standard", 6.0)]
        cases += [("probing", surf, "probe", None, "standard", 6.0) for surf in SURFACES]
        cases += [("probing, fast cycle", surf, "probe", None, "fast", 3.0) for surf in SURFACES]
        if speed == 80.0:
            cases.append(("probing, ISO class B road", "dry", "probe", rough, "standard", 6.0))
        for label, surf, policy, road, cycle, period in cases:
            zones = [(0.0, SURFACES[surf], LABEL[SURFACES[surf]])]
            log, pilot = bench.run(zones, track, seed=1, policy=policy, period=period, cycle=cycle, speed_kmh=speed, duration=duration, road=road, t_first=5.0)
            all_t = log["t"] > 4.0        # the cruise control has settled; the first probe starts at 5 s
            idle = all_t & (log["state"] == 0)
            busy = all_t & (log["state"] > 0)
            ref = idle if idle.any() else all_t
            row = {"speed_kmh": speed, "case": label, "surface": surf, "mu": SURFACES[surf], "cycle": cycle, "period_s": period, "cycles": int(pilot.probe_id),
                   "probe_time_share": float(busy[all_t].mean()), "power_kW": float(cv.electric_power(log)[all_t].mean() / 1e3)}
            row.update({f"run_{k}": v for k, v in comfort(log, all_t, ref).items()})
            if busy.any():
                row.update({f"probing_{k}": v for k, v in comfort(log, busy, ref).items()})
            rows.append(row)
            for r in pilot.results:
                est.append({"speed_kmh": speed, "surface": surf, "cycle": cycle, "road": "ISO B" if road is not None else "flat", "mu_true": SURFACES[surf], "t": r["t"],
                            "duration_s": r["t"] - r["t_start"], "level_N": r["level_N"], "mu_hat": r["mu_hat"], "accepted": r["accepted"], "bound": r["mu_lower_bound"]})
            tag = f"v{speed:03.0f}_{surf}_{'probe' if policy == 'probe' else 'ref'}{'_fast' if cycle == 'fast' else ''}{'_isoB' if road is not None else ''}"
            save_log(out / "logs" / tag, log, pilot, zones, {"speed_kmh": speed, "case": label})
            print(f"E1 {speed:5.0f} km/h {label:30s} {surf:5s}: pitch {row['run_pitch_peak_deg']:.3f} deg, roll {row['run_roll_peak_deg']:.3f} deg, "
                  f"aw {row['run_aw_total_m_s2']:.3f} m/s2, ax peak {row['run_ax_peak_m_s2']:.2f}, yaw {row['run_yaw_rate_peak_deg_s']:.2f} deg/s, "
                  f"lane {row['run_lane_offset_peak_m']:.3f} m, {int(pilot.probe_id)} cycles", flush=True)
        write_csv(out / "comfort_by_speed.csv", rows)
        write_csv(out / "estimates_by_speed.csv", est)


# ---------------------------------------------------------------------------
# E2  probing period
# ---------------------------------------------------------------------------

ZONE_LENGTHS = [260.0, 340.0, 300.0, 380.0, 240.0, 320.0, 360.0, 280.0, 300.0, 340.0, 300.0]     # irregular, so that no period is phase-locked
ZONE_MU = [cv.MU_DRY, cv.MU_WET, cv.MU_SNOW, cv.MU_WET, cv.MU_DRY, cv.MU_SNOW, cv.MU_DRY, cv.MU_WET, cv.MU_SNOW, cv.MU_WET, cv.MU_DRY]


def e2(bench: Bench, out: Path, periods=(2.0, 3.0, 4.0, 6.0, 8.0, 12.0), shifts=(0.0, 70.0)) -> None:
    track = cv.Track(straight=FAR)
    edges = np.concatenate([[0.0], np.cumsum(ZONE_LENGTHS)])
    changes, runs = [], []
    for cycle in CYCLES:
        for period in periods:
            for shift in shifts:
                zones = [(0.0 if i == 0 else float(edges[i] + shift), mu, LABEL[mu]) for i, mu in enumerate(ZONE_MU)]
                log, pilot = bench.run(zones, track, seed=1, period=period, cycle=cycle, duration=200.0, stop_at=float(edges[-1]) + shift)
                cost = straight_costs(log, pilot)
                dets = cv.detection(pilot, zones, log)
                for d, (s0, _, _), prev in zip(dets, zones[1:], ZONE_MU[:-1]):
                    changes.append({"cycle": cycle, "period_s": period, "shift_m": shift, "from_mu": prev, "to_mu": d["mu"], "change_at_m": s0,
                                    "delay_s": d["delay_s"], "delay_m": d["delay_m"], "belief": d["belief"]})
                dl = np.array([d["delay_s"] for d in dets])
                durations = [r["t"] - r["t_start"] for r in pilot.results if r["accepted"]]
                runs.append({"cycle": cycle, "period_s": period, "shift_m": shift, "delay_median_s": float(np.nanmedian(dl)), "delay_max_s": float(np.nanmax(dl)),
                             "missed": int(np.isnan(dl).sum()), "changes": len(dl), "cycle_time_mean_s": float(np.mean(durations)) if durations else float("nan"),
                             "cycle_every_s": float(log["t"][-1] / max(pilot.probe_id, 1)), **cost})
                save_log(out / "logs" / f"straight_{cycle}_T{period:g}_shift{shift:g}", log, pilot, zones, {"cycle": cycle, "period": period}, every=20)
                print(f"E2 {cycle:8s} T {period:4.1f} s shift {shift:+4.0f}: delay median {np.nanmedian(dl):.1f} s, max {np.nanmax(dl):.1f} s, missed {int(np.isnan(dl).sum())}; "
                      f"probing {100 * cost['probe_time_share']:.0f} %, {cost['power_kW']:.1f} kW, a cycle every {runs[-1]['cycle_every_s']:.1f} s", flush=True)
                write_csv(out / "delay_changes.csv", changes)
                write_csv(out / "delay_runs.csv", runs)


def e2curve(bench: Bench, out: Path, periods=(2.0, 3.0, 4.0, 6.0, 8.0, 12.0), curve_shifts=(-60.0, -30.0, 0.0, 30.0, 60.0), budget: int = 45) -> None:
    """The mixed road with its curve: does the snow get known in time? Resumes from ``curve_outcome.csv``; at most ``budget`` runs
    per call (the CarSim solver library becomes unstable after a few hundred sessions in one process)."""
    mixed = cv.Track(cv.STRAIGHT["mixed"])
    path = out / "curve_outcome.csv"
    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    done = {(r["cycle"], float(r["period_s"]), float(r["shift_m"])) for r in rows}
    for cycle in CYCLES:
        for period in periods:
            for shift in curve_shifts:
                if (cycle, period, shift) in done:
                    continue
                if budget <= 0:
                    return
                budget -= 1
                zones = [(0.0, cv.MU_DRY, LABEL[cv.MU_DRY]), (200.0 + shift, cv.MU_WET, LABEL[cv.MU_WET]), (400.0 + shift, cv.MU_SNOW, LABEL[cv.MU_SNOW])]
                log, pilot = bench.run(zones, mixed, seed=1, period=period, cycle=cycle)
                row = {"cycle": cycle, "period_s": period, "shift_m": shift, "snow_run_in_m": cv.STRAIGHT["mixed"] - 400.0 - shift, **curve_rows(log, pilot, mixed, zones, bench.mass)[0]}
                det = cv.detection(pilot, zones, log)
                row["snow_known_after_m"] = det[1]["delay_m"]
                rows.append(row)
                print(f"E2 curve {cycle:8s} T {period:4.1f} s shift {shift:+4.0f}: entry {row['entry_speed_kmh']:.0f} km/h, offset {row['max_lane_offset_m']:.2f} m, {row['outcome']}", flush=True)
                write_csv(out / "curve_outcome.csv", rows)


# ---------------------------------------------------------------------------
# E3  accuracy of the estimate and its effect in the curve
# ---------------------------------------------------------------------------


def e3(bench: Bench, out: Path, mus=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0), seeds=range(10),
       errors=(-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4)) -> None:
    track = cv.Track(straight=FAR)
    rows = []
    for cycle in CYCLES:
        for mu in mus:
            for seed in seeds:
                zones = [(0.0, mu, f"mu {mu:.2f}")]
                log, pilot = bench.run(zones, track, seed=seed, period=0.0, cycle=cycle, duration=14.0)
                for r in pilot.results:
                    rows.append({"cycle": cycle, "mu_true": mu, "seed": seed, "t": r["t"], "duration_s": r["t"] - r["t_start"], "level_N": r["level_N"], "stage": r["stage"],
                                 "mu_hat": r["mu_hat"], "rel_error": r["mu_hat"] / mu - 1.0, "accepted": r["accepted"], "valid": r["valid"], "bound": r["mu_lower_bound"],
                                 "static_load_error": float(pilot.sens.static_gain - 1.0), "torque_gain_error": float(pilot.sens.tq_gain - 1.0)})
            acc = np.array([r["rel_error"] for r in rows if r["cycle"] == cycle and r["mu_true"] == mu and r["accepted"]])
            print(f"E3 {cycle:8s} mu {mu:.1f}: {len(acc)} accepted, error mean {100 * acc.mean() if len(acc) else float('nan'):+.1f} %, "
                  f"sd {100 * acc.std() if len(acc) else float('nan'):.1f} %, max |e| {100 * np.abs(acc).max() if len(acc) else float('nan'):.1f} %", flush=True)
            write_csv(out / "accuracy.csv", rows)
    # what an error of the friction value does in the curve: the planner is given mu * (1 + e)
    single = cv.Track(cv.L_STRAIGHT)
    sens = []
    for surf, mu in SURFACES.items():
        for e in errors:
            zones = [(0.0, mu, LABEL[mu])]
            log, pilot = bench.run(zones, single, policy="fixed", belief0=mu * (1.0 + e))
            row = {"surface": surf, "mu_true": mu, "belief_error": e, "belief": mu * (1.0 + e), "time_s": float(log["t"][-1]), **curve_rows(log, pilot, single, zones, bench.mass)[0]}
            sens.append(row)
            save_log(out / "logs" / f"sensitivity_{surf}_{100 * e:+.0f}pct", log, pilot, zones, {"belief_error": e}, every=20)
            print(f"E3 sensitivity {surf:5s} error {100 * e:+4.0f} %: entry {row['entry_speed_kmh']:.0f} km/h, friction use {row['friction_use_max']:.2f}, "
                  f"offset {row['max_lane_offset_m']:.2f} m, {row['outcome']}", flush=True)
            write_csv(out / "sensitivity.csv", sens)


def e3budget(bench: Bench, out: Path, mus=(0.3, 0.5, 0.8), seeds=range(10)) -> None:
    """Where the estimation error comes from: the same probes with better knowledge of the wheel loads and torques,
    and with less deep unloading (a higher load floor of the unloaded wheels)."""
    base = pc.Noise()
    scaled = lambda k: pc.Noise(torque_gain=k * base.torque_gain, actuator_gain=k * base.actuator_gain, radius_coef=k * base.radius_coef, static_load=k * base.static_load)   # noqa: E731
    cases = [("assumed errors (2 % static load, 3 % actuator force, 3 % torque)", scaled(1.0), 800.0), ("half of the assumed errors", scaled(0.5), 800.0),
             ("no gain errors (signal noise only)", scaled(0.0), 800.0), ("assumed errors, load floor 1200 N", scaled(1.0), 1200.0),
             ("assumed errors, load floor 1600 N", scaled(1.0), 1600.0)]
    track = cv.Track(straight=FAR)
    rows = []
    for label, noise, floor in cases:
        for mu in mus:
            for seed in seeds:
                log, pilot = bench.run([(0.0, mu, f"mu {mu:.2f}")], track, seed=seed, period=0.0, cycle="fast", duration=14.0, noise=noise, fz_floor=floor)
                cost = straight_costs(log, pilot)
                for r in pilot.results:
                    rows.append({"case": label, "load_floor_N": floor, "mu_true": mu, "seed": seed, "level_N": r["level_N"], "mu_hat": r["mu_hat"], "rel_error": r["mu_hat"] / mu - 1.0,
                                 "accepted": r["accepted"], "duration_s": r["t"] - r["t_start"], "power_kW": cost.get("power_kW", float("nan")),
                                 "static_load_error": float(pilot.sens.static_gain - 1.0), "actuator_gain_error": float(pilot.sens.act_gain - 1.0),
                                 "torque_gain_error": float(pilot.sens.tq_gain - 1.0)})
            e = np.array([r["rel_error"] for r in rows if r["case"] == label and r["mu_true"] == mu and r["accepted"]])
            print(f"E3 budget {label:68s} mu {mu:.1f}: {len(e):3d} accepted, mean {100 * e.mean() if len(e) else float('nan'):+5.1f} %, sd {100 * e.std() if len(e) else float('nan'):4.1f} %, "
                  f"within 10 % {100 * np.mean(np.abs(e) <= 0.1) if len(e) else float('nan'):3.0f} %", flush=True)
            write_csv(out / "error_budget.csv", rows)


# ---------------------------------------------------------------------------
# E4  baselines
# ---------------------------------------------------------------------------

ROUTE = [(450.0, 45.0), (500.0, -45.0), (550.0, 45.0)]       # straight before each curve [m], turn [deg]
ROUTE_ZONES = [(0.0, cv.MU_DRY, LABEL[cv.MU_DRY]), (700.0, cv.MU_WET, LABEL[cv.MU_WET]), (1300.0, cv.MU_SNOW, LABEL[cv.MU_SNOW]), (1900.0, cv.MU_DRY, LABEL[cv.MU_DRY])]
POLICIES = [("probing", "probe", None, 0), ("probing", "probe", None, 1), ("probing", "probe", None, 2),
            ("fixed mu 0.80", "fixed", 0.80, 0), ("fixed mu 0.50", "fixed", 0.50, 0), ("fixed mu 0.25", "fixed", 0.25, 0)]


def e4(bench: Bench, out: Path, method_seeds: int = 3) -> None:
    rows = []
    for name, zones in cv.SCENARIOS.items():
        track = cv.Track(cv.STRAIGHT[name])
        for label, policy, belief0, seed in POLICIES:
            log, pilot = bench.run(zones, track, seed=seed, policy=policy, belief0=belief0)
            row = {"scenario": name, "policy": label, "seed": seed, "time_s": float(log["t"][-1]), **curve_rows(log, pilot, track, zones, bench.mass)[0], **straight_costs(log, pilot)}
            rows.append(row)
            save_log(out / "logs" / f"single_{name}_{label.replace(' ', '_')}_seed{seed}", log, pilot, zones, {"scenario": name, "policy": label}, every=20)
            print(f"E4 {name:6s} {label:14s} seed {seed}: entry {row['entry_speed_kmh']:.0f} km/h, use {row['friction_use_max']:.2f}, Fx avail {row['avail_fx_min_g']:.2f} g, "
                  f"Fy avail {row['avail_fy_min_g']:.2f} g, offset {row['max_lane_offset_m']:.2f} m, {row['outcome']}, {row['time_s']:.1f} s", flush=True)
            write_csv(out / "single_curve.csv", rows)
    route = cv.Track(segments=ROUTE, exit_length=150.0)
    rows, totals = [], []
    for label, policy, belief0, seed in POLICIES:
        log, pilot = bench.run(ROUTE_ZONES, route, seed=seed, policy=policy, belief0=belief0, duration=260.0)
        per_curve = curve_rows(log, pilot, route, ROUTE_ZONES, bench.mass)
        for r in per_curve:
            rows.append({"policy": label, "seed": seed, **r})
        finished = bool(log["s"][-1] >= route.length - 3.0)
        totals.append({"policy": label, "seed": seed, "finished": finished, "time_s": float(log["t"][-1]), "distance_m": float(log["s"][-1]),
                       "curves_in_lane": sum(r.get("outcome") == "stays in lane" for r in per_curve), "curves": len(per_curve),
                       "max_lane_offset_m": float(np.abs(log["lat"]).max()), "mean_speed_kmh": float(log["s"][-1] / log["t"][-1] * 3.6),
                       "energy_kWh": float(cv.electric_power(log).sum() * DT / 3.6e6), **straight_costs(log, pilot)})
        save_log(out / "logs" / f"route_{label.replace(' ', '_')}_seed{seed}", log, pilot, ROUTE_ZONES, {"policy": label, "segments": ROUTE}, every=20)
        print(f"E4 route {label:14s} seed {seed}: {'finished' if finished else 'NOT finished'} in {log['t'][-1]:.1f} s, {totals[-1]['curves_in_lane']}/{len(per_curve)} curves in lane, "
              f"max offset {totals[-1]['max_lane_offset_m']:.2f} m", flush=True)
        write_csv(out / "route_curves.csv", rows)
        write_csv(out / "route_totals.csv", totals)


def e4method(bench: Bench | None, out: Path, seeds: int = 3) -> None:
    """Estimation method: load shift against torque-only excitation (``probe_compare``, flat road).
    One process per torque configuration; their tables are merged."""
    dst = out / "method_load_shift_vs_torque"
    dst.mkdir(parents=True, exist_ok=True)
    merged: dict[str, list[dict]] = {"runs.csv": [], "summary.csv": [], "required.csv": []}
    for config in ("front", "rear", "opposing"):
        for attempt in range(4):
            done = sorted((REPO / "results").glob(f"probe_compare_paperE4_{config}_*/required.csv"))
            if done:
                break
            subprocess.run([sys.executable, "-m", "risk_aware_active_suspension.review.probe_compare", "--seeds", str(seeds), "--configs", config,
                            "--tag", f"_paperE4_{config}"], cwd=str(REPO))
        src = sorted((REPO / "results").glob(f"probe_compare_paperE4_{config}_*/required.csv"))[-1].parent
        for name in merged:
            with open(src / name, newline="", encoding="utf-8") as fh:
                merged[name] += list(csv.DictReader(fh))
        shutil.copy2(src / "calibration.json", dst / "calibration.json")
    for name, rows in merged.items():
        write_csv(dst / name, rows)


def wheel_rows(log: dict, track, mass: float) -> dict:
    """Curve measures per wheel: friction use (mean over the constant-radius arc and peak in the curve) and load fluctuation."""
    s_in, s_out = track.curves[0]
    arc = (log["s"] >= s_in + cv.L_CLOTHOID) & (log["s"] < s_out - cv.L_CLOTHOID)
    curve = (log["s"] >= s_in) & (log["s"] < s_out)
    if not arc.any():
        return {}
    cap = np.maximum(log["mu"] * log["fz"], 1.0)
    use = np.hypot(log["fx"], log["fy"]) / cap
    veh = np.hypot(log["fx"].sum(axis=1), log["fy"].sum(axis=1)) / cap.sum(axis=1)
    k = np.ones(200) / 200.0        # 0.2 s mean: the quasi-static load
    fluct = np.column_stack([log["fz"][:, w] - np.convolve(log["fz"][:, w], k, mode="same") for w in range(4)])
    row = {"speed_arc_kmh": float(log["v"][arc].mean() * 3.6), "ay_arc_g": float(log["ay"][arc].mean() / G), "use_vehicle_arc": float(veh[arc].mean()),
           "use_wheel_max_arc": float(use[arc].mean(axis=0).max()), "use_wheel_p99_curve": float(np.percentile(use[curve].max(axis=1), 99)),
           "use_front_arc": float(use[arc][:, :2].mean(axis=0).max()), "use_rear_arc": float(use[arc][:, 2:].mean(axis=0).max()),
           "fz_min_curve_N": float(log["fz"][curve].min()), "fz_fluct_rms_N": float(np.sqrt(np.mean(fluct[arc] ** 2))),
           "roll_arc_deg": float(log["roll"][arc].mean()), "actuator_force_rms_N": float(np.sqrt(np.mean(log["force"][curve] ** 2))),
           "max_lane_offset_m": float(np.abs(log["lat"][curve]).max()), "slip_angle_max_deg": float(np.abs(log["beta"][curve]).max()),
           "finished": bool(log["s"][-1] >= track.length - 3.0)}
    for w, name in enumerate(("FL", "FR", "RL", "RR")):
        row[f"use_{name}_arc"] = float(use[arc][:, w].mean())
    return row


def e5(bench: Bench, out: Path) -> None:
    """Active suspension in the curve. Flat road: diagonal load shift that balances the friction use of the axles.
    Rough road: wheel damping (groundhook) that steadies the tire loads. The planner is given mu * (1 + e) so that the
    curve is taken at increasing shares of the friction limit; the suspension laws use plant signals (best case)."""
    track = cv.Track(cv.L_STRAIGHT)
    rows = []
    flat_cases = [("passive", {"curve_ctrl": "passive"}), ("balance, true mu", {"curve_ctrl": "balance", "curve_mu": "true", "warp_max": 2500.0}),
                  ("balance, mu assumed 0.8", {"curve_ctrl": "balance", "curve_mu": 0.8, "warp_max": 2500.0})]
    for surf, mu in SURFACES.items():
        for e in (0.0, 0.1, 0.2, 0.3, 0.4):
            for label, kw in flat_cases:
                log, pilot = bench.run([(0.0, mu, LABEL[mu])], track, policy="fixed", belief0=mu * (1.0 + e), **kw)
                rows.append({"road": "flat", "surface": surf, "mu": mu, "planned_use": cv.ETA_Y * (1.0 + e), "suspension": label, **wheel_rows(log, track, bench.mass)})
                save_log(out / "logs" / f"flat_{surf}_{100 * e:+.0f}pct_{label.replace(' ', '_').replace(',', '')}", log, pilot, [(0.0, mu, surf)], {"suspension": label}, every=20)
                r = rows[-1]
                print(f"E5 flat {surf:5s} planned {r['planned_use']:.2f} {label:24s}: wheel max {r['use_wheel_max_arc']:.3f} (front {r['use_front_arc']:.3f}, rear {r['use_rear_arc']:.3f}), "
                      f"vehicle {r['use_vehicle_arc']:.3f}, lane {r['max_lane_offset_m']:.2f} m, min load {r['fz_min_curve_N']:.0f} N, force rms {r['actuator_force_rms_N']:.0f} N", flush=True)
                write_csv(out / "curve_suspension.csv", rows)
    rough_cases = [("passive", {"curve_ctrl": "passive"}), ("groundhook 1000 Ns/m", {"curve_ctrl": "groundhook", "hook_gain": 1000.0}),
                   ("groundhook 2500 Ns/m", {"curve_ctrl": "groundhook", "hook_gain": 2500.0})]
    for road_class in ("B", "C"):
        road = iso_road(road_class, seed=5, total=track.length + 60.0)
        for surf, mu in (("wet", cv.MU_WET), ("snow", cv.MU_SNOW)):
            for e in (0.0, 0.2, 0.3):
                for label, kw in rough_cases:
                    log, pilot = bench.run([(0.0, mu, LABEL[mu])], track, policy="fixed", belief0=mu * (1.0 + e), road=road, **kw)
                    rows.append({"road": f"ISO {road_class}", "surface": surf, "mu": mu, "planned_use": cv.ETA_Y * (1.0 + e), "suspension": label,
                                 **wheel_rows(log, track, bench.mass), "az_rms_m_s2": float(np.sqrt(np.mean((log["az"] - log["az"].mean()) ** 2)))})
                    save_log(out / "logs" / f"iso{road_class}_{surf}_{100 * e:+.0f}pct_{label.replace(' ', '_').replace('/', '')}", log, pilot, [(0.0, mu, surf)], {"suspension": label}, every=20)
                    r = rows[-1]
                    print(f"E5 ISO {road_class} {surf:5s} planned {r['planned_use']:.2f} {label:22s}: load fluctuation {r['fz_fluct_rms_N']:.0f} N rms, wheel use p99 {r['use_wheel_p99_curve']:.3f}, "
                          f"mean {r['use_vehicle_arc']:.3f}, lane {r['max_lane_offset_m']:.2f} m, az rms {r['az_rms_m_s2']:.2f}, force rms {r['actuator_force_rms_N']:.0f} N", flush=True)
                    write_csv(out / "curve_suspension.csv", rows)


def e5laws(bench: Bench, out: Path) -> None:
    """Rough-road curve (ISO class C, wet, planned friction use 0.84): simple actuator laws aimed at steadier tire loads.
    The last one feeds back the true tire load, which no vehicle can measure: it marks what such laws can reach."""
    track = cv.Track(cv.L_STRAIGHT)
    road = iso_road("C", seed=5, total=track.length + 60.0)
    laws = {"passive": None,
            "wheel damping 1000 Ns/m": lambda m: 1000.0 * m["vz"],
            "wheel damping, reversed sign": lambda m: -1000.0 * m["vz"],
            "extra damper +1000 Ns/m": lambda m: 1.0 * m["jncr"],
            "extra damper +2500 Ns/m": lambda m: 2.5 * m["jncr"],
            "softer damper -700 Ns/m": lambda m: -0.7 * m["jncr"],
            "tire-load feedback 0.5 (true load)": lambda m: -0.5 * (m["fz_true"] - m["fz_slow"])}
    rows = []
    for name, law in laws.items():
        class Law(cv.Pilot):
            slow = None

            def step(self, t, meas, law=law):
                tq, _ = super().step(t, meas)
                if law is not None and t > 1.0:
                    if self.slow is None:
                        self.slow = meas["fz_true"].copy()
                    self.slow += 0.005 * (meas["fz_true"] - self.slow)      # 0.2 s mean load
                    self.force = np.clip(law(dict(meas, fz_slow=self.slow)), -3000.0, 3000.0)
                return tq, self.force

        log, pilot = cv.run(bench.cs, [(0.0, cv.MU_WET, "wet")], lambda: Law(track, bench.cal, bench.noise, 0, "fixed", 6.0, bench.mass, belief0=cv.MU_WET * 1.2),
                            track, bench.noise, 0, bench.cal.static, road=road)
        rows.append({"law": name, **wheel_rows(log, track, bench.mass), "az_rms_m_s2": float(np.sqrt(np.mean((log["az"] - log["az"].mean()) ** 2)))})
        r = rows[-1]
        print(f"E5 law {name:36s}: load fluctuation {r['fz_fluct_rms_N']:.0f} N rms, wheel use p99 {r['use_wheel_p99_curve']:.3f}, az rms {r['az_rms_m_s2']:.2f}", flush=True)
        write_csv(out / "rough_road_laws.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+", choices=["e1", "e2", "e2curve", "e3", "e3budget", "e4", "e4method", "e5", "e5laws"])
    args = parser.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    bench = Bench() if args.groups != ["e4method"] else None
    for g in args.groups:
        out = OUT_ROOT / FOLDER[g[:2]]
        out.mkdir(exist_ok=True)
        {"e1": e1, "e2": e2, "e2curve": e2curve, "e3": e3, "e3budget": e3budget, "e4": e4, "e4method": e4method, "e5": e5, "e5laws": e5laws}[g](bench, out)
        print(f"{g} done -> {out}", flush=True)


if __name__ == "__main__":
    main()
