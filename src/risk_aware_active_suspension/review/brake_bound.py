"""Upper-bound test for load protection on torque-loaded wheels (revision, Dec 2026).

Question: on the CarSim plant, how much does a road-induced normal-load dip cost a
wheel whose longitudinal force is imposed by a brake torque, and how much could any
suspension controller gain back?

The absolute upper bound of every load-smoothing controller is the same manoeuvre on
a flat road, so the first quantity is the gap ``disturbed road - flat road`` with the
passive suspension. Only if that gap is large is an actuator-limited bound worth
computing (``--stage oracle``).

Conventions (CarSim FMU): Vx km/h, Ax/Ay in g, AVz deg/s, Kappa < 0 in braking,
corner order FL, FR, RL, RR. The brake pressures are imported at the actuators, so
CarSim's own ABS and its 60 ms pressure lag are bypassed; both are reproduced here
(thresholds and time constant copied from the CarSim dataset).

Run (CarSim GUI must be open, it provides the license)::

    python -m risk_aware_active_suspension.review.brake_bound --stage characterize
    python -m risk_aware_active_suspension.review.brake_bound --stage mechanism
    python -m risk_aware_active_suspension.review.brake_bound --stage gap
    python -m risk_aware_active_suspension.review.brake_bound --stage turn
    python -m risk_aware_active_suspension.review.brake_bound --stage oracle
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from risk_aware_active_suspension.inputs.road import ISO8608_GD_N0, ISO8608_N0
from risk_aware_active_suspension.plants.carsim_fmu import CarSimFmuPlant
from risk_aware_active_suspension.scenarios.carsim_passthrough import DEFAULT_FMU_PATH

REPO = Path(__file__).resolve().parents[3]
G = 9.81
DT = 0.001
V0_KMH = 80.0
WHEELBASE = 2.866          # LX_AXLE(2) of the CarSim dataset
FMU_FORCE_SIGN = -1.0      # as in carsim_v2: positive command raises the tire load
TC_BK = 0.06               # s, CarSim brake actuator time constant
ABS_ON = (0.09, 0.09, 0.09, 0.09)    # re-apply below this slip (CarSim ABS_SLIP_ON)
ABS_OFF = (0.15, 0.15, 0.12, 0.12)   # release above this slip (CarSim ABS_SLIP_OFF)
ABS_VMIN = 2.0             # km/h
T_BRAKE = 1.5              # s, brake onset (CarSim needs about 1 s to settle)
BRAKE_GAIN = np.array([775.0, 775.0, 292.0, 292.0])   # N of tire force per MPa (stage characterize)
SLIP_KP, SLIP_KI = 20.0, 150.0   # MPa and MPa/s per unit slip error, continuous slip controller
DRIVER_KP, DRIVER_KI = 1.05, 2.62   # deg handwheel per deg/s and per deg (carsim_v2 gains: 60 deg/(rad/s), 150 deg/rad)
OUT = (
    "Vx", "Ax", "Ay", "AVz", "Beta", "Xo", "Yo", "Yaw", "Az_SM",
    "Fz_L1", "Fz_R1", "Fz_L2", "Fz_R2", "Fx_L1", "Fx_R1", "Fx_L2", "Fx_R2",
    "Fy_L1", "Fy_R1", "Fy_L2", "Fy_R2", "Kappa_L1", "Kappa_R1", "Kappa_L2", "Kappa_R2",
    "Alpha_L1", "Alpha_R1", "Alpha_L2", "Alpha_R2",
)


# ---------------------------------------------------------------------------
# Road: spatial profiles for the left and right track
# ---------------------------------------------------------------------------


@dataclass
class Road:
    """Height of the left/right track as a function of travelled distance."""

    dx: float = 0.01
    left: np.ndarray = field(default_factory=lambda: np.zeros(2))
    right: np.ndarray = field(default_factory=lambda: np.zeros(2))
    label: str = "flat"

    def heights(self, x_front: float) -> np.ndarray:
        def at(profile: np.ndarray, x: float) -> float:
            if x <= 0.0:
                return float(profile[0])
            pos = x / self.dx
            i = int(pos)
            if i >= len(profile) - 1:
                return float(profile[-1])
            frac = pos - i
            return float(profile[i] * (1.0 - frac) + profile[i + 1] * frac)

        xr = x_front - WHEELBASE
        return np.array([at(self.left, x_front), at(self.right, x_front), at(self.left, xr), at(self.right, xr)])


def flat_road() -> Road:
    return Road()


def bump_road(x0: float, height: float, length: float, track: str = "left", total: float = 200.0, dx: float = 0.01) -> Road:
    """Cosine bump of the given length starting at x0 on one or both tracks (rear wheels pass it too)."""
    x = np.arange(0.0, total, dx)
    z = np.zeros_like(x)
    mask = (x >= x0) & (x <= x0 + length)
    z[mask] = 0.5 * height * (1.0 - np.cos(2.0 * np.pi * (x[mask] - x0) / length))
    zero = np.zeros_like(x)
    left = z if track in ("left", "both") else zero
    right = z if track in ("right", "both") else zero
    return Road(dx, left, right, f"bump{height * 1e3:.0f}mm_{track}")


def iso_road(class_: str, seed: int, total: float = 200.0, dx: float = 0.01, fade: float = 5.0,
             n_min: float = 0.011, n_max: float = 2.83, coherent: bool = False) -> Road:
    """ISO 8608 profile, limited to the standard band (wavelengths 0.35-90 m).

    The CarSim tire sees the height at one contact point, so wavelengths shorter than
    the contact patch must not be fed in; the standard band already excludes them.
    Left and right tracks are independent (no coherence model).
    """
    n = int(round(total / dx))
    freqs = np.fft.rfftfreq(n, d=dx)  # cycles/m
    psd = np.zeros_like(freqs)
    band = (freqs >= n_min) & (freqs <= n_max)
    psd[band] = ISO8608_GD_N0[class_.upper()] * (freqs[band] / ISO8608_N0) ** -2
    x = np.arange(n) * dx
    window = np.clip(x / fade, 0.0, 1.0)
    window = window * window * (3.0 - 2.0 * window)
    tracks = []
    for s in (seed, seed + 1000):
        rng = np.random.default_rng(s)
        phase = rng.uniform(0.0, 2.0 * np.pi, len(freqs))
        spectrum = np.sqrt(psd * n / (2.0 * dx)) * np.exp(1j * phase)
        z = np.fft.irfft(spectrum, n=n)
        tracks.append((z - z[0]) * window)
    if coherent:  # identical left and right tracks: no roll excitation from the road
        return Road(dx, tracks[0], tracks[0], f"ISO-{class_.upper()}_s{seed}_coh")
    return Road(dx, tracks[0], tracks[1], f"ISO-{class_.upper()}_s{seed}")


# ---------------------------------------------------------------------------
# Co-simulation
# ---------------------------------------------------------------------------


@dataclass
class Case:
    road: Road
    mu: float = 0.7
    pressure: float | Callable[[float], float] = 4.0   # MPa, driver demand (same for all wheels)
    abs_on: bool = True
    steer: float = 0.0            # deg handwheel, open loop (ramped in before braking)
    duration: float = 6.0
    v_stop: float = 5.0           # km/h, end of run
    force: Callable[[float], np.ndarray] | None = None   # suspension force command, N (4,)
    label: str = ""
    # Brake-side variants (robustness study)
    brake_split: str = "equal"    # "equal": same pressure at the four wheels; "load": tire force demand
                                  # proportional to the slowly varying wheel load (ideal EBD / cornering brake control)
    slip_ctrl: str = "bangbang"   # "bangbang": CarSim-type threshold ABS; "pi": continuous slip regulation
    tc_bk: float = TC_BK          # s, brake pressure lag
    slip_target: float = 0.08     # slip set point of the "pi" controller
    yaw_ref: np.ndarray | None = None   # deg/s per step: closed-loop driver tracking this yaw rate


def _smooth(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def _inputs(cs: CarSimFmuPlant, steer: float, force: np.ndarray, brake: np.ndarray, road: np.ndarray, mu: float) -> dict[str, float]:
    sm = cs.signal_map
    v = {name: 0.0 for name in sm.input_names}
    v[sm.speed] = V0_KMH
    v[sm.steer] = float(steer)
    for names, data in ((sm.active_force, force), (sm.brake_pressure, brake), (sm.road_height, road)):
        for name, value in zip(names, np.asarray(data, dtype=float)):
            v[name] = float(value)
    for names in (sm.mu_x, sm.mu_y):
        for name in names:
            v[name] = float(mu)
    return v


class CarSimNotRunning(RuntimeError):
    """The FMU returned an all-zero state: CarSim had no licence for this session."""


def run(cs: CarSimFmuPlant, case: Case, attempts: int = 6) -> dict[str, np.ndarray]:
    """Run one case. Without a licence the FMU silently returns zeros, so the first
    200 ms are checked and the session is retried after a pause."""
    import time as _time

    for attempt in range(attempts):
        try:
            return _run_once(cs, case)
        except CarSimNotRunning:
            print(f"  CarSim returned zeros (no licence for this session), retry {attempt + 1}/{attempts}", flush=True)
            _time.sleep(5.0)
    raise CarSimNotRunning("CarSim FMU keeps returning zeros; is the CarSim GUI open with a valid licence?")


def _run_once(cs: CarSimFmuPlant, case: Case, x_holder: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    n = int(round(case.duration / DT))
    keys4 = ("fz", "fx", "fy", "kappa", "alpha", "p", "release", "road", "force")
    log = {k: np.zeros((n, 4)) for k in keys4}
    log.update({k: np.zeros(n) for k in ("t", "vx", "ax", "ay", "r", "beta", "xo", "yo", "yaw", "az", "x")})
    log["steer"] = np.zeros(n)
    p = np.zeros(4)
    release = np.zeros(4, dtype=bool)
    p_int = np.full(4, 1.0e3)
    fz_lp = None
    i_yaw = 0.0
    x = 0.0
    k_end = n
    init = _inputs(cs, 0.0, np.zeros(4), np.zeros(4), case.road.heights(0.0), case.mu)
    with cs.session(start_time=0.0, stop_time=case.duration + DT, initial_inputs=init) as sess:
        for k in range(n):
            t = k * DT
            out = sess.get_reals(OUT)
            vx = out["Vx"]
            if k == 200 and abs(vx) < 1.0:
                raise CarSimNotRunning
            x += max(vx, 0.0) / 3.6 * DT
            kappa = np.array([out["Kappa_L1"], out["Kappa_R1"], out["Kappa_L2"], out["Kappa_R2"]])
            slip = -kappa

            fz_now = np.array([out["Fz_L1"], out["Fz_R1"], out["Fz_L2"], out["Fz_R2"]])
            fz_lp = fz_now.copy() if fz_lp is None else fz_lp + DT / 0.3 * (fz_now - fz_lp)

            p_driver = case.pressure(t) if callable(case.pressure) else case.pressure * _smooth((t - T_BRAKE) / 0.2)
            if case.brake_split == "load":
                # same total tire-force demand as with equal pressures, shared in proportion to the wheel loads
                p_wheel = p_driver * BRAKE_GAIN.sum() * fz_lp / max(fz_lp.sum(), 1.0) / BRAKE_GAIN
            elif case.brake_split == "front":
                p_wheel = np.array([p_driver, p_driver, 0.0, 0.0], dtype=float)   # front-axle torque only (friction_probe)
            elif case.brake_split == "rear":
                p_wheel = np.array([0.0, 0.0, p_driver, p_driver], dtype=float)
            else:
                p_wheel = np.full(4, float(p_driver))
            if case.abs_on and vx > ABS_VMIN:
                if case.slip_ctrl == "pi":
                    err = case.slip_target - slip
                    p_int = np.clip(p_int + DT * SLIP_KI * err, 0.0, p_wheel)
                    p_cmd = np.clip(p_int + SLIP_KP * err, 0.0, p_wheel)
                    release = p_cmd < p_wheel - 1e-3
                else:
                    release = np.where(slip > ABS_OFF, True, np.where(slip < ABS_ON, False, release))
                    p_cmd = np.where(release, 0.0, p_wheel)
            else:
                release = np.zeros(4, dtype=bool)
                p_cmd = p_wheel
            p += DT / case.tc_bk * (p_cmd - p)

            steer = case.steer * _smooth((t - 0.4) / 0.8)
            if case.yaw_ref is not None and t > 1.2:
                e_yaw = float(case.yaw_ref[min(k, len(case.yaw_ref) - 1)] - out["AVz"])
                i_yaw = float(np.clip(i_yaw + DT * e_yaw, -30.0, 30.0))
                steer = float(np.clip(steer + DRIVER_KP * e_yaw + DRIVER_KI * i_yaw, -180.0, 180.0))
            z = case.road.heights(x)
            if x_holder is not None:
                x_holder["x"] = x
            force = case.force(t) if case.force is not None else np.zeros(4)
            sess.set_reals(_inputs(cs, steer, FMU_FORCE_SIGN * force, p, z, case.mu))
            sess.do_step(t, DT)

            log["t"][k], log["vx"][k], log["x"][k], log["steer"][k] = t, vx, x, steer
            log["ax"][k], log["ay"][k], log["az"][k] = out["Ax"] * G, out["Ay"] * G, out["Az_SM"] * G
            log["r"][k], log["beta"][k] = out["AVz"], out["Beta"]
            log["xo"][k], log["yo"][k], log["yaw"][k] = out["Xo"], out["Yo"], out["Yaw"]
            log["fz"][k] = [out["Fz_L1"], out["Fz_R1"], out["Fz_L2"], out["Fz_R2"]]
            log["fx"][k] = [out["Fx_L1"], out["Fx_R1"], out["Fx_L2"], out["Fx_R2"]]
            log["fy"][k] = [out["Fy_L1"], out["Fy_R1"], out["Fy_L2"], out["Fy_R2"]]
            log["alpha"][k] = [out["Alpha_L1"], out["Alpha_R1"], out["Alpha_L2"], out["Alpha_R2"]]
            log["kappa"][k], log["p"][k], log["release"][k], log["road"][k], log["force"][k] = kappa, p, release, z, force
            if t > T_BRAKE + 0.5 and vx < case.v_stop:
                k_end = k + 1
                break
    return {key: val[:k_end] for key, val in log.items()}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def distance_between(run_: dict[str, np.ndarray], v_hi: float, v_lo: float) -> float:
    """Distance travelled while slowing from v_hi to v_lo (km/h), nan if not reached."""
    t, vx, x = run_["t"], run_["vx"], run_["x"]
    after = t >= T_BRAKE
    hi = np.flatnonzero(after & (vx <= v_hi))
    lo = np.flatnonzero(after & (vx <= v_lo))
    if len(hi) == 0 or len(lo) == 0:
        return float("nan")
    return float(x[lo[0]] - x[hi[0]])


def brake_metrics(run_: dict[str, np.ndarray], mu: float, window: tuple[float, float] | None = None) -> dict[str, float]:
    t = run_["t"]
    w = (t >= (window[0] if window else T_BRAKE + 0.4)) & (t <= (window[1] if window else t[-1]))
    slip = -run_["kappa"][w]
    fz, fx, fy = run_["fz"][w], run_["fx"][w], run_["fy"][w]
    rho_t = np.abs(fx) / (mu * np.maximum(fz, 1.0))
    rel = run_["release"][w]
    return {
        "t_end": float(t[-1]),
        "v_end": float(run_["vx"][-1]),
        "mean_decel": float(-np.mean(run_["ax"][w])),
        "slip_max_f": float(slip[:, :2].max()),
        "slip_max_r": float(slip[:, 2:].max()),
        "slip_gt15_ms": float(np.sum(slip.max(axis=1) > 0.15) * DT * 1e3),
        "locked_ms": float(np.sum(slip.max(axis=1) > 0.9) * DT * 1e3),
        "abs_events": float(np.sum(np.diff(rel.astype(int), axis=0) > 0)),
        "abs_release_ms": float(rel.any(axis=1).sum() * DT * 1e3),
        "fz_min_f": float(fz[:, :2].min()),
        "fz_min_r": float(fz[:, 2:].min()),
        "fz_std_f_pct": float(100.0 * fz[:, :2].std(axis=0).mean() / fz[:, :2].mean()),
        "rho_t_mean_f": float(rho_t[:, :2].mean()),
        "rho_t_mean_r": float(rho_t[:, 2:].mean()),
        "util_mean_f": float((np.hypot(fx, fy) / (mu * np.maximum(fz, 1.0)))[:, :2].mean()),
    }


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def _write(out: Path, name: str, rows: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def stage_characterize(cs: CarSimFmuPlant, out: Path) -> None:
    """Slow pressure ramp on a flat road: peak Fx/Fz per axle and the slip where it occurs."""
    rows = []
    for mu in (0.7, 0.4):
        ramp = lambda t: 14.0 * min(max((t - T_BRAKE) / 6.0, 0.0), 1.0)  # noqa: E731
        r = run(cs, Case(flat_road(), mu=mu, pressure=ramp, abs_on=False, duration=8.0, v_stop=3.0))
        ratio = np.abs(r["fx"]) / np.maximum(r["fz"], 1.0)
        slip = -r["kappa"]
        row = {"mu": mu}
        for name, cols in (("front", [0, 1]), ("rear", [2, 3])):
            m = ratio[:, cols].mean(axis=1)
            k = int(np.argmax(m))
            row.update({f"peak_ratio_{name}": float(m[k]), f"slip_at_peak_{name}": float(slip[k, cols].mean()),
                        f"p_at_peak_{name}": float(r["p"][k, cols].mean()), f"t_peak_{name}": float(r["t"][k])})
        # brake gain: tire force per MPa at small slip
        lin = (r["t"] > T_BRAKE + 0.5) & (slip.max(axis=1) < 0.03)
        row["fx_per_mpa_front"] = float(np.mean(np.abs(r["fx"][lin][:, :2]) / np.maximum(r["p"][lin][:, :2], 1e-6)))
        row["fx_per_mpa_rear"] = float(np.mean(np.abs(r["fx"][lin][:, 2:]) / np.maximum(r["p"][lin][:, 2:], 1e-6)))
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    _write(out, "characterize.csv", rows)


def _flat_reference(cs: CarSimFmuPlant, mu: float, pressure: float, steer: float = 0.0, duration: float = 5.0) -> dict[str, np.ndarray]:
    return run(cs, Case(flat_road(), mu=mu, pressure=pressure, abs_on=False, steer=steer, duration=duration))


def pressure_for_ratio(cs: CarSimFmuPlant, mu: float, target: float, peak_ratio: float, steer: float = 0.0) -> tuple[float, float]:
    """Constant pressure giving the front torque utilization |Fx|/(peak_ratio Fz) = target on a flat road."""
    lo, hi = 0.5, 12.0
    got = float("nan")
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        r = _flat_reference(cs, mu, mid, steer, duration=3.2)
        w = r["t"] > T_BRAKE + 0.6
        got = float(np.mean(np.abs(r["fx"][w][:, :2]) / np.maximum(r["fz"][w][:, :2], 1.0)) / peak_ratio)
        slipping = float((-r["kappa"][w]).max()) > 0.3
        if got > target or slipping:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi), got


def stage_mechanism(cs: CarSimFmuPlant, out: Path, peak: dict[float, float]) -> None:
    """Constant brake torque near the limit, one bump under the front-left wheel."""
    rows, raw = [], {}
    t_bump = 2.6
    for mu in (0.7, 0.4):
        for target in (0.80, 0.90, 0.95):
            p, got = pressure_for_ratio(cs, mu, target, peak[mu])
            ref = _flat_reference(cs, mu, p)
            x0 = float(np.interp(t_bump, ref["t"], ref["x"]))
            v_b = float(np.interp(t_bump, ref["t"], ref["vx"])) / 3.6
            for road in (flat_road(), bump_road(x0, 0.020, 0.03 * v_b), bump_road(x0, 0.035, 0.03 * v_b)):
                for abs_on in (False, True):
                    r = run(cs, Case(road, mu=mu, pressure=p, abs_on=abs_on, duration=5.0))
                    m = brake_metrics(r, mu, window=(t_bump - 0.1, t_bump + 1.2))
                    near = (r["t"] >= t_bump - 0.05) & (r["t"] <= t_bump + 0.25)
                    row = {"mu": mu, "rho_T_target": target, "rho_T_flat": round(got, 3), "p_MPa": round(p, 3),
                           "road": road.label, "abs": abs_on,
                           "fz_FL_before": float(np.mean(r["fz"][(r["t"] > t_bump - 0.3) & (r["t"] < t_bump - 0.05), 0])),
                           "fz_FL_min": float(r["fz"][near, 0].min()) if near.any() else float("nan"),
                           "slip_FL_max": float((-r["kappa"][near, 0]).max()) if near.any() else float("nan"),
                           "d_80_40": distance_between(r, 79.0, 40.0), **m}
                    rows.append(row)
                    raw[f"mu{mu}_rho{target}_{road.label}_abs{int(abs_on)}"] = r
                    print(f"mu={mu} rhoT={target:.2f}(flat {got:.2f}) p={p:.2f} {road.label:14s} abs={int(abs_on)} "
                          f"FzFL {row['fz_FL_before']:.0f}->{row['fz_FL_min']:.0f} slipFLmax={row['slip_FL_max']:.3f} "
                          f"slip>0.15 {m['slip_gt15_ms']:.0f}ms locked {m['locked_ms']:.0f}ms absEv={m['abs_events']:.0f} "
                          f"d80-40={row['d_80_40']:.2f}m v_end={m['v_end']:.1f}", flush=True)
    _write(out, "mechanism.csv", rows)
    np.savez_compressed(out / "mechanism_raw.npz", **{f"{k}__{kk}": vv for k, r in raw.items() for kk, vv in r.items()})


def stage_gap(cs: CarSimFmuPlant, out: Path, seeds: int = 3) -> None:
    """Full ABS stop: stopping distance on disturbed roads against the flat road (passive suspension)."""
    rows = []
    for mu in (0.7, 0.4):
        ref = run(cs, Case(flat_road(), mu=mu, pressure=12.0, abs_on=True, duration=14.0))
        x0 = float(np.interp(T_BRAKE + 0.8, ref["t"], ref["x"]))
        roads = [flat_road(), bump_road(x0, 0.020, 0.6), bump_road(x0, 0.035, 0.6), bump_road(x0, 0.035, 0.6, "both")]
        roads += [iso_road(c, s) for c in ("B", "C", "D") for s in range(seeds)]
        d_flat = None
        for road in roads:
            r = ref if road.label == "flat" else run(cs, Case(road, mu=mu, pressure=12.0, abs_on=True, duration=14.0))
            m = brake_metrics(r, mu)
            d = distance_between(r, 79.0, 10.0)
            if road.label == "flat":
                d_flat = d
            row = {"mu": mu, "road": road.label, "d_80_10": d, "gap_pct": 100.0 * (d - d_flat) / d_flat, **m}
            rows.append(row)
            print(f"mu={mu} {road.label:16s} d(80->10)={d:6.2f} m  gap={row['gap_pct']:+5.1f}%  decel={m['mean_decel']:.2f} "
                  f"FzStd_f={m['fz_std_f_pct']:.0f}% FzMin_f={m['fz_min_f']:.0f} absEv={m['abs_events']:.0f} "
                  f"slip>0.15 {m['slip_gt15_ms']:.0f}ms", flush=True)
    _write(out, "gap_full_stop.csv", rows)


def _lateral_deviation(run_: dict[str, np.ndarray], ref: dict[str, np.ndarray]) -> np.ndarray:
    """Offset of the run from the flat-road run at equal times, normal to the flat-road path (m)."""
    n = min(len(run_["t"]), len(ref["t"]))
    tx, ty = np.gradient(ref["xo"][:n]), np.gradient(ref["yo"][:n])
    norm = np.maximum(np.hypot(tx, ty), 1e-9)
    nx, ny = -ty / norm, tx / norm
    return (run_["xo"][:n] - ref["xo"][:n]) * nx + (run_["yo"][:n] - ref["yo"][:n]) * ny


def stage_turn(cs: CarSimFmuPlant, out: Path, seeds: int = 3) -> None:
    """Braking in a turn, open-loop steering, ABS on: path and yaw response against the flat road."""
    rows = []
    t_bump = 2.6
    for mu, steer, p in ((0.7, 28.0, 2.8), (0.7, 28.0, 3.6), (0.4, 16.0, 1.6)):
        ref = run(cs, Case(flat_road(), mu=mu, pressure=p, abs_on=True, steer=steer, duration=5.0))
        x0 = float(np.interp(t_bump, ref["t"], ref["x"]))
        v_b = float(np.interp(t_bump, ref["t"], ref["vx"])) / 3.6
        w0 = (ref["t"] > T_BRAKE + 0.6) & (ref["t"] < t_bump)
        util = np.hypot(ref["fx"], ref["fy"])[w0] / (mu * np.maximum(ref["fz"][w0], 1.0))
        base = {"mu": mu, "steer_deg": steer, "p_MPa": p, "ax_flat": float(ref["ax"][w0].mean()), "ay_flat": float(ref["ay"][w0].mean()),
                "util_flat_FL": float(util[:, 0].mean()), "util_flat_FR": float(util[:, 1].mean()),
                "util_flat_RL": float(util[:, 2].mean()), "util_flat_RR": float(util[:, 3].mean())}
        print({k: round(v, 3) for k, v in base.items()}, flush=True)
        roads = [bump_road(x0, h, 0.03 * v_b, tr) for h in (0.020, 0.035) for tr in ("left", "right")]
        roads += [iso_road(c, s_) for c in ("C", "D") for s_ in range(seeds)]
        for road in roads:
            r = run(cs, Case(road, mu=mu, pressure=p, abs_on=True, steer=steer, duration=5.0))
            n = min(len(r["t"]), len(ref["t"]))
            w = (ref["t"][:n] >= (t_bump - 0.05 if road.label.startswith("bump") else T_BRAKE)) & (ref["t"][:n] <= t_bump + 1.5)
            dev = _lateral_deviation(r, ref)
            m = brake_metrics(r, mu, window=(T_BRAKE + 0.4, t_bump + 1.5))
            row = {**base, "road": road.label,
                   "lat_dev_max_m": float(np.abs(dev[w]).max()), "lat_dev_end_m": float(dev[w][-1]),
                   "dr_max_degs": float(np.abs(r["r"][:n] - ref["r"][:n])[w].max()),
                   "r_flat_degs": float(np.abs(ref["r"][:n][w]).mean()),
                   "dbeta_max_deg": float(np.abs(r["beta"][:n] - ref["beta"][:n])[w].max()),
                   "day_rms": float(np.sqrt(np.mean((r["ay"][:n] - ref["ay"][:n])[w] ** 2))),
                   "dv_end_kmh": float(r["vx"][:n][w][-1] - ref["vx"][:n][w][-1]), **m}
            rows.append(row)
            print(f"mu={mu} p={p} {road.label:16s} latDev max={row['lat_dev_max_m']:.3f} m end={row['lat_dev_end_m']:+.3f} m "
                  f"dYawRate max={row['dr_max_degs']:.2f} deg/s (flat {row['r_flat_degs']:.1f}) dBeta max={row['dbeta_max_deg']:.2f} deg "
                  f"dV_end={row['dv_end_kmh']:+.2f} km/h absEv={m['abs_events']:.0f} slipMax f/r={m['slip_max_f']:.2f}/{m['slip_max_r']:.2f}", flush=True)
    _write(out, "turn.csv", rows)


# ---------------------------------------------------------------------------
# Actuator-limited bound: optimal non-causal feedforward (full road knowledge)
# ---------------------------------------------------------------------------

TS_U = 0.010     # control grid of the feedforward
TS_Y = 0.005     # load samples used in the fit
T_RESP = 1.5     # length of the identified step responses


def identify_step_responses(cs: CarSimFmuPlant, mu: float = 0.7, amp: float = 1000.0) -> np.ndarray:
    """S[j, i, k]: load change of wheel i (N per N) k ms after a force step on actuator j (flat road, no braking)."""
    t0 = 1.5
    base = run(cs, Case(flat_road(), mu=mu, pressure=0.0, abs_on=False, duration=t0 + T_RESP + 0.01))
    resp = np.zeros((4, 4, int(round(T_RESP / DT))))
    for j in range(4):
        def force(t: float, j: int = j) -> np.ndarray:
            f = np.zeros(4)
            f[j] = amp if t >= t0 else 0.0
            return f
        r = run(cs, Case(flat_road(), mu=mu, pressure=0.0, abs_on=False, duration=t0 + T_RESP + 0.01, force=force))
        k0 = int(round(t0 / DT))
        resp[j] = ((r["fz"] - base["fz"])[k0:k0 + resp.shape[2]] / amp).T
    return resp


def _lifted_model(resp: np.ndarray, n_u: int, n_y: int) -> np.ndarray:
    """G such that load deviation (n_y samples x 4 wheels) = G @ u (n_u samples x 4 actuators)."""
    n_resp = resp.shape[2]

    def step(j: int, i: int, tau: np.ndarray) -> np.ndarray:
        k = np.rint(tau / DT).astype(int)
        val = resp[j, i, np.clip(k, 0, n_resp - 1)]
        return np.where(k < 0, 0.0, val)

    ty = np.arange(n_y) * TS_Y
    tu = np.arange(n_u) * TS_U
    lag = ty[:, None] - tu[None, :]
    g = np.zeros((n_y * 4, n_u * 4))
    for j in range(4):
        for i in range(4):
            g[i::4, j::4] = step(j, i, lag) - step(j, i, lag - TS_U)
    return g


def optimal_feedforward(g: np.ndarray, d: np.ndarray, f_max: float, slew: float | None, reg: float = 1e-4) -> np.ndarray:
    """min ||d + G u||^2 + reg ||u||^2  s.t. |u| <= f_max, |du/dt| <= slew. Returns u (n_u, 4)."""
    import osqp
    import scipy.sparse as sp

    n = g.shape[1]
    p_mat = sp.csc_matrix(np.triu(g.T @ g + reg * np.eye(n)))
    q = g.T @ d
    rows = [sp.identity(n, format="csc")]
    lo, hi = [np.full(n, -f_max)], [np.full(n, f_max)]
    if slew is not None:
        diff = sp.identity(n, format="lil")
        for k in range(4, n):
            diff[k, k - 4] = -1.0
        rows.append(diff.tocsc())
        lim = np.full(n, slew * TS_U)
        lo.append(-lim)
        hi.append(lim)
    solver = osqp.OSQP()
    solver.setup(P=p_mat, q=q, A=sp.vstack(rows, format="csc"), l=np.concatenate(lo), u=np.concatenate(hi),
                 verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=20000, polish=False)
    res = solver.solve()
    return np.asarray(res.x).reshape(-1, 4)


def stage_oracle(cs: CarSimFmuPlant, out: Path, seeds: int = 5) -> None:
    """Braking in a turn on an ISO road: what a force- and slew-limited actuator with full road
    knowledge recovers. Not a true upper bound: the feedforward is computed with a linear load model
    whose gain is 20-35 % low on the CarSim plant (amplitude-dependent damping), and it is applied
    once, without learning on the plant.

    Only the load fluctuation above 1 Hz is targeted. Fitting the total deviation from the flat-road
    run also asks for a quasi-static roll moment, which changes the body attitude and the handling
    balance and would be credited to fluctuation suppression by mistake.
    """
    from scipy.signal import butter, filtfilt

    resp = identify_step_responses(cs, amp=3000.0)
    dc = resp[:, :, -200:].mean(axis=2)
    print("FL actuator -> FL load, gain after 20/50/100 ms and steady state:",
          np.round([resp[0, 0, 20], resp[0, 0, 50], resp[0, 0, 100], dc[0, 0]], 2), flush=True)
    print("steady-state load change per N on the FL actuator (FL, FR, RL, RR):", np.round(dc[0], 3), flush=True)
    rows = []
    t_start, t_end, mu = 1.0, 4.2, 0.7
    n_u, n_y = int(round((t_end - t_start) / TS_U)), int(round((t_end - t_start) / TS_Y))
    g = _lifted_model(resp, n_u, n_y)
    hp_b, hp_a = butter(2, 1.0, btype="high", fs=1.0 / TS_Y)
    limits = (("4kN_8kN/s", 4000.0, 8000.0), ("4kN_40kN/s", 4000.0, 40000.0))
    for steer, p, cls in ((28.0, 2.8, "C"), (20.0, 3.4, "C"), (28.0, 2.4, "C")):
        case_flat = Case(flat_road(), mu=mu, pressure=p, abs_on=True, steer=steer, duration=t_end)
        ref = run(cs, case_flat)
        for seed in range(seeds):
            road = iso_road(cls, seed)
            case = Case(road, mu=mu, pressure=p, abs_on=True, steer=steer, duration=t_end)
            passive = run(cs, case)
            n = min(len(passive["t"]), len(ref["t"]))
            w = (ref["t"][:n] >= T_BRAKE) & (ref["t"][:n] <= t_end - 0.1)
            ky = np.minimum(np.rint((t_start + np.arange(n_y) * TS_Y) / DT).astype(int), n - 1)

            def report(label: str, r: dict[str, np.ndarray], u: np.ndarray | None, on: str = road.label) -> None:
                m = min(len(r["t"]), n)
                ww = w[:m]
                dfz = (r["fz"][:m] - ref["fz"][:m])[ww]
                row = {"steer": steer, "p_MPa": p, "road": on, "seed": seed, "actuator": label,
                       "d_ay_pct": float(100 * (r["ay"][:m] - ref["ay"][:m])[ww].mean() / ref["ay"][:m][ww].mean()),
                       "lat_dev_end_m": float(_lateral_deviation(r, ref)[:m][ww][-1]),
                       "d_ax": float((r["ax"][:m] - ref["ax"][:m])[ww].mean()),
                       "fz_fluct_rms_N": float(np.sqrt(np.mean((dfz - dfz.mean(axis=0)) ** 2))),
                       "slip_gt15_ms": float(np.sum((-r["kappa"][:m][ww]).max(axis=1) > 0.15)),
                       "abs_events": float(np.sum(np.diff(r["release"][:m][ww].astype(int), axis=0) > 0)),
                       "u_rms_N": float(np.sqrt(np.mean(u ** 2))) if u is not None else 0.0,
                       "u_mean_abs_N": float(np.abs(u.mean(axis=0)).mean()) if u is not None else 0.0,
                       "heave_rms": float(np.sqrt(np.mean(r["az"][:m][ww] ** 2)))}
                rows.append(row)
                print(f"steer={steer:.0f} p={p} {on:10s} {label:11s} d_ay={row['d_ay_pct']:+6.1f}%  latDev={row['lat_dev_end_m']:+.3f} m  "
                      f"Fz fluct rms={row['fz_fluct_rms_N']:4.0f} N  slip>0.15 {row['slip_gt15_ms']:4.0f} ms  "
                      f"u rms={row['u_rms_N']:4.0f} (mean {row['u_mean_abs_N']:3.0f}) N  heave={row['heave_rms']:.2f}", flush=True)

            report("passive", passive, None)
            d = filtfilt(hp_b, hp_a, passive["fz"][ky] - ref["fz"][ky], axis=0)
            x_grid = np.interp(t_start + np.arange(n_u) * TS_U, passive["t"], passive["x"])
            x_flat = np.interp(t_start + np.arange(n_u) * TS_U, ref["t"], ref["x"])
            for label, f_max, slew in limits:
                u = optimal_feedforward(g, d.reshape(-1), f_max, slew)
                report(label, _run_with_feedforward(cs, case, x_grid, u), u)
                if seed == 0:  # control: the same force on the flat road must not change the response by itself
                    report(label, _run_with_feedforward(cs, case_flat, x_flat, u), u, on="flat+force")
    _write(out, "oracle.csv", rows)
    print("\nmean over seeds (rough road):")
    for steer, p in sorted({(r["steer"], r["p_MPa"]) for r in rows}):
        for label in ("passive",) + tuple(lim[0] for lim in limits):
            sel = [r for r in rows if r["steer"] == steer and r["p_MPa"] == p and r["actuator"] == label and r["road"] != "flat+force"]
            day = np.array([r["d_ay_pct"] for r in sel])
            dev = np.array([r["lat_dev_end_m"] for r in sel])
            fl = np.array([r["fz_fluct_rms_N"] for r in sel])
            sl = np.array([r["slip_gt15_ms"] for r in sel])
            print(f"  steer={steer:.0f} p={p} {label:11s} d_ay={day.mean():+6.1f}% (sd {day.std(ddof=1):.1f})  "
                  f"latDev={dev.mean():+.3f} m (sd {dev.std(ddof=1):.3f})  Fz fluct={fl.mean():4.0f} N  slip>0.15 {sl.mean():4.0f} ms", flush=True)


def _run_with_feedforward(cs: CarSimFmuPlant, case: Case, x_grid: np.ndarray, u: np.ndarray) -> dict[str, np.ndarray]:
    """Apply u as a function of travelled distance, so the force stays aligned with the road features."""
    holder: dict[str, float] = {"x": 0.0}

    def force(t: float) -> np.ndarray:
        x = holder["x"]
        return np.array([np.interp(x, x_grid, u[:, j], left=0.0, right=0.0) for j in range(4)])

    for attempt in range(6):
        try:
            return _run_once(cs, dataclasses.replace(case, force=force), holder)
        except CarSimNotRunning:
            import time as _time
            _time.sleep(5.0)
    raise CarSimNotRunning("CarSim FMU keeps returning zeros")


# ---------------------------------------------------------------------------
# Robustness of the braking-in-turn loss against brake-side remedies
# ---------------------------------------------------------------------------

VARIANTS: dict[str, dict] = {
    "equal p, threshold ABS, 60 ms": dict(brake_split="equal", slip_ctrl="bangbang", tc_bk=0.06),
    "equal p, threshold ABS, 20 ms": dict(brake_split="equal", slip_ctrl="bangbang", tc_bk=0.02),
    "equal p, slip PI, 60 ms": dict(brake_split="equal", slip_ctrl="pi", tc_bk=0.06),
    "equal p, slip PI, 20 ms": dict(brake_split="equal", slip_ctrl="pi", tc_bk=0.02),
    "load split, threshold ABS, 60 ms": dict(brake_split="load", slip_ctrl="bangbang", tc_bk=0.06),
    "load split, slip PI, 60 ms": dict(brake_split="load", slip_ctrl="pi", tc_bk=0.06),
    "load split, slip PI, 20 ms": dict(brake_split="load", slip_ctrl="pi", tc_bk=0.02),
}


def loss_vs_flat(cs: CarSimFmuPlant, base: Case, roads: list[Road], t_end: float = 4.2, peak_ratio: float = 0.676) -> dict[str, float]:
    """Lateral-acceleration loss and path offset on rough roads, relative to the same case on the flat road."""
    ref = run(cs, dataclasses.replace(base, road=flat_road(), duration=t_end))
    w0 = (ref["t"] > T_BRAKE + 0.6) & (ref["t"] < t_end - 0.1)
    util = (np.hypot(ref["fx"], ref["fy"])[w0] / (peak_ratio * np.maximum(ref["fz"][w0], 1.0))).mean(axis=0)
    rho_t = (np.abs(ref["fx"])[w0] / (peak_ratio * np.maximum(ref["fz"][w0], 1.0))).mean(axis=0)
    day, dev, slip_ms, dax, dsteer = [], [], [], [], []
    for road in roads:
        r = run(cs, dataclasses.replace(base, road=road, duration=t_end))
        n = min(len(r["t"]), len(ref["t"]))
        w = (ref["t"][:n] >= T_BRAKE) & (ref["t"][:n] <= t_end - 0.1)
        day.append(100 * (r["ay"][:n] - ref["ay"][:n])[w].mean() / ref["ay"][:n][w].mean())
        dax.append((r["ax"][:n] - ref["ax"][:n])[w].mean())
        dev.append(_lateral_deviation(r, ref)[:n][w][-1])
        slip_ms.append(np.sum((-r["kappa"][:n][w]).max(axis=1) > 0.15))
        dsteer.append(np.sqrt(np.mean((r["steer"][:n] - ref["steer"][:n])[w] ** 2)))
    return {
        "ax_flat": float(ref["ax"][w0].mean()), "ay_flat": float(ref["ay"][w0].mean()),
        "a_over_limit": float(np.hypot(ref["ax"][w0], ref["ay"][w0]).mean() / (peak_ratio * G)),
        "util_max": float(util.max()), "util_max_wheel": ("FL", "FR", "RL", "RR")[int(util.argmax())],
        "rho_T_max": float(rho_t.max()), "beta_end_flat": float(ref["beta"][-1]),
        "abs_ms_flat": float(ref["release"][w0].any(axis=1).sum()),
        "d_ay_pct": float(np.mean(day)), "d_ay_sd": float(np.std(day, ddof=1)) if len(day) > 1 else 0.0,
        "lat_dev_m": float(np.mean(dev)), "lat_dev_sd": float(np.std(dev, ddof=1)) if len(dev) > 1 else 0.0,
        "d_ax": float(np.mean(dax)), "slip_gt15_ms": float(np.mean(slip_ms)), "steer_extra_rms_deg": float(np.mean(dsteer)),
    }


def _print_loss(tag: str, m: dict[str, float]) -> None:
    flag = "  [flat reference unstable]" if abs(m["beta_end_flat"]) > 4.0 else ""
    print(f"{tag:46s} |a|/lim={m['a_over_limit']:.2f} util_max={m['util_max']:.2f}({m['util_max_wheel']}) rhoT_max={m['rho_T_max']:.2f} "
          f"| d_ay={m['d_ay_pct']:+6.1f}% (sd {m['d_ay_sd']:.1f}) latDev={m['lat_dev_m']:+.3f} m d_ax={m['d_ax']:+.2f} "
          f"slip>0.15 {m['slip_gt15_ms']:4.0f} ms{flag}", flush=True)


def stage_robust(cs: CarSimFmuPlant, out: Path, seeds: int = 5) -> None:
    """Does the loss survive better brake force distribution and better slip control? (mu 0.7, ISO C)"""
    rows = []
    roads = [iso_road("C", s) for s in range(seeds)]
    for name, kw in VARIANTS.items():
        for steer, pressures in ((28.0, (2.0, 2.4, 2.8, 3.2, 3.6, 4.0)), (20.0, (3.4, 4.0, 4.6))):
            for p in pressures:
                m = loss_vs_flat(cs, Case(flat_road(), mu=0.7, pressure=p, steer=steer, abs_on=True, **kw), roads)
                rows.append({"variant": name, "steer": steer, "p_MPa": p, **m})
                _print_loss(f"{name} | steer {steer:.0f} p {p}", m)
                _write(out, "robust_brake_side.csv", rows)


BASE_CFG = dict(brake_split="equal", slip_ctrl="bangbang", tc_bk=0.06)
BEST_CFG = dict(brake_split="load", slip_ctrl="pi", tc_bk=0.02)


def _peak(cs: CarSimFmuPlant, mu: float) -> tuple[float, float]:
    """Peak |Fx|/Fz of the front axle and the slip where it occurs (flat road, slow pressure ramp)."""
    ramp = lambda t: 20.0 * mu * min(max((t - T_BRAKE) / 6.0, 0.0), 1.0)  # noqa: E731
    r = run(cs, Case(flat_road(), mu=mu, pressure=ramp, abs_on=False, duration=8.0, v_stop=3.0))
    ratio = (np.abs(r["fx"]) / np.maximum(r["fz"], 1.0))[:, :2].mean(axis=1)
    k = int(np.argmax(ratio))
    return float(ratio[k]), float((-r["kappa"][k, :2]).mean())


def stage_robust_other(cs: CarSimFmuPlant, out: Path, seeds: int = 5) -> None:
    """Closed-loop driver, road coherence and class, friction level."""
    rows = []

    def record(group: str, tag: str, m: dict[str, float]) -> None:
        rows.append({"group": group, "case": tag, **m})
        _print_loss(tag, m)
        _write(out, "robust_other.csv", rows)

    roads_c = [iso_road("C", s) for s in range(seeds)]
    cases = (("base", BASE_CFG, 28.0, 2.8), ("base", BASE_CFG, 20.0, 3.4), ("best", BEST_CFG, 28.0, 4.0), ("best", BEST_CFG, 20.0, 4.6))

    print("\n-- closed-loop driver tracking the flat-road yaw rate (mu 0.7, ISO C)", flush=True)
    for name, cfg, steer, p in cases:
        base = Case(flat_road(), mu=0.7, pressure=p, steer=steer, **cfg)
        ol = run(cs, dataclasses.replace(base, duration=4.2))
        m = loss_vs_flat(cs, dataclasses.replace(base, yaw_ref=ol["r"]), roads_c)
        record("driver", f"{name} brakes, steer {steer:.0f} p {p}, closed-loop driver", m)
        print(f"{'':46s}   extra steering rms {m['steer_extra_rms_deg']:.1f} deg (open-loop angle {steer:.0f} deg)", flush=True)

    print("\n-- road: coherent tracks (no roll input) and class B (mu 0.7)", flush=True)
    for name, cfg, steer, p in cases:
        base = Case(flat_road(), mu=0.7, pressure=p, steer=steer, **cfg)
        record("road", f"{name} brakes, steer {steer:.0f} p {p}, ISO C coherent", loss_vs_flat(cs, base, [iso_road("C", s, coherent=True) for s in range(seeds)]))
        record("road", f"{name} brakes, steer {steer:.0f} p {p}, ISO B", loss_vs_flat(cs, base, [iso_road("B", s) for s in range(seeds)]))

    print("\n-- friction level (ISO C); utilization is relative to the measured peak at each mu", flush=True)
    for mu, steer, pressures in ((0.4, 16.0, (1.4, 1.8, 2.2, 2.6)), (1.0, 40.0, (3.0, 4.0, 5.0, 6.0))):
        peak, slip_peak = _peak(cs, mu)
        print(f"mu={mu}: peak |Fx|/Fz = {peak:.3f} at slip {slip_peak:.3f}", flush=True)
        for name, cfg in (("base", BASE_CFG), ("best", BEST_CFG)):
            for p in pressures:
                base = Case(flat_road(), mu=mu, pressure=p, steer=steer, slip_target=0.8 * slip_peak, **cfg)
                record("mu", f"mu {mu} {name} brakes, steer {steer:.0f} p {p}", loss_vs_flat(cs, base, roads_c, peak_ratio=peak))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="characterize", choices=["characterize", "mechanism", "gap", "turn", "oracle", "robust", "robust_other"])
    parser.add_argument("--peak07", type=float, default=float("nan"), help="peak Fx/Fz at mu 0.7 (from characterize)")
    parser.add_argument("--peak04", type=float, default=float("nan"))
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    cs = CarSimFmuPlant(DEFAULT_FMU_PATH)
    out = REPO / "results" / f"brake_bound_{args.stage}_{datetime.now():%Y%m%d_%H%M%S}"
    if args.stage == "characterize":
        stage_characterize(cs, out)
    elif args.stage == "mechanism":
        stage_mechanism(cs, out, {0.7: args.peak07, 0.4: args.peak04})
    elif args.stage == "gap":
        stage_gap(cs, out, args.seeds)
    elif args.stage == "turn":
        stage_turn(cs, out, args.seeds)
    elif args.stage == "robust":
        stage_robust(cs, out, args.seeds)
    elif args.stage == "robust_other":
        stage_robust_other(cs, out, args.seeds)
    else:
        stage_oracle(cs, out, args.seeds)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
