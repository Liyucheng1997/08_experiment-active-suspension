"""Closed-loop friction probe by load modulation, compared with torque excitation
(revision, Dec 2026).

Plant: ``probe_FMI2.fmu`` (see ``build_probe_fmu``): the project's CarSim vehicle with
a torque input at every wheel (wheel-individual motors, both signs, 10 ms lag) and the
engine disconnected.

Both methods see the plant only through sensor-level signals:

* slip from wheel speeds (noisy; radius ratios calibrated in free rolling). CarSim keeps
  the effective rolling radius constant, so a load-dependent radius is added to the
  measured wheel speeds and compensated with an imperfectly known coefficient;
* wheel load from a suspension force model (spring, anti-roll bar, damper, actuator,
  torque reaction; calibrated once on a separate run) plus the unsprung inertia term
  from the super-twisting observer of the paper (same update law as ``observers/sto.py``);
* tire force from the motor torque (gain error drawn per run) and rolling resistance.

Torque configurations (``--configs``):

* ``front`` / ``rear``: braking torque on one axle; the other axle rolls freely and is
  the speed reference. The vehicle slows down.
* ``opposing``: drive torque on the front axle, equal braking force on the rear axle
  (Albinsson et al., VSD 2017). No net force; the speed reference is a GPS-like signal.

Methods:

* ``load``  : constant torque; the warp force is ramped until the slip of an unloaded
              wheel is twice its linear prediction (or a slip / load floor is reached),
              then withdrawn; repeated on the other diagonal.
* ``torque``: constant load; the torque is ramped until the slip limit or the cap.

The same brush-model fit (two unknowns: friction and normalised slip stiffness,
residual in slip) is applied to both.

Run (CarSim GUI must be open)::

    python -m risk_aware_active_suspension.review.probe_compare
"""
from __future__ import annotations

import argparse
import csv
import json
import time as _time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import least_squares

from risk_aware_active_suspension.plants.carsim_fmu import CarSimFmuPlant
from risk_aware_active_suspension.review.brake_bound import DT, FMU_FORCE_SIGN, G, REPO, CarSimNotRunning, Road, _smooth, flat_road, iso_road
from risk_aware_active_suspension.review.build_probe_fmu import DST_FMU, build

W = ("L1", "R1", "L2", "R2")
PER_WHEEL = ("Fz", "Fx", "Kappa", "AVy", "Jnc", "JncR", "Vz_WC")
OUT_ALL = ("Vx", "Ax", "Ay", "AVz", "Xo", "Yo", "Yaw", "Roll", "Pitch") + tuple(f"{s}_{w}" for s in PER_WHEEL for w in W)
WARP = np.array([1.0, -1.0, -1.0, 1.0])      # positive amplitude loads FL and RR, unloads FR and RL
PARTNER = np.array([1, 0, 3, 2])
SIGNS = {"front": np.array([-1.0, -1.0, 0.0, 0.0]), "rear": np.array([0.0, 0.0, -1.0, -1.0]), "opposing": np.array([1.0, 1.0, -1.0, -1.0])}
T_TORQUE = 1.5       # s, torque onset
T_PROBE = 2.5        # s, start of the load probe
TC_MOTOR = 0.010     # s
R0 = 0.325           # m, CarSim effective rolling radius (RRE)
K_R = 1.0 / (3.0 * 268.0e3)   # m/N: rolling radius falls by a third of the tire deflection (stiffness 268 N/mm)
N_REG = 8            # 1, jounce, jounce difference, jounce rate, |jounce rate|, actuator force, wheel torque, ax
F_SIG = 5.0          # Hz, common low-pass of slip, load and force (road-induced fluctuations are noise for the fit)
STO_L1, STO_L2, STO_EPS = 300.0, 20000.0, 0.05   # the gains used so far (50, 500, 0.02) are too slow on rough roads
WHEEL_J = 1.67       # kg m2, spin inertia of wheel and tire (CarSim vehicle datum ISPIN)


@dataclass
class Noise:
    wheel_speed: float = 0.005    # relative, per 1 ms sample (about 0.1 % after the 15 Hz filter)
    v_ref: float = 0.005          # relative, per 1 ms sample, GPS-like reference (opposing configuration)
    jounce: float = 0.2           # mm
    jounce_rate: float = 5.0      # mm/s
    vz: float = 0.002             # m/s
    ax: float = 0.05              # m/s2
    torque_gain: float = 0.03     # relative, drawn once per run
    actuator_gain: float = 0.03   # relative, drawn once per run
    radius_coef: float = 0.10     # relative error of the radius-load coefficient, drawn once per run
    static_load: float = 0.02     # relative error of the known static wheel loads, drawn once per run


@dataclass
class Calibration:
    coef: np.ndarray    # (4, N_REG) suspension force model per wheel
    m_u: np.ndarray     # (4,) kg
    fx_a: np.ndarray    # (4,) N per N-m
    fx_b: np.ndarray    # (4,) N per N of load (rolling resistance, negative)
    fx_j: np.ndarray    # (4,) N per rad/s2 of wheel acceleration (spin inertia / radius)
    static: np.ndarray  # (4,) N, static wheel loads on a flat road


# ---------------------------------------------------------------------------
# Co-simulation
# ---------------------------------------------------------------------------


def _inputs(force: np.ndarray, torque: np.ndarray, road: np.ndarray, mu, steer: float = 0.0) -> dict[str, float]:
    mu4 = np.broadcast_to(np.asarray(mu, dtype=float), (4,))
    v = {"IMP_STEER_SW": float(steer), "IMP_SPEED": 80.0, "IMP_MY_OUT_D1_L": 0.0, "IMP_MY_OUT_D1_R": 0.0}
    for i, w in enumerate(W):
        v[f"IMP_FZEX{w}"] = float(FMU_FORCE_SIGN * force[i])
        v[f"IMP_PBK_{w}"] = 0.0
        v[f"IMP_MUX_{w}"] = v[f"IMP_MUY_{w}"] = float(mu4[i])
        v[f"IMP_ZGND_{w}"] = float(road[i])
        v[f"IMP_MYUSM_{w}"] = float(torque[i])
    return v


def cosim(cs: CarSimFmuPlant, mu: float, make_ctrl: Callable[[], object], road: Road, noise: Noise, seed: int,
          duration: float = 9.0, attempts: int = 8, static: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], object]:
    for attempt in range(attempts):
        try:
            ctrl = make_ctrl()
            return _cosim_once(cs, mu, ctrl, road, noise, np.random.default_rng(seed), duration, static), ctrl
        except CarSimNotRunning:
            print(f"  CarSim returned zeros, retry {attempt + 1}/{attempts}", flush=True)
            _time.sleep(5.0)
    raise CarSimNotRunning("CarSim FMU keeps returning zeros; is the CarSim GUI open?")


def _cosim_once(cs, mu, ctrl, road, noise, rng, duration, static):
    n = int(round(duration / DT))
    log = {k: np.zeros((n, 4)) for k in ("fz", "fx", "kappa", "tq", "force", "jnc", "jncr", "vz", "omega", "slip_hat", "fz_hat", "fx_hat")}
    log.update({k: np.zeros(n) for k in ("t", "x", "vx", "ax", "ay", "r", "xo", "yo", "yaw", "roll", "pitch", "phase", "use")})
    log["mu"] = np.zeros((n, 4))
    log["steer"], log["lat"] = np.zeros(n), np.zeros(n)
    origin = None
    mu_of = mu if callable(mu) else (lambda _x: mu)   # mu(x): friction under the front axle at distance x
    tq = np.zeros(4)
    cut = np.zeros(4, dtype=bool)
    fz_ref = static
    x = 0.0
    k_end = n
    with cs.session(start_time=0.0, stop_time=duration + DT, initial_inputs=_inputs(np.zeros(4), tq, road.heights(0.0), mu_of(0.0))) as sess:
        for k in range(n):
            t = k * DT
            out = sess.get_reals(OUT_ALL)
            vx = out["Vx"]
            if k == 200 and abs(vx) < 1.0:
                raise CarSimNotRunning
            x += max(vx, 0.0) / 3.6 * DT
            tr = {s: np.array([out[f"{s}_{w}"] for w in W]) for s in PER_WHEEL}
            radius = R0 - K_R * (tr["Fz"] - fz_ref) if fz_ref is not None else R0   # synthetic load-dependent rolling radius
            meas = {
                "omega": tr["AVy"] * R0 / radius * (1.0 + noise.wheel_speed * rng.standard_normal(4)),
                "v_ref": vx * (1.0 + noise.v_ref * rng.standard_normal()),
                "jnc": tr["Jnc"] + noise.jounce * rng.standard_normal(4),
                "jncr": tr["JncR"] + noise.jounce_rate * rng.standard_normal(4),
                "vz": tr["Vz_WC"] / 3.6 + noise.vz * rng.standard_normal(4),
                "ax": out["Ax"] * G + noise.ax * rng.standard_normal(),
                "tq": tq.copy(),
            }
            if k == 1000:
                origin = (out["Xo"], out["Yo"], np.deg2rad(out["Yaw"]))
            if origin is not None:      # lane position and heading (camera-type signals for a lane-keeping driver)
                meas["lat"] = -(out["Xo"] - origin[0]) * np.sin(origin[2]) + (out["Yo"] - origin[1]) * np.cos(origin[2])
                meas["heading"] = out["Yaw"] - np.rad2deg(origin[2])
            else:
                meas["lat"], meas["heading"] = 0.0, 0.0

            tq_cmd, force = ctrl.step(t, meas)
            slip_abs = np.abs(tr["Kappa"])
            cut = np.where(slip_abs > 0.15, True, np.where(slip_abs < 0.05, False, cut))    # ABS / traction backstop
            tq += DT / TC_MOTOR * (np.where(cut, 0.0, tq_cmd) - tq)
            mu_now = np.broadcast_to(np.asarray(mu_of(x), dtype=float), (4,))
            steer = float(getattr(ctrl, "steer", 0.0))
            sess.set_reals(_inputs(force, tq, road.heights(x), mu_now, steer))
            sess.do_step(t, DT)

            log["t"][k], log["vx"][k], log["ax"][k], log["ay"][k] = t, vx, out["Ax"] * G, out["Ay"] * G
            log["r"][k], log["xo"][k], log["yo"][k], log["yaw"][k], log["roll"][k] = out["AVz"], out["Xo"], out["Yo"], out["Yaw"], out["Roll"]
            log["pitch"][k], log["x"][k], log["mu"][k] = out["Pitch"], x, mu_now
            log["steer"][k], log["lat"][k] = steer, meas["lat"]
            log["fz"][k], log["fx"][k], log["kappa"][k] = tr["Fz"], tr["Fx"], tr["Kappa"]
            log["jnc"][k], log["jncr"][k], log["vz"][k] = tr["Jnc"], tr["JncR"], tr["Vz_WC"] / 3.6
            log["tq"][k], log["force"][k], log["omega"][k] = tq, force, tr["AVy"] * np.pi / 30.0
            log["slip_hat"][k], log["fz_hat"][k], log["fx_hat"][k] = ctrl.slip, ctrl.fz, ctrl.fx
            log["phase"][k], log["use"][k] = ctrl.phase_code, float(ctrl.use)
            if ctrl.finished_at is not None and t > ctrl.finished_at + 0.3:
                k_end = k + 1
                break
    return {key: val[:k_end] for key, val in log.items()}


# ---------------------------------------------------------------------------
# Sensing
# ---------------------------------------------------------------------------


def _lp(freq: float) -> float:
    return DT / (1.0 / (2.0 * np.pi * freq) + DT)


class Sensing:
    """Slip magnitude, load and force magnitude of the torque-carrying wheels."""

    def __init__(self, signs: np.ndarray, cal: Calibration | None, noise: Noise, rng: np.random.Generator):
        self.signs = np.asarray(signs, dtype=float)
        self.free = self.signs == 0.0
        self.cal = cal
        self.tq_gain = 1.0 + noise.torque_gain * rng.standard_normal()
        self.act_gain = 1.0 + noise.actuator_gain * rng.standard_normal()
        self.kr_hat = K_R * (1.0 + noise.radius_coef * rng.standard_normal())
        self.static_gain = 1.0 + noise.static_load * rng.standard_normal()
        self.offset = (self.static_gain - 1.0) * cal.static if cal is not None else np.zeros(4)
        self.fz0 = self.static_gain * cal.static if cal is not None else np.zeros(4)
        self.omega_dot, self.fx_f = np.zeros(4), np.zeros(4)
        self.started = False
        self.v_hat, self.chi = np.zeros(4), np.zeros(4)
        self.omega_f, self.ref_f, self.fz_f = np.zeros(4), 0.0, np.zeros(4)
        self.cal_sum, self.cal_n = np.zeros(4), 0
        self.gain = np.ones(4)
        self.omega_raw = np.zeros(4)
        self.raw_slip, self.raw_fz, self.raw_fx = np.zeros(4), np.zeros(4), np.zeros(4)

    def update(self, t: float, meas: dict, force_prev: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tq = self.tq_gain * meas["tq"]
        # --- load: suspension force model + unsprung inertia (super-twisting differentiator) ---
        if not self.started:
            self.v_hat = meas["vz"].copy()
        e = self.v_hat - meas["vz"]
        sw = np.clip(e / STO_EPS, -1.0, 1.0)
        self.v_hat = self.v_hat + DT * (-STO_L1 * np.sqrt(np.abs(e)) * sw + self.chi)
        self.chi = self.chi - DT * STO_L2 * sw
        fz = np.zeros(4)
        if self.cal is not None:
            reg = np.column_stack([np.ones(4), meas["jnc"], meas["jnc"] - meas["jnc"][PARTNER], meas["jncr"], np.abs(meas["jncr"]),
                                   self.act_gain * force_prev, tq, np.full(4, meas["ax"])])
            fz = np.sum(self.cal.coef * reg, axis=1) + self.cal.m_u * self.chi + self.offset
        self.fz_f = fz.copy() if not self.started else self.fz_f + _lp(F_SIG) * (fz - self.fz_f)

        # --- slip: wheel speeds, corrected for the load-dependent rolling radius ---
        omega = meas["omega"] * (R0 - self.kr_hat * (self.fz_f - self.fz0)) / R0
        if not self.started:
            self.omega_f, self.ref_f = omega.copy(), float(meas["v_ref"])
        prev = self.omega_f
        self.omega_f = self.omega_f + _lp(F_SIG) * (omega - self.omega_f)
        self.ref_f += _lp(F_SIG) * (meas["v_ref"] - self.ref_f)
        self.omega_dot = (self.omega_f - prev) / DT * np.pi / 30.0     # rad/s2 (wheel speeds are in rpm)
        ref = self.omega_f[self.free].mean() if self.free.any() else self.ref_f
        # unfiltered slip and force, for estimators that smooth a stored record without phase lag
        ref_raw = omega[self.free].mean() if self.free.any() else float(meas["v_ref"])
        self.raw_slip = self.signs * (self.gain * omega / ref_raw - 1.0) if ref_raw > 0.0 else np.zeros(4)
        wdot_raw = (omega - self.omega_raw) / DT * np.pi / 30.0 if self.started else np.zeros(4)
        self.omega_raw = omega.copy()
        self.raw_fz = fz.copy()
        self.raw_fx = self.signs * (self.cal.fx_a * tq + self.cal.fx_b * fz + self.cal.fx_j * wdot_raw) if self.cal is not None else np.zeros(4)
        self.started = True
        if 1.0 <= t < T_TORQUE - 0.05 and ref > 0.0:     # free rolling: radius ratios and reference loads
            self.cal_sum += self.omega_f / ref
            self.cal_n += 1
            self.gain = self.cal_n / self.cal_sum
        slip = self.signs * (self.gain * self.omega_f / ref - 1.0) if ref > 0.0 else np.zeros(4)
        fx = np.zeros(4)
        if self.cal is not None:
            fx = self.signs * (self.cal.fx_a * tq + self.cal.fx_b * self.fz_f + self.cal.fx_j * self.omega_dot)
        self.fx_f = self.fx_f + _lp(F_SIG) * (fx - self.fx_f)     # same filter as slip and load
        return slip, self.fz_f.copy(), self.fx_f.copy()


# ---------------------------------------------------------------------------
# Controllers
# ---------------------------------------------------------------------------


class _Base:
    phase_code = 0.0
    use = False
    finished_at: float | None = None
    e_max = 0.0

    def __init__(self, config: str, cal: Calibration | None, noise: Noise, seed: int):
        self.config = config
        self.signs = SIGNS[config]
        self.active = self.signs != 0.0
        self.sens = Sensing(self.signs, cal, noise, np.random.default_rng(1000 + seed))
        self.n_per_nm = float(np.mean(cal.fx_a)) if cal is not None else 3.0
        self.force = np.zeros(4)
        self.slip, self.fz, self.fx = np.zeros(4), np.zeros(4), np.zeros(4)
        self.reasons: list[str] = []

    def _sense(self, t, meas):
        self.slip, self.fz, self.fx = self.sens.update(t, meas, self.force)

    def _torque(self, axle_force: float) -> np.ndarray:
        return self.signs * axle_force / 2.0 / self.n_per_nm


class Scripted(_Base):
    """Open-loop inputs (calibration run)."""

    def __init__(self, torque: Callable[[float], np.ndarray], force: Callable[[float], np.ndarray]):
        super().__init__("front", None, Noise(), 0)
        self._t, self._f = torque, force

    def step(self, t, meas):
        self._sense(t, meas)
        self.force = self._f(t)
        return self._t(t), self.force


class LoadProbe(_Base):
    def __init__(self, config, level, cal, noise, seed, amp_max=4000.0, rate=4000.0, retreat=20000.0,
                 e_stop=2.0, excess_min=0.004, slip_stop=0.06, fz_floor=500.0):
        super().__init__(config, cal, noise, seed)
        self.level, self.amp_max, self.rate, self.retreat = level, amp_max, rate, retreat
        self.e_stop, self.excess_min, self.slip_stop, self.fz_floor = e_stop, excess_min, slip_stop, fz_floor
        self.phase, self.dir, self.amp = "wait", 1.0, 0.0
        self.base_sum, self.base_n, self.comp0 = np.zeros(4), 0, np.full(4, 0.04)
        self.slip_s = np.zeros(4)
        self.count, self.t_mark = 0, 0.0
        self.amp_used: list[float] = []

    def step(self, t, meas):
        self._sense(t, meas)
        tq_cmd = self._torque(self.level * _smooth((t - T_TORQUE) / 0.2))
        self.slip_s = self.slip
        ratio = np.maximum(self.fx, 1.0) / np.maximum(self.fz, 1.0)
        self.use = False
        if self.phase == "wait":
            if t >= T_PROBE - 0.5:
                self.base_sum += self.slip_s / ratio
                self.base_n += 1
                self.use = True
            if t >= T_PROBE:
                self.comp0 = np.maximum(self.base_sum / max(self.base_n, 1), 0.01)
                self.phase = "ramp"
        elif self.phase == "ramp":
            self.use = True
            self.amp = min(self.amp + self.rate * DT, self.amp_max)
            unl = self.active & ((WARP * self.dir) < 0.0)
            lin = self.comp0 * ratio
            e = float(np.max(self.slip_s[unl] / lin[unl]))
            self.e_max = max(self.e_max, e)
            excess = bool(np.any((self.slip_s[unl] >= self.e_stop * lin[unl]) & (self.slip_s[unl] - lin[unl] >= self.excess_min)))
            self.count = self.count + 1 if excess else 0
            reason = None
            if self.count >= 10:
                reason = "excess"
            elif self.slip[unl].max() >= self.slip_stop:
                reason = "slip"
            elif self.fz.min() <= self.fz_floor:
                reason = "floor"
            elif self.amp >= self.amp_max:
                self.t_mark = self.t_mark or t
                if t - self.t_mark >= 0.15:
                    reason = "max"
            if reason:
                self.reasons.append(reason)
                self.amp_used.append(self.amp)
                self.phase, self.count, self.t_mark = "retreat", 0, 0.0
        elif self.phase == "retreat":
            self.amp = max(self.amp - self.retreat * DT, 0.0)
            if self.amp == 0.0:
                self.phase, self.t_mark = "dwell", t
        elif self.phase == "dwell":
            if t - self.t_mark > 0.25:
                if self.dir > 0:
                    self.dir, self.phase, self.t_mark = -1.0, "ramp", 0.0
                else:
                    self.phase, self.finished_at = "done", t
        self.phase_code = {"wait": 0, "ramp": 1, "retreat": 2, "dwell": 3, "done": 4}[self.phase]
        self.force = self.dir * self.amp * WARP
        return tq_cmd, self.force


class TorqueProbe(_Base):
    def __init__(self, config, cap, cal, noise, seed, ramp_time=2.0, slip_stop=0.06):
        super().__init__(config, cal, noise, seed)
        self.cap, self.ramp_time, self.slip_stop = cap, ramp_time, slip_stop
        self.phase = "ramp"

    def step(self, t, meas):
        self._sense(t, meas)
        tq_cmd = np.zeros(4)
        self.use = False
        if self.phase == "ramp":
            level = self.cap * float(np.clip((t - T_TORQUE) / self.ramp_time, 0.0, 1.0))
            tq_cmd = self._torque(level)
            self.use = t > T_TORQUE + 0.05
            reason = None
            if t > T_TORQUE and self.slip[self.active].max() >= self.slip_stop:
                reason = "slip"
            elif t >= T_TORQUE + self.ramp_time + 0.2:
                reason = "max"
            if reason:
                self.reasons.append(reason)
                self.phase, self.finished_at = "done", t
        self.phase_code = 1.0 if self.phase == "ramp" else 4.0
        return tq_cmd, self.force


# ---------------------------------------------------------------------------
# Calibration (truth signals of one separate run)
# ---------------------------------------------------------------------------


def calibrate(cs: CarSimFmuPlant, out: Path) -> Calibration:
    """One 11 s run at mu 1.0 on an ISO class B road: warp sweep, braking front, braking rear, driving front."""

    def pulse(t, t0, t1):
        return _smooth((t - t0) / 0.03) * (1.0 - _smooth((t - t1) / 0.03))   # sharp edges excite the wheel inertia

    def torque(t):
        f = -300.0 * pulse(t, 3.0, 5.0) + 250.0 * pulse(t, 9.0, 10.5)
        r = -200.0 * pulse(t, 6.2, 8.2)
        return np.array([f, f, r, r])

    def force(t):
        return 2500.0 * np.sin(2.0 * np.pi * 0.6 * (t - 1.0)) * WARP if t > 1.0 else np.zeros(4)

    log, _ = cosim(cs, 1.0, lambda: Scripted(torque, force), iso_road("B", seed=11, total=300.0), Noise(), 0, duration=11.0)
    s = log["t"] > 1.0
    k5 = np.ones(5) / 5.0
    coef, m_u, fx_a, fx_b, fx_j = np.zeros((4, N_REG)), np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
    rms, rms_fx = np.zeros(2), np.zeros(2)
    for a, idx in enumerate(((0, 1), (2, 3))):
        xs, ys, fxs, fys = [], [], [], []
        for w in idx:
            vdot = np.gradient(np.convolve(log["vz"][:, w], k5, mode="same"), DT)
            xs.append(np.column_stack([np.ones(s.sum()), log["jnc"][s, w], log["jnc"][s, w] - log["jnc"][s, PARTNER[w]], log["jncr"][s, w],
                                       np.abs(log["jncr"][s, w]), log["force"][s, w], log["tq"][s, w], log["ax"][s], vdot[s]]))
            ys.append(log["fz"][s, w])
            wdot = np.gradient(np.convolve(log["omega"][:, w], k5, mode="same"), DT)
            fxs.append(np.column_stack([log["tq"][s, w], log["fz"][s, w], wdot[s]]))
            fys.append(log["fx"][s, w])
        x, y = np.vstack(xs), np.concatenate(ys)
        theta, *_ = np.linalg.lstsq(x, y, rcond=None)
        rms[a] = float(np.sqrt(np.mean((x @ theta - y) ** 2)))
        ab, *_ = np.linalg.lstsq(np.vstack(fxs), np.concatenate(fys), rcond=None)
        rms_fx[a] = float(np.sqrt(np.mean((np.vstack(fxs) @ ab - np.concatenate(fys)) ** 2)))
        for w in idx:
            # the wheel-acceleration term is not excited enough here: use the vehicle datum
            coef[w], m_u[w], fx_a[w], fx_b[w], fx_j[w] = theta[:N_REG], theta[N_REG], ab[0], ab[1], -WHEEL_J / R0
    # flat road, no inputs: static wheel loads; the model constant is set to reproduce them
    flat, _ = cosim(cs, 1.0, lambda: Scripted(lambda t: np.zeros(4), lambda t: np.zeros(4)), flat_road(), Noise(), 0, duration=1.6)
    q = flat["t"] >= 1.0
    static = flat["fz"][q].mean(axis=0)
    for w in range(4):
        reg = np.column_stack([np.ones(q.sum()), flat["jnc"][q, w], flat["jnc"][q, w] - flat["jnc"][q, PARTNER[w]], flat["jncr"][q, w],
                               np.abs(flat["jncr"][q, w]), flat["force"][q, w], flat["tq"][q, w], flat["ax"][q]])
        coef[w, 0] += static[w] - float(np.mean(reg @ coef[w]))
    out.mkdir(parents=True, exist_ok=True)
    names = ["const_N", "jounce_N_per_mm", "jounce_diff_N_per_mm", "jounce_rate_N_per_mm_s", "abs_jounce_rate_N_per_mm_s", "actuator_N_per_N", "torque_N_per_Nm", "ax_N_per_m_s2"]
    (out / "calibration.json").write_text(json.dumps({
        "load_front": dict(zip(names, coef[0].tolist())), "load_rear": dict(zip(names, coef[2].tolist())),
        "unsprung_kg": [m_u[0], m_u[2]], "load_fit_rms_N": rms.tolist(), "static_load_N": static.tolist(),
        "fx_N_per_Nm": [fx_a[0], fx_a[2]], "rolling_resistance": [fx_b[0], fx_b[2]], "fx_N_per_rad_s2": [fx_j[0], fx_j[2]], "fx_fit_rms_N": rms_fx.tolist(),
    }, indent=2), encoding="utf-8")
    print(f"calibration: load fit rms {rms[0]:.0f} / {rms[1]:.0f} N, unsprung {m_u[0]:.0f} / {m_u[2]:.0f} kg; "
          f"Fx = {fx_a[0]:.3f} T {fx_b[0]:+.4f} Fz {fx_j[0]:+.2f} wdot (front), {fx_a[2]:.3f} T {fx_b[2]:+.4f} Fz {fx_j[2]:+.2f} wdot (rear), rms {rms_fx[0]:.0f} / {rms_fx[1]:.0f} N", flush=True)
    return Calibration(coef, m_u, fx_a, fx_b, fx_j, static)


# ---------------------------------------------------------------------------
# Estimation and analysis
# ---------------------------------------------------------------------------


def h_brush(u: np.ndarray) -> np.ndarray:
    """Normalised slip of the brush model: slip = mu / c * h(u), u = fx / (mu fz), h'(0) = 1."""
    return 3.0 * (1.0 - np.cbrt(1.0 - u))


def reference_shape() -> Callable[[np.ndarray], np.ndarray]:
    """h(u) of the tire's own normalised force-slip curve (CarSim Fx table, 3.2 kN column).

    Stands for a tire characterised on a test rig: the road is assumed to scale the
    curve by mu (similarity), the two free parameters stay mu and the slip stiffness."""
    from risk_aware_active_suspension.review.build_probe_fmu import DATA, DST_RUN

    lines = (DATA / "Results" / DST_RUN / "Run_all.par").read_text(encoding="latin-1").splitlines()
    i0 = next(i for i, ln in enumerate(lines) if ln.startswith("FX_TIRE_CARPET"))
    rows = [[float(v) for v in ln.replace(",", " ").split()] for ln in lines[i0 + 1:i0 + 140] if ln.strip() and ln.strip()[0].isdigit()]
    tab = np.array([r for r in rows if len(r) == 9][1:])
    kap, fx = tab[:, 0], tab[:, 2]
    k = int(np.argmax(fx))
    u = np.concatenate([[0.0], fx[:k + 1] / fx[k]])
    sig = np.concatenate([[0.0], kap[:k + 1]])
    sig = sig * (u[1] / sig[1])      # scale so that h'(0) = 1
    return lambda x: np.interp(x, u, sig)


def fit_mu(slip: np.ndarray, fz: np.ndarray, fx: np.ndarray, h: Callable[[np.ndarray], np.ndarray] = h_brush) -> tuple[float, float, float]:
    """(mu, c) minimising the slip residual (the noisy signal); robust loss."""
    lb = min(0.9 * float(np.max(fx / (fz + 150.0))), 1.8)

    def resid(p):
        return (p[0] / p[1] * h(np.clip(fx / (p[0] * fz), 0.0, 0.999)) - slip) / 0.002

    best = None
    for mu0 in (1.05 * lb + 0.01, 2.0 * lb + 0.05, 1.5):
        sol = least_squares(resid, x0=[float(np.clip(mu0, lb + 1e-3, 2.49)), 25.0], bounds=([lb, 5.0], [2.5, 80.0]), loss="soft_l1")
        if best is None or sol.cost < best.cost:
            best = sol
    return float(best.x[0]), float(best.x[1]), float(np.sqrt(2.0 * best.cost / len(fx)))


def linear_rms(slip: np.ndarray, fz: np.ndarray, fx: np.ndarray) -> float:
    """Residual of the best linear tire (slip = fx / (c fz)), same robust loss as fit_mu."""
    sol = least_squares(lambda p: (fx / fz / p[0] - slip) / 0.002, x0=[25.0], bounds=([5.0], [80.0]), loss="soft_l1")
    return float(np.sqrt(2.0 * sol.cost / len(fx)))


H_REF = None


RHO_MIN, NL_GAIN_MIN = 0.8, 1.3


def is_identified(row: dict, tag: str = "") -> bool:
    """mu is reported only if the fit puts the data near saturation and the nonlinear
    model explains the slip clearly better than a linear tire; otherwise a lower bound."""
    mu_hat, res = float(row[f"mu_hat{tag}"]), float(row[f"fit_res{tag}"])
    if not np.isfinite(mu_hat) or mu_hat >= 2.4:
        return False
    return float(row["mu_lower_bound"]) / mu_hat >= RHO_MIN and float(row["lin_res"]) / max(res, 1e-9) >= NL_GAIN_MIN


def analyse(log: dict[str, np.ndarray], ctrl, mu: float, t0: float) -> dict[str, float]:
    act = np.flatnonzero(ctrl.active)
    idx = np.flatnonzero(log["use"] > 0.5)[::10]
    slip, fz, fx = (log[k][idx][:, act].ravel() for k in ("slip_hat", "fz_hat", "fx_hat"))
    ok = (fx > 30.0) & (fz > 100.0)
    row: dict[str, float] = {"n_samples": int(ok.sum())}
    global H_REF
    if H_REF is None:
        H_REF = reference_shape()
    if ok.sum() >= 20:
        ratio_max = float(np.max(fx[ok] / (fz[ok] + 150.0)))   # 150 N: allowance for the load error
        row["mu_lower_bound"] = ratio_max
        row["lin_res"] = linear_rms(slip[ok], fz[ok], fx[ok])
        for tag, h in (("", h_brush), ("_ref", H_REF)):
            mu_hat, c_hat, res = fit_mu(slip[ok], fz[ok], fx[ok], h)
            row.update({f"mu_hat{tag}": mu_hat, f"c_hat{tag}": c_hat, f"fit_res{tag}": res})
    else:
        row["mu_lower_bound"] = row["lin_res"] = float("nan")
        for tag in ("", "_ref"):
            row.update({f"mu_hat{tag}": float("nan"), f"c_hat{tag}": float("nan"), f"fit_res{tag}": float("nan")})
    for tag in ("", "_ref"):
        row[f"identified{tag}"] = float(is_identified(row, tag))
    row["samples"] = (slip[ok], fz[ok], fx[ok])

    use = log["use"] > 0.5
    win = log["t"] >= t0
    fx_t, fz_t = np.abs(log["fx"][:, act]), log["fz"][:, act]
    axle = np.array([np.abs(log["fx"][use][:, :2]).sum(axis=1).max(), np.abs(log["fx"][use][:, 2:]).sum(axis=1).max()])
    v = log["vx"] / 3.6
    psi0 = np.deg2rad(log["yaw"][win][0])
    lat = -(log["xo"][win] - log["xo"][win][0]) * np.sin(psi0) + (log["yo"][win] - log["yo"][win][0]) * np.cos(psi0)
    row.update({
        "axle_force_max_N": float(axle[ctrl.signs[[0, 2]] != 0.0].max()),
        "power_kW": float(axle[ctrl.signs[[0, 2]] != 0.0].max() * v[use].mean() / 1e3),
        "wheel_util_max": float((fx_t[use] / (mu * np.maximum(fz_t[use], 1.0))).max()),
        "fz_min_N": float(log["fz"][win].min()),
        "slip_true_max_pct": float(100.0 * np.abs(log["kappa"][win][:, act]).max()),
        "fz_err_rms_N": float(np.sqrt(np.mean((log["fz_hat"][use][:, act] - fz_t[use]) ** 2))),
        "fx_err_rms_N": float(np.sqrt(np.mean((log["fx_hat"][use][:, act] - fx_t[use]) ** 2))),
        "slip_err_rms_pct": float(100.0 * np.sqrt(np.mean((log["slip_hat"][use][:, act] - np.abs(log["kappa"][use][:, act])) ** 2))),
        "duration_s": float(log["t"][win][-1] - t0),
        "dv_kmh": float(log["vx"][win][-1] - log["vx"][win][0]),
        "ax_peak_g": float(np.abs(log["ax"][win]).max() / G),
        "yaw_rate_max_deg_s": float(np.abs(log["r"][win] - log["r"][win][0]).max()),
        "lat_dev_m": float(np.abs(lat).max()),
        "roll_change_deg": float(np.abs(log["roll"][win] - log["roll"][win][0]).max()),
        "actuator_energy_J": float(np.sum(np.abs(log["force"][win] * log["jncr"][win] / 1e3)) * DT),
        "amp_max_N": float(np.abs(log["force"][win]).max()),
        "e_max": float(ctrl.e_max),
        "stop": "+".join(ctrl.reasons),
    })
    return row


LEVELS = {   # axle force, N (load: constant level; torque: cap of the ramp)
    ("load", "front"): [300, 600, 900, 1200, 1600, 2000, 2500, 3000, 3600, 4300, 5000],
    ("load", "rear"): [200, 400, 600, 800, 1100, 1500, 1900, 2300, 2800, 3300],
    ("load", "opposing"): [300, 600, 900, 1200, 1600, 2000, 2500, 3000],
    ("torque", "front"): [1000, 1500, 2000, 3000, 4000, 5000, 6000, 7500, 9000, 10500],
    ("torque", "rear"): [800, 1200, 1800, 2400, 3000, 3600, 4200, 5000, 6000, 7000],
    ("torque", "opposing"): [800, 1200, 1800, 2400, 3000, 3600, 4200, 5000, 6000, 7000],
}


def run_cases(cs, cal, methods, configs, mus, seeds: int, road_class: str, noise: Noise, out: Path) -> list[dict]:
    rows: list[dict] = []
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    for config in configs:
        for method in methods:
            for mu in mus:
                for level in LEVELS[(method, config)]:
                    for seed in range(seeds):
                        road = flat_road() if road_class == "flat" else iso_road(road_class, seed=seed, total=300.0)
                        if method == "load":
                            make, t0 = (lambda: LoadProbe(config, level, cal, noise, seed)), T_PROBE   # noqa: E731
                        else:
                            make, t0 = (lambda: TorqueProbe(config, level, cal, noise, seed)), T_TORQUE   # noqa: E731
                        log, ctrl = cosim(cs, mu, make, road, noise, seed, static=cal.static)
                        m = analyse(log, ctrl, mu, t0)
                        slip_s, fz_s, fx_s = m.pop("samples")
                        np.savez_compressed(out / "samples" / f"{config}_{method}_mu{mu:.1f}_{level}_s{seed}.npz", slip=slip_s, fz=fz_s, fx=fx_s)
                        rows.append({"config": config, "method": method, "road": road_class, "mu": mu, "level_N": level, "seed": seed, **m})
                        if seed == 0:
                            np.savez_compressed(out / "logs" / f"{config}_{method}_mu{mu:.1f}_{level}.npz", **{k: v[::5] for k, v in log.items()})
                        print(
                            f"{config:8s} {method:6s} mu {mu:.1f} F {level:5d} s{seed}: brush {m['mu_hat']:.2f}{'*' if m['identified'] else ' '} "
                            f"ref {m['mu_hat_ref']:.2f}{'*' if m['identified_ref'] else ' '} (bound >= {m['mu_lower_bound']:.2f}) stop {m['stop']:13s} "
                            f"force {m['axle_force_max_N']:.0f} N, wheel util {m['wheel_util_max']:.2f}, amp {m['amp_max_N']:.0f} N | "
                            f"err Fz {m['fz_err_rms_N']:.0f} N, Fx {m['fx_err_rms_N']:.0f} N, slip {m['slip_err_rms_pct']:.2f} % | "
                            f"{m['duration_s']:.1f} s, dv {m['dv_kmh']:+.1f} km/h, yaw {m['yaw_rate_max_deg_s']:.1f} deg/s, lat {m['lat_dev_m']:.2f} m",
                            flush=True,
                        )
        _write(out / "runs.csv", rows)
    return rows


TOL = 0.15


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    key_of = lambda r: (r["config"], r["method"], r["road"], r["mu"], r["level_N"])   # noqa: E731
    for key in sorted({key_of(r) for r in rows}):
        grp = [r for r in rows if key_of(r) == key]
        num = lambda name: float(np.mean([float(r[name]) for r in grp]))   # noqa: E731
        mu = key[3]
        row = {"config": key[0], "method": key[1], "road": key[2], "mu": mu, "level_N": key[4], "runs": len(grp)}
        for tag in ("", "_ref"):
            mu_hat = np.array([float(r[f"mu_hat{tag}"]) for r in grp])
            ident = np.array([is_identified(r, tag) for r in grp])
            good = bool(ident.all() and np.all(np.abs(mu_hat - mu) <= TOL * mu))
            row.update({f"identified_frac{tag}": float(ident.mean()), f"mu_hat_mean{tag}": float(np.mean(mu_hat)),
                        f"mu_hat_sd{tag}": float(np.std(mu_hat)), f"all_within_tol{tag}": int(good),
                        f"wrong_frac{tag}": float(np.mean(ident & (np.abs(mu_hat - mu) > TOL * mu)))})
        row["bound_valid_frac"] = float(np.mean([float(r["mu_lower_bound"]) <= 1.03 * mu for r in grp]))
        row["nl_gain"] = float(np.mean([float(r["lin_res"]) / max(float(r["fit_res"]), 1e-9) for r in grp]))
        row.update({
            "mu_lower_bound": num("mu_lower_bound"), "axle_force_N": num("axle_force_max_N"), "power_kW": num("power_kW"),
            "wheel_util": num("wheel_util_max"), "amp_N": num("amp_max_N"), "duration_s": num("duration_s"), "dv_kmh": num("dv_kmh"),
            "ax_peak_g": num("ax_peak_g"), "yaw_rate_deg_s": num("yaw_rate_max_deg_s"), "lat_dev_m": num("lat_dev_m"),
            "roll_deg": num("roll_change_deg"), "actuator_energy_J": num("actuator_energy_J"), "fz_err_rms_N": num("fz_err_rms_N"),
            "fx_err_rms_N": num("fx_err_rms_N"), "slip_err_rms_pct": num("slip_err_rms_pct"),
        })
        out.append(row)
    return out


def required(summary: list[dict]) -> list[dict]:
    """Smallest excitation level at which every run recovers mu within TOL."""
    out = []
    for key in sorted({(s["config"], s["method"], s["road"], s["mu"]) for s in summary}):
        grp = sorted((s for s in summary if (s["config"], s["method"], s["road"], s["mu"]) == key), key=lambda s: s["level_N"])
        for tag in ("", "_ref"):
            hit = next((s for s in grp if s[f"all_within_tol{tag}"]), None)
            row = {"config": key[0], "method": key[1], "road": key[2], "mu": key[3], "estimator": "brush" if tag == "" else "reference shape"}
            if hit:
                row.update({"level_N": hit["level_N"], "mu_hat_mean": hit[f"mu_hat_mean{tag}"], "mu_hat_sd": hit[f"mu_hat_sd{tag}"]})
                row.update({k: hit[k] for k in ("axle_force_N", "power_kW", "wheel_util", "duration_s", "dv_kmh", "ax_peak_g", "yaw_rate_deg_s", "lat_dev_m", "amp_N")})
            else:
                row.update({"level_N": float("nan")})
            out.append(row)
    return out


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["load", "torque"])
    parser.add_argument("--configs", nargs="+", default=["front", "rear", "opposing"])
    parser.add_argument("--mus", type=float, nargs="+", default=[0.2, 0.3, 0.5, 0.7, 1.0])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--road", default="flat", choices=["flat", "A", "B", "C"])
    parser.add_argument("--no-radius-effect", action="store_true")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.no_radius_effect:
        global K_R
        K_R = 0.0
    if not DST_FMU.exists():
        build()
    cs = CarSimFmuPlant(DST_FMU)
    out = REPO / "results" / f"probe_compare{args.tag}_{datetime.now():%Y%m%d_%H%M%S}"
    cal = calibrate(cs, out)
    rows = run_cases(cs, cal, args.methods, args.configs, args.mus, args.seeds, args.road, Noise(), out)
    summary = summarise(rows)
    _write(out / "summary.csv", summary)
    req = required(summary)
    _write(out / "required.csv", req)
    for r in req:
        if np.isnan(r["level_N"]):
            print(f"{r['config']:8s} {r['method']:6s} {r['estimator']:15s} mu {r['mu']:.1f}: not recovered within {TOL:.0%} at any level")
        else:
            print(f"{r['config']:8s} {r['method']:6s} {r['estimator']:15s} mu {r['mu']:.1f}: axle force {r['axle_force_N']:.0f} N ({r['power_kW']:.0f} kW), wheel util {r['wheel_util']:.2f}, "
                  f"mu_hat {r['mu_hat_mean']:.2f} +- {r['mu_hat_sd']:.2f}, {r['duration_s']:.1f} s, dv {r['dv_kmh']:+.1f} km/h, lat {r['lat_dev_m']:.2f} m")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
