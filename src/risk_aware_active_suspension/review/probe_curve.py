"""Straight-then-curve scenarios with periodic friction probing (revision, Dec 2026).

Every scenario is a straight followed by a left curve of 100 m radius (clothoid in, arc,
clothoid out), approached at 80 km/h. The straight is 280 m long for the three uniform roads
and 750 m for the mixed road. Four friction layouts:

* ``dry``   mu 0.80 everywhere
* ``wet``   mu 0.50 everywhere
* ``snow``  mu 0.25 everywhere
* ``mixed`` dry -> wet -> snow along the straight; the curve is on snow

The vehicle can only brake for the curve in time if it knows the friction of the road
it is on. Three policies are compared:

* ``probe``    periodic friction probing on the straight (opposing axle torques plus the
               diagonal load shift of ``probe_compare``); the entry speed and the braking
               rate follow the latest accepted estimate
* ``none``     no probing, the planner assumes a dry road (mu 0.80)
* ``cautious`` no probing, the planner assumes snow (mu 0.25) everywhere

Plant: CarSim (FMU ``probe_FMI2``), flat test pad; the curve exists as a path for the
driver model, as friction zones, and in the animation. The suspension actuators are only
used for the probe; they are idle in the curve.

Run (CarSim GUI must be open)::

    python -m risk_aware_active_suspension.review.probe_curve                 # four scenarios x three policies
    python -m risk_aware_active_suspension.review.probe_curve --sweep        # probing period sweep on ``mixed``
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time as _time
from datetime import datetime
from pathlib import Path as _FsPath

import numpy as np

from risk_aware_active_suspension.plants.carsim_fmu import CarSimFmuPlant
from risk_aware_active_suspension.review import probe_compare as pc
from risk_aware_active_suspension.review.brake_bound import DT, G, REPO, CarSimNotRunning
from risk_aware_active_suspension.review.probe_demo import estimate

W = pc.W
WHEELBASE = 2.866
V_SET = 80.0 / 3.6                   # m/s
L_STRAIGHT, L_CLOTHOID, R_CURVE, TURN_DEG, L_EXIT = 280.0, 40.0, 100.0, 45.0, 30.0
ETA_Y, ETA_X, A_BRAKE_MAX = 0.70, 0.60, 3.0     # share of the believed friction used in the curve / for braking; comfort limit m/s2
MU_DRY, MU_WET, MU_SNOW = 0.80, 0.50, 0.25
SCENARIOS = {
    "dry": [(0.0, MU_DRY, "Dry asphalt")],
    "wet": [(0.0, MU_WET, "Wet asphalt")],
    "snow": [(0.0, MU_SNOW, "Packed snow / ice")],
    "mixed": [(0.0, MU_DRY, "Dry asphalt"), (200.0, MU_WET, "Wet asphalt"), (400.0, MU_SNOW, "Packed snow / ice")],
}
STRAIGHT = {"dry": L_STRAIGHT, "wet": L_STRAIGHT, "snow": L_STRAIGHT, "mixed": 750.0}     # m of straight before the curve
LEVELS = (900.0, 1600.0, 3000.0)     # axle force of the opposing torque pair, N
TORQUE_RATE = 4000.0                 # N/s
T_FIRST = 1.5                        # s, first probe
F_FIT = 8.0                          # Hz, forward-backward smoothing of the cycle record before the fit
CYCLE_GUESS = 4.0                    # s, time reserved for one probe cycle before braking must start
KP_V, KI_V = 2500.0, 150.0           # N per m/s, N per m/s per s
LK_Y, LK_PSI, T_PREVIEW = 10.0, 10.0, 0.25     # deg handwheel per m / per deg; s
LK_I_MAX = 25.0                      # deg handwheel, largest contribution of the integral term of the lane keeping
HEADING_REF = (-254.5, 0.466)        # deg per unit curvature: heading of the car against the lane in a steady curve, h0 + h1 v^2 (five speeds on dry asphalt)
STEER_FF = (2667.0, 2.20)           # handwheel deg per unit curvature: c0 + c1 v^2 (steps at 45 and 80 km/h, see steering_gain)
ETA_MOTOR = 0.90                     # one-way efficiency of the wheel drives (energy accounting only)
OUT = pc.OUT_ALL + tuple(f"Fy_{w}" for w in W) + ("Az_SM", "Beta", "AVx", "AVy")


class Track:
    """Centre line of the lane: station -> position, heading, curvature.

    ``segments`` lists (length of the straight before a curve, turn in degrees, positive = left);
    the default is one straight and one left curve."""

    def __init__(self, straight: float = L_STRAIGHT, ds: float = 0.05, segments: list | None = None, exit_length: float = L_EXIT):
        segments = segments or [(straight, TURN_DEG)]
        knots_s, knots_k, self.curves, s = [-1.0], [0.0], [], 0.0
        for length, turn in segments:
            sign = 1.0 if turn >= 0.0 else -1.0
            arc = np.deg2rad(abs(turn)) * R_CURVE - L_CLOTHOID       # the two clothoids turn by L_CLOTHOID / R in total
            s_in = s + length
            s_out = s_in + 2.0 * L_CLOTHOID + arc
            knots_s += [s_in, s_in + L_CLOTHOID, s_out - L_CLOTHOID, s_out]
            knots_k += [0.0, sign / R_CURVE, sign / R_CURVE, 0.0]
            self.curves.append((s_in, s_out))
            s = s_out
        self.s_curve, self.s_curve_end = self.curves[0]
        self.length = s + exit_length
        self.ds = ds
        self.s = np.arange(0.0, self.length + ds, ds)
        self.kappa = np.interp(self.s, knots_s, knots_k)
        self.psi = np.concatenate([[0.0], np.cumsum(0.5 * (self.kappa[1:] + self.kappa[:-1]) * ds)])
        self.x = np.concatenate([[0.0], np.cumsum(np.cos(0.5 * (self.psi[1:] + self.psi[:-1])) * ds)])
        self.y = np.concatenate([[0.0], np.cumsum(np.sin(0.5 * (self.psi[1:] + self.psi[:-1])) * ds)])

    def next_curve(self, s: float) -> tuple[float, float] | None:
        """(entry, exit) station of the curve the car is in or approaching."""
        for curve in self.curves:
            if s < curve[1]:
                return curve
        return None

    def in_curve(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s)
        return np.any([(s >= a) & (s < b) for a, b in self.curves], axis=0)

    def locate(self, x: float, y: float, hint: int) -> tuple[int, float]:
        """Index of the nearest centre-line point (searched around ``hint``) and the offset to its left."""
        a, b = max(hint - 200, 0), min(hint + 400, len(self.s))
        i = a + int(np.argmin((self.x[a:b] - x) ** 2 + (self.y[a:b] - y) ** 2))
        return i, float(-(x - self.x[i]) * np.sin(self.psi[i]) + (y - self.y[i]) * np.cos(self.psi[i]))

    def curvature(self, s: float) -> float:
        return float(np.interp(s, self.s, self.kappa))


def mu_at(zones: list, s: float) -> float:
    mu = zones[0][1]
    for s0, m, _ in zones:
        if s >= s0:
            mu = m
    return mu


def mu_wheels(zones: list, s: float) -> np.ndarray:
    """Friction under the four wheels with the front axle at station ``s``. A zone's value is one number, or a
    (left, right) pair for a road whose two wheel tracks differ (split friction)."""
    front, rear = (np.broadcast_to(np.asarray(mu_at(zones, x), dtype=float), (2,)) for x in (s, s - WHEELBASE))
    return np.concatenate([front, rear])


def curve_speed(mu: float, v_set: float = V_SET) -> float:
    return min(v_set, float(np.sqrt(ETA_Y * mu * G * R_CURVE)))


def brake_rate(mu: float) -> float:
    return min(A_BRAKE_MAX, ETA_X * mu * G)


class Pilot(pc._Base):
    """Driver, speed planner and friction prober in one controller."""

    CODE = {"idle": 0, "torque": 1, "baseline": 2, "ramp": 3, "retreat": 4, "dwell": 5, "release": 6}
    cycle_guess = CYCLE_GUESS

    def __init__(self, track: Track, cal, noise, seed, policy: str = "probe", period: float = 6.0, mass: float = 1600.0,
                 levels=LEVELS, amp_max=4000.0, rate=5000.0, retreat=10000.0, e_stop=2.0, excess_min=0.004, slip_stop=0.06,
                 fz_floor=800.0, slip_guard=0.035, v_set: float = V_SET, belief0: float | None = None, double: bool = True,
                 torque_rate: float = TORQUE_RATE, settle: float = 0.3, baseline: float = 0.35, dwell: float = 0.2,
                 curve_ctrl: str = "passive", curve_mu: str | float = "true", warp_max: float = 3000.0, warp_gain: float = 30000.0,
                 hook_gain: float = 2000.0, lk_i: float = 0.0, heading_ref: tuple | None = None, lk_y: float = LK_Y):
        super().__init__("opposing", cal, noise, seed)
        # lane keeping. heading_ref: the heading error is taken relative to the heading the car has in a steady curve,
        # (h0 + h1 v^2) x curvature, e.g. ``HEADING_REF``. None is the driver of the earlier experiments: there the steady
        # heading (2.2 deg at 35 km/h, 0.3 deg at 80 km/h in the 100 m curve) acts as an error and the car runs up to 0.8 m
        # inside the lane centre at low speed. lk_y: gain on the lane offset, deg handwheel per m (with the heading gain of
        # 10 deg per deg, 10 looks 57 m ahead and 30 looks 19 m ahead). lk_i: integral gain, deg handwheel per m s
        self.lk_i, self.lat_i, self.heading_ref, self.lk_y = lk_i, 0.0, heading_ref, lk_y
        self.track, self.policy, self.period, self.mass = track, policy, period, mass
        self.levels, self.amp_max, self.rate, self.retreat = levels, amp_max, rate, retreat
        self.e_stop, self.excess_min, self.slip_stop, self.fz_floor, self.slip_guard = e_stop, excess_min, slip_stop, fz_floor, slip_guard
        # one cycle shifts load to one diagonal and then to the other (double) or to one diagonal only, alternating between cycles
        self.double, self.torque_rate, self.settle, self.baseline, self.dwell, self.dir0 = double, torque_rate, settle, baseline, dwell, 1.0
        # friction the planner works with: "probe" starts from a dry road and updates it; the other policies keep a fixed value
        self.belief = belief0 if belief0 is not None else {"probe": MU_DRY, "none": MU_DRY, "cautious": MU_SNOW, "fixed": MU_DRY}[policy]
        self.state, self.k, self.level, self.target = "idle", 0, 0.0, 0.0
        self.start_level = levels[0]
        self.dir, self.amp, self.count, self.t_mark, self.t_next = 1.0, 0.0, 0, 0.0, T_FIRST
        self.comp0 = np.full(4, 0.04)
        self.base_sum, self.base_n = np.zeros(4), 0
        self.record: list[tuple] = []          # raw slip, load, force of the running cycle + "use" flag
        self.results: list[dict] = []
        self.events: list[dict] = []
        self.lin = np.zeros(4)
        self.probe_id = 0
        self.front_share = float(cal.static[:2].sum() / cal.static.sum())
        road_load = 150.0 + 150.0 * (v_set / V_SET) ** 2
        self.steer, self.v_f, self.cruise_i, self.f_long = 0.0, v_set, road_load, road_load
        self.v_set, self.v_target, self.braking = v_set, v_set, False
        self.t_cycle = 0.0
        # suspension in the curve: "passive", or "balance" = diagonal load shift that equalises the friction use of the two axles.
        # curve_mu: friction used to compute the use: "true" (per wheel, oracle), "belief" (the planner's value) or a number.
        self.curve_ctrl, self.curve_mu, self.warp_max, self.warp_gain, self.warp = curve_ctrl, curve_mu, warp_max, warp_gain, 0.0
        # "groundhook": actuator force proportional to the measured vertical speed of each wheel (damps the wheel on the road,
        # which steadies the tire load on a rough road); "balance+groundhook": both
        self.hook_gain = hook_gain

    # --- probing -------------------------------------------------------------------------------------
    def _may_probe(self, t: float, s: float, v: float) -> bool:
        if self.policy != "probe" or self.braking or t < self.t_next or self.v_target - self.v_f > 0.5:
            return False
        nxt = self.track.next_curve(s)
        if nxt is None:
            return self.track.length - s > v * self.cycle_guess
        d_brake = max(v ** 2 - curve_speed(self.belief, self.v_set) ** 2, 0.0) / (2.0 * brake_rate(self.belief))
        d_worst = max(v ** 2 - curve_speed(MU_SNOW, self.v_set) ** 2, 0.0) / (2.0 * brake_rate(MU_SNOW))      # room to still react to the worst result
        return nxt[0] - s > max(d_brake, d_worst) + v * self.cycle_guess

    def _abort(self, t: float, why: str) -> None:
        self.events.append({"t": t, "what": f"cycle aborted: {why}"})
        self.target, self.state = 0.0, "release"

    def _probe(self, t: float, s: float, v: float) -> None:
        self.level += float(np.clip(self.target - self.level, -self.torque_rate * DT, self.torque_rate * DT))
        ratio = np.maximum(self.fx, 1.0) / np.maximum(self.fz, 1.0)
        self.lin = self.comp0 * ratio
        collect = False
        if self.state != "idle" and self.state != "release" and self.braking:
            self._abort(t, "braking for the curve")
        if self.state == "idle":
            self.amp = max(self.amp - self.retreat * DT, 0.0)
            if self._may_probe(t, s, v):
                self.k, self.target, self.state, self.t_mark = 0, self.start_level, "torque", 0.0
                self.probe_id += 1
                self.t_cycle = t
                self.t_next = t + self.period
                self.record = []
                if not self.double:
                    self.dir0 = -self.dir0
                self.events.append({"t": t, "what": "cycle start", "level_N": self.start_level})
        elif self.state == "torque":
            if self.slip.max() >= self.slip_guard:       # the road does not carry this torque: friction is far below the belief
                low = float(np.max(ratio))
                self.belief = min(self.belief, low)
                self.events.append({"t": t, "what": "slip during torque build-up", "mu_now_at_most": low})
                if self.target > self.levels[0] * 1.05:
                    self.target, self.t_mark = self.levels[0], 0.0
                elif self.level <= self.levels[0] * 1.05:
                    self._abort(t, "slip at the lowest level")
            elif abs(self.level - self.target) < 1.0:
                self.t_mark = self.t_mark or t
                if t - self.t_mark >= self.settle:
                    self.state, self.t_mark = "baseline", t
                    self.base_sum, self.base_n = np.zeros(4), 0
        elif self.state == "baseline":
            self.base_sum += self.slip / ratio
            self.base_n += 1
            collect = True
            if t - self.t_mark >= self.baseline:
                self.comp0 = np.maximum(self.base_sum / self.base_n, 0.01)
                self.state, self.dir, self.t_mark, self.count = "ramp", self.dir0, 0.0, 0
        elif self.state == "ramp":
            collect = True
            self.amp = min(self.amp + self.rate * DT, self.amp_max)
            unl = (pc.WARP * self.dir) < 0.0
            excess = bool(np.any((self.slip[unl] >= self.e_stop * self.lin[unl]) & (self.slip[unl] - self.lin[unl] >= self.excess_min)))
            self.count = self.count + 1 if excess else 0
            stop = self.count >= 10 or self.slip[unl].max() >= self.slip_stop or self.fz.min() <= self.fz_floor
            if self.amp >= self.amp_max:
                self.t_mark = self.t_mark or t
                stop = stop or t - self.t_mark >= 0.15
            if stop:
                self.state, self.count, self.t_mark = "retreat", 0, 0.0
        elif self.state == "retreat":
            collect = self.amp > 0.5 * self.amp_max
            self.amp = max(self.amp - self.retreat * DT, 0.0)
            if self.amp == 0.0:
                self.state, self.t_mark = "dwell", t
        elif self.state == "dwell":
            if t - self.t_mark > self.dwell:
                if self.double and self.dir == self.dir0:
                    self.dir, self.state, self.t_mark = -self.dir0, "ramp", 0.0
                else:
                    self._decide(self._fit(), t, s)
        elif self.state == "release":
            self.amp = max(self.amp - self.retreat * DT, 0.0)
            if self.level < 1.0 and self.amp == 0.0:
                self.state = "idle"
        if self.state not in ("idle", "release"):
            self.record.append((self.sens.raw_slip.copy(), self.sens.raw_fz.copy(), self.sens.raw_fx.copy(), collect))
        self.use = collect
        self.phase_code = float(self.CODE[self.state])
        self.force = self.dir * self.amp * pc.WARP

    def _fit(self) -> dict:
        """Brush-model fit on the cycle record, smoothed forwards and backwards (no phase lag)."""
        slip, fz, fx = (np.array([r[i] for r in self.record]) for i in range(3))
        use = np.array([r[3] for r in self.record])
        a = pc._lp(F_FIT)
        for arr in (slip, fz, fx):
            for sweep in (range(1, len(arr)), range(len(arr) - 2, -1, -1)):
                prev = 0 if sweep.step > 0 else len(arr) - 1
                for i in sweep:
                    arr[i] = arr[prev] + a * (arr[i] - arr[prev])
                    prev = i
        pick = np.flatnonzero(use)[::10]
        return estimate(slip[pick].ravel(), fz[pick].ravel(), fx[pick].ravel())

    def _decide(self, est: dict, t: float, s: float) -> None:
        """Accept, step down, climb or give up after one double probe.

        Acceptance follows ``probe_demo``. Two additions for driving: an estimate whose probe
        reached 70 % of the estimated limit lowers the planner's belief at once, accepted or
        not (the safe direction), and a torque level above 70 % of the estimated limit is
        reduced before the next probe."""
        level = self.target
        fz_min = float(self.sens.cal.static.min())
        valid = est["mu_hat"] < 2.4 and est["mu_lower_bound"] / est["mu_hat"] >= 0.7
        too_high = bool(valid and level / 2.0 / (est["mu_hat"] * fz_min) > 0.70)
        prev = self.results[-1] if self.results and self.results[-1]["probe"] == self.probe_id else None
        repeat = bool(valid and prev and prev["valid"] and abs(est["mu_hat"] - prev["mu_hat"]) <= 0.10 * est["mu_hat"] and not too_high)
        est.update({"t": t, "s": s, "t_start": self.t_cycle, "level_N": level, "stage": self.k, "probe": self.probe_id, "valid": bool(valid),
                    "accepted": bool(est["identified"] or repeat)})
        self.results.append(est)
        self.k += 1
        if valid and est["mu_hat"] < self.belief:
            self.belief = float(est["mu_hat"])
        mu_ref = est["mu_hat"] if valid else est["mu_lower_bound"]
        cap = 2.0 * (0.60 if valid else 0.70) * mu_ref * fz_min
        fitting = [lv for lv in self.levels if lv <= cap]
        if est["accepted"]:
            self.belief = float(est["mu_hat"])
            self.start_level = level if not too_high else (fitting[-1] if fitting else self.levels[0])
            self.target, self.state = 0.0, "release"
            return
        if too_high and level > self.levels[0] * 1.05 and self.k < 3:       # torque too high for this road: repeat lower
            self.start_level = fitting[-1] if fitting else self.levels[0]
            self.target, self.state, self.t_mark = self.start_level, "torque", 0.0
            return
        higher = [lv for lv in self.levels if lv > level * 1.05]
        nxt = float(max(level, min(higher[0], cap))) if higher else level
        if self.k >= 3 or nxt <= level * 1.05:
            self.start_level = self.levels[0]
            self.target, self.state = 0.0, "release"
            return
        self.target = nxt
        self.state, self.t_mark = "torque", 0.0

    # --- driving -------------------------------------------------------------------------------------
    def step(self, t, meas):
        self._sense(t, meas)
        s, v = meas["s"], meas["v"]
        self.v_f += pc._lp(2.0) * (v - self.v_f)
        # speed plan from the believed friction
        v_c, a_b = curve_speed(self.belief, self.v_set), brake_rate(self.belief)
        nxt = self.track.next_curve(s)
        d = nxt[0] - s - 10.0 if nxt is not None else 1.0e9
        v_allowed = float(np.sqrt(v_c ** 2 + 2.0 * a_b * d)) if d > 0.0 else v_c
        self.v_target = min(self.v_set, v_allowed)
        self.braking = bool(self.v_target < self.v_f - 0.2 or (nxt is not None and s > nxt[0] - 15.0))
        if t > 1.0:
            self._probe(t, s, v)
        if t > 1.0:
            if self.state == "idle" or self.braking:
                ff = -self.mass * a_b if (self.v_target < self.v_set - 0.05 and d > 0.0) else 0.0
                err = self.v_target - self.v_f
                if not self.braking:
                    self.cruise_i = float(np.clip(self.cruise_i + KI_V * err * DT, -600.0, 600.0))
                limit = 1.15 * self.mass * a_b
                self.f_long = float(np.clip(ff + KP_V * err + self.cruise_i, -limit, min(3000.0, 0.4 * self.belief * self.mass * G)))
            kappa = self.track.curvature(s + T_PREVIEW * v)
            if self.lk_i > 0.0:
                self.lat_i = float(np.clip(self.lat_i + meas["lat"] * DT, -LK_I_MAX / self.lk_i, LK_I_MAX / self.lk_i))
            heading = meas["heading"]
            if self.heading_ref is not None:
                heading -= (self.heading_ref[0] + self.heading_ref[1] * v ** 2) * self.track.curvature(s)
            self.steer = float(np.clip((STEER_FF[0] + STEER_FF[1] * v ** 2) * kappa - self.lk_y * meas["lat"] - LK_PSI * heading - self.lk_i * self.lat_i,
                                       -360.0, 360.0))
        if "balance" in self.curve_ctrl:
            self._balance(meas, nxt is not None and s > nxt[0] - 5.0)
        if "groundhook" in self.curve_ctrl and self.state == "idle" and t > 1.0:
            self.force = self.force + np.clip(self.hook_gain * meas["vz"], -3000.0, 3000.0)
        tq = self._torque(self.level)
        split = np.array([self.front_share, self.front_share, 1.0 - self.front_share, 1.0 - self.front_share]) / 2.0
        tq = tq + self.f_long * split / self.n_per_nm
        return tq, self.force


def _balance(self, meas: dict, in_curve: bool) -> None:
    """Diagonal (warp) actuator forces in the curve. They leave heave, roll and pitch forces unchanged and move lateral load
    transfer between the axles; an integral law drives the larger wheel friction use of the front axle and of the rear axle
    towards each other. Wheel forces are taken from the plant (this tests the potential, not an implementable estimator)."""
    if not in_curve or self.state != "idle":
        self.warp -= float(np.clip(self.warp, -8000.0 * DT, 8000.0 * DT))
    else:
        mu = meas["mu_true"] if self.curve_mu == "true" else np.full(4, self.belief if self.curve_mu == "belief" else float(self.curve_mu))
        use = np.hypot(meas["fx_true"], meas["fy_true"]) / np.maximum(mu * meas["fz_true"], 200.0)
        err = float(use[:2].max() - use[2:].max())
        # positive warp loads front-left and rear-right: in a left curve that takes load transfer off the front axle
        side = 1.0 if meas["fy_true"].sum() >= 0.0 else -1.0
        step = side * self.warp_gain * err * DT
        if meas["fz_true"].min() < 1200.0 and step * self.warp > 0.0:      # never unload a wheel towards lift-off
            step = 0.0
        self.warp = float(np.clip(self.warp + step, -self.warp_max, self.warp_max))
    if self.state == "idle":
        self.force = self.warp * pc.WARP


Pilot._balance = _balance


def run(cs: CarSimFmuPlant, zones: list, make_pilot, track: Track, noise: pc.Noise, seed: int, static: np.ndarray,
        duration: float = 120.0, attempts: int = 8, steer_script=None, stop_at: float | None = None, road=None) -> tuple[dict, Pilot]:
    for attempt in range(attempts):
        try:
            pilot = make_pilot()
            return _run_once(cs, zones, pilot, track, noise, np.random.default_rng(seed), static, duration, steer_script, stop_at, road), pilot
        except CarSimNotRunning:
            print(f"  CarSim returned zeros, retry {attempt + 1}/{attempts}", flush=True)
            _time.sleep(5.0)
        except (KeyError, TypeError) as exc:      # seen once: the solver DLL returned an inconsistent state right after a previous session
            print(f"  run failed ({exc!r}), retry {attempt + 1}/{attempts}", flush=True)
            _time.sleep(5.0)
    raise CarSimNotRunning("CarSim FMU keeps returning zeros; is the CarSim GUI open?")


def _run_once(cs, zones, pilot, track, noise, rng, static, duration, steer_script, stop_at=None, road=None):
    n = int(round(duration / DT))
    four = ("fz", "fx", "fy", "kappa", "tq", "force", "omega", "slip_hat", "fz_hat", "fx_hat", "mu", "jncr")
    one = ("t", "s", "v", "ax", "ay", "az", "r", "xo", "yo", "yaw", "roll", "pitch", "state", "use", "steer", "lat", "heading", "belief",
           "v_target", "level", "f_long", "beta", "roll_rate", "pitch_rate")
    log = {k: np.zeros((n, 4)) for k in four}
    log.update({k: np.zeros(n) for k in one})
    tq, cut = np.zeros(4), np.zeros(4, dtype=bool)
    hint, k_end = 0, n
    zero = np.zeros(4)
    with cs.session(start_time=0.0, stop_time=duration + DT, initial_inputs=pc._inputs(zero, tq, zero, mu_wheels(zones, 0.0))) as sess:
        for k in range(n):
            t = k * DT
            out = sess.get_reals(OUT)
            vx = out["Vx"]
            if k == 200 and abs(vx) < 1.0:
                raise CarSimNotRunning
            hint, lat = track.locate(out["Xo"], out["Yo"], hint)
            s = float(track.s[hint])
            heading = (np.deg2rad(out["Yaw"]) - track.psi[hint] + np.pi) % (2.0 * np.pi) - np.pi
            tr = {q: np.array([out[f"{q}_{w}"] for w in W]) for q in pc.PER_WHEEL + ("Fy",)}
            radius = pc.R0 - pc.K_R * (tr["Fz"] - static)       # synthetic load-dependent rolling radius
            meas = {
                "omega": tr["AVy"] * pc.R0 / radius * (1.0 + noise.wheel_speed * rng.standard_normal(4)),
                "v_ref": vx * (1.0 + noise.v_ref * rng.standard_normal()),
                "jnc": tr["Jnc"] + noise.jounce * rng.standard_normal(4),
                "jncr": tr["JncR"] + noise.jounce_rate * rng.standard_normal(4),
                "vz": tr["Vz_WC"] / 3.6 + noise.vz * rng.standard_normal(4),
                "ax": out["Ax"] * G + noise.ax * rng.standard_normal(),
                "tq": tq.copy(), "s": s, "v": vx / 3.6, "lat": lat, "heading": float(np.rad2deg(heading)),
                # plant values, only used by the curve suspension study (Pilot._balance)
                "fz_true": tr["Fz"], "fx_true": tr["Fx"], "fy_true": tr["Fy"], "mu_true": mu_wheels(zones, s),
            }
            tq_cmd, force = pilot.step(t, meas)
            slip_abs = np.abs(tr["Kappa"])
            cut = np.where(slip_abs > 0.15, True, np.where(slip_abs < 0.05, False, cut))    # ABS / traction backstop
            tq += DT / pc.TC_MOTOR * (np.where(cut, 0.0, tq_cmd) - tq)
            mu_now = mu_wheels(zones, s)
            steer = pilot.steer if steer_script is None else float(steer_script(t))
            sess.set_reals(pc._inputs(force, tq, zero if road is None else road.heights(s), mu_now, steer))
            sess.do_step(t, DT)

            for key, val in (("t", t), ("s", s), ("v", vx / 3.6), ("ax", out["Ax"] * G), ("ay", out["Ay"] * G), ("az", out["Az_SM"] * G),
                             ("r", out["AVz"]), ("xo", out["Xo"]), ("yo", out["Yo"]), ("yaw", out["Yaw"]), ("roll", out["Roll"]),
                             ("pitch", out["Pitch"]), ("state", pilot.phase_code), ("use", float(pilot.use)), ("steer", steer), ("lat", lat),
                             ("heading", meas["heading"]), ("belief", pilot.belief), ("v_target", pilot.v_target), ("level", pilot.level),
                             ("f_long", pilot.f_long), ("beta", out["Beta"]), ("roll_rate", out["AVx"]), ("pitch_rate", out["AVy"])):
                log[key][k] = val
            for key, val in (("fz", tr["Fz"]), ("fx", tr["Fx"]), ("fy", tr["Fy"]), ("kappa", tr["Kappa"]), ("tq", tq), ("force", force),
                             ("omega", tr["AVy"] * np.pi / 30.0), ("slip_hat", pilot.slip), ("fz_hat", pilot.fz), ("fx_hat", pilot.fx),
                             ("mu", mu_now), ("jncr", tr["JncR"])):
                log[key][k] = val
            if s >= track.length - 2.0 or abs(lat) > 25.0 or (t > 3.0 and vx < 8.0) or (stop_at is not None and s >= stop_at):
                k_end = k + 1
                break
    return {key: val[:k_end] for key, val in log.items()}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def electric_power(log: dict) -> np.ndarray:
    """Electrical power of the four wheel drives, W (drive: P / eta, regeneration: P * eta)."""
    p = log["tq"] * log["omega"]
    return np.where(p > 0.0, p / ETA_MOTOR, p * ETA_MOTOR).sum(axis=1)


def summarise(log: dict, pilot: Pilot, track: Track, zones: list) -> dict:
    t, s = log["t"], log["s"]
    curve = s >= track.s_curve
    straight = (t > 1.5) & ~curve & (log["v_target"] >= pilot.v_set - 0.05)
    rho = np.hypot(log["fx"], log["fy"]) / np.maximum(log["mu"] * log["fz"], 1.0)
    rho_axle = np.hypot(log["fx"].sum(axis=1), log["fy"].sum(axis=1)) / np.maximum((log["mu"] * log["fz"]).sum(axis=1), 1.0)
    i_entry = int(np.argmax(curve)) if curve.any() else len(t) - 1
    lat_curve = np.abs(log["lat"][curve]) if curve.any() else np.zeros(1)
    finished = bool(s[-1] >= track.length - 3.0)
    probing = log["state"] > 0
    row = {
        "finished": finished,
        "time_s": float(t[-1]),
        "entry_speed_kmh": float(log["v"][i_entry] * 3.6),
        "entry_speed_planned_kmh": float(curve_speed(mu_at(zones, track.s_curve)) * 3.6),
        "max_lane_offset_m": float(lat_curve.max()),
        "max_slip_angle_deg": float(np.abs(log["beta"][curve]).max()) if curve.any() else 0.0,
        "friction_use_curve_max": float(rho_axle[curve].max()) if curve.any() else 0.0,
        "friction_use_curve_p95_wheel": float(np.percentile(rho[curve], 95)) if curve.any() else 0.0,
        "belief_at_entry": float(log["belief"][i_entry]),
        "true_mu_at_entry": float(log["mu"][i_entry, 0]),
        "probe_cycles": int(pilot.probe_id),
        "probe_time_share": float(probing[straight].mean()) if straight.any() else 0.0,
        "power_straight_kW": float(electric_power(log)[straight].mean() / 1e3) if straight.any() else 0.0,
        "ax_rms_straight_g": float(np.sqrt(np.mean(log["ax"][straight] ** 2)) / G) if straight.any() else 0.0,
        "az_rms_straight_g": float(np.sqrt(np.mean((log["az"][straight] - log["az"][straight].mean()) ** 2)) / G) if straight.any() else 0.0,
        "yaw_rate_max_straight_deg_s": float(np.abs(log["r"][straight]).max()) if straight.any() else 0.0,
        "lane_offset_max_straight_m": float(np.abs(log["lat"][straight]).max()) if straight.any() else 0.0,
    }
    row["outcome"] = "stays in lane" if finished and row["max_lane_offset_m"] <= 1.0 else ("leaves lane" if row["max_lane_offset_m"] <= 3.0 and finished else "leaves road")
    return row


def detection(pilot: Pilot, zones: list, log: dict) -> list[dict]:
    """For each friction change: distance and time until the planner's belief is within 20 % of the new value."""
    rows = []
    for s0, mu, name in zones[1:]:
        i0 = int(np.argmax(log["s"] >= s0))
        ok = (np.abs(log["belief"][i0:] - mu) <= 0.20 * mu)
        if ok.any():
            i1 = i0 + int(np.argmax(ok))
            rows.append({"zone": name, "mu": mu, "delay_s": float(log["t"][i1] - log["t"][i0]), "delay_m": float(log["s"][i1] - s0), "belief": float(log["belief"][i1])})
        else:
            rows.append({"zone": name, "mu": mu, "delay_s": float("nan"), "delay_m": float("nan"), "belief": float(log["belief"][-1])})
    return rows


def save_log(path: _FsPath, log: dict, pilot: Pilot, zones: list, extra: dict) -> None:
    np.savez_compressed(path.with_suffix(".npz"), **{k: v[::5] for k, v in log.items()})
    path.with_suffix(".json").write_text(json.dumps({"zones": zones, "results": pilot.results, "events": pilot.events, **extra}, indent=2, default=float), encoding="utf-8")


def steering_gain(cs, cal, track, noise) -> None:
    """Handwheel angle per unit path curvature at two speeds (open-loop steps on dry asphalt)."""
    zones = SCENARIOS["dry"]
    for v_set, t_step, angle in ((V_SET, 4.0, 20.0), (45.0 / 3.6, 14.0, 40.0)):
        def make(v_set=v_set):
            pilot = Pilot(track, cal, noise, 0, policy="none")
            pilot.v_set = v_set
            return pilot

        log, _ = run(cs, zones, make, track, noise, 0, cal.static, duration=t_step + 4.0, steer_script=lambda t, t_step=t_step, angle=angle: angle if t > t_step else 0.0)
        q = log["t"] > log["t"][-1] - 1.0
        v, r = log["v"][q].mean(), np.deg2rad(log["r"][q].mean())
        print(f"v = {v * 3.6:.1f} km/h: yaw rate {np.rad2deg(r):.2f} deg/s at {angle:.0f} deg handwheel -> {angle / (r / v):.0f} deg per 1/m, ay {log['ay'][q].mean() / G:.3f} g")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    parser.add_argument("--policies", nargs="+", default=["probe", "none", "cautious"])
    parser.add_argument("--period", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sweep", action="store_true", help="probing period sweep on the mixed scenario")
    parser.add_argument("--periods", type=float, nargs="+", default=[0.0, 4.0, 6.0, 8.0, 12.0, 16.0])
    parser.add_argument("--shifts", type=float, nargs="+", default=[-60.0, -40.0, -20.0, 0.0, 20.0, 40.0])
    parser.add_argument("--delay", action="store_true", help="detection delay and cost against the probing period on a long straight")
    parser.add_argument("--steering", action="store_true", help="identify the steering feed-forward and stop")
    parser.add_argument("--video", action="store_true", help="run with an FMU that also writes the VS Visualizer scene (one per scenario and policy)")
    parser.add_argument("--tag", default="")
    parser.add_argument("--method", default="load", choices=["load", "track"], help="friction probe of the scenario runs: load-shift cycle, or limit tracking (probe_track)")
    args = parser.parse_args()
    if not pc.DST_FMU.exists():
        pc.build()
    cs = CarSimFmuPlant(pc.DST_FMU)
    out = REPO / "results" / f"probe_curve{args.tag}_{datetime.now():%Y%m%d_%H%M%S}"
    cal = pc.calibrate(cs, out)
    noise, track = pc.Noise(), Track()
    mass = float(cal.static.sum() / G)

    def pilot_of(track, policy):
        if args.method == "track":
            from risk_aware_active_suspension.review import probe_track as pt      # imports this module

            return pt.TrackPilot(track, cal, noise, args.seed, policy, args.period, mass, track_kw=pt.RATES["quick"])
        return Pilot(track, cal, noise, args.seed, policy, args.period, mass)

    if args.steering:
        steering_gain(cs, cal, track, noise)
        return
    rows = []
    mixed_track = Track(STRAIGHT["mixed"])
    if args.delay:
        # long straight, friction changes every 300 m in both directions; the curve is far behind the last change
        seq = [MU_DRY, MU_WET, MU_SNOW, MU_WET, MU_DRY, MU_SNOW, MU_DRY, MU_WET, MU_SNOW, MU_WET, MU_DRY]
        label = {MU_DRY: "Dry asphalt", MU_WET: "Wet asphalt", MU_SNOW: "Packed snow / ice"}
        long_track = Track(straight=300.0 * len(seq) + 600.0)
        for period in args.periods:
            for shift in args.shifts[:3]:
                zones = [(0.0 if i == 0 else 300.0 * i + 100.0 + shift, mu, label[mu]) for i, mu in enumerate(seq)]
                log, pilot = run(cs, zones, lambda: Pilot(long_track, cal, noise, args.seed, "probe", period, mass), long_track, noise, args.seed,
                                 cal.static, duration=220.0, stop_at=300.0 * len(seq) + 300.0)
                base = summarise(log, pilot, long_track, zones)
                dets = detection(pilot, zones, log)
                for d, (s0, _, _), prev in zip(dets, zones[1:], seq[:-1]):
                    rows.append({"period_s": period, "shift_m": shift, "from_mu": prev, "to_mu": d["mu"], "change_at_m": s0, "delay_s": d["delay_s"], "delay_m": d["delay_m"],
                                 "belief": d["belief"], "probe_time_share": base["probe_time_share"], "power_straight_kW": base["power_straight_kW"],
                                 "ax_rms_straight_g": base["ax_rms_straight_g"], "az_rms_straight_g": base["az_rms_straight_g"],
                                 "yaw_rate_max_straight_deg_s": base["yaw_rate_max_straight_deg_s"], "lane_offset_max_straight_m": base["lane_offset_max_straight_m"],
                                 "probe_cycles": base["probe_cycles"], "time_s": base["time_s"]})
                save_log(out / f"delay_T{period:g}_shift{shift:g}", log, pilot, zones, {"period": period, "shift": shift})
                dl = np.array([d["delay_s"] for d in dets])
                print(f"T {period:4.1f} s shift {shift:+4.0f} m: delay median {np.nanmedian(dl):.1f} s, max {np.nanmax(dl):.1f} s, missed {int(np.isnan(dl).sum())}/{len(dl)}; "
                      f"probing {100 * base['probe_time_share']:.0f} % of the time, {base['power_straight_kW']:.1f} kW, {base['probe_cycles']} cycles in {base['time_s']:.0f} s", flush=True)
    elif args.sweep:
        for period in args.periods:
            for shift in args.shifts:
                zones = [(0.0, MU_DRY, "Dry asphalt"), (200.0 + shift, MU_WET, "Wet asphalt"), (400.0 + shift, MU_SNOW, "Packed snow / ice")]
                log, pilot = run(cs, zones, lambda: Pilot(mixed_track, cal, noise, args.seed, "probe", period, mass), mixed_track, noise, args.seed, cal.static)
                row = {"period_s": period, "shift_m": shift, **summarise(log, pilot, mixed_track, zones)}
                for d in detection(pilot, zones, log):
                    key = "wet" if d["mu"] == MU_WET else "snow"
                    row[f"{key}_delay_s"], row[f"{key}_delay_m"] = d["delay_s"], d["delay_m"]
                rows.append(row)
                save_log(out / f"sweep_T{period:g}_shift{shift:g}", log, pilot, zones, {"period": period, "shift": shift})
                print(f"T {period:4.1f} s shift {shift:+4.0f} m: snow known after {row['snow_delay_m']:.0f} m, entry {row['entry_speed_kmh']:.0f} km/h (plan {row['entry_speed_planned_kmh']:.0f}), "
                      f"offset {row['max_lane_offset_m']:.2f} m, {row['outcome']}; probing {100 * row['probe_time_share']:.0f} % of the straight, {row['power_straight_kW']:.1f} kW", flush=True)
    else:
        for name in args.scenarios:
            zones = SCENARIOS[name]
            track = Track(STRAIGHT[name])
            for policy in args.policies:
                plant = cs
                if args.video:      # same model; the run parsfile additionally holds the 3D scene and writes the variables it shows
                    from risk_aware_active_suspension.review import build_probe_fmu

                    plant = CarSimFmuPlant(build_probe_fmu.build(zones, name=f"{name}_{policy}", track=track))
                log, pilot = run(plant, zones, lambda: pilot_of(track, policy), track, noise, args.seed, cal.static)
                row = {"scenario": name, "policy": policy, "period_s": args.period, **summarise(log, pilot, track, zones)}
                rows.append(row)
                save_log(out / f"{name}_{policy}", log, pilot, zones, {"scenario": name, "policy": policy, "period": args.period, "straight": STRAIGHT[name],
                                                                         "method": args.method})
                if args.video:
                    run_dir = build_probe_fmu.DATA / "Results" / build_probe_fmu.demo_run(f"{name}_{policy}")
                    for ext in ("vs", "vsb"):
                        shutil.copy2(run_dir / f"LastRun.{ext}", out / f"{name}_{policy}.{ext}")
                print(f"{name:6s} {policy:9s}: belief at entry {row['belief_at_entry']:.2f} (true {row['true_mu_at_entry']:.2f}), entry {row['entry_speed_kmh']:.0f} km/h, "
                      f"lane offset {row['max_lane_offset_m']:.2f} m, friction use {row['friction_use_curve_max']:.2f}, {row['outcome']}, {row['time_s']:.1f} s, "
                      f"{row['probe_cycles']} cycles, {row['power_straight_kW']:.1f} kW on the straight", flush=True)
                for r in pilot.results:
                    print(f"      t {r['t']:5.1f} s (s {r['s']:4.0f} m) level {r['level_N']:.0f} N: mu_hat {r['mu_hat']:.2f} {'ACCEPTED' if r['accepted'] else 'not accepted'} (bound >= {r['mu_lower_bound']:.2f}), true {mu_at(zones, r['s']):.2f}")
    with open(out / ("delay.csv" if args.delay else "sweep.csv" if args.sweep else "scenarios.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
