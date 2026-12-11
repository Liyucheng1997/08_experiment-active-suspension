"""Demonstration run of the closed-loop friction probe (revision, Dec 2026).

One continuous CarSim run at 80 km/h on a straight road whose friction changes twice
(dry -> wet -> icy). In each zone the vehicle starts a probe: equal and opposite
torques on the front and rear axle (no net force), then the diagonal load shift of
``probe_compare.LoadProbe``. The torque level climbs a ladder until the estimate is
accepted by the identification rule; otherwise a lower bound is reported.

The log is saved for ``probe_demo_video``.

Run (CarSim GUI must be open)::

    python -m risk_aware_active_suspension.review.probe_demo
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from risk_aware_active_suspension.plants.carsim_fmu import CarSimFmuPlant
from risk_aware_active_suspension.review import probe_compare as pc
from risk_aware_active_suspension.review.brake_bound import DT, REPO, flat_road

ZONES = [(0.0, 0.80, "Dry asphalt"), (250.0, 0.50, "Wet asphalt"), (480.0, 0.25, "Packed snow / ice")]   # start x [m], mu, label
WHEELBASE = 2.866
LEVELS = (900.0, 1600.0, 3000.0)     # axle force of the opposing torque pair, N
TORQUE_RATE = 3000.0                 # N/s
V_SET = 80.0                         # km/h, cruise control on the front axle
CRUISE_KP, CRUISE_KI = 150.0, 40.0    # N per km/h and N per km/h s; the cruise force is frozen while a probe runs
LK_Y, LK_PSI = 10.0, 10.0            # lane keeping: deg handwheel per m and per deg of heading


def mu_of(x: float) -> np.ndarray:
    def at(pos: float) -> float:
        mu = ZONES[0][1]
        for x0, m, _ in ZONES:
            if pos >= x0:
                mu = m
        return mu

    f, r = at(x), at(x - WHEELBASE)
    return np.array([f, f, r, r])


def estimate(slip: np.ndarray, fz: np.ndarray, fx: np.ndarray) -> dict:
    ok = (fx > 30.0) & (fz > 100.0)
    slip, fz, fx = slip[ok], fz[ok], fx[ok]
    mu_hat, c_hat, res = pc.fit_mu(slip, fz, fx)
    row = {"mu_hat": mu_hat, "c_hat": c_hat, "fit_res": res, "lin_res": pc.linear_rms(slip, fz, fx),
           "mu_lower_bound": float(np.max(fx / (fz + 150.0)))}
    row["identified"] = bool(pc.is_identified(row))
    return row


class ProbeSequence(pc._Base):
    """Probes at the trigger times; torque ladder until the estimate is accepted."""

    CODE = {"idle": 0, "torque": 1, "baseline": 2, "ramp": 3, "retreat": 4, "dwell": 5, "release": 6}

    def __init__(self, cal, noise, seed, triggers, levels=LEVELS, amp_max=4000.0, rate=5000.0, retreat=10000.0,
                 e_stop=2.0, excess_min=0.004, slip_stop=0.06, fz_floor=800.0):
        super().__init__("opposing", cal, noise, seed)
        self.triggers, self.levels = list(triggers), levels
        self.amp_max, self.rate, self.retreat = amp_max, rate, retreat
        self.e_stop, self.excess_min, self.slip_stop, self.fz_floor = e_stop, excess_min, slip_stop, fz_floor
        self.state, self.k, self.level, self.target = "idle", 0, 0.0, 0.0
        self.dir, self.amp, self.count, self.t_mark, self.t_idle = 1.0, 0.0, 0, 0.0, 0.0
        self.comp0 = np.full(4, 0.04)
        self.base_sum, self.base_n = np.zeros(4), 0
        self.samples: list[tuple] = []
        self.results: list[dict] = []
        self.events: list[tuple[float, str]] = []
        self.trace: list[tuple] = []
        self.lin = np.zeros(4)
        self.step_n = 0
        self.probe_id = 0
        self.steer, self.cruise_i, self.v_f, self.cruise = 0.0, 300.0, V_SET, 300.0    # about the road load at 80 km/h

    def step(self, t, meas):
        self._sense(t, meas)
        self.step_n += 1
        self.level += float(np.clip(self.target - self.level, -TORQUE_RATE * DT, TORQUE_RATE * DT))
        ratio = np.maximum(self.fx, 1.0) / np.maximum(self.fz, 1.0)
        self.lin = self.comp0 * ratio
        self.use = False
        collect = False
        if self.state == "idle":
            if self.triggers and t >= self.triggers[0]:
                self.triggers.pop(0)
                self.k, self.target, self.state, self.t_mark = 0, self.levels[0], "torque", 0.0
                self.probe_id += 1
                self.events.append((t, "probe"))
        elif self.state == "torque":
            if abs(self.level - self.target) < 1.0:
                self.t_mark = self.t_mark or t
                if t - self.t_mark >= 0.35:
                    self.state, self.t_mark = "baseline", t
                    self.base_sum, self.base_n, self.samples = np.zeros(4), 0, []
        elif self.state == "baseline":
            self.base_sum += self.slip / ratio
            self.base_n += 1
            collect = True
            if t - self.t_mark >= 0.4:
                self.comp0 = np.maximum(self.base_sum / self.base_n, 0.01)
                self.state, self.dir, self.t_mark, self.count = "ramp", 1.0, 0.0, 0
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
            self.amp = max(self.amp - self.retreat * DT, 0.0)
            if self.amp == 0.0:
                self.state, self.t_mark = "dwell", t
        elif self.state == "dwell":
            if t - self.t_mark > 0.25:
                if self.dir > 0:
                    self.dir, self.state, self.t_mark = -1.0, "ramp", 0.0
                else:
                    s = np.array(self.samples)
                    est = estimate(s[:, 0].ravel(), s[:, 1].ravel(), s[:, 2].ravel())
                    self._decide(est, t)
        elif self.state == "release":
            if self.level < 1.0:
                self.state, self.t_idle = "idle", t
        if self.state == "idle" and not self.triggers and self.results and self.finished_at is None and t - self.t_idle > 1.5:
            self.finished_at = t
        if collect and self.step_n % 10 == 0:
            self.samples.append((self.slip.copy(), self.fz.copy(), self.fx.copy()))
        self.use = collect
        self.phase_code = float(self.CODE[self.state])
        self.force = self.dir * self.amp * pc.WARP
        self.trace.append((t, self.level, self.CODE[self.state], self.k, *self.lin))
        # cruise control (front axle) and a slow lane-keeping driver
        self.v_f += pc._lp(2.0) * (meas["v_ref"] - self.v_f)
        if t > 1.0:
            if self.state == "idle":
                self.cruise_i = float(np.clip(self.cruise_i + CRUISE_KI * (V_SET - self.v_f) * DT, -600.0, 600.0))
                self.cruise = float(np.clip(CRUISE_KP * (V_SET - self.v_f) + self.cruise_i, -600.0, 600.0))
            self.steer = float(np.clip(-LK_Y * meas["lat"] - LK_PSI * meas["heading"], -20.0, 20.0))
        tq = self._torque(self.level)
        tq[:2] += self.cruise / 2.0 / self.n_per_nm
        return tq, self.force


def _decide(self, est: dict, t: float) -> None:
    """Accept, repeat, climb or give up after one double probe.

    A value is accepted if the single-probe rule of ``probe_compare`` holds, or if two
    consecutive probes agree within 10 % and the torque level stays below 70 % of the
    friction limit implied by the estimate. The next level never exceeds 60 % of that limit."""
    level = self.target
    fz_min = float(self.sens.cal.static.min())
    valid = est["mu_hat"] < 2.4 and est["mu_lower_bound"] / est["mu_hat"] >= RHO_VALID
    prev = self.results[-1] if self.results and self.results[-1]["probe"] == self.probe_id else None
    repeat = bool(valid and prev and prev["valid"] and abs(est["mu_hat"] - prev["mu_hat"]) <= 0.10 * est["mu_hat"]
                  and level / 2.0 / (est["mu_hat"] * fz_min) <= 0.70)
    est.update({"t": t, "level_N": level, "stage": self.k, "probe": self.probe_id, "valid": bool(valid),
                "accepted": bool(est["identified"] or repeat)})
    self.results.append(est)
    self.k += 1
    if est["accepted"] or self.k >= MAX_STAGES:
        self.target, self.state = 0.0, "release"
        return
    mu_ref = est["mu_hat"] if valid else est["mu_lower_bound"]
    cap = 2.0 * (0.60 if valid else 0.70) * mu_ref * fz_min
    higher = [lv for lv in self.levels if lv > level * 1.05]
    self.target = float(max(level, min(higher[0], cap))) if higher else level
    self.state, self.t_mark = "torque", 0.0


ProbeSequence._decide = _decide
RHO_VALID = 0.7
MAX_STAGES = 4


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--triggers", type=float, nargs="+", default=[2.0, 12.5, 22.8])
    parser.add_argument("--duration", type=float, default=45.0)
    parser.add_argument("--scene", action="store_true", help="run the demonstration with the FMU that also writes the VS Visualizer scene")
    args = parser.parse_args()
    if not pc.DST_FMU.exists():
        pc.build()
    cs = CarSimFmuPlant(pc.DST_FMU)
    out = REPO / "results" / f"probe_demo_{datetime.now():%Y%m%d_%H%M%S}"
    cal = pc.calibrate(cs, out)
    noise = pc.Noise()
    if args.scene:      # same model; the run parsfile additionally holds the 3D scene and writes the variables it shows
        from risk_aware_active_suspension.review import build_probe_fmu

        cs = CarSimFmuPlant(build_probe_fmu.build(ZONES))
    log, ctrl = pc.cosim(cs, mu_of, lambda: ProbeSequence(cal, noise, args.seed, args.triggers), flat_road(), noise, args.seed,
                         duration=args.duration, static=cal.static)
    if args.scene:
        run_dir = build_probe_fmu.DATA / "Results" / build_probe_fmu.DEMO_RUN
        for name in ("LastRun.vs", "LastRun.vsb"):
            shutil.copy2(run_dir / name, out / name)
    trace = np.array(ctrl.trace)[:len(log["t"])]
    np.savez_compressed(out / "demo_log.npz", **{k: v[::5] for k, v in log.items()}, level=trace[::5, 1], state=trace[::5, 2],
                        stage=trace[::5, 3], lin=trace[::5, 4:8])
    meta = {"zones": ZONES, "levels": LEVELS, "seed": args.seed, "triggers": args.triggers, "results": ctrl.results,
            "static_load_N": cal.static.tolist(), "speed_kmh": float(log["vx"].mean())}
    (out / "demo_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    lat = log["lat"]
    for r in ctrl.results:
        mu_true = mu_of(float(np.interp(r["t"], log["t"], log["x"])))[0]
        print(f"t {r['t']:5.1f} s  probe {r['probe']} level {r['level_N']:.0f} N  mu_hat {r['mu_hat']:.2f} ({'ACCEPTED' if r['accepted'] else 'not yet'}; single-probe rule {r['identified']}, bound >= {r['mu_lower_bound']:.2f})  true {mu_true:.2f}")
    print(f"duration {log['t'][-1]:.1f} s, distance {log['x'][-1]:.0f} m, speed {log['vx'].min():.1f}-{log['vx'].max():.1f} km/h, |ax| max {np.abs(log['ax'][1500:]).max() / 9.81:.3f} g, "
          f"yaw rate max {np.abs(log['r'][1500:]).max():.2f} deg/s, lateral offset max {np.abs(lat[1500:]).max():.2f} m, roll max {np.abs(log['roll'][1500:] - log['roll'][1500]).max():.2f} deg, handwheel max {np.abs(log['steer']).max():.1f} deg, "
          f"pitch max {np.abs(log['pitch'][1500:] - log['pitch'][1500]).max():.2f} deg")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
