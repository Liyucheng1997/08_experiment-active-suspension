"""Friction probe that holds a wheel at its friction limit while its load changes (Dec 2026).

The load-shift probe of ``probe_compare`` keeps the torque constant and lowers the wheel load until the wheel slips;
friction is then force / remaining load, which is sensitive to the error of that small load, and a torque level that
is too low for the road has to be raised and the probe repeated.

Here the order is reversed:

1. ``unload``   the diagonal load shift lowers the load of one rear wheel to the floor (no torque yet);
2. ``engage``   a slip controller brakes that wheel to a slip near the peak of the tire curve. It finds the torque by
                itself, whatever the friction is. The other rear wheel brakes equally (no yaw moment), the front
                wheels drive with the same force (no net force);
3. ``sweep``    the load is raised again while the controller holds the slip. The tire force follows friction x load,
                so friction is the SLOPE of force against load. A constant error of the load (static wheel load) or of
                the force does not change a slope;
4. ``release``  torque and load shift are withdrawn.

``Tracker`` is the probe itself; ``TrackProbe`` runs one probe on a straight road (plant, sensing chain and noise model
of ``probe_compare``); ``TrackPilot`` is the driver of ``probe_curve`` with this probe instead of the load-shift cycle.

Run (CarSim GUI must be open)::

    python -m risk_aware_active_suspension.review.probe_track
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

import numpy as np

from risk_aware_active_suspension.plants.carsim_fmu import CarSimFmuPlant
from risk_aware_active_suspension.review import probe_compare as pc
from risk_aware_active_suspension.review import probe_curve as cv
from risk_aware_active_suspension.review.brake_bound import DT, REPO, flat_road

# actuator rates: "same" = the ramp of the fast cycle of ``paper_experiments`` (6 kN/s); "quick" = unloading at the rate that
# cycle already uses to withdraw the load shift (12 kN/s), which is possible here because nothing is measured while unloading
RATES = {"same": {"rate": 6000.0, "sweep_rate": 4000.0}, "quick": {"rate": 12000.0, "sweep_rate": 6000.0}}
F_CTRL = 25.0            # Hz, low-pass of the signals the slip controller uses
F_FIT = 15.0             # Hz, forward-backward smoothing of the record before the fit
KP, KI = 14000.0, 1.4e5  # N per unit slip, N/s per unit slip at V_GAIN (wheel: 0.0029 slip/s per N there; loop at about 6 Hz)
V_GAIN = 80.0 / 3.6      # m/s; the wheel's slip rate per unit force falls with speed, the gains rise with it
K_PEAK = 0.12            # target slip = K_PEAK x running force / load (the tire's peak is at slip 0.14 x friction)


class Tracker:
    """One probe: unload, engage the slip control, sweep the load, release. ``sens`` is the ``probe_compare.Sensing`` of the
    controller that owns the tracker (it must have been updated before ``step``)."""

    def __init__(self, sens: pc.Sensing, fz_floor: float = 800.0, fz_top: float | None = None, force_cap: float = 1500.0, rate: float = 6000.0,
                 sweep_rate: float = 4000.0, retreat: float = 12000.0, amp_max: float = 4000.0, slip_min: float = 0.03, slip_max: float = 0.12,
                 trim: float = 0.0):
        self.sens = sens
        self.fz_floor, self.fz_top, self.force_cap = fz_floor, fz_floor + 1000.0 if fz_top is None else fz_top, force_cap
        self.rate, self.sweep_rate, self.retreat, self.amp_max = rate, sweep_rate, retreat, amp_max
        self.slip_min, self.slip_max, self.trim = slip_min, slip_max, trim      # trim: s at the start of the sweep left out of the fit
        self.state, self.dir, self.probe, self.amp, self.fp, self.use = "idle", 1.0, 2, 0.0, 0.0, False
        self.slip_c, self.fz_c, self.fx_c, self.omega_c, self.wdot_c = np.zeros(4), None, np.zeros(4), None, np.zeros(4)
        self.t_begin = self.t_end = float("nan")
        self._reset()

    def _reset(self) -> None:
        self.integ, self.mu_run, self.target, self.t_mark, self.n_ok, self.engaged, self.aborted = 0.0, 0.0, 0.0, 0.0, 0, False, False
        self.record: list[tuple] = []       # (slip, load, force from torque, wheel speed) of the probe wheel from "engage" on, unfiltered
        self.i_sweep = self.i_end = 0       # rows of the sweep in the record

    def start(self, t: float, direction: float) -> None:
        self._reset()
        self.dir = 1.0 if direction > 0 else -1.0
        self.probe = 2 if self.dir > 0 else 3              # the rear wheel that this load shift unloads
        self.state, self.t_begin = "unload", t

    def abort(self) -> None:
        if self.state not in ("idle", "release"):
            self.state, self.aborted = "release", True

    # --- slip control ------------------------------------------------------------------------------
    def _control(self, speed: float, feedforward: float = 0.0) -> None:
        w = self.probe
        # tire force = force of the motor torque minus what decelerates the wheel; without the second term a rising torque
        # would raise the running friction value, the slip target and hence the torque again
        tire = self.fx_c[w] - self.sens.cal.fx_j[w] * self.wdot_c[w]
        self.mu_run += pc._lp(10.0) * (max(tire, 0.0) / max(self.fz_c[w], 200.0) - self.mu_run)
        goal = float(np.clip(K_PEAK * self.mu_run, self.slip_min, self.slip_max))
        self.target += float(np.clip(goal - self.target, -1.0 * DT, 1.0 * DT))      # at most 0.1 of slip per 0.1 s
        gain = float(np.clip(speed / V_GAIN, 0.4, 2.0))
        err = self.target - self.slip_c[w]
        self.integ = float(np.clip(self.integ + gain * KI * err * DT + feedforward, 0.0, self.force_cap))
        self.fp = float(np.clip(self.integ + gain * KP * err, 0.0, self.force_cap))

    def step(self, t: float, tq_meas: np.ndarray, speed: float = V_GAIN) -> dict | None:
        """Advance by one sample. Returns the result in the sample in which a probe ends (None otherwise, and for an aborted probe)."""
        sens, cal = self.sens, self.sens.cal
        # braking force of the rear wheels from the motor torque and the rolling resistance; the wheel-inertia term is added
        # where the wheel speed has been smoothed (differentiating the raw wheel speed gives an error of several kN)
        raw_fx = -(cal.fx_a * sens.tq_gain * np.asarray(tq_meas) + cal.fx_b * sens.raw_fz)
        if self.fz_c is None:
            self.fz_c, self.omega_c = sens.raw_fz.copy(), sens.omega_raw.copy()
        a = pc._lp(F_CTRL)
        prev = self.omega_c.copy()
        self.omega_c += a * (sens.omega_raw - self.omega_c)
        self.wdot_c = (self.omega_c - prev) / DT * np.pi / 30.0
        self.slip_c += a * (sens.raw_slip - self.slip_c)
        self.fz_c += a * (sens.raw_fz - self.fz_c)
        self.fx_c += a * (raw_fx - self.fx_c)
        w = self.probe
        row = (float(sens.raw_slip[w]), float(sens.raw_fz[w]), float(raw_fx[w]), float(sens.omega_raw[w]))
        self.use = False
        result = None
        if self.state == "unload":
            self.amp = min(self.amp + self.rate * DT, self.amp_max)
            if self.fz_c[w] <= self.fz_floor or self.amp >= self.amp_max:
                self.state, self.t_mark = "engage", t
        elif self.state == "engage":
            self._control(speed)
            self.record.append(row)
            self.n_ok = self.n_ok + 1 if self.target >= self.slip_min and abs(self.slip_c[w] - self.target) < 0.3 * self.target else 0
            self.engaged = self.engaged or self.n_ok >= 20
            if self.n_ok >= 60 or t - self.t_mark > 0.30:
                self.state, self.i_sweep = "sweep", len(self.record)
        elif self.state == "sweep":
            self._control(speed, feedforward=self.mu_run * self.sweep_rate * DT)       # the force has to rise with the load
            self.amp = max(self.amp - self.sweep_rate * DT, 0.0)
            self.record.append(row)
            self.use = True
            if self.fz_c[w] >= self.fz_top or self.integ >= 0.97 * self.force_cap or self.amp == 0.0:
                self.state, self.i_end = "release", len(self.record)
        elif self.state == "release":
            if not self.aborted and len(self.record) < self.i_end + 40:       # a few more rows, so that the smoothing has data beyond the sweep
                self.record.append(row)
            self.fp = max(self.fp - 20000.0 * DT, 0.0)
            self.integ = 0.0
            self.amp = max(self.amp - self.retreat * DT, 0.0)
            if self.fp == 0.0 and self.amp == 0.0:
                self.state, self.t_end = "idle", t
                result = None if self.aborted or self.i_end - self.i_sweep < 30 else self._fit()
        return result

    # --- estimate ----------------------------------------------------------------------------------
    def _fit(self) -> dict:
        slip, fz, fx, omega = (np.array([r[i] for r in self.record]) for i in range(4))
        a = pc._lp(F_FIT)
        for arr in (slip, fz, fx, omega):
            for i in range(1, len(arr)):
                arr[i] = arr[i - 1] + a * (arr[i] - arr[i - 1])
            for i in range(len(arr) - 2, -1, -1):
                arr[i] = arr[i + 1] + a * (arr[i] - arr[i + 1])
        fx = fx - self.sens.cal.fx_j[self.probe] * np.gradient(omega, DT) * np.pi / 30.0       # wheel inertia (wheel speed in rpm)
        hold = slice(max(self.i_sweep - 30, 0), self.i_sweep)          # slip held at the lowest load, just before the sweep
        floor = float(np.mean(fx[hold] / fz[hold])) if self.i_sweep > 0 else float("nan")
        slip, fz, fx = (arr[self.i_sweep + int(round(self.trim / DT)):self.i_end] for arr in (slip, fz, fx))
        slope, cut = np.polyfit(fz, fx, 1)
        rms = float(np.sqrt(np.mean((fx - (slope * fz + cut)) ** 2)))
        offset = float(cut / slope) if slope > 0.02 else float("nan")
        span = float(fz.max() - fz.min())
        # the estimate is used only if the slip was held, the sweep covered enough load, and force against load is a straight
        # line through a plausible load offset (a friction change during the sweep bends it)
        quality = bool(self.engaged and span >= 300.0 and 0.05 <= slope <= 1.4 and rms <= max(50.0, 0.06 * float(fx.max())) and abs(offset) <= 500.0)
        return {"mu_slope": float(slope), "load_offset_N": offset, "mu_ratio_floor": floor, "mu_ratio_sweep": float(np.mean(fx / fz)),
                "mu_lower_bound": float(np.max(fx / (fz + 150.0))), "fit_rms_N": rms, "load_span_N": span, "force_max_N": float(fx.max()),
                "slip_mean": float(slip.mean()), "sweep_s": len(fx) * DT, "engaged": bool(self.engaged), "quality": quality,
                "duration_s": float(self.t_end - self.t_begin)}


class TrackProbe(pc._Base):
    """One probe on a straight road, without a driver (``probe_compare.cosim``)."""

    CODE = {"idle": 0, "unload": 1, "engage": 2, "sweep": 3, "release": 4}

    def __init__(self, cal, noise, seed, direction: float = 1.0, t_start: float = pc.T_TORQUE, **kw):
        super().__init__("opposing", cal, noise, seed)
        self.tracker = Tracker(self.sens, **kw)
        self.direction, self.t_start, self.started = direction, t_start, False
        self.result: dict = {}

    @property
    def probe(self) -> int:
        return self.tracker.probe

    def step(self, t, meas):
        self._sense(t, meas)
        tr = self.tracker
        if not self.started and t >= self.t_start:
            tr.start(t, self.direction)
            self.started = True
        res = tr.step(t, meas["tq"])
        if self.started and tr.state == "idle" and self.finished_at is None:
            self.finished_at, self.result = t, res or {}
        self.use = tr.use
        self.phase_code = float(self.CODE[tr.state])
        self.force = tr.dir * tr.amp * pc.WARP
        return np.array([tr.fp, tr.fp, -tr.fp, -tr.fp]) / self.n_per_nm, self.force


class TrackPilot(cv.Pilot):
    """Driver and speed planner of ``probe_curve.Pilot``; the friction probe is a ``Tracker`` (one rear wheel per probe,
    the two rear wheels in turn). Every probe that passes its quality check sets the planner's friction value."""

    CODE = {"idle": 0, "unload": 1, "engage": 2, "sweep": 3, "release": 6}
    cycle_guess = 1.5        # s reserved for one probe before braking for a curve must start

    def __init__(self, *args, track_kw: dict | None = None, **kw):
        super().__init__(*args, **kw)
        self.tracker = Tracker(self.sens, fz_floor=self.fz_floor, **(track_kw or {}))
        self._tq_meas = np.zeros(4)

    def step(self, t, meas):
        self._tq_meas = meas["tq"]
        return super().step(t, meas)

    def _probe(self, t: float, s: float, v: float) -> None:
        tr = self.tracker
        if tr.state not in ("idle", "release") and self.braking:
            tr.abort()
            self.events.append({"t": t, "what": "cycle aborted: braking for the curve"})
        if tr.state == "idle" and self._may_probe(t, s, v):
            self.probe_id += 1
            self.t_cycle, self.t_next = t, t + self.period
            self.dir0 = -self.dir0
            tr.start(t, self.dir0)
            self.events.append({"t": t, "what": "cycle start"})
        res = tr.step(t, self._tq_meas, v)
        if res is not None:
            self._decide_track(res, t, s)
        self.level = 2.0 * tr.fp          # the base class turns the level into opposing axle torques
        self.amp, self.dir, self.state, self.use = tr.amp, tr.dir, tr.state, tr.use
        self.phase_code = float(self.CODE[tr.state])
        self.force = tr.dir * tr.amp * pc.WARP

    def _decide_track(self, res: dict, t: float, s: float) -> None:
        ok = bool(res["quality"])
        est = {**res, "mu_hat": float(np.clip(res["mu_slope"], 0.05, 1.2)), "identified": ok, "t": t, "s": s, "t_start": self.t_cycle,
               "level_N": 2.0 * res["force_max_N"], "stage": 0, "probe": self.probe_id, "valid": ok, "accepted": ok}
        self.results.append(est)
        if ok:
            self.belief = est["mu_hat"]
        elif res["engaged"] and 0.05 <= res["mu_ratio_sweep"] < self.belief:
            # a probe that fails the check may still lower the planner's value (the safe direction): force / load of the sweep
            self.belief = float(res["mu_ratio_sweep"])
            self.events.append({"t": t, "what": "estimate not accepted, belief lowered", "mu_now_at_most": self.belief})


def probe_once(cs, cal, mu: float, noise: pc.Noise, seed: int, **kw) -> tuple[dict, dict, TrackProbe]:
    log, ctrl = pc.cosim(cs, mu, lambda: TrackProbe(cal, noise, seed, direction=1.0 if seed % 2 == 0 else -1.0, **kw), flat_road(), noise, seed,
                         duration=4.0, static=cal.static)
    tr = ctrl.tracker
    w, m = ctrl.probe, log["use"] > 0.5
    win = (log["t"] >= tr.t_begin) & (log["t"] <= tr.t_end)
    psi0 = np.deg2rad(log["yaw"][win][0])
    lat = -(log["xo"][win] - log["xo"][win][0]) * np.sin(psi0) + (log["yo"][win] - log["yo"][win][0]) * np.cos(psi0)
    row = {"mu": mu, "seed": seed, **ctrl.result,
           "true_slip_mean": float(np.abs(log["kappa"][m, w]).mean()) if m.any() else float("nan"),
           "true_slip_max": float(np.abs(log["kappa"][win][:, w]).max()),
           "true_ratio_sweep": float(np.mean(np.abs(log["fx"][m, w]) / log["fz"][m, w])) if m.any() else float("nan"),
           "true_load_min_N": float(log["fz"][win][:, w].min()), "axle_force_max_N": float(np.abs(log["fx"][win][:, 2:]).sum(axis=1).max()),
           "ax_peak_m_s2": float(np.abs(log["ax"][win]).max()), "yaw_rate_peak_deg_s": float(np.abs(log["r"][win] - log["r"][win][0]).max()),
           "lat_dev_m": float(np.abs(lat).max()), "dv_kmh": float(log["vx"][win][-1] - log["vx"][win][0]),
           "static_load_error": float(ctrl.sens.static_gain - 1.0), "actuator_gain_error": float(ctrl.sens.act_gain - 1.0),
           "torque_gain_error": float(ctrl.sens.tq_gain - 1.0)}
    return row, log, ctrl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mus", type=float, nargs="+", default=[0.2, 0.3, 0.5, 0.8, 1.0])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    cs = CarSimFmuPlant(pc.DST_FMU)
    out = REPO / "results" / f"probe_track{args.tag}_{datetime.now():%Y%m%d_%H%M%S}"
    cal = pc.calibrate(cs, out)
    base = pc.Noise()
    exact = pc.Noise(torque_gain=0.0, actuator_gain=0.0, radius_coef=0.0, static_load=0.0)
    rows = []
    for rates, case, noise in [(r, c, n) for r in RATES for c, n in (("no gain errors", exact), ("assumed errors", base))]:
        for mu in args.mus:
            for seed in range(args.seeds):
                row, log, _ = probe_once(cs, cal, mu, noise, seed, **RATES[rates])
                rows.append({"rates": rates, "case": case, **row})
                if seed == 0:
                    np.savez_compressed(out / f"log_{rates}_{case.replace(' ', '_')}_mu{mu:.1f}.npz", **{k: v for k, v in log.items()})
            g = [r for r in rows if r["rates"] == rates and r["case"] == case and r["mu"] == mu]
            e_s, e_r = (np.array([r[k] for r in g]) / mu - 1.0 for k in ("mu_slope", "mu_ratio_floor"))
            print(f"{rates:5s} {case:15s} mu {mu:.1f}: slope {100 * e_s.mean():+5.1f} ± {100 * e_s.std():4.1f} %, force / load at the floor {100 * e_r.mean():+5.1f} ± {100 * e_r.std():4.1f} %, "
                  f"{np.mean([r['duration_s'] for r in g]):.2f} s, true slip {100 * np.mean([r['true_slip_mean'] for r in g]):.1f} %, "
                  f"axle force {np.mean([r['axle_force_max_N'] for r in g]):.0f} N, {sum(r['quality'] for r in g)}/{len(g)} pass the check", flush=True)
            with open(out / "probes.csv", "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                writer.writeheader()
                writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
