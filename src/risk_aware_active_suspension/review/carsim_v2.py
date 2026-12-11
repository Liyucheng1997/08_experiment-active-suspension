"""Redesigned CarSim validation (revision, Nov 2026).

Fixes the three defects of the submitted CarSim study (docs/review, YL checks):

1. The maneuver is actually driven: closed-loop PI driver on the measured lateral
   acceleration (steering-wheel angle) and longitudinal acceleration (brake
   pressure), with feedforward gains calibrated on this CarSim vehicle. The
   submitted runs used an open-loop map and reached only ~1 m/s^2.
2. Utilization is measured with CarSim's own tire forces:
   rho_ij = sqrt(Fx^2 + Fy^2) / (mu Fz). The submitted runs divided a synthetic
   demand by CarSim's Fz.
3. The controller only uses what a vehicle has: measured accelerations (IMU), the
   CarSim-derived 14-state vector, road/maneuver preview, and a load estimate
   (true Fz, quasi-static eqs. 8-10, or the retuned STO in residual form). The
   risk signal uses the force-balance demand from the measured acceleration.

All controllers share the same driver, the same 4 kN actuator box and the same
8 kN/s slew limit (actuator realism, R3.9). Co-simulation runs at 1 ms (plant,
observer, driver); the MPC updates every 5 ms.

Run (CarSim GUI must be open, it provides the license)::

    python -m risk_aware_active_suspension.review.carsim_v2 --calibrate
    python -m risk_aware_active_suspension.review.carsim_v2
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from risk_aware_active_suspension.controllers.risk_qp import RiskQPParams
from risk_aware_active_suspension.controllers.risk_weights import RiskWeightParams
from risk_aware_active_suspension.plants.carsim_fmu import CarSimFmuPlant
from risk_aware_active_suspension.plants.full_car import FullCar
from risk_aware_active_suspension.review.novelty_feasibility import (
    ESTIMATORS,
    REPO,
    RHO_SAFE,
    ControllerSpec,
    ResidualObserver,
    RoadHoldingMPC,
    Scenario,
    build_inputs,
    tire_demand,
)
from risk_aware_active_suspension.scenarios.carsim_passthrough import DEFAULT_FMU_PATH
from risk_aware_active_suspension.scenarios.carsim_risk_mpc_validation import (
    OUTPUTS,
    _corner_output,
    _state_from_carsim,
)
from risk_aware_active_suspension.scenarios.risk_mpc_residual_prediction import _full_car_corner_phi_known
from risk_aware_active_suspension.utils.config import from_yaml, lqr_from_yaml

G = 9.81
DT = 0.001          # co-simulation step
TS = 0.005          # MPC period
SPEED_KMH = 80.0
F_MAX = 4000.0
SLEW = 8000.0        # N/s, all controllers
FMU_FORCE_SIGN = -1.0
T_METRIC = 1.0       # metrics from here on (CarSim settling)
VU_NOISE = 0.005     # m/s on the unsprung-velocity channel used by observers

# Driver (calibrated on this vehicle, Nov 2026): +40 deg handwheel -> ~5 m/s^2; 2 MPa -> -2.54 m/s^2.
# Steering tracks the yaw rate r_ref = a_y,ref / v_x (yaw damping), with a_y feedforward.
STEER_FF = 8.0       # deg per m/s^2
STEER_KP, STEER_KI = 60.0, 150.0  # deg per rad/s, deg per rad
OUT = OUTPUTS + ("AVz",)
BRAKE_FF = 1.0 / 1.27  # MPa per m/s^2
BRAKE_KP, BRAKE_KI = 0.25, 2.0
ACC_FILTER_TAU = 0.02
VEL_FILTER_TAU = 0.003  # derivative filter for velocity states (wheel hop ~11 Hz stays unattenuated)

# Average (quasi-static) utilization |a|/(mu g) about 0.45-0.66: the passive CarSim car must stay controllable
# (no ESC in this model); CarSim's brake bias and handling balance put the critical wheel higher, and road
# load dips push it past rho_safe.
SCENARIOS: tuple[Scenario, ...] = (
    Scenario("C1_mixed_mu0.7", 8.0, 0.7, "ramp", -2.0, 4.0, 3.0, 7.5, bump_wheel=1, bump_height=0.015,
             bump_start=5.5, comfort_window=(1.0, 3.0)),
    Scenario("C2_mixed_mu1.0", 8.0, 1.0, "ramp", -2.0, 4.0, 3.0, 7.5, bump_wheel=1, bump_height=0.015,
             bump_start=5.5, risk_level="low", comfort_window=(1.0, 3.0)),
    Scenario("C3_dlc_mu0.7", 6.0, 0.7, "double_lane_change", 0.0, 4.5, 1.0, 5.0),
    Scenario("C4_brake_mu0.7", 5.0, 0.7, "ramp", -4.5, 0.0, 1.5, 4.5),
    Scenario("C5_corner_bump_flat_mu0.7", 4.5, 0.7, "ramp", 0.0, 4.0, 0.6, 4.5, road_class=None,
             bump_wheel=1, bump_height=0.02, bump_start=3.0),
)

CONTROLLERS: tuple[ControllerSpec, ...] = (
    ControllerSpec("Passive", "passive"),
    ControllerSpec("Comfort-MPC", "comfort"),
    ControllerSpec("RoadHold w=3e-3", "road_holding", 3e-3),
    ControllerSpec("Accel-RH w=6e-3", "accel_rh", 6e-3),
    ControllerSpec("Risk-RH w=3e-3 [true Fz]", "risk_rh", 3e-3, "oracle"),
    ControllerSpec("Risk-RH w=3e-3 [STO]", "risk_rh", 3e-3, "sto_tuned"),
    ControllerSpec("Risk-RH w=3e-3 [QS]", "risk_rh", 3e-3, "quasi_static"),
)


def _make_controller(spec: ControllerSpec, vehicle, lqr):
    if spec.family == "passive":
        return None
    # Slew limit is applied outside the QP (actuator saturation). With hard rate rows and a 50 ms horizon the
    # MPC is not closed-loop stable (analytical steady turn: roll 8.1 deg vs 1.54 deg), see R3.5.
    qp = RiskQPParams(rho_safe=RHO_SAFE, enforce_rate=False, df_max=SLEW, r_du_factor=1.0e-5,
                      osqp_eps_abs=1.0e-5, osqp_eps_rel=1.0e-5, osqp_max_iter=100000)
    risk = RiskWeightParams(rho_th=0.75, k_rho=25.0, kappa_rho=0.0, q_c_min=1.0, q_c_max=1.0, q_p_min=0.0, q_p_max=0.0)
    w = spec.weight if spec.family in ("road_holding", "accel_rh", "risk_rh") else 0.0
    schedule = {"risk_rh": "rho", "accel_rh": "accel"}.get(spec.family, "none")
    return RoadHoldingMPC(vehicle, lqr, risk, qp, horizon=10, warm_start=False, reuse_solver=True, w_rh=w, schedule=schedule)


def _inputs(cs: CarSimFmuPlant, steer: float, force: np.ndarray, brake: float, road: np.ndarray, mu: float) -> dict[str, float]:
    sm = cs.signal_map
    v = {name: 0.0 for name in sm.input_names}
    v[sm.speed] = SPEED_KMH
    v[sm.steer] = float(steer)
    for names, data in ((sm.active_force, force), (sm.brake_pressure, np.full(4, brake)), (sm.road_height, road)):
        for name, value in zip(names, np.asarray(data, dtype=float)):
            v[name] = float(value)
    for names in (sm.mu_x, sm.mu_y):
        for name in names:
            v[name] = float(mu)
    return v


# Control-oriented model of the CarSim vehicle, identified from passive CarSim runs (Nov 2026):
# static loads 4704/3129 N -> m = 1597 kg, front share 0.601; lateral transfer at a_y = 4.3 -> h = 0.50 m;
# body rise under +1.5 kN per corner -> heave stiffness ~2x the analytical default; inertias scaled with mass.
# Remaining known gaps: CarSim splits lateral transfer 50/50 front/rear (model: 60/40); braking transfer
# implies h = 0.43 m with L = 2.6 m.
IDENTIFIED = {"m": 1597.0, "l_f": 1.037, "l_r": 1.563, "h_g": 0.50, "k_s": 60000.0, "c_s": 2830.0, "I_x": 640.0, "I_y": 2560.0,
              "k_t": 268000.0}  # +10 mm road step -> +2.68 kN
MODEL = "identified"
DEBUG: dict[str, bool] = {}


def _vehicle_model():
    vehicle = from_yaml(REPO / "configs/vehicle_default.yaml")
    return dataclasses.replace(vehicle, **IDENTIFIED) if MODEL == "identified" else vehicle


def run_one(cs: CarSimFmuPlant, sc: Scenario, spec: ControllerSpec, seed: int = 1) -> dict[str, np.ndarray]:
    vehicle = _vehicle_model()
    lqr = dataclasses.replace(lqr_from_yaml(REPO / "configs/controller_default.yaml"), f_max=F_MAX)
    plant = FullCar(vehicle)
    inp = build_inputs(plant, sc)
    t, roads, ax_ref, ay_ref = inp["t"], inp["roads"], inp["a_x"], inp["a_y"]
    n = len(t)
    steps = int(round(TS / DT))
    static = plant.static_loads()
    controller = _make_controller(spec, vehicle, lqr)
    estimator = ResidualObserver(*ESTIMATORS[spec.fz_source], vehicle.m_u) if spec.fz_source in ESTIMATORS else None
    rng = np.random.default_rng(seed)

    log = {k: np.zeros((n, 4)) for k in ("fz", "fx", "fy", "fz_est", "force", "rho")}
    log.update({k: np.zeros(n) for k in ("ax", "ay", "ax_ref", "ay_ref", "az", "steer", "brake", "vx", "sigma", "roll", "pitch")})
    log["state"] = np.zeros((n, 14))
    force = np.zeros(4)
    force_prev = np.zeros(4)
    ax_f = ay_f = 0.0
    i_steer = i_brake = 0.0
    baseline = None
    prev_pos = None
    vel = np.zeros(7)
    init = _inputs(cs, 0.0, np.zeros(4), 0.0, roads[0], sc.mu)
    with cs.session(start_time=0.0, stop_time=float(t[-1]) + DT, initial_inputs=init) as sess:
        for k in range(n):
            out = sess.get_reals(OUT)
            if baseline is None and out["Vx"] > 1.0:
                baseline = dict(out)
            state = _state_from_carsim(cs, out, baseline)
            # CarSim pitch is positive nose-down (braking gives +0.9 deg); the model's theta is positive
            # nose-up (eq. 3). The legacy mapping copied it unchanged, so the MPC pushed pitch the wrong way.
            state[4] = -state[4]
            # Velocity states from filtered derivatives of the position/angle channels. The legacy mapping used
            # Vz_WC_* for the unsprung velocity, which is not the derivative of the wheel-centre height
            # (correlation 0.06), and Vz_SM/3.6 overestimated the heave rate by about 34 %.
            pos = state[[0, 2, 4, 6, 8, 10, 12]]
            if prev_pos is None:
                vel = np.zeros(7)
            else:
                vel += (DT / VEL_FILTER_TAU) * ((pos - prev_pos) / DT - vel)
            prev_pos = pos.copy()
            state[[1, 3, 5, 7, 9, 11, 13]] = vel if baseline is not None else 0.0
            fz = _corner_output(cs, out, cs.signal_map.fz)
            fx = _corner_output(cs, out, cs.signal_map.fx)
            fy = _corner_output(cs, out, cs.signal_map.fy)
            ax_m, ay_m = out["Ax"] * G, out["Ay"] * G
            ax_f += DT / ACC_FILTER_TAU * (ax_m - ax_f)
            ay_f += DT / ACC_FILTER_TAU * (ay_m - ay_f)

            # Load estimate available to the controller
            fz_qs_meas = plant.normal_loads_quasi_static(ax_f, ay_f)
            if spec.fz_source == "oracle":
                fz_est = fz
            elif spec.fz_source == "quasi_static":
                fz_est = fz_qs_meas
            elif estimator is not None:
                v_meas = state[[7, 9, 11, 13]] + rng.normal(scale=VU_NOISE, size=4)
                phi = np.array([_full_car_corner_phi_known(plant, state, force, c) for c in range(4)])
                fz_est = estimator.step(v_meas, phi, fz_qs_meas, static)
            else:
                fz_est = fz_qs_meas

            # Controller (every TS, after settling)
            if controller is not None and k % steps == 0 and t[k] >= 0.3 and baseline is not None:
                idx = np.minimum(k + steps * np.arange(controller.horizon), n - 1)
                a_mag = float(np.hypot(ax_f, ay_f))
                demand_hat = tire_demand(fz_qs_meas, a_mag)
                rho_hat = demand_hat / (sc.mu * np.maximum(fz_est, 1.0))
                cmd = controller.compute(
                    state,
                    rho_ij=rho_hat,
                    f_z_hat=np.tile(fz_est, (controller.horizon, 1)),
                    f_c=np.tile(demand_hat, (controller.horizon, 1)),
                    mu=sc.mu,
                    road_horizon=roads[idx] * (0.0 if DEBUG.get("no_road_preview") else 1.0),
                    body_acc_horizon=np.column_stack([ax_ref[idx], ay_ref[idx]]) * (0.0 if DEBUG.get("no_acc_preview") else 1.0),
                    fz_ref_horizon=inp["fz_qs"][idx],
                )
                force = np.clip(cmd, force_prev - SLEW * TS, force_prev + SLEW * TS)
                force_prev = force.copy()

            # Driver: PI on measured accelerations with calibrated feedforward
            v_mps = max(out["Vx"] / 3.6, 5.0)
            e_r = ay_ref[k] / v_mps - np.deg2rad(out["AVz"])
            i_steer = np.clip(i_steer + DT * e_r, -0.5, 0.5)
            steer = float(np.clip(STEER_FF * ay_ref[k] + STEER_KP * e_r + STEER_KI * i_steer, -180.0, 180.0))
            e_x = ax_f - ax_ref[k]  # > 0: not braking hard enough
            if ax_ref[k] < -0.05:
                i_brake = np.clip(i_brake + DT * e_x, -2.0, 4.0)
                brake = float(np.clip(-ax_ref[k] * BRAKE_FF + BRAKE_KP * e_x + BRAKE_KI * i_brake, 0.0, 15.0))
            else:
                i_brake, brake = 0.0, 0.0

            sess.set_reals(_inputs(cs, steer, FMU_FORCE_SIGN * force, brake, roads[k], sc.mu))
            sess.do_step(float(t[k]), DT)

            log["fz"][k], log["fx"][k], log["fy"][k], log["fz_est"][k], log["force"][k] = fz, fx, fy, fz_est, force
            log["rho"][k] = np.hypot(fx, fy) / (sc.mu * np.maximum(fz, 1.0))
            log["ax"][k], log["ay"][k], log["ax_ref"][k], log["ay_ref"][k] = ax_m, ay_m, ax_ref[k], ay_ref[k]
            log["az"][k], log["steer"][k], log["brake"][k], log["vx"][k] = out["Az_SM"] * G, steer, brake, out["Vx"]
            log["roll"][k], log["pitch"][k] = out["Roll"], out["Pitch"]
            log["state"][k] = state
            log["sigma"][k] = controller.sigma_log[-1] if controller is not None and controller.sigma_log else 0.0
    log["t"] = t
    return log


def metrics(sc: Scenario, run: dict[str, np.ndarray]) -> dict[str, float]:
    t = run["t"]
    w = t >= T_METRIC
    r = run["rho"][w].max(axis=1)
    m = {
        "peak_rho": float(r.max()),
        "p95_rho": float(np.percentile(r, 95)),
        "exceed_safe_ms": float(np.sum(r > RHO_SAFE) * DT * 1e3),
        "exceed_1_ms": float(np.sum(r > 1.0) * DT * 1e3),
        "heave_rms": float(np.sqrt(np.mean(run["az"][w] ** 2))),
        "min_fz": float(run["fz"][w].min()),
        "force_rms": float(np.sqrt(np.mean(run["force"][w] ** 2))),
        "ax_track_rmse": float(np.sqrt(np.mean((run["ax"][w] - run["ax_ref"][w]) ** 2))),
        "ay_track_rmse": float(np.sqrt(np.mean((run["ay"][w] - run["ay_ref"][w]) ** 2))),
        "max_abs_ay": float(np.max(np.abs(run["ay"][w]))),
        "min_ax": float(np.min(run["ax"][w])),
        "fz_est_rmse": float(np.sqrt(np.mean((run["fz_est"][w] - run["fz"][w]) ** 2))),
        "mean_sigma": float(np.mean(run["sigma"][w])),
    }
    if sc.comfort_window is not None:
        cw = (t >= sc.comfort_window[0]) & (t < sc.comfort_window[1])
        m["heave_rms_lowrisk"] = float(np.sqrt(np.mean(run["az"][cw] ** 2)))
    return m


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", action="store_true", help="passive runs only, report maneuver tracking")
    parser.add_argument("--scenarios", default="")
    parser.add_argument("--only", default="")
    parser.add_argument("--model", default="identified", choices=["identified", "nominal"], help="controller/observer model")
    args = parser.parse_args()
    global MODEL
    MODEL = args.model
    import os
    for flag in os.environ.get("CARSIM_DEBUG", "").split(","):
        if flag:
            DEBUG[flag] = True
    cs = CarSimFmuPlant(DEFAULT_FMU_PATH)
    scs = [s for s in SCENARIOS if args.scenarios in s.name]
    ctrls = [c for c in CONTROLLERS if (c.family == "passive" if args.calibrate else args.only in c.label)]
    out = REPO / "results" / f"carsim_v2_{'calib' if args.calibrate else 'main'}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    rows, raw = [], {}
    for sc in scs:
        for spec in ctrls:
            t0 = time.perf_counter()
            run = run_one(cs, sc, spec)
            m = metrics(sc, run)
            rows.append({"scenario": sc.name, "mu": sc.mu, "controller": spec.label, **m})
            for key, val in run.items():
                raw[f"{sc.name}|{spec.label}|{key}"] = val
            low = f" heave_low={m['heave_rms_lowrisk']:.3f}" if "heave_rms_lowrisk" in m else ""
            print(f"{sc.name:26s} {spec.label:26s} peak={m['peak_rho']:.3f} p95={m['p95_rho']:.3f} >safe={m['exceed_safe_ms']:5.0f}ms "
                  f">1={m['exceed_1_ms']:4.0f}ms heave={m['heave_rms']:.3f}{low} minFz={m['min_fz']:5.0f} "
                  f"|ay|max={m['max_abs_ay']:.2f} ax_min={m['min_ax']:.2f} track(x,y)={m['ax_track_rmse']:.2f},{m['ay_track_rmse']:.2f} "
                  f"Fz_rmse={m['fz_est_rmse']:.0f} ({time.perf_counter() - t0:.0f}s)", flush=True)
            with (out / "runs.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                writer.writeheader()
                writer.writerows(rows)
    np.savez_compressed(out / "raw.npz", **{k.replace("|", "__"): v for k, v in raw.items()})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
