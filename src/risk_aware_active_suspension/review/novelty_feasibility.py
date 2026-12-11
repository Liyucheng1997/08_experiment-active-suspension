"""Quick feasibility test of the repositioned core claim (revision, Nov 2026).

Claim under test: scheduling the suspension's tire-load protection by the
estimated friction utilization gives a better overall safety-comfort trade-off
than (i) comfort-only control, (ii) always-on road holding and (iii) the same
protection scheduled by the acceleration level, with identical plant, horizon,
preview and actuator envelope.

Deliberate simplifications (fast check, not the paper pipeline):

* Force-consistent tire demand: sum F_x = m a_x, sum F_y = m a_y, split among
  wheels in proportion to the quasi-static loads of eqs. (8)-(10). Fast road
  load changes do not redistribute the demand (default) or do so through a
  first-order tire relaxation lag (``--relax-tau``).
* The scheduling load estimate comes from the true F_z (oracle), the
  quasi-static formula (no observer) or the STO; the MPC prediction itself uses
  the measured state only (no residual double counting, check C10).

Run::

    python -m risk_aware_active_suspension.review.novelty_feasibility --jobs 12
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from risk_aware_active_suspension.controllers.risk_mpc import FullCarRiskMPC
from risk_aware_active_suspension.controllers.risk_qp import RiskQPParams
from risk_aware_active_suspension.controllers.risk_weights import RiskWeightParams, sigma_rho
from risk_aware_active_suspension.inputs.road import iso8608, rounded_bump
from risk_aware_active_suspension.observers.sto import STO
from risk_aware_active_suspension.plants.full_car import FullCar
from risk_aware_active_suspension.scenarios.risk_mpc_residual_prediction import _full_car_corner_phi_known
from risk_aware_active_suspension.utils.config import ObserverParams, from_yaml, lqr_from_yaml

REPO = Path(__file__).resolve().parents[3]
GRAVITY = 9.81
DT = 0.001
V_X = 80.0 / 3.6
RHO_SAFE = 0.85
MU_DESIGN = 0.75  # friction the acceleration scheduler is tuned for


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scenario:
    name: str
    duration: float
    mu: float
    profile: str  # "none" | "ramp" | "lane_change" | "double_lane_change"
    a_x_peak: float = 0.0
    a_y_peak: float = 0.0
    turn_on: float = 1.0
    turn_off: float = 4.0
    road_class: str | None = "C"
    road_scale: float = 0.1
    seeds: tuple[int, int] = (11, 17)
    bump_wheel: int | None = None
    bump_height: float = 0.0
    bump_start: float = 0.0
    bump_duration: float = 0.03
    risk_level: str = "high"  # nominal label, for reading the tables only
    comfort_window: tuple[float, float] | None = None  # extra low-risk comfort metric


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("P1_straight_C_mu0.9", 5.0, 0.9, "none", risk_level="low"),
    Scenario("P2_mixed_mu0.75", 8.0, 0.75, "ramp", -3.0, 4.5, 3.0, 7.5, bump_wheel=1, bump_height=0.015,
             bump_start=5.5, comfort_window=(0.5, 3.0)),
    Scenario("P3_mixed_mu1.0", 8.0, 1.0, "ramp", -3.0, 4.5, 3.0, 7.5, bump_wheel=1, bump_height=0.015,
             bump_start=5.5, risk_level="low", comfort_window=(0.5, 3.0)),
    Scenario("P4_mixed_mu0.75_seedB", 8.0, 0.75, "ramp", -3.0, 4.5, 3.0, 7.5, seeds=(23, 29), bump_wheel=1,
             bump_height=0.015, bump_start=5.5, comfort_window=(0.5, 3.0)),
    Scenario("P5_dlc_mu0.7", 6.0, 0.7, "double_lane_change", 0.0, 4.5, 1.0, 5.0),
    Scenario("P6_dlc_mu0.9", 6.0, 0.9, "double_lane_change", 0.0, 4.5, 1.0, 5.0, risk_level="low"),
    Scenario("P7_brake_mu0.7", 5.0, 0.7, "ramp", -5.0, 0.0, 1.5, 4.5),
    Scenario("P8_corner_bump_flat_mu0.7", 4.0, 0.7, "ramp", 0.0, 4.5, 0.5, 4.0, road_class=None,
             bump_wheel=1, bump_height=0.02, bump_start=2.5),
)


def _smooth_window(t: np.ndarray, on: float, off: float, rise: float = 0.5) -> np.ndarray:
    up = np.clip((t - on) / rise, 0.0, 1.0)
    down = np.clip((off - t) / rise, 0.0, 1.0)
    s = np.minimum(up, down)
    return s * s * (3.0 - 2.0 * s)


def _road(plant: FullCar, t: np.ndarray, sc: Scenario) -> np.ndarray:
    if sc.road_class is None:
        return np.zeros((len(t), 4))
    # Same construction as rough_road_validation._straight_two_track_road (front leads rear by L/v).
    delay_s = plant.params.wheelbase / V_X
    delay = int(round(delay_s / DT))
    ext = np.arange(0.0, t[-1] + delay_s + (delay + 2) * DT, DT)
    left = iso8608(sc.road_class, v_x=V_X, t=ext, seed=sc.seeds[0])
    right = iso8608(sc.road_class, v_x=V_X, t=ext, seed=sc.seeds[1])
    n = len(t)
    road = np.column_stack([left[delay:delay + n], right[delay:delay + n], left[:n], right[:n]])
    return road * sc.road_scale


def tire_demand(load_share: np.ndarray, a_mag: float) -> np.ndarray:
    """Per-wheel combined horizontal demand |F_c,ij| from force balance.

    The vehicle needs |sum F| = m |a|; it is split in proportion to ``load_share``
    (quasi-static loads of eqs. (8)-(10), or relaxation-lagged loads), which sum to
    m g, so sum_ij F_c,ij = m |a| and the quasi-static utilization is |a| / (mu g) on
    every wheel.
    """
    return np.maximum(np.asarray(load_share, dtype=float), 0.0) * a_mag / GRAVITY


def build_inputs(plant: FullCar, sc: Scenario) -> dict[str, np.ndarray]:
    t = np.arange(0.0, sc.duration, DT)
    roads = _road(plant, t, sc)
    if sc.bump_wheel is not None:
        roads[:, sc.bump_wheel] += rounded_bump(t, height=sc.bump_height, start=sc.bump_start, duration=sc.bump_duration)
    if sc.profile == "none":
        a_x = np.zeros_like(t)
        a_y = np.zeros_like(t)
    elif sc.profile == "ramp":
        shape = _smooth_window(t, sc.turn_on, sc.turn_off)
        a_x, a_y = sc.a_x_peak * shape, sc.a_y_peak * shape
    else:
        cycles = 1.0 if sc.profile == "lane_change" else 2.0
        tau = np.clip((t - sc.turn_on) / (sc.turn_off - sc.turn_on), 0.0, 1.0)
        a_y = sc.a_y_peak * np.sin(np.pi * tau) ** 2 * np.sin(2.0 * np.pi * cycles * tau)
        a_x = np.zeros_like(t)
    fz_qs = np.array([plant.normal_loads_quasi_static(ax, ay) for ax, ay in zip(a_x, a_y)])
    return {"t": t, "roads": roads, "a_x": a_x, "a_y": a_y, "fz_qs": fz_qs, "a_mag": np.hypot(a_x, a_y)}


# ---------------------------------------------------------------------------
# Controllers
# ---------------------------------------------------------------------------


@dataclass
class RoadHoldingMPC(FullCarRiskMPC):
    """Comfort MPC + w * sum (F_z,pred - F_z,qs)^2 with a fixed or scheduled weight w."""

    w_rh: float = 0.0
    # "none": fixed w; "rho": w = sigma(max_ij rho_hat_ij) w_rh; "accel": w = sigma(|a|/(MU_DESIGN g)) w_rh.
    schedule: str = "none"
    sigma_log: list[float] = field(default_factory=list, init=False, repr=False)
    _ctx: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def compute(self, state, *args, road_horizon=None, body_acc_horizon=None, fz_ref_horizon=None, **kwargs):
        sigma = 1.0
        if self.schedule == "rho":
            sigma = float(sigma_rho(np.max(np.asarray(kwargs.get("rho_ij"), dtype=float)), self.risk.rho_th, self.risk.k_rho))
        elif self.schedule == "accel":
            a_now = float(np.hypot(*np.asarray(body_acc_horizon, dtype=float)[0]))
            sigma = float(sigma_rho(a_now / (MU_DESIGN * GRAVITY), self.risk.rho_th, self.risk.k_rho))
        self.sigma_log.append(sigma)
        self._ctx = {"road": road_horizon, "acc": body_acc_horizon, "ref": fz_ref_horizon, "w": self.w_rh * sigma}
        return super().compute(state, *args, road_horizon=road_horizon, body_acc_horizon=body_acc_horizon, **kwargs)

    def _build_cost(self, x0, q_c_h, q_p_h):
        p, q = super()._build_cost(x0, q_c_h, q_p_h)
        w_eff = self._ctx.get("w", 0.0)
        if w_eff <= 0.0 or self._ctx.get("road") is None:
            return p, q
        n_u = 4 * self.horizon
        fz_u, fz_const = self._physical_fz_prediction_affine(
            x0=x0,
            road_h=np.asarray(self._ctx["road"], dtype=float),
            body_acc_h=np.asarray(self._ctx["acc"], dtype=float),
            fz_residual_h=None,
        )
        ref = np.asarray(self._ctx["ref"], dtype=float).reshape(-1)
        dense = p.toarray()
        sym = dense + np.triu(dense, 1).T
        sym[:n_u, :n_u] += 2.0 * w_eff * fz_u.T @ fz_u
        q = q.copy()
        q[:n_u] += 2.0 * w_eff * fz_u.T @ (fz_const - ref)
        return sp.triu(sp.csc_matrix(sym), format="csc"), q


class ResidualObserver:
    """Streaming F_z estimator on the unsprung-velocity channel (see review/sto_diagnosis.py).

    kind "sto": super-twisting with boundary layer, params (l1, l2, eps, n_sub);
    kind "lin": linear observer / steady-state KF, params (w,), gains 2*0.7*w and w^2.
    residual_form=True estimates only F_z - F_qs (paper eqs. 11-12); False the whole F_z - F_z0.
    """

    def __init__(self, kind: str, params: tuple, m_u: float, residual_form: bool = True):
        self.kind, self.params, self.m_u, self.residual_form = kind, params, m_u, residual_form
        self.v_hat: np.ndarray | None = None
        self.chi = np.zeros(4)

    def step(self, v_meas: np.ndarray, phi: np.ndarray, fz_qs: np.ndarray, static: np.ndarray) -> np.ndarray:
        base = fz_qs if self.residual_form else static
        phi = phi + (base - static) / self.m_u
        if self.v_hat is None:
            self.v_hat = v_meas.copy()
        n_sub = int(self.params[3]) if self.kind == "sto" else 1
        h = DT / n_sub
        for _ in range(n_sub):
            e = v_meas - self.v_hat
            if self.kind == "lin":
                w = self.params[0]
                v_dot, chi_dot = phi + self.chi + 1.4 * w * e, w * w * e
            else:
                l1, l2, eps = self.params[:3]
                s = np.clip(e / eps, -1.0, 1.0)
                v_dot, chi_dot = phi + self.chi + l1 * np.sqrt(np.abs(e)) * s, l2 * s
            self.v_hat = self.v_hat + h * v_dot
            self.chi = self.chi + h * chi_dot
        return base + self.m_u * self.chi


ESTIMATORS = {
    "sto_tuned": ("sto", (250.0, 10000.0, 0.05, 10)),
    "lin250": ("lin", (250.0,)),
}


@dataclass(frozen=True)
class ControllerSpec:
    label: str
    family: str  # passive | comfort | road_holding | accel_rh | risk_rh | risk_mpc_paper
    weight: float = 0.0
    fz_source: str = "oracle"  # oracle | quasi_static | sto  (load estimate used for rho_hat)


CONTROLLERS: tuple[ControllerSpec, ...] = (
    ControllerSpec("Passive", "passive"),
    ControllerSpec("Comfort-MPC", "comfort"),
    ControllerSpec("RoadHold w=1e-3", "road_holding", 1e-3),
    ControllerSpec("RoadHold w=3e-3", "road_holding", 3e-3),
    ControllerSpec("Accel-RH w=3e-3", "accel_rh", 3e-3),
    ControllerSpec("Accel-RH w=6e-3", "accel_rh", 6e-3),
    ControllerSpec("Risk-RH w=1e-3", "risk_rh", 1e-3),
    ControllerSpec("Risk-RH w=3e-3", "risk_rh", 3e-3),
    ControllerSpec("Risk-RH w=3e-3 [QS]", "risk_rh", 3e-3, "quasi_static"),
    ControllerSpec("Risk-RH w=3e-3 [STO]", "risk_rh", 3e-3, "sto"),
    ControllerSpec("Risk-RH w=3e-3 [STO tuned]", "risk_rh", 3e-3, "sto_tuned"),
    ControllerSpec("Risk-RH w=3e-3 [LIN250]", "risk_rh", 3e-3, "lin250"),
    ControllerSpec("Risk-MPC paper q=1e-2", "risk_mpc_paper", 1e-2),
)


def make_controller(spec: ControllerSpec, vehicle, lqr):
    if spec.family == "passive":
        return None
    qp = RiskQPParams(rho_safe=RHO_SAFE, enforce_rate=False, r_du_factor=1.0e-5,
                      osqp_eps_abs=1.0e-5, osqp_eps_rel=1.0e-5, osqp_max_iter=100000)
    q_p_max = spec.weight if spec.family == "risk_mpc_paper" else 0.0
    risk = RiskWeightParams(rho_th=0.75, k_rho=25.0, kappa_rho=0.0, q_c_min=1.0, q_c_max=1.0, q_p_min=0.0, q_p_max=q_p_max)
    w = spec.weight if spec.family in ("road_holding", "accel_rh", "risk_rh") else 0.0
    schedule = {"risk_rh": "rho", "accel_rh": "accel"}.get(spec.family, "none")
    return RoadHoldingMPC(vehicle, lqr, risk, qp, horizon=10, warm_start=False, reuse_solver=True, w_rh=w, schedule=schedule)


# ---------------------------------------------------------------------------
# Closed loop
# ---------------------------------------------------------------------------


MISMATCH = {"none": {}, "combined": {"m_u": 0.8, "k_s": 1.2, "c_s": 1.3, "k_t": 0.85}}


def simulate(sc: Scenario, spec: ControllerSpec, relax_tau: float | None = None, mu_error: float = 0.0,
             vu_noise: float = 0.0, mismatch: str = "none") -> dict[str, np.ndarray]:
    """``plant`` is the nominal model used by controller and estimators; ``truth`` is the simulated
    vehicle, whose parameters are scaled by MISMATCH[mismatch]."""
    vehicle = from_yaml(REPO / "configs/vehicle_default.yaml")
    lqr = lqr_from_yaml(REPO / "configs/controller_default.yaml")
    plant = FullCar(vehicle)
    truth = FullCar(dataclasses.replace(vehicle, **{k: getattr(vehicle, k) * v for k, v in MISMATCH[mismatch].items()}))
    inp = build_inputs(plant, sc)
    t, roads, a_x, a_y = inp["t"], inp["roads"], inp["a_x"], inp["a_y"]
    n = len(t)
    steps = int(round(lqr.T_s / DT))
    mu_hat = sc.mu * (1.0 + mu_error)
    controller = make_controller(spec, vehicle, lqr)
    observers = [STO(ObserverParams(), unsprung_mass=vehicle.m_u, use_saturation=True) for _ in range(4)]
    estimator = ResidualObserver(*ESTIMATORS[spec.fz_source], vehicle.m_u) if spec.fz_source in ESTIMATORS else None
    rng = np.random.default_rng(1)
    static = plant.static_loads()
    state = np.zeros(14)
    force = np.zeros(4)
    fz_lag = static.copy()
    fz = np.zeros((n, 4))
    fz_est = np.zeros((n, 4))
    demand = np.zeros((n, 4))
    forces = np.zeros((n, 4))
    heave = np.zeros(n)
    for k in range(n):
        fz[k] = truth.tire_normal_forces(state, roads[k])
        v_meas = state[[7, 9, 11, 13]] + (rng.normal(scale=vu_noise, size=4) if vu_noise > 0 else 0.0)
        if spec.fz_source == "sto":
            for c, ob in enumerate(observers):
                d_hat, _ = ob.step(v_u_meas=v_meas[c], phi_known=_full_car_corner_phi_known(plant, state, force, c), dt=DT)
                fz_est[k, c] = static[c] + d_hat
        elif estimator is not None:
            phi = np.array([_full_car_corner_phi_known(plant, state, force, c) for c in range(4)])
            fz_est[k] = estimator.step(v_meas, phi, inp["fz_qs"][k], static)
        elif spec.fz_source == "quasi_static":
            fz_est[k] = inp["fz_qs"][k]
        elif spec.fz_source == "oracle":
            fz_est[k] = fz[k]
        else:
            raise ValueError(f"unknown fz_source {spec.fz_source!r}")
        if relax_tau is None:
            share = inp["fz_qs"][k]
        else:
            fz_lag += (DT / relax_tau) * (fz[k] - fz_lag)
            share = fz_lag
        demand[k] = tire_demand(share, inp["a_mag"][k])
        if controller is not None and k % steps == 0:
            idx = np.minimum(k + steps * np.arange(controller.horizon), n - 1)
            rho_hat = demand[k] / (mu_hat * np.maximum(fz_est[k], 1.0))
            force = controller.compute(
                state,
                rho_ij=rho_hat,
                f_z_hat=np.tile(fz_est[k], (controller.horizon, 1)),
                f_c=np.tile(demand[k], (controller.horizon, 1)),
                mu=mu_hat,
                road_horizon=roads[idx],
                body_acc_horizon=np.column_stack([a_x[idx], a_y[idx]]),
                fz_ref_horizon=inp["fz_qs"][idx],
            )
        forces[k] = force
        heave[k] = truth.body_accelerations(state, roads[k], u=force, body_acc=np.array([a_x[k], a_y[k]]))[0]
        if k < n - 1:
            state = truth.step(state, roads[k], DT, u=force, body_acc=np.array([a_x[k], a_y[k]]))
    rho_w = demand / (sc.mu * np.maximum(fz, 1.0))
    sigma = np.zeros(n)
    if controller is not None and controller.sigma_log:
        sigma = np.repeat(np.asarray(controller.sigma_log), steps)[:n]
    return {"t": t, "rho_max": rho_w.max(axis=1), "forces": forces, "heave": heave, "sigma": sigma,
            "fz": fz, "fz_est": fz_est}


def metrics(sc: Scenario, run: dict[str, np.ndarray]) -> dict[str, float]:
    t = run["t"]
    w = t >= 0.5
    r = run["rho_max"][w]
    out = {
        "heave_rms": float(np.sqrt(np.mean(run["heave"][w] ** 2))),
        "peak_rho": float(r.max()),
        "p95_rho": float(np.percentile(r, 95)),
        "exceed_safe_ms": float(np.sum(r > RHO_SAFE) * DT * 1e3),
        "exceed_1_ms": float(np.sum(r > 1.0) * DT * 1e3),
        "force_rms": float(np.sqrt(np.mean(run["forces"][w] ** 2))),
        "mean_sigma": float(np.mean(run["sigma"][w])),
        "fz_est_rmse": float(np.sqrt(np.mean((run["fz"][w] - run["fz_est"][w]) ** 2))),
    }
    if sc.comfort_window is not None:
        cw = (t >= sc.comfort_window[0]) & (t < sc.comfort_window[1])
        out["heave_rms_lowrisk"] = float(np.sqrt(np.mean(run["heave"][cw] ** 2)))
    return out


def _job(args: tuple[Scenario, ControllerSpec, float | None, float, float, str]) -> dict[str, Any]:
    sc, spec, relax_tau, mu_error, vu_noise, mismatch = args
    t0 = time.perf_counter()
    m = metrics(sc, simulate(sc, spec, relax_tau, mu_error, vu_noise, mismatch))
    return {"scenario": sc.name, "risk_level": sc.risk_level, "mu": sc.mu, "controller": spec.label,
            "family": spec.family, "fz_source": spec.fz_source, **m, "runtime_s": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per controller: total exceedance over all scenarios, heave relative to Comfort-MPC, wins."""
    comfort = {r["scenario"]: r for r in rows if r["controller"] == "Comfort-MPC"}
    out = []
    for label in dict.fromkeys(r["controller"] for r in rows):
        sub = [r for r in rows if r["controller"] == label]
        ratio = [r["heave_rms"] / max(comfort[r["scenario"]]["heave_rms"], 1e-9) for r in sub if r["scenario"] in comfort]
        out.append({
            "controller": label,
            "sum_exceed_safe_ms": sum(r["exceed_safe_ms"] for r in sub),
            "sum_exceed_1_ms": sum(r["exceed_1_ms"] for r in sub),
            "worst_peak_rho": max(r["peak_rho"] for r in sub),
            "mean_heave_vs_comfort": float(np.mean(ratio)) if ratio else float("nan"),
            "mean_heave_vs_comfort_low_risk": float(np.mean([r["heave_rms"] / max(comfort[r["scenario"]]["heave_rms"], 1e-9)
                                                            for r in sub if r["risk_level"] == "low" and r["scenario"] in comfort] or [np.nan])),
        })
    return out


def dominance(rows: list[dict[str, Any]], ours: str, tol_ms: float = 5.0, tol_heave: float = 0.02) -> dict[str, str]:
    """Per baseline: scenarios where `ours` is at least as safe AND at least as comfortable (W),
    worse on both (L), or a trade-off (T)."""
    by = {(r["scenario"], r["controller"]): r for r in rows}
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    result = {}
    for label in dict.fromkeys(r["controller"] for r in rows):
        if label == ours:
            continue
        marks = []
        for s in scenarios:
            a, b = by.get((s, ours)), by.get((s, label))
            if a is None or b is None:
                continue
            safer = a["exceed_safe_ms"] <= b["exceed_safe_ms"] + tol_ms
            calmer = a["heave_rms"] <= b["heave_rms"] * (1 + tol_heave)
            marks.append("W" if safer and calmer else "L" if not safer and not calmer else "T")
        result[label] = "".join(marks)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--relax-tau", type=float, default=None, help="tire relaxation lag [s]; default frozen demand")
    parser.add_argument("--mu-error", type=float, default=0.0, help="relative error of the controller's mu estimate")
    parser.add_argument("--scenarios", default="", help="substring filter on scenario names")
    parser.add_argument("--only", default="", help="substring filter on controller labels")
    parser.add_argument("--vu-noise", type=float, default=0.0, help="std of unsprung-velocity measurement noise [m/s]")
    parser.add_argument("--mismatch", default="none", choices=sorted(MISMATCH), help="plant-vs-model parameter mismatch")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    scenarios = [s for s in SCENARIOS if args.scenarios in s.name]
    controllers = [c for c in CONTROLLERS if args.only in c.label]
    jobs = [(s, c, args.relax_tau, args.mu_error, args.vu_noise, args.mismatch) for s in scenarios for c in controllers]
    tag = ("frozen" if args.relax_tau is None else f"relax{int(args.relax_tau * 1e3)}ms") + (f"_muerr{args.mu_error:+g}" if args.mu_error else "") \
        + (f"_noise{args.vu_noise:g}" if args.vu_noise else "") + (f"_mismatch-{args.mismatch}" if args.mismatch != "none" else "")
    out = REPO / "results" / f"novelty_multiscenario_{tag}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(_job, jobs))
    print(f"{len(rows)} runs in {time.perf_counter() - t0:.0f}s -> {out}")
    _write_csv(out / "runs.csv", rows)
    agg = aggregate(rows)
    _write_csv(out / "aggregate.csv", agg)
    for s in scenarios:
        print(f"\n== {s.name} (mu={s.mu}, {s.risk_level})")
        for r in (r for r in rows if r["scenario"] == s.name):
            extra = f" heave_low={r['heave_rms_lowrisk']:.3f}" if "heave_rms_lowrisk" in r else ""
            print(f"  {r['controller']:24s} heave={r['heave_rms']:.3f}{extra} peak={r['peak_rho']:.3f} p95={r['p95_rho']:.3f} "
                  f">safe={r['exceed_safe_ms']:5.0f}ms >1={r['exceed_1_ms']:4.0f}ms sigma={r['mean_sigma']:.2f} Fz_rmse={r['fz_est_rmse']:.0f}")
    print("\n== aggregate over scenarios")
    for a in agg:
        print(f"  {a['controller']:24s} sum>safe={a['sum_exceed_safe_ms']:6.0f}ms sum>1={a['sum_exceed_1_ms']:5.0f}ms "
              f"worst_peak={a['worst_peak_rho']:.2f} heave/comfort={a['mean_heave_vs_comfort']:.2f} "
              f"(low-risk {a['mean_heave_vs_comfort_low_risk']:.2f})")
    ours = "Risk-RH w=3e-3"
    if any(r["controller"] == ours for r in rows):
        print(f"\n== {ours} vs each controller per scenario (W = safer and calmer, L = worse on both, T = trade-off)")
        print("   scenario order: " + ", ".join(s.name.split("_")[0] for s in scenarios))
        for label, marks in dominance(rows, ours).items():
            print(f"  {label:24s} {marks}")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
