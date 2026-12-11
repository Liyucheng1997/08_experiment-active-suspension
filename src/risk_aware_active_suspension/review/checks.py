"""Reviewer-driven consistency checks for the IEEE Access resubmission.

Each check verifies one claim of the submitted manuscript against the code
or data and returns a :class:`CheckResult`:

* ``PASS``: the claim holds.
* ``FAIL``: the reviewer concern is confirmed and needs a fix.
* ``INFO``: numbers to quote in the response, no pass/fail criterion.

The register mapping reviewer comments to checks is
``docs/review/REVIEW_ITEMS.md``. Checks deliberately import private helpers
from the scenario modules so that they test exactly what produced the paper
results.
"""
from __future__ import annotations

import inspect
import os
import platform
import re
import sys
import time
from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np

from risk_aware_active_suspension.controllers.comfort_qp import FullCarComfortQP
from risk_aware_active_suspension.controllers.risk_mpc import (
    RESIDUAL_DECAY,
    FullCarRiskMPC,
    _body_acc_input_matrix,
    discretize_full_car,
)
from risk_aware_active_suspension.controllers.risk_qp import RiskQPParams
from risk_aware_active_suspension.metrics.tire import rho
from risk_aware_active_suspension.observers.sto import STO
from risk_aware_active_suspension.plants.full_car import CORNER_NAMES, FullCar
from risk_aware_active_suspension.scenarios import risk_mpc_scenario_sweep as sweep
from risk_aware_active_suspension.scenarios.risk_mpc_residual_prediction import (
    _full_car_corner_phi_known,
    run_mpc_residual_closed_loop,
)
from risk_aware_active_suspension.scenarios.risk_qp_fullcar_ground_truth import _coupled_f_c
from risk_aware_active_suspension.utils.config import from_yaml, lqr_from_yaml, observer_from_yaml

GRAVITY = 9.81
REPO = Path(__file__).resolve().parents[3]
PAPER_TEX = Path(os.environ.get("RAAS_PAPER_TEX", r"F:/我的编程项目/430_主动悬架论文/sample.tex"))
DT = 0.001  # plant integration step used by the paper sweep
RHO_SAFE = 0.85
DELTA_FZ_ERR_PAPER = 100.0


@dataclass
class CheckResult:
    check_id: str
    title: str
    reviewer_items: list[str]
    status: str
    finding: str
    evidence: dict[str, Any] = field(default_factory=dict)
    runtime_s: float = 0.0


@dataclass(frozen=True)
class Check:
    check_id: str
    title: str
    reviewer_items: tuple[str, ...]
    func: Callable[[], tuple[str, str, dict[str, Any]]]
    slow: bool = False


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _vehicle():
    return from_yaml(REPO / "configs/vehicle_default.yaml")


@lru_cache(maxsize=None)
def _lqr():
    return lqr_from_yaml(REPO / "configs/controller_default.yaml")


@lru_cache(maxsize=None)
def _observer():
    return observer_from_yaml(REPO / "configs/observer_default.yaml")


@lru_cache(maxsize=None)
def _plant() -> FullCar:
    return FullCar(_vehicle())


def _spec(prefix: str) -> sweep.Phase6Scenario:
    return next(s for s in sweep.PHASE6_SCENARIOS if s.name.startswith(prefix))


@lru_cache(maxsize=None)
def _inputs(prefix: str):
    return sweep._build_inputs(_plant(), _spec(prefix), DT)


def _paper_qp() -> RiskQPParams:
    # Identical to run_phase_6_main_sweep.
    return RiskQPParams(
        rho_safe=RHO_SAFE,
        enforce_rate=False,
        r_du_factor=1.0e-5,
        osqp_eps_abs=1.0e-5,
        osqp_eps_rel=1.0e-5,
        osqp_max_iter=100000,
    )


def _paper_mpc(prefix: str, horizon: int = 10) -> FullCarRiskMPC:
    return FullCarRiskMPC(
        _vehicle(),
        _lqr(),
        sweep._risk_params_for(_spec(prefix)),
        _paper_qp(),
        horizon=horizon,
        warm_start=False,
        reuse_solver=True,
    )


@lru_cache(maxsize=None)
def _closed_loop(prefix: str) -> dict[str, Any]:
    """Re-run one paper scenario exactly as run_phase_6_main_sweep does."""
    spec = _spec(prefix)
    t, roads, a_x, a_y, f_c = _inputs(prefix)
    plant = _plant()
    comfort = sweep._run_comfort(FullCarComfortQP(_vehicle(), _lqr()), plant, t, roads, a_x, a_y, f_c, spec.mu)
    controller = _paper_mpc(prefix)
    walls: list[float] = []
    original = controller.compute

    def timed_compute(*args: Any, **kwargs: Any) -> np.ndarray:
        t0 = time.perf_counter()
        out = original(*args, **kwargs)
        walls.append(time.perf_counter() - t0)
        return out

    controller.compute = timed_compute  # type: ignore[method-assign]
    mpc = run_mpc_residual_closed_loop(
        controller,
        plant,
        t,
        roads,
        a_y,
        f_c,
        spec.mu,
        _observer(),
        prediction_mode=RESIDUAL_DECAY,
        alpha=0.95,
        fz_tightening_n=_observer().delta_fz_err,
        a_x=a_x,
    )
    summary = sweep._summarize_scenario(spec, comfort, mpc, _lqr().f_max)
    return {"t": t, "comfort": comfort, "mpc": mpc, "summary": summary, "compute_wall_s": np.array(walls)}


def _peak_accel(prefix: str) -> float:
    _, _, a_x, a_y, _ = _inputs(prefix)
    return float(np.max(np.hypot(a_x, a_y)))


def _r(value: Any, nd: int = 3) -> Any:
    if isinstance(value, dict):
        return {k: _r(v, nd) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_r(v, nd) for v in value]
    if isinstance(value, np.ndarray):
        return _r(value.tolist(), nd)
    if isinstance(value, (float, np.floating)):
        return round(float(value), nd)
    if isinstance(value, np.integer):
        return int(value)
    return value


# ---------------------------------------------------------------------------
# Manuscript table parsing
# ---------------------------------------------------------------------------


def _clean_cell(cell: str) -> float:
    cell = cell.strip().replace("\\textbf{", "").replace("}", "").replace("$", "").replace("\\\\", "")
    if "approx" in cell:
        return float("nan")
    try:
        return float(cell)
    except ValueError:
        return float("nan")


def _paper_table(label: str) -> dict[str, list[float]]:
    if not PAPER_TEX.exists():
        raise FileNotFoundError(f"manuscript not found: {PAPER_TEX} (set RAAS_PAPER_TEX)")
    text = PAPER_TEX.read_text(encoding="utf-8")
    start = text.index(f"\\label{{{label}}}")
    body = text[start: text.index("\\bottomrule", start)]
    rows: dict[str, list[float]] = {}
    for line in body.splitlines():
        match = re.match(r"\s*(S\d)\s*&(.*)", line)
        if match:
            rows[match.group(1)] = [_clean_cell(c) for c in match.group(2).split("&")]
    return rows


def _table3() -> dict[str, dict[str, float]]:
    rows = _paper_table("tab:scenario-summary")
    return {
        k: {"comfort_rho": v[0], "mpc_rho": v[1], "comfort_heave": v[3], "mpc_heave": v[4]}
        for k, v in rows.items()
    }


def _table2() -> dict[str, dict[str, float]]:
    rows = _paper_table("tab:mpc-vs-qp")
    return {
        k: {"comfort_rho": v[0], "comfort_heave": v[1], "np1_rho": v[2], "np1_heave": v[3], "mpc_rho": v[4], "mpc_heave": v[5]}
        for k, v in rows.items()
    }


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def c01_force_balance():
    """Sum of per-wheel demand magnitudes must cover m*|a| (triangle inequality)."""
    m = _vehicle().m
    table = {}
    bad = []
    for spec in sweep.PHASE6_SCENARIOS:
        key = spec.name[:2]
        _, _, a_x, a_y, f_c = _inputs(key)
        required = m * np.hypot(a_x, a_y)
        supplied = np.sum(f_c, axis=1)
        idx = int(np.argmax(required))
        ratio = float(supplied[idx] / required[idx]) if required[idx] > 1.0 else float("nan")
        table[key] = {
            "peak_|a|_m_s2": float(np.hypot(a_x, a_y)[idx]),
            "required_m|a|_N": float(required[idx]),
            "sum_Fc_N": float(supplied[idx]),
            "supplied/required": ratio,
            "demand_rule": "coupled to a_y" if spec.coupled_lateral_demand else "constant per-wheel tuple",
        }
        if required[idx] > 1.0 and ratio < 0.95:
            bad.append(key)
    status = "FAIL" if bad else "PASS"
    finding = (
        f"Tire-force demand violates force balance in {', '.join(bad)}: the per-wheel demand is a constant tuple "
        "that is not derived from a_x, a_y (sum |F_c| < m|a|)."
        if bad
        else "Per-wheel demand covers m|a| in every scenario."
    )
    return status, finding, {"mass_kg": m, "scenarios": table, "violating": bad}


def c02_maneuver_feasibility():
    """Quasi-static average utilization |a|/(mu g); >1 means the maneuver cannot be driven."""
    table = {}
    infeasible, above_safe = [], []
    for spec in sweep.PHASE6_SCENARIOS:
        key = spec.name[:2]
        u_qs = _peak_accel(key) / (spec.mu * GRAVITY)
        table[key] = {"peak_|a|": _peak_accel(key), "mu": spec.mu, "rho_qs=|a|/(mu g)": u_qs}
        if u_qs > 1.0:
            infeasible.append(key)
        elif u_qs > RHO_SAFE:
            above_safe.append(key)
    status = "FAIL" if infeasible else "PASS"
    finding = (
        f"With force-consistent demand, {', '.join(infeasible)} exceed the friction limit on average "
        f"(|a|/(mu g) > 1); {', '.join(above_safe) or 'none'} sit above rho_safe = {RHO_SAFE} before any road excitation."
    )
    return status, finding, {"scenarios": table, "infeasible": infeasible, "above_rho_safe": above_safe}


def c03_reported_rho_vs_bound():
    """Some wheel must reach rho >= |a|/(mu g); compare with Table 3 Comfort-QP peaks."""
    t3 = _table3()
    table, bad = {}, []
    for spec in sweep.PHASE6_SCENARIOS:
        key = spec.name[:2]
        bound = _peak_accel(key) / (spec.mu * GRAVITY)
        reported = t3.get(key, {}).get("comfort_rho", float("nan"))
        table[key] = {"lower_bound": bound, "table3_comfort_peak": reported}
        if np.isfinite(reported) and reported < bound - 0.01:
            bad.append(key)
    status = "FAIL" if bad else "PASS"
    finding = (
        f"Table 3 peak rho is below the physical lower bound max_ij rho_ij >= |a|/(mu g) in {', '.join(bad)} "
        "(e.g., S6: bound 1.02 vs reported 0.71)."
        if bad
        else "All reported peaks respect the lower bound."
    )
    return status, finding, {"scenarios": table, "violating": bad}


def c04_eq15_cancels_wheel_dependence():
    """Eq. (15): F_y split proportional to F_z makes rho equal on both wheels of an axle when F_x = 0."""
    mu, f_y_axle = 0.8, 4000.0
    cases = {}
    for name, (fz_left, fz_right) in {"symmetric": (3900.0, 3900.0), "lateral transfer": (2500.0, 5300.0), "left wheel dip": (1200.0, 5300.0)}.items():
        total = fz_left + fz_right
        f_y = np.array([f_y_axle * fz_left / total, f_y_axle * fz_right / total])
        r = rho(0.0, f_y, np.array([fz_left, fz_right]), mu)
        cases[name] = {"Fz_left": fz_left, "Fz_right": fz_right, "rho_left": float(r[0]), "rho_right": float(r[1])}
    equal = all(abs(c["rho_left"] - c["rho_right"]) < 1e-9 for c in cases.values())
    # What the code actually does: S1-S8 hold a constant tuple, S9 uses the quasi-static split frozen in time.
    status = "FAIL" if equal else "PASS"
    finding = (
        "Confirmed: with eq. (15) and F_x = 0, rho_left == rho_right == F_y,axle/(mu*sum F_z) for any left/right "
        "load split, so a one-wheel load dip does not raise that wheel's utilization. The code does not use eq. (15) "
        "(constant demand in S1-S8, quasi-static split frozen in S9), so paper and code also disagree."
    )
    return status, finding, {"mu": mu, "F_y_axle_N": f_y_axle, "cases": cases}


def c05_demand_split_vs_eq10():
    """Lateral split implied by _coupled_f_c (S9 demand) vs eq. (10) / plant quasi-static loads."""
    plant = _plant()
    a_y = 4.0
    implied = _coupled_f_c(plant, a_y) * GRAVITY / a_y
    eq10 = plant.normal_loads_quasi_static(0.0, a_y)
    static = plant.static_loads()
    rel = np.abs(implied - eq10) / eq10
    status = "FAIL" if np.max(rel) > 0.01 else "PASS"
    finding = (
        "The S9 demand helper splits lateral transfer equally between axles (m h a_y/(2t) per corner), "
        "whereas eq. (10) and the plant use l_r/L and l_f/L."
        if status == "FAIL"
        else "Demand split matches eq. (10)."
    )
    return status, finding, {
        "a_y": a_y,
        "corners": list(CORNER_NAMES),
        "delta_Fz_demand_helper_N": implied - static,
        "delta_Fz_eq10_N": eq10 - static,
        "max_rel_diff": float(np.max(rel)),
    }


def _steady_state(a_x: float, a_y: float) -> tuple[np.ndarray, np.ndarray]:
    plant = _plant()
    g_vec = plant.derivative(np.zeros(14), np.zeros(4), None, body_acc=np.array([a_x, a_y]))
    x_ss = np.linalg.solve(plant.A, -g_vec)
    return x_ss, plant.tire_normal_forces(x_ss, np.zeros(4))


def c06_eq10_vs_plant_steady_state():
    """Eqs. (9)-(10) vs the 14-state plant steady state under constant a_x, a_y."""
    plant = _plant()
    cases = {}
    worst_rel = 0.0
    static = plant.static_loads()
    for a_x, a_y in ((0.0, 4.0), (-6.0, 0.0), (-6.0, 5.0)):
        _, fz_dyn = _steady_state(a_x, a_y)
        fz_qs = plant.normal_loads_quasi_static(a_x, a_y)
        err = float(np.max(np.abs(fz_dyn - fz_qs)))
        rel = err / float(np.max(np.abs(fz_qs - static)))
        worst_rel = max(worst_rel, rel)
        cases[f"a_x={a_x}, a_y={a_y}"] = {"Fz_plant_ss": fz_dyn, "Fz_eq8_10": fz_qs, "max_abs_err_N": err, "err/transfer": rel}
    v = _vehicle()
    k_f, k_r = plant.corner_k[0], plant.corner_k[2]
    roll_share_spring = k_f / (k_f + k_r)
    keff_f, keff_r = k_f * v.k_t / (k_f + v.k_t), k_r * v.k_t / (k_r + v.k_t)
    roll_share_series = keff_f / (keff_f + keff_r)
    status = "PASS" if worst_rel < 0.02 else "FAIL"
    finding = (
        f"Eqs. (8)-(10) match the plant steady state within {100 * worst_rel:.1f}% of the transferred load. The "
        f"longitudinal transfer is exact. The l_r/L lateral split equals the suspension-spring roll-stiffness share "
        f"({roll_share_spring:.4f}). The plant's true share includes the tire in series ({roll_share_series:.4f}), "
        "which explains the small residual. Answer to R1.4: state the assumptions (roll axis at ground, h_g from "
        "ground) and give the general form with a roll-stiffness distribution kappa_f."
    )
    return status, finding, {
        "cases": cases,
        "front_roll_share_springs": roll_share_spring,
        "front_roll_share_springs_plus_tire": roll_share_series,
        "l_r_over_L": v.l_r / v.wheelbase,
    }


def c07_residual_absorbs_load_transfer():
    """Paper eq. (11): F_bar includes load transfer so d_z is the fast part. Code: F_bar = static only."""
    plant = _plant()
    obs = _observer()
    a_y_final = 4.0
    t = np.arange(0.0, 3.0, DT)
    a_y = a_y_final * np.clip((t - 0.5) / 0.5, 0.0, 1.0)
    observers = [STO(obs, unsprung_mass=plant.params.m_u, use_saturation=True) for _ in range(4)]
    state = np.zeros(14)
    d_hat = np.zeros(4)
    for idx in range(len(t) - 1):
        for c, ob in enumerate(observers):
            d_hat[c], _ = ob.step(v_u_meas=state[7 + 2 * c], phi_known=_full_car_corner_phi_known(plant, state, np.zeros(4), c), dt=DT)
        state = plant.step(state, np.zeros(4), DT, u=np.zeros(4), body_acc=np.array([0.0, a_y[idx]]))
    delta_qs = plant.normal_loads_quasi_static(0.0, a_y_final) - plant.static_loads()
    ratio = float(np.max(np.abs(d_hat)) / np.max(np.abs(delta_qs)))
    status = "FAIL" if ratio > 0.5 else "PASS"
    finding = (
        "In steady cornering on a flat road the STO residual equals the quasi-static load transfer "
        f"(|d_hat|/|dF_qs| = {ratio:.2f}). The implementation uses F_bar = static loads only, so d_z is the whole "
        "dynamic deviation, not the 'fast residual' of eqs. (11)-(12). Paper and code disagree on the decomposition."
    )
    return status, finding, {"corners": list(CORNER_NAMES), "d_hat_end_N": d_hat, "delta_Fz_quasi_static_N": delta_qs, "ratio": ratio}


def c08_prediction_handles_time_varying_inputs():
    """Margin rows use the stacked prediction (time-varying U); compare with step rollout and with eq. (41)."""
    vehicle, lqr = _vehicle(), _lqr()
    controller = _paper_mpc("S9")
    h = controller.horizon
    rng = np.random.default_rng(0)
    x0 = rng.normal(scale=[0.01, 0.05, 0.005, 0.02, 0.005, 0.02] + [0.003, 0.05] * 4)
    road_h = rng.normal(scale=0.005, size=(h, 4))
    acc_h = rng.normal(scale=2.0, size=(h, 2))
    u_seq = rng.uniform(-3000.0, 3000.0, size=(h, 4))
    fz_u, fz_const = controller._physical_fz_prediction_affine(x0=x0, road_h=road_h, body_acc_h=acc_h, fz_residual_h=None)
    fz_impl = (fz_u @ u_seq.reshape(-1) + fz_const).reshape(h, 4)

    pm = discretize_full_car(vehicle, lqr.T_s)
    static = _plant().static_loads()
    x = x0.copy()
    fz_roll = np.zeros((h, 4))
    for s in range(h):
        x = pm.A_d @ x + pm.B_d @ u_seq[s] + pm.E_d @ road_h[s] + pm.G_d @ acc_h[s]
        fz_roll[s] = static + vehicle.k_t * (road_h[s] - x[[6, 8, 10, 12]])
    impl_err = float(np.max(np.abs(fz_impl - fz_roll)))

    # Paper eq. (41): Gamma^(Np) applied to u_{k+l} as if the input were held constant.
    a_sum = sum(np.linalg.matrix_power(pm.A_d, r) for r in range(h))
    gamma = -vehicle.k_t * (a_sum @ pm.B_d)[[6, 8, 10, 12], :]
    contrib_true = (fz_u @ u_seq.reshape(-1)).reshape(h, 4)
    contrib_eq41 = (gamma @ u_seq.T).T
    eq41_err = float(np.max(np.abs(contrib_true - contrib_eq41)))
    lower_triangular = bool(np.allclose(np.triu(np.ones((h, h)), 1) * np.array([[np.abs(fz_u[4 * i:4 * i + 4, 4 * j:4 * j + 4]).max() for j in range(h)] for i in range(h)]), 0.0))
    status = "PASS" if impl_err < 1e-6 * max(1.0, float(np.max(np.abs(fz_roll)))) else "FAIL"
    finding = (
        f"Implementation is correct: the margin rows use the stacked Markov-parameter prediction (block lower "
        f"triangular = {lower_triangular}), matching a step-by-step rollout with time-varying inputs (max error "
        f"{impl_err:.2e} N). The paper's eq. (41) (constant-input Gamma) would misstate the input contribution by up "
        f"to {eq41_err:.0f} N for the same input sequence, so only the manuscript needs rewriting."
    )
    return status, finding, {"impl_vs_rollout_max_err_N": impl_err, "eq41_vs_true_input_contribution_max_err_N": eq41_err, "block_lower_triangular": lower_triangular}


def c09_constraint_set():
    """Which of the paper's constraints (28)-(30) are actually implemented in the analytical study."""
    controller = _paper_mpc("S9")
    h = controller.horizon
    t, roads, a_x, a_y, f_c = _inputs("S9")
    idx = list(range(0, 5 * h, 5))
    a_mat, _, _ = controller._build_constraints(
        x0=np.zeros(14),
        fz_h=np.tile(_plant().static_loads(), (h, 1)),
        fc_h=f_c[idx],
        mu=0.7,
        road_h=roads[idx],
        body_acc_h=np.column_stack([a_x[idx], a_y[idx]]),
        fz_residual_h=np.zeros((h, 4)),
    )
    n_rows = int(a_mat.shape[0])
    expected_groups = {"force box": 4 * h, "slack >= 0": 4 * h, "rate": 4 * h, "margin": 4 * h}
    n_expected = sum(expected_groups.values())
    qp = _paper_qp()
    source = inspect.getsource(FullCarRiskMPC)
    has_stroke = "stroke" in source.lower()
    has_fzmin = bool(re.search(r"f_?z_?min", source, re.IGNORECASE))
    has_terminal = "P_dare" in inspect.getsource(sys.modules[FullCarRiskMPC.__module__]) or "terminal" in source
    missing = []
    if not has_stroke:
        missing.append("stroke limits s_min <= s <= s_max (eq. 30)")
    if not has_fzmin:
        missing.append("F_z,safe >= F_z^min (eq. 30)")
    if not qp.enforce_rate:
        missing.append("rate limit |dF_e| <= dF_max (eq. 29): built but disabled (enforce_rate=False, bound = 1e12)")
    status = "FAIL" if missing else "PASS"
    finding = (
        f"Constraint matrix has {n_rows} rows = force box + slack + rate + margin ({n_expected}). Not active in the "
        f"analytical study: {'; '.join(missing)}. Terminal cost: the stage cost at N-1 is augmented with the LQR "
        f"Riccati matrix P (useful for the R3.5 stability argument)."
    )
    return status, finding, {"rows": n_rows, "row_groups": expected_groups, "missing_or_disabled": missing, "terminal_cost_LQR_P": has_terminal}


def c10_residual_double_counting():
    """MPC predicts F_z from the full state AND adds the STO residual: is the deviation counted twice?"""
    plant, vehicle = _plant(), _vehicle()
    controller = _paper_mpc("S1")
    h = controller.horizon
    t, roads, a_x, a_y, _ = _inputs("S1")  # straight rough road: isolates the residual from body-acceleration terms
    states = np.zeros((len(t), 14))
    for i in range(len(t) - 1):
        states[i + 1] = plant.step(states[i], roads[i], DT, u=np.zeros(4))
    fz = plant.batch_tire_normal_forces(states, roads)
    dev = np.max(np.abs(fz - plant.static_loads()), axis=1)
    steps = int(round(_lqr().T_s / DT))
    window = (t >= 0.5) & (np.arange(len(t)) < len(t) - (h + 1) * steps)  # skip the start-up transient
    k = int(np.argmax(np.where(window, dev, 0.0)))
    k -= k % steps
    idx = k + steps * np.arange(h)
    d_hat = fz[k] - plant.static_loads()  # ideal STO, exactly as wired in run_mpc_residual_closed_loop
    residual_h = np.array([d_hat * 0.95 ** l for l in range(h)])
    zero_acc = np.zeros((h, 2))
    fz_u, const_wo = controller._physical_fz_prediction_affine(x0=states[k], road_h=roads[idx], body_acc_h=zero_acc, fz_residual_h=None)
    _, const_w = controller._physical_fz_prediction_affine(x0=states[k], road_h=roads[idx], body_acc_h=zero_acc, fz_residual_h=residual_h)
    truth = fz[idx + steps]
    err_wo = np.abs(const_wo.reshape(h, 4) - truth)
    err_w = np.abs(const_w.reshape(h, 4) - truth)
    ratio = float(err_w.mean() / max(err_wo.mean(), 1e-9))
    status = "FAIL" if err_w.mean() > 2.0 * err_wo.mean() and err_w.max() > DELTA_FZ_ERR_PAPER else "PASS"
    finding = (
        f"Double counting confirmed: the model prediction from the measured full state already tracks F_z "
        f"(mean error {err_wo.mean():.0f} N); adding the STO residual as wired in the paper code raises it to "
        f"{err_w.mean():.0f} N (x{ratio:.1f}, max {err_w.max():.0f} N). The 'no STO' ablation (A1) therefore removes "
        "a duplicated term, not only the observer. Fix: incremental prediction F_hat(k) + [model(k+l) - model(k)]."
        if status == "FAIL"
        else "No double counting detected."
    )
    return status, finding, {
        "time_s": float(t[k]),
        "d_hat_N": d_hat,
        "mean_err_without_residual_N": float(err_wo.mean()),
        "mean_err_with_residual_N": float(err_w.mean()),
        "max_err_with_residual_N": float(err_w.max()),
    }


def c11_sto_error_vs_bound():
    """STO error in the paper's closed loop (S8, S9) vs the 100 N tightening; CarSim RMSE from the paper run."""
    per_scn = {}
    worst_p95 = 0.0
    for key in ("S8", "S9"):
        run = _closed_loop(key)
        mask = run["t"] >= 0.5
        err = np.abs(run["mpc"]["fz_true"][mask] - run["mpc"]["fz_hat"][mask])
        per_scn[key] = {
            "rmse_N": np.sqrt(np.mean(err ** 2, axis=0)),
            "p95_N": np.percentile(err, 95, axis=0),
            "p99_N": np.percentile(err, 99, axis=0),
            "max_N": np.max(err, axis=0),
            "coverage_|e|<=100N": float(np.mean(err <= DELTA_FZ_ERR_PAPER)),
        }
        worst_p95 = max(worst_p95, float(np.max(per_scn[key]["p95_N"])))
    carsim = {}
    logs = sorted(REPO.glob("results/phase-7.3_carsim_sto-validation_*/log.txt"))
    if logs:
        for line in logs[-1].read_text(encoding="utf-8").splitlines():
            if line.startswith(("max_rmse_n", "lambda_1", "lambda_2")):
                key, value = line.split(":", 1)
                carsim[key] = float(value)
    status = "FAIL" if worst_p95 > DELTA_FZ_ERR_PAPER else "PASS"
    finding = (
        f"Worst-wheel P95 STO error is {worst_p95:.0f} N in the paper's own closed loop (S8/S9) against a 100 N "
        f"tightening; CarSim RMSE is {carsim.get('max_rmse_n', float('nan')):.0f} N. Proposition 1's premise "
        "|F_z - F_hat_z| <= dF_err does not hold most of the time; recalibrate dF_err and report coverage."
        if status == "FAIL"
        else f"P95 error {worst_p95:.0f} N is within the 100 N bound."
    )
    return status, finding, {"corners": list(CORNER_NAMES), "analytical": per_scn, "carsim_phase_7_3": carsim}


def c12_sto_rate_capacity():
    """Super-twisting needs |d dot| < m_u * lambda_2 (roughly); compare with the true dF_z/dt."""
    obs, m_u = _observer(), _vehicle().m_u
    capacity = m_u * obs.lambda_2
    rates = {}
    for key in ("S8", "S9"):
        fz = _closed_loop(key)["mpc"]["fz_true"]
        rates[key] = float(np.max(np.abs(np.gradient(fz, DT, axis=0))))
    worst = max(rates.values())
    status = "FAIL" if worst > capacity else "PASS"
    finding = (
        f"Max true |dF_z/dt| = {worst / 1e3:.0f} kN/s vs the tracking capacity m_u*lambda_2 = {capacity / 1e3:.2f} kN/s "
        f"(lambda_2 = {obs.lambda_2:g}). Assumption 4 is violated during the S9 bump, so the paper must distinguish ideal "
        "finite-time convergence from practical, bounded-error convergence (R2.T2) and quantify the lag."
        if status == "FAIL"
        else "Load rate within the STO tracking capacity."
    )
    return status, finding, {"capacity_N_per_s": capacity, "max_dFz_dt_N_per_s": rates}


def c13_sto_gain_consistency():
    """Observer gains used by the paper's experiments should be one documented set."""
    sets: dict[str, list[str]] = {}
    default = _observer()
    sets.setdefault(f"({default.lambda_1:g}, {default.lambda_2:g})", []).append("configs/observer_default.yaml (S1-S9, ablation)")
    pattern = re.compile(r"ObserverParams\(\s*lambda_1=([\d.e+]+),\s*lambda_2=([\d.e+]+)")
    for path in sorted((REPO / "src/risk_aware_active_suspension/scenarios").glob("*.py")):
        for l1, l2 in pattern.findall(path.read_text(encoding="utf-8")):
            sets.setdefault(f"({float(l1):g}, {float(l2):g})", []).append(path.name)
    status = "FAIL" if len(sets) > 1 else "PASS"
    finding = (
        f"{len(sets)} different (lambda_1, lambda_2) sets are used across the experiments. The paper reports (20, 75) "
        "and (50, 500) for CarSim; pick one set with a documented gain-noise trade-off."
    )
    return status, finding, {"gain_sets": sets}


def c14_tables_2_3_consistency():
    """Same scenario, same controller -> same numbers in Tables 2 and 3."""
    t2, t3 = _table2(), _table3()
    diffs = {}
    for key in sorted(set(t2) & set(t3)):
        row = {}
        for col in ("comfort_rho", "comfort_heave", "mpc_rho", "mpc_heave"):
            a, b = t2[key][col], t3[key][col]
            if np.isfinite(a) and np.isfinite(b) and abs(a - b) > 5e-4:
                row[col] = {"table2": a, "table3": b}
        if row:
            diffs[key] = row
    status = "FAIL" if diffs else "PASS"
    finding = (
        "Tables 2 and 3 disagree for identical scenario/controller pairs (they come from different runs); regenerate "
        "both from a single run."
        if diffs
        else "Tables 2 and 3 agree."
    )
    return status, finding, {"differences": diffs}


def c15_single_qp_tuning():
    values = sweep.Q_P_MAX_BY_RISK
    status = "FAIL" if len(set(values.values())) > 1 else "PASS"
    finding = (
        "q_p^max is chosen per risk group (low/medium/high), i.e., the controller is told the scenario's risk level "
        "in advance. Use one tuning for all scenarios."
    )
    return status, finding, {"Q_P_MAX_BY_RISK": values}


def c16_baseline_information_parity():
    """Comfort baseline should see the same horizon and preview as Risk-MPC (Comfort-MPC)."""
    params = [p for p in inspect.signature(FullCarComfortQP.compute).parameters if p not in ("self", "_", "__")]
    risk_params = [p for p in inspect.signature(FullCarRiskMPC.compute).parameters if p not in ("self", "_", "__")]
    status = "FAIL"
    finding = (
        "The only analytical baseline (Comfort-QP) is a one-step LQR-type QP that receives only the state "
        f"(compute{tuple(params)}), while Risk-MPC uses N_p = 10 with road and acceleration preview. Part of the gain "
        "may come from preview rather than from the risk mechanism. Add Comfort-MPC (same horizon and preview), "
        "passive, and road-holding baselines; for R2.4 also a quasi-static VLR baseline and an alternative observer."
    )
    return status, finding, {"comfort_qp_inputs": params, "risk_mpc_inputs": risk_params, "risk_mpc_horizon": 10}


def c17_mass_bookkeeping():
    v = _vehicle()
    plant = _plant()
    static_sum = float(np.sum(plant.static_loads()))
    total_with_unsprung = (v.m + 4 * v.m_u) * GRAVITY
    status = "FAIL" if abs(static_sum - total_with_unsprung) > 1.0 else "PASS"
    finding = (
        f"m = {v.m:g} kg is used both as sprung mass (body dynamics, Sec. V-A) and as total mass (eqs. 8-10). Static "
        f"loads sum to {static_sum:.0f} N, omitting the 4 x {v.m_u:g} kg unsprung mass ({total_with_unsprung:.0f} N). "
        "Define m_s and m = m_s + 4 m_u consistently (R1.2, R1.4)."
    )
    return status, finding, {"m_kg": v.m, "m_u_kg": v.m_u, "sum_static_N": static_sum, "(m+4m_u)g_N": total_with_unsprung}


def c18_sign_conventions():
    plant = _plant()
    xy = dict(zip(CORNER_NAMES, plant.corner_xy))
    geometry_ok = xy["FL"][0] > 0 and xy["FL"][1] > 0 and xy["FR"][1] < 0 and xy["RL"][0] < 0
    x_turn, fz_turn = _steady_state(0.0, 4.0)
    x_brake, fz_brake = _steady_state(-6.0, 0.0)
    static = plant.static_loads()
    checks = {
        "corner coordinates (x fwd, y left)": geometry_ok,
        "left turn (+a_y): phi > 0 (left side up)": bool(x_turn[2] > 0),
        "left turn: right wheels gain load": bool(fz_turn[1] > static[1] and fz_turn[3] > static[3]),
        "braking (a_x<0): theta < 0 (nose down)": bool(x_brake[4] < 0),
        "braking: front wheels gain load": bool(fz_brake[0] > static[0] and fz_brake[2] < static[2]),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    finding = (
        "Eq. (3) conventions are consistent with the plant: z_ij = z_s + x_ij theta + y_ij phi with x forward, y left, "
        "phi > 0 raising the left side, theta > 0 raising the front."
        if status == "PASS"
        else "Sign convention inconsistency detected."
    )
    return status, finding, {"corner_xy": {k: list(v) for k, v in xy.items()}, "checks": checks}


def c19_time_scales():
    v, plant = _vehicle(), _plant()
    k_f = plant.corner_k[0]
    f_hop = np.sqrt((k_f + v.k_t) / v.m_u) / (2 * np.pi)
    f_heave = np.sqrt(sum(plant.corner_k) * v.k_t / (sum(plant.corner_k) + 4 * v.k_t) / v.m) / (2 * np.pi)
    return "INFO", (
        f"Wheel-hop mode ~{f_hop:.1f} Hz: a road-induced load dip develops within a quarter period of "
        f"~{1000 / (4 * f_hop):.0f} ms. Use this (and the S9 trace) to support the 'tens of milliseconds' claim instead of ref. [8]."
    ), {
        "wheel_hop_Hz": f_hop,
        "quarter_period_ms": 1000 / (4 * f_hop),
        "body_heave_Hz_approx": f_heave,
        "roll_Hz": plant.analytical_roll_natural_frequency() / (2 * np.pi),
        "pitch_Hz": plant.analytical_pitch_natural_frequency() / (2 * np.pi),
    }


def c20_timing_scope():
    run = _closed_loop("S9")
    solve = run["mpc"]["solve_time"]
    solve = solve[solve > 0] * 1e3
    wall = run["compute_wall_s"] * 1e3
    try:
        import osqp

        osqp_version = getattr(osqp, "__version__", "unknown")
    except Exception:  # pragma: no cover
        osqp_version = "unknown"
    return "INFO", (
        "Reported timing is OSQP solve() only. The full controller call (cost/constraint build + update + solve) "
        f"is P95 {np.percentile(wall, 95):.2f} ms vs solve-only P95 {np.percentile(solve, 95):.2f} ms on this machine. "
        "Report both, plus the hardware below (R2.T4)."
    ), {
        "machine": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "osqp": osqp_version,
        "solve_only_ms": {"median": float(np.median(solve)), "p95": float(np.percentile(solve, 95))},
        "full_compute_ms": {"median": float(np.median(wall)), "p95": float(np.percentile(wall, 95))},
    }


def c21_acceleration_source():
    names = {f.name for f in fields(sweep.Phase6Scenario)}
    steering = sorted(n for n in names if re.search(r"steer|delta|yaw", n))
    status = "FAIL" if not steering else "PASS"
    finding = (
        "a_x(t), a_y(t) are prescribed smooth profiles (_smooth_step / lane_change_a_y); no steering input, yaw rate "
        "or planar model exists in the analytical scenarios, while Sec. II-E describes a bicycle model driven by "
        "delta_f. Add a steering-driven planar model (a_y = v_y_dot + v_x r in the body frame) or rewrite Sec. II-E."
    )
    return status, finding, {"scenario_fields": sorted(names), "steering_related_fields": steering}


def c22_prediction_model_vs_plant():
    """The MPC's body-acceleration input matrix must match the plant's inertial reaction."""
    v, plant = _vehicle(), _plant()
    acc = np.array([1.0, 1.0])
    plant_resp = plant.derivative(np.zeros(14), np.zeros(4), None, body_acc=acc)
    mpc_resp = _body_acc_input_matrix(v) @ acc
    rows = {"roll accel (row 3)": (float(plant_resp[3]), float(mpc_resp[3])), "pitch accel (row 5)": (float(plant_resp[5]), float(mpc_resp[5]))}
    mismatched = [k for k, (p, m) in rows.items() if abs(p - m) > 1e-9]
    status = "FAIL" if mismatched else "PASS"
    finding = (
        f"Sign mismatch in {', '.join(mismatched)}: the plant applies +m h a_y / I_x (changed in commit 3923990) but "
        "the MPC prediction still uses -m h a_y / I_x, so the controller predicts lateral load transfer in the "
        "opposite direction. Fix before any rerun; check which sign produced the paper numbers (C23)."
        if mismatched
        else "Prediction model matches the plant."
    )
    return status, finding, {"plant_vs_mpc": rows}


def c23_reproduce_paper_numbers():
    """Re-run S7-S9 with the current code and compare with Table 3."""
    t3 = _table3()
    rows, bad = {}, []
    for key in ("S7", "S8", "S9"):
        s = _closed_loop(key)["summary"]
        now = {"comfort_rho": s["comfort_peak_rho"], "mpc_rho": s["mpc_peak_rho"], "comfort_heave": s["comfort_heave_rms"], "mpc_heave": s["mpc_heave_rms"]}
        rows[key] = {col: {"paper": t3[key][col], "current_code": now[col]} for col in now}
        if abs(now["comfort_rho"] - t3[key]["comfort_rho"]) > 0.01 or abs(now["mpc_rho"] - t3[key]["mpc_rho"]) > 0.01:
            bad.append(key)
    status = "FAIL" if bad else "PASS"
    finding = (
        f"Current code does not reproduce Table 3 peak rho for {', '.join(bad)} (tolerance 0.01)."
        if bad
        else "Current code reproduces the Table 3 peaks for S7-S9."
    )
    return status, finding, {"rows": rows, "not_reproduced": bad}


CHECKS: tuple[Check, ...] = (
    Check("C01", "Tire-force demand satisfies force balance", ("R2.1", "SDG.1"), c01_force_balance),
    Check("C02", "Scenarios are physically drivable (|a| <= mu g)", ("R2.1", "SDG.1"), c02_maneuver_feasibility),
    Check("C03", "Reported peak rho respects |a|/(mu g)", ("R2.1", "SDG.1"), c03_reported_rho_vs_bound),
    Check("C04", "Eq. (15) keeps wheel-specific utilization", ("R2.2", "R3.3", "R3.4", "R1.1"), c04_eq15_cancels_wheel_dependence),
    Check("C05", "Demand split consistent with eq. (10)", ("R1.4", "R2.2"), c05_demand_split_vs_eq10),
    Check("C06", "Eqs. (8)-(10) match the plant steady state", ("R1.4", "SDG.2"), c06_eq10_vs_plant_steady_state),
    Check("C07", "F_bar/d_z decomposition as in eqs. (11)-(12)", ("R1.4", "R1.5"), c07_residual_absorbs_load_transfer),
    Check("C08", "MPC prediction handles time-varying inputs (eq. 41)", ("R2.3", "R3.10", "R3.7", "SDG.3"), c08_prediction_handles_time_varying_inputs),
    Check("C09", "Implemented constraints match eqs. (28)-(30)", ("R2.3", "R2.T5", "R3.5"), c09_constraint_set),
    Check("C10", "STO residual not double counted in the prediction", ("R2.4",), c10_residual_double_counting),
    Check("C11", "STO error within the 100 N tightening", ("R2.4", "R1.6"), c11_sto_error_vs_bound, slow=True),
    Check("C12", "Load rate within STO tracking capacity", ("R1.6", "R2.T2"), c12_sto_rate_capacity, slow=True),
    Check("C13", "One observer gain set across experiments", ("R1.6",), c13_sto_gain_consistency),
    Check("C14", "Tables 2 and 3 consistent", ("R2.T1", "SDG.4"), c14_tables_2_3_consistency),
    Check("C15", "Single q_p tuning for all scenarios", ("SDG.8", "R2.T5"), c15_single_qp_tuning),
    Check("C16", "Baseline has the same horizon and preview", ("R2.4", "R2.T3", "SDG.7"), c16_baseline_information_parity),
    Check("C17", "Mass bookkeeping (m vs m_s, static loads)", ("R1.2", "R1.4", "SDG.2"), c17_mass_bookkeeping),
    Check("C18", "Sign conventions of eq. (3)", ("R3.2", "SDG.2"), c18_sign_conventions),
    Check("C19", "Time scales (wheel hop, body modes)", ("R1.3", "R2.Q4"), c19_time_scales),
    Check("C20", "Timing: hardware, solve vs full call", ("R2.T4", "SDG.6"), c20_timing_scope, slow=True),
    Check("C21", "a_x, a_y generated from steering/planar model", ("R1.5", "R3.4", "R3.6", "SDG.5"), c21_acceleration_source),
    Check("C22", "MPC prediction model matches the plant", ("R1.5", "SDG.2", "SDG.5"), c22_prediction_model_vs_plant),
    Check("C23", "Current code reproduces Table 3 (S7-S9)", ("R2.T1", "R3.11", "SDG.4"), c23_reproduce_paper_numbers, slow=True),
)


def run_check(check: Check) -> CheckResult:
    t0 = time.perf_counter()
    try:
        status, finding, evidence = check.func()
    except Exception as exc:  # report, do not abort the audit
        status, finding, evidence = "ERROR", f"{type(exc).__name__}: {exc}", {}
    return CheckResult(
        check_id=check.check_id,
        title=check.title,
        reviewer_items=list(check.reviewer_items),
        status=status,
        finding=finding,
        evidence=_r(evidence),
        runtime_s=round(time.perf_counter() - t0, 2),
    )
