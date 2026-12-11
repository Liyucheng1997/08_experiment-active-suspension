"""Physics invariants that every experiment must satisfy (revision audit, Nov 2026).

These tests check consistency with physics, not that results reach a target.
They exist because the submitted results passed every result-oriented
acceptance check while violating force balance (reviewer comment R2.1); see
docs/review/REVIEW_ITEMS.md.

Known violations in the legacy paper pipeline (``risk_mpc_scenario_sweep``)
are marked ``xfail(strict=True)``: they document the defect, and the strict flag
makes the test fail loudly once the defect is fixed, so the marker gets removed.
"""
from __future__ import annotations

import numpy as np
import pytest

from risk_aware_active_suspension.controllers.risk_mpc import (
    FullCarRiskMPC,
    _body_acc_input_matrix,
    discretize_full_car,
)
from risk_aware_active_suspension.controllers.risk_qp import RiskQPParams
from risk_aware_active_suspension.controllers.risk_weights import RiskWeightParams
from risk_aware_active_suspension.plants.full_car import FullCar
from risk_aware_active_suspension.review import checks
from risk_aware_active_suspension.review import novelty_feasibility as nf
from risk_aware_active_suspension.scenarios import risk_mpc_scenario_sweep as legacy
from risk_aware_active_suspension.utils.config import lqr_from_yaml

GRAVITY = 9.81
FR, RR = 1, 3  # right wheels in (FL, FR, RL, RR)


@pytest.fixture
def plant(default_vehicle) -> FullCar:
    return FullCar(default_vehicle)


@pytest.fixture
def lqr(repo_root):
    return lqr_from_yaml(repo_root / "configs" / "controller_default.yaml")


def _mpc(vehicle, lqr, horizon: int = 10) -> FullCarRiskMPC:
    risk = RiskWeightParams(kappa_rho=0.0, q_p_max=0.0)
    return FullCarRiskMPC(vehicle, lqr, risk, RiskQPParams(enforce_rate=False), horizon=horizon)


def _steady_state(plant: FullCar, a_x: float, a_y: float) -> tuple[np.ndarray, np.ndarray]:
    g_vec = plant.derivative(np.zeros(14), np.zeros(4), None, body_acc=np.array([a_x, a_y]))
    x_ss = np.linalg.solve(plant.A, -g_vec)
    return x_ss, plant.tire_normal_forces(x_ss, np.zeros(4))


# ---------------------------------------------------------------------------
# 1. Plant and controller model agree
# ---------------------------------------------------------------------------


def test_mpc_body_acceleration_input_matches_plant(default_vehicle, plant) -> None:
    """The MPC must predict load transfer in the same direction as the plant (audit C22)."""
    for acc in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
        plant_resp = plant.derivative(np.zeros(14), np.zeros(4), None, body_acc=acc)
        np.testing.assert_allclose(_body_acc_input_matrix(default_vehicle) @ acc, plant_resp, atol=1e-12)


def test_mpc_discrete_model_matches_one_plant_step(default_vehicle, plant, lqr) -> None:
    """ZOH model used by the MPC = one plant step with held inputs (up to RK4 error)."""
    rng = np.random.default_rng(0)
    pm = discretize_full_car(default_vehicle, lqr.T_s)
    x = rng.normal(scale=[0.01, 0.05, 0.005, 0.02, 0.005, 0.02] + [0.003, 0.05] * 4)
    u, w, acc = rng.uniform(-2000, 2000, 4), rng.normal(scale=0.005, size=4), np.array([-3.0, 4.0])
    x_plant = x.copy()
    for _ in range(5):  # plant integrates at 1 ms, controller samples at 5 ms
        x_plant = plant.step(x_plant, w, lqr.T_s / 5, u=u, body_acc=acc)
    x_model = pm.A_d @ x + pm.B_d @ u + pm.E_d @ w + pm.G_d @ acc
    np.testing.assert_allclose(x_model, x_plant, rtol=1e-4, atol=1e-7)


def test_stacked_prediction_handles_time_varying_inputs(default_vehicle, lqr) -> None:
    """Margin/cost rows use the stacked prediction, exact for any input sequence (audit C08)."""
    assert checks.c08_prediction_handles_time_varying_inputs()[0] == "PASS"


def test_model_prediction_without_residual_tracks_the_plant(default_vehicle, plant, lqr) -> None:
    """With the measured state, the model alone predicts F_z over the horizon; adding the
    observer residual on top would count the same deviation twice (audit C10)."""
    sc = next(s for s in nf.SCENARIOS if s.name.startswith("P1"))
    inp = nf.build_inputs(plant, sc)
    n, steps = len(inp["t"]), 5
    states = np.zeros((n, 14))
    for i in range(n - 1):
        states[i + 1] = plant.step(states[i], inp["roads"][i], nf.DT, u=np.zeros(4))
    fz = plant.batch_tire_normal_forces(states, inp["roads"])
    mpc = _mpc(default_vehicle, lqr)
    errors = []
    for k in range(1000, n - 12 * steps, 250):
        idx = k + steps * np.arange(mpc.horizon)
        _, const = mpc._physical_fz_prediction_affine(
            x0=states[k], road_h=inp["roads"][idx], body_acc_h=np.zeros((mpc.horizon, 2)), fz_residual_h=None
        )
        errors.append(np.abs(const.reshape(mpc.horizon, 4) - fz[idx + steps]).mean())
    assert np.mean(errors) < 150.0


@pytest.mark.xfail(strict=True, reason="legacy runner adds the STO residual on top of the model prediction (audit C10)")
def test_legacy_runner_does_not_double_count_the_residual() -> None:
    assert checks.c10_residual_double_counting()[0] == "PASS"


# ---------------------------------------------------------------------------
# 2. Load transfer and sign conventions
# ---------------------------------------------------------------------------


def test_static_loads_carry_the_weight(default_vehicle, plant) -> None:
    assert np.sum(plant.static_loads()) == pytest.approx(default_vehicle.m * GRAVITY, rel=1e-12)


@pytest.mark.parametrize("a_x, a_y", [(0.0, 4.0), (-6.0, 0.0), (-6.0, 5.0), (3.0, -4.0)])
def test_steady_state_matches_quasi_static_eqs_8_10(plant, a_x: float, a_y: float) -> None:
    """Eqs. (8)-(10) equal the plant steady state within 2 % of the transferred load (audit C06)."""
    _, fz_dyn = _steady_state(plant, a_x, a_y)
    fz_qs = plant.normal_loads_quasi_static(a_x, a_y)
    transfer = np.max(np.abs(fz_qs - plant.static_loads()))
    assert np.max(np.abs(fz_dyn - fz_qs)) <= 0.02 * transfer
    assert np.sum(fz_dyn) == pytest.approx(np.sum(plant.static_loads()), rel=1e-9)  # transfer, not creation


def test_sign_conventions_eq_3(plant) -> None:
    """+a_y (left turn) rolls phi > 0 and loads the right wheels; braking pitches nose-down and loads the front."""
    static = plant.static_loads()
    x_turn, fz_turn = _steady_state(plant, 0.0, 4.0)
    assert x_turn[2] > 0 and fz_turn[FR] > static[FR] and fz_turn[RR] > static[RR]
    x_brake, fz_brake = _steady_state(plant, -6.0, 0.0)
    assert x_brake[4] < 0 and fz_brake[0] > static[0] and fz_brake[2] < static[2]


# ---------------------------------------------------------------------------
# 3. Tire-force demand: force balance, utilization bound, feasibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sc", nf.SCENARIOS, ids=lambda s: s.name)
def test_demand_satisfies_force_balance(plant, default_vehicle, sc) -> None:
    """sum_ij |F_c,ij| = m |a| at every instant (R2.1)."""
    inp = nf.build_inputs(plant, sc)
    demand = np.array([nf.tire_demand(fz, a) for fz, a in zip(inp["fz_qs"], inp["a_mag"])])
    np.testing.assert_allclose(demand.sum(axis=1), default_vehicle.m * inp["a_mag"], rtol=1e-9, atol=1e-6)


@pytest.mark.parametrize("sc", nf.SCENARIOS, ids=lambda s: s.name)
def test_scenario_is_drivable_and_risk_comes_from_dynamics(plant, sc) -> None:
    """Quasi-static utilization |a|/(mu g) <= rho_safe: the maneuver itself is feasible, and
    any excursion above rho_safe is caused by load dynamics, which is what the controller targets."""
    inp = nf.build_inputs(plant, sc)
    assert np.max(inp["a_mag"]) / (sc.mu * GRAVITY) <= nf.RHO_SAFE


def test_peak_utilization_respects_the_physical_lower_bound() -> None:
    """max_ij rho_ij >= sum F_c / (mu sum F_z) at every instant (the bound R2.1 used for S6)."""
    sc = next(s for s in nf.SCENARIOS if s.name.startswith("P7"))
    run = nf.simulate(sc, nf.ControllerSpec("Passive", "passive"))
    plant = FullCar(nf.from_yaml(nf.REPO / "configs/vehicle_default.yaml"))
    inp = nf.build_inputs(plant, sc)
    demand = np.array([nf.tire_demand(fz, a) for fz, a in zip(inp["fz_qs"], inp["a_mag"])])
    bound = demand.sum(axis=1) / (sc.mu * run["fz"].sum(axis=1))
    assert np.all(run["rho_max"] >= bound - 1e-9)


_LEGACY_BROKEN = {"S2", "S3", "S4", "S6", "S7", "S8"}  # audit C01: constant demand tuples


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(s, marks=pytest.mark.xfail(strict=True, reason="legacy constant demand tuple violates force balance (R2.1, audit C01)"))
        if s.name[:2] in _LEGACY_BROKEN else s
        for s in legacy.PHASE6_SCENARIOS
    ],
    ids=lambda s: s.name,
)
def test_legacy_paper_scenarios_force_balance(plant, default_vehicle, spec) -> None:
    _, _, a_x, a_y, f_c = legacy._build_inputs(plant, spec, 0.001)
    a_mag = np.hypot(a_x, a_y)
    assert np.all(f_c.sum(axis=1) >= 0.95 * default_vehicle.m * a_mag)


@pytest.mark.xfail(strict=True, reason="S6 and S8 exceed the friction limit with consistent forces (R2.1, audit C02)")
def test_legacy_paper_scenarios_are_drivable() -> None:
    assert checks.c02_maneuver_feasibility()[0] == "PASS"
