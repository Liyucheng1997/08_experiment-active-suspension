"""Why does the STO help so little? Estimation-only sweep (revision, Nov 2026).

For several scenarios of ``novelty_feasibility`` the passive plant is simulated
once; every estimator is then run on the same signals, with and without
measurement noise on the unsprung-velocity channel v_u (in a vehicle it is
reconstructed from body IMU rates and differentiated stroke, eq. 6).

Estimators of the total normal load F_z:

* ``qs``        quasi-static eqs. (8)-(10) only (no observer)
* ``sto``       STO on the full deviation F_z - F_z0 (as implemented, check C07)
* ``sto_qs``    STO on the residual only, F_hat = F_qs + d_hat (paper eqs. 11-12)
* ``lin``       linear observer / steady-state KF with the same model as sto_qs,
                gains L1 = 2 zeta w, L2 = w^2 (bandwidth w)

Run::

    python -m risk_aware_active_suspension.review.sto_diagnosis
"""
from __future__ import annotations

import csv
import dataclasses
import itertools
import os
import sys
from datetime import datetime

import numpy as np

from risk_aware_active_suspension.plants.full_car import FullCar
from risk_aware_active_suspension.review.novelty_feasibility import DT, REPO, SCENARIOS, build_inputs
from risk_aware_active_suspension.scenarios.risk_mpc_residual_prediction import _full_car_corner_phi_known
from risk_aware_active_suspension.utils.config import from_yaml

SCENARIO_KEYS = ("P2", "P3", "P5", "P7", "P8")
NOISE_LEVELS = (0.0, 0.005, 0.01)  # std of v_u measurement noise [m/s], white at 1 kHz
STO_L1 = (20.0, 50.0, 150.0, 400.0)
STO_L2 = (75.0, 500.0, 2000.0, 10000.0, 40000.0)
STO_EPS = (0.02, 0.005)
LIN_W = (30.0, 60.0, 120.0, 250.0, 500.0)


def _scenario(key: str):
    if key == "P8sharp":  # same corner + bump, but a 12 ms instead of 30 ms bump (steeper load rate)
        base = next(s for s in SCENARIOS if s.name.startswith("P8"))
        return dataclasses.replace(base, name="P8sharp_corner_bump12ms", bump_duration=0.012)
    return next(s for s in SCENARIOS if s.name.startswith(key))


def passive_run(plant: FullCar, key: str, true_plant: FullCar | None = None) -> dict[str, np.ndarray]:
    """Simulate ``true_plant`` (default: ``plant``); the observer's known term uses the nominal ``plant``."""
    truth = true_plant or plant
    inp = build_inputs(plant, _scenario(key))
    n = len(inp["t"])
    states = np.zeros((n, 14))
    for k in range(n - 1):
        states[k + 1] = truth.step(states[k], inp["roads"][k], DT, u=np.zeros(4), body_acc=np.array([inp["a_x"][k], inp["a_y"][k]]))
    fz = truth.batch_tire_normal_forces(states, inp["roads"])
    phi = np.array([[_full_car_corner_phi_known(plant, s, np.zeros(4), c) for c in range(4)] for s in states])
    return {"t": inp["t"], "states": states, "fz": fz, "fz_qs": inp["fz_qs"], "phi": phi}


def run_estimator(kind: str, params: tuple, run: dict[str, np.ndarray], plant: FullCar, noise: float, seed: int = 0) -> np.ndarray:
    m_u = plant.params.m_u
    static = plant.static_loads()
    n = len(run["t"])
    rng = np.random.default_rng(seed)
    v_meas = run["states"][:, [7, 9, 11, 13]] + rng.normal(scale=noise, size=(n, 4)) if noise > 0 else run["states"][:, [7, 9, 11, 13]]
    if kind == "qs":
        return run["fz_qs"].copy()
    use_qs = kind in ("sto_qs", "lin")
    base = run["fz_qs"] if use_qs else np.tile(static, (n, 1))
    phi = run["phi"] + (base - static) / m_u  # known part includes F_qs - F0 when the residual form is used
    v_hat = v_meas[0].copy()
    chi = np.zeros(4)
    out = np.zeros((n, 4))
    # Optional internal sub-stepping: the measurement is held for one 1 ms sample while
    # the observer integrates with DT / n_sub (cheap: a few flops per corner).
    n_sub = int(params[3]) if kind != "lin" and len(params) > 3 else (int(params[1]) if kind == "lin" and len(params) > 1 else 1)
    h = DT / n_sub
    for k in range(n):
        for _ in range(n_sub):
            e = v_meas[k] - v_hat
            if kind == "lin":
                w = params[0]
                v_dot = phi[k] + chi + 2.0 * 0.7 * w * e
                chi_dot = w * w * e
            else:
                l1, l2, eps = params[:3]
                s = np.clip(e / eps, -1.0, 1.0)
                v_dot = phi[k] + chi + l1 * np.sqrt(np.abs(e)) * s
                chi_dot = l2 * s
            v_hat = v_hat + h * v_dot
            chi = chi + h * chi_dot
        out[k] = base[k] + m_u * chi
        if not np.all(np.isfinite(out[k])) or np.max(np.abs(out[k])) > 1e6:
            out[k:] = np.nan
            break
    return out


def score(est: np.ndarray, run: dict[str, np.ndarray]) -> dict[str, float]:
    w = run["t"] >= 0.5
    if np.any(~np.isfinite(est[w])):
        return {"rmse": np.inf, "p95": np.inf, "dip_rmse": np.inf, "dip_capture": 0.0}
    err = est[w] - run["fz"][w]
    true_dyn = run["fz"][w] - run["fz_qs"][w]
    est_dyn = est[w] - run["fz_qs"][w]
    dip = true_dyn < -0.15 * run["fz_qs"][w]  # load more than 15% below its quasi-static value
    capture = float(np.sum(est_dyn[dip] * true_dyn[dip]) / max(np.sum(true_dyn[dip] ** 2), 1e-9)) if np.any(dip) else float("nan")
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "p95": float(np.percentile(np.abs(err), 95)),
        "dip_rmse": float(np.sqrt(np.mean(err[dip] ** 2))) if np.any(dip) else float("nan"),
        "dip_capture": capture,  # 1 = dips fully reproduced, 0 = invisible (like qs)
    }


_RUNS: dict[str, dict[str, np.ndarray]] = {}
_PLANT: FullCar | None = None


def _init() -> None:
    global _RUNS, _PLANT
    _PLANT = FullCar(from_yaml(REPO / "configs/vehicle_default.yaml"))
    _RUNS = {k: passive_run(_PLANT, k) for k in SCENARIO_KEYS}


def _evaluate(job: tuple[str, tuple, float]) -> dict:
    kind, params, noise = job
    per = [score(run_estimator(kind, params, _RUNS[k], _PLANT, noise), _RUNS[k]) for k in SCENARIO_KEYS]
    return {
        "kind": kind,
        "params": "/".join(f"{p:g}" for p in params),
        "noise": noise,
        "rmse": float(np.mean([p["rmse"] for p in per])),
        "p95": float(np.mean([p["p95"] for p in per])),
        "dip_rmse": float(np.nanmean([p["dip_rmse"] for p in per])),
        "dip_capture": float(np.nanmean([p["dip_capture"] for p in per])),
    }


def main() -> None:
    import os
    from concurrent.futures import ProcessPoolExecutor

    configs = [("qs", ())]
    if os.environ.get("STO_SWEEP", "coarse") == "coarse":
        configs += [("sto", p) for p in itertools.product(STO_L1, STO_L2, STO_EPS)]
        configs += [("sto_qs", p) for p in itertools.product(STO_L1, STO_L2, STO_EPS)]
        configs += [("lin", (w,)) for w in LIN_W]
    else:  # fine: lambda_1 = c sqrt(lambda_2), boundary layer, sub-stepping
        configs += [("sto", (20.0, 75.0, 0.02, 1))]
        for l2, c, eps, nsub in itertools.product((3000.0, 10000.0, 30000.0), (1.5, 2.5), (0.02, 0.05, 0.1), (1, 10)):
            configs.append(("sto_qs", (c * np.sqrt(l2), l2, eps, nsub)))
        configs += [("lin", (w, nsub)) for w in (250.0, 500.0, 800.0) for nsub in (1, 10)]
    jobs = [(kind, params, noise) for kind, params in configs for noise in NOISE_LEVELS]
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 4), initializer=_init) as pool:
        rows = list(pool.map(_evaluate, jobs, chunksize=4))
    out = REPO / "results" / f"sto_diagnosis_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for noise in NOISE_LEVELS:
        print(f"\n== v_u noise std {noise} m/s  (mean over {', '.join(SCENARIO_KEYS)})")
        sub = [r for r in rows if r["noise"] == noise]
        paper = next(r for r in sub if r["kind"] == "sto" and r["params"].startswith("20/75/0.02"))
        show = [next(r for r in sub if r["kind"] == "qs"), paper]
        for kind in ("sto", "sto_qs", "lin"):
            show += sorted((r for r in sub if r["kind"] == kind and np.isfinite(r["rmse"])), key=lambda r: r["rmse"])[:3]
        for r in show:
            print(f"  {r['kind']:7s} {r['params']:16s} rmse={r['rmse']:7.1f} p95={r['p95']:7.1f} "
                  f"dip_rmse={r['dip_rmse']:7.1f} dip_capture={r['dip_capture']:.2f}")
    print(f"\nwrote {out}")


# ---------------------------------------------------------------------------
# Parameter mismatch: plant differs from the observer's nominal model
# ---------------------------------------------------------------------------

MISMATCH_CASES = {
    "nominal": {},
    "m_u -20%": {"m_u": 0.8},
    "m_u +20%": {"m_u": 1.2},
    "k_s +20%": {"k_s": 1.2},
    "c_s +30%": {"c_s": 1.3},
    "k_t -15%": {"k_t": 0.85},
    "combined": {"m_u": 0.8, "k_s": 1.2, "c_s": 1.3, "k_t": 0.85},
}
MISMATCH_SCENARIOS = ("P2", "P3", "P5", "P7", "P8", "P8sharp")
MISMATCH_ESTIMATORS = (
    ("qs", ()),
    ("sto_qs", (150.0, 3000.0, 0.05, 10)),
    ("sto_qs", (250.0, 10000.0, 0.05, 10)),
    ("sto_qs", (433.0, 30000.0, 0.05, 10)),
    ("lin", (250.0,)),
    ("lin", (500.0,)),
)
MISMATCH_NOISE = 0.005
_MRUNS: dict[tuple[str, str], dict[str, np.ndarray]] = {}


def _perturbed(nominal, scale: dict[str, float]):
    return dataclasses.replace(nominal, **{k: getattr(nominal, k) * v for k, v in scale.items()})


def _init_mismatch() -> None:
    global _MRUNS, _PLANT
    nominal = from_yaml(REPO / "configs/vehicle_default.yaml")
    _PLANT = FullCar(nominal)
    _MRUNS = {
        (case, key): passive_run(_PLANT, key, FullCar(_perturbed(nominal, scale)))
        for case, scale in MISMATCH_CASES.items()
        for key in MISMATCH_SCENARIOS
    }


def _evaluate_mismatch(job: tuple[str, str, tuple]) -> list[dict]:
    case, kind, params = job
    rows = []
    for key in MISMATCH_SCENARIOS:
        s = score(run_estimator(kind, params, _MRUNS[(case, key)], _PLANT, MISMATCH_NOISE), _MRUNS[(case, key)])
        rows.append({"case": case, "scenario": key, "kind": kind, "params": "/".join(f"{p:g}" for p in params), **s})
    return rows


def mismatch_main() -> None:
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(case, kind, params) for case in MISMATCH_CASES for kind, params in MISMATCH_ESTIMATORS]
    with ProcessPoolExecutor(max_workers=12, initializer=_init_mismatch) as pool:
        rows = [r for chunk in pool.map(_evaluate_mismatch, jobs) for r in chunk]
    out = REPO / "results" / f"sto_mismatch_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "mismatch.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels = [f"{k} {'/'.join(f'{p:g}' for p in pr)}" for k, pr in MISMATCH_ESTIMATORS]
    for title, keys in (("mean over P2,P3,P5,P7,P8", MISMATCH_SCENARIOS[:-1]), ("P8sharp (12 ms bump)", ("P8sharp",))):
        for metric in ("rmse", "dip_capture"):
            print(f"\n== {metric}, {title}, v_u noise {MISMATCH_NOISE} m/s")
            print("  " + " " * 10 + "".join(f"{lbl:>22s}" for lbl in labels))
            for case in MISMATCH_CASES:
                vals = []
                for kind, params in MISMATCH_ESTIMATORS:
                    p = "/".join(f"{x:g}" for x in params)
                    sel = [r[metric] for r in rows if r["case"] == case and r["kind"] == kind and r["params"] == p and r["scenario"] in keys]
                    vals.append(float(np.nanmean(sel)))
                print(f"  {case:10s}" + "".join(f"{v:22.2f}" for v in vals))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    if os.environ.get("STO_SWEEP") == "mismatch":
        mismatch_main()
    else:
        main()
