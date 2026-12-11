"""Feasibility test: friction probing by warp load modulation (revision, Dec 2026).

Idea: the warp mode of the four suspension actuators (+, -, -, +) changes the wheel
loads without a net heave, roll or pitch force on the body. A wheel that carries a
known, constant torque is thereby moved along the utilisation axis
``rho = |Fx| / (mu Fz)`` while the vehicle-level forces stay the same. The slip
response to the load sweep exposes the nonlinear part of the tire curve, hence mu,
at a vehicle-level utilisation where the tire is otherwise in its linear range.

Question answered here: on the CarSim plant, with light braking on a flat road,
(1) how large is the slip signal, (2) can mu be recovered from (Fx, Fz, slip) of one
probe, (3) how much does the probe disturb the vehicle?

Run (CarSim GUI must be open)::

    python -m risk_aware_active_suspension.review.friction_probe
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from risk_aware_active_suspension.plants.carsim_fmu import CarSimFmuPlant
from risk_aware_active_suspension.review.brake_bound import BRAKE_GAIN, REPO, Case, flat_road, run
from risk_aware_active_suspension.scenarios.carsim_passthrough import DEFAULT_FMU_PATH

WARP = np.array([1.0, -1.0, -1.0, 1.0])   # FL, FR, RL, RR
T_PROBE = 2.5                              # s, probe start (brake applied at 1.5 s)


def warp_force(amp: float, freq: float, cycles: float = 2.0, pattern: np.ndarray = WARP):
    def f(t: float) -> np.ndarray:
        if t < T_PROBE or t > T_PROBE + cycles / freq:
            return np.zeros(4)
        return amp * np.sin(2.0 * np.pi * freq * (t - T_PROBE)) * pattern

    return f


def brush_fx(slip: np.ndarray, fz: np.ndarray, mu: float, c: float) -> np.ndarray:
    """Brush model, slip stiffness c * Fz, friction mu."""
    s = np.clip(c * slip / (3.0 * mu), 0.0, 1.0)
    return mu * fz * (1.0 - (1.0 - s) ** 3)


def fit_mu(slip: np.ndarray, fz: np.ndarray, fx: np.ndarray) -> tuple[float, float, float]:
    """Least-squares (mu, c) of the brush model; returns mu, c and the relative residual."""
    best = None
    for mu0 in (0.15, 0.4, 0.9):
        sol = least_squares(
            lambda p: (brush_fx(slip, fz, p[0], p[1]) - fx) / np.mean(fx),
            x0=[mu0, 20.0], bounds=([0.03, 2.0], [2.0, 80.0]),
        )
        if best is None or sol.cost < best.cost:
            best = sol
    return float(best.x[0]), float(best.x[1]), float(np.sqrt(2.0 * best.cost / len(fx)))


def probe_case(mu: float, pressure: float, amp: float, freq: float, cycles: float = 2.0, pattern: np.ndarray = WARP, split: str = "front") -> Case:
    return Case(
        road=flat_road(), mu=mu, pressure=pressure, abs_on=True, duration=T_PROBE + cycles / freq + 0.3,
        v_stop=5.0, force=warp_force(amp, freq, cycles, pattern) if amp > 0 else None,
        brake_split=split,   # torque on the probed axle only; the other axle rolls freely
    )


def analyse(run_: dict[str, np.ndarray], ref: dict[str, np.ndarray], mu: float, rng: np.random.Generator, wheels=(0, 1)) -> dict[str, float]:
    t = run_["t"]
    w = t >= T_PROBE
    idx = np.flatnonzero(w)[::10]            # 100 Hz samples
    slip = -run_["kappa"][idx][:, wheels]
    fz = run_["fz"][idx][:, wheels]
    fx = -run_["fx"][idx][:, wheels]
    rho = fx / (mu * np.maximum(fz, 1.0))
    mu_hat, c_hat, res = fit_mu(slip.ravel(), fz.ravel(), fx.ravel())

    # sensitivity to measurement errors: slip noise 0.1 % (1 sigma, 100 Hz), 5 % gain errors on Fz and Fx
    trials = []
    for _ in range(100):
        s_n = slip + rng.normal(0.0, 0.001, slip.shape)
        gz, gx = rng.normal(1.0, 0.05), rng.normal(1.0, 0.05)
        trials.append(fit_mu(np.maximum(s_n, 0.0).ravel(), (gz * fz).ravel(), (gx * fx).ravel())[0])
    trials = np.array(trials)

    n = min(len(t), len(ref["t"]))
    wn = np.flatnonzero(t[:n] >= T_PROBE)
    return {
        "fz_min": float(fz.min()), "fz_max": float(fz.max()), "fz_rear_min": float(run_["fz"][w][:, 2:].min()),
        "rho_static": float(np.mean(-ref["fx"][wn][:, wheels] / (mu * ref["fz"][wn][:, wheels]))),
        "rho_max": float(rho.max()),
        "slip_static_pct": float(100.0 * np.mean(-ref["kappa"][wn][:, wheels])),
        "slip_max_pct": float(100.0 * slip.max()),
        "abs_ms": float(run_["release"][w].any(axis=1).sum()),
        "mu_hat": mu_hat, "c_hat": c_hat, "fit_res": res,
        "mu_hat_noise_mean": float(trials.mean()), "mu_hat_noise_sd": float(trials.std()),
        # disturbance relative to the same manoeuvre without the probe
        "d_ax_max": float(np.abs(run_["ax"][wn] - ref["ax"][wn]).max()),
        "ay_max": float(np.abs(run_["ay"][wn]).max()),
        "az_rms": float(np.sqrt(np.mean((run_["az"][wn] - ref["az"][wn]) ** 2))),
        "yaw_rate_max": float(np.abs(run_["r"][wn]).max()),
        "lat_dev_m": float(np.abs(run_["yo"][wn] - ref["yo"][wn]).max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--amp", type=float, default=4000.0)
    parser.add_argument("--freq", type=float, default=0.5)
    parser.add_argument("--pressures", type=float, nargs="+", default=[0.3, 0.65, 1.3])
    parser.add_argument("--mus", type=float, nargs="+", default=[0.2, 0.3, 0.5, 0.7, 1.0])
    parser.add_argument("--cycles", type=float, default=2.0)
    parser.add_argument("--axle", default="front", choices=["front", "rear"])
    args = parser.parse_args()
    cs = CarSimFmuPlant(DEFAULT_FMU_PATH)
    rng = np.random.default_rng(0)
    out = REPO / "results" / f"friction_probe_{datetime.now():%Y%m%d_%H%M%S}"
    rows = []
    for p in args.pressures:
        for mu in args.mus:
            ref = run(cs, probe_case(mu, p, 0.0, args.freq, args.cycles, split=args.axle))
            prb = run(cs, probe_case(mu, p, args.amp, args.freq, args.cycles, split=args.axle))
            wheels = (0, 1) if args.axle == "front" else (2, 3)
            m = analyse(prb, ref, mu, rng, wheels)
            decel = float(-np.mean(ref["ax"][ref["t"] >= T_PROBE]))
            rows.append({"mu": mu, "pressure": p, "decel_g": decel / 9.81, "axle": args.axle, "amp": args.amp, "freq": args.freq, "fx_wheel_N": BRAKE_GAIN[wheels[0]] * p, **m})
            print(
                f"mu {mu:.1f} p {p:.2f} ({decel / 9.81:.3f} g): Fz {m['fz_min']:.0f}-{m['fz_max']:.0f} N (rear min {m['fz_rear_min']:.0f}), rho {m['rho_static']:.2f}->{m['rho_max']:.2f}, "
                f"slip {m['slip_static_pct']:.2f}->{m['slip_max_pct']:.2f} %, ABS {m['abs_ms']:.0f} ms | mu_hat {m['mu_hat']:.2f} "
                f"(noise: {m['mu_hat_noise_mean']:.2f} +- {m['mu_hat_noise_sd']:.2f}) | d_ax {m['d_ax_max']:.2f}, ay {m['ay_max']:.2f}, "
                f"az_rms {m['az_rms']:.2f} m/s2, yaw {m['yaw_rate_max']:.2f} deg/s, lat {m['lat_dev_m']:.3f} m",
                flush=True,
            )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "friction_probe.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
