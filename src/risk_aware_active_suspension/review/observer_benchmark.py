"""STO vs linear observers (KF-type) on the isolated wheel channel (revision, Nov 2026).

Channel (eq. 5 with the known term removed, which every observer cancels exactly):

    v_u_dot = chi(t),   chi = d(t) / m_u,   y_k = v_u(k T) + noise,  T = 1 ms

d(t) is the normal-load residual to be estimated. All observers get the same
sampled, noisy measurement (held between samples) and integrate internally at
20 kHz, so only the observer law differs.

Families
  sto   super-twisting with boundary layer eps: l1 = c sqrt(l2)
  kf2   2nd-order linear observer (= steady-state KF, random-walk disturbance):
        l1 = 2 zeta w, l2 = w^2
  kf3   3rd-order linear observer with a ramp disturbance model (chi, chi_dot):
        poles (s + w)^3, the obvious fix for the ramp lag of kf2

Tests
  noise floor   d = const, measurement noise only -> RMSE of d_hat
  ramp          d ramps at 50 kN/s for 60 ms, no noise -> error at ramp end
                (theory for kf2: e = 2 zeta r / w; sto: 0 if l2 > r/m_u)
  dip           raised-cosine load dip of 1500 N lasting D ms (max rate 1500 pi / D),
                no noise -> peak error (pure lag), and with noise
  convergence   d = 1000 N, d_hat(0) = 0, no noise -> time until |e| stays below tol

Run::

    python -m risk_aware_active_suspension.review.observer_benchmark
"""
from __future__ import annotations

import csv
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from risk_aware_active_suspension.review.novelty_feasibility import REPO

M_U = 50.0
T_S = 1e-3
N_SUB = 20
H = T_S / N_SUB
ZETA = 0.7
NOISE = 0.005
DIP_AMP = 1500.0
DIP_DURATIONS_MS = (8, 12, 20, 30, 50, 80)
RAMP_RATE = 50e3  # N/s
TOLS = (100.0, 10.0, 1.0, 0.1)


# ---------------------------------------------------------------------------
# Configurations (vectorized: one column per configuration)
# ---------------------------------------------------------------------------


def configs() -> list[dict]:
    out = []
    for w in np.logspace(np.log10(20), np.log10(3000), 30):
        out.append({"family": "kf2", "w": w, "label": f"kf2 w={w:.0f}"})
        out.append({"family": "kf3", "w": w, "label": f"kf3 w={w:.0f}"})
    for l2 in np.logspace(np.log10(200), np.log10(5e5), 30):
        for c in (1.5, 2.5):
            for eps in (1e-4, 1e-3, 1e-2):
                out.append({"family": "sto", "l2": l2, "l1": c * np.sqrt(l2), "eps": eps,
                            "label": f"sto l2={l2:.0f} c={c} eps={eps:g}"})
    return out


def run(cfgs: list[dict], d_fine: np.ndarray, noise: float, d_hat0: float = 0.0, seed: int = 0,
        sampled: bool = True, every: int | None = None) -> np.ndarray:
    """Return d_hat at 1 kHz for every configuration, shape (n_samples, n_cfg).

    sampled=True : measurement every T_S; the output injection is computed from the error at
                   the sample instant and held while the model integrates (sampled-data observer).
    sampled=False: measurement at every 20 kHz step (approximates the continuous-time observer
                   the theory refers to).
    """
    n_fine = len(d_fine)
    n_samp = n_fine // N_SUB
    chi = d_fine / M_U
    v_true = np.concatenate([[0.0], np.cumsum(0.5 * (chi[1:] + chi[:-1]) * H)])
    rng = np.random.default_rng(seed)
    if every is None:
        every = N_SUB if sampled else 1
    y_fine = v_true + (np.repeat(rng.normal(scale=noise, size=n_fine // every + 1), every)[:n_fine] if noise > 0 else 0.0)

    fam = np.array([c["family"] for c in cfgs])
    sto, kf2, kf3 = fam == "sto", fam == "kf2", fam == "kf3"
    w = np.array([c.get("w", 1.0) for c in cfgs])
    l1 = np.array([c.get("l1", 0.0) for c in cfgs])
    l2 = np.array([c.get("l2", 0.0) for c in cfgs])
    eps = np.array([c.get("eps", 1.0) for c in cfgs])
    g1 = np.where(kf2, 2 * ZETA * w, 3 * w)
    g2 = np.where(kf2, w * w, 3 * w * w)
    g3 = np.where(kf3, w ** 3, 0.0)

    n = len(cfgs)
    v_hat = np.full(n, y_fine[0])
    chi_hat = np.full(n, d_hat0 / M_U)
    psi_hat = np.zeros(n)  # chi_dot estimate (kf3 only)
    out = np.zeros((n_samp, n))
    corr_v = corr_chi = corr_psi = np.zeros(n)
    with np.errstate(over="ignore", invalid="ignore"):
        for j in range(n_samp * N_SUB):
            if j % every == 0:  # new measurement: recompute and hold the output injection
                e = y_fine[j] - v_hat
                s = np.clip(e / eps, -1.0, 1.0)
                corr_v = np.where(sto, l1 * np.sqrt(np.abs(e)) * s, g1 * e)
                corr_chi = np.where(sto, l2 * s, g2 * e)
                corr_psi = g3 * e
            v_hat = v_hat + H * (chi_hat + corr_v)
            chi_hat = chi_hat + H * (psi_hat + corr_chi)
            psi_hat = psi_hat + H * corr_psi
            if (j + 1) % N_SUB == 0:
                out[(j + 1) // N_SUB - 1] = M_U * chi_hat
    out[~np.isfinite(out)] = np.inf
    return out


# ---------------------------------------------------------------------------
# Test signals
# ---------------------------------------------------------------------------


def t_fine(duration: float) -> np.ndarray:
    return np.arange(0.0, duration, H)


def dip(t: np.ndarray, t0: float, dur: float) -> np.ndarray:
    x = np.clip((t - t0) / dur, 0.0, 1.0)
    return -DIP_AMP * 0.5 * (1.0 - np.cos(2 * np.pi * x)) * ((t >= t0) & (t <= t0 + dur))


def first_time_within(err: np.ndarray, tol: float) -> float:
    bad = np.abs(err) > tol
    if not np.any(bad):
        return 0.0
    last = int(np.max(np.nonzero(bad)[0]))
    return (last + 1) * T_S if last < len(err) - 1 else np.inf


def main() -> None:
    cfgs = configs()
    rows = [dict(c) for c in cfgs]

    def truth(d: np.ndarray) -> np.ndarray:  # d at the instants where run() records d_hat
        return d[N_SUB - 1::N_SUB]

    # Noise floor (constant residual, noise only), sampled observer
    tf = t_fine(0.6)
    est = run(cfgs, np.zeros_like(tf), NOISE)
    floor = np.sqrt(np.mean(est[100:] ** 2, axis=0))
    for r, v in zip(rows, floor):
        r["noise_floor_N"] = v

    # Ramp (no noise): error at the end of a 60 ms ramp, continuous and sampled
    tf = t_fine(0.3)
    d = -RAMP_RATE * np.clip(tf - 0.1, 0.0, 0.06)
    k_end = int(round(0.16 / T_S)) - 1
    for sampled, tag in ((False, "cont"), (True, "samp")):
        est = run(cfgs, d, 0.0, sampled=sampled)
        for i, r in enumerate(rows):
            r[f"ramp_err_{tag}_N"] = abs(est[k_end, i] - truth(d)[k_end])
    for r in rows:
        if r["family"] == "kf2":
            r["ramp_err_theory_N"] = 2 * ZETA * RAMP_RATE / r["w"]

    # Dips of different duration (rate): pure lag (continuous, no noise) and practical (sampled, noise)
    for dur_ms in DIP_DURATIONS_MS:
        tf = t_fine(0.4)
        d = dip(tf, 0.1, dur_ms / 1e3)
        win = slice(int(0.1 / T_S), int((0.1 + dur_ms / 1e3 + 0.03) / T_S))
        for sampled, noise, tag in ((False, 0.0, "lag"), (True, 0.0, "samp"), (True, NOISE, "noisy")):
            est = run(cfgs, d, noise, seed=3, sampled=sampled)
            err = np.max(np.abs(est[win] - truth(d)[win, None]), axis=0)
            for r, v in zip(rows, err):
                r[f"dip{dur_ms}_{tag}_N"] = v

    # Convergence from a 1000 N initial error (no noise), continuous and sampled
    tf = t_fine(0.5)
    for sampled, tag in ((False, "cont"), (True, "samp")):
        est = run(cfgs, np.full_like(tf, 1000.0), 0.0, d_hat0=0.0, sampled=sampled)
        for i, r in enumerate(rows):
            e = est[:, i] - 1000.0
            for tol in TOLS:
                r[f"t_conv_{tag}_{tol:g}N_ms"] = 1e3 * first_time_within(e, tol)

    out = REPO / "results" / f"observer_benchmark_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    report(rows, out)


def best_under(rows: list[dict], family: str, floor: float, key: str = "dip12_noisy_N") -> dict | None:
    cand = [r for r in rows if r["family"] == family and np.isfinite(r["noise_floor_N"]) and r["noise_floor_N"] <= floor and np.isfinite(r[key])]
    return min(cand, key=lambda r: r[key]) if cand else None


def report(rows: list[dict], out) -> None:
    kf2 = [r for r in rows if r["family"] == "kf2"]
    print("== ramp lag check, kf2 (50 kN/s): continuous-time measured vs theory 2 zeta r / w")
    for r in kf2[::6]:
        print(f"  w={r['w']:7.1f}  measured={r['ramp_err_cont_N']:7.1f} N  theory={r['ramp_err_theory_N']:7.1f} N")
    print("\n== matched noise floor (sampled 1 kHz, v_u noise %g m/s): best of each family, selected on 12 ms dip, sampled+noisy" % NOISE)
    for floor in (25.0, 50.0, 100.0):
        print(f"\n-- noise floor <= {floor:g} N")
        for fam in ("kf2", "kf3", "sto"):
            r = best_under(rows, fam, floor, key="dip12_noisy_N")
            if r is None:
                print(f"  {fam}: none")
                continue
            dips = "  ".join(f"{d}ms:{r[f'dip{d}_lag_N']:4.0f}/{r[f'dip{d}_noisy_N']:4.0f}" for d in DIP_DURATIONS_MS)
            conv_c = "  ".join(f"{t:g}N:{r[f't_conv_cont_{t:g}N_ms']:5.0f}" for t in TOLS)
            conv_s = "  ".join(f"{t:g}N:{r[f't_conv_samp_{t:g}N_ms']:5.0f}" for t in TOLS)
            print(f"  {r['label']:32s} floor={r['noise_floor_N']:5.1f} ramp cont/samp={r['ramp_err_cont_N']:6.1f}/{r['ramp_err_samp_N']:6.1f}")
            print(f"      dip peak error, continuous no-noise / sampled noisy [N]  {dips}")
            print(f"      convergence [ms] continuous  {conv_c}")
            print(f"      convergence [ms] sampled     {conv_s}")
    _plot(rows, out)
    print(f"\nwrote {out}")


def _plot(rows: list[dict], out) -> None:
    colors = {"kf2": "#1f77b4", "kf3": "#2ca02c", "sto": "#d62728"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for fam, col in colors.items():
        pts = [r for r in rows if r["family"] == fam and np.isfinite(r["noise_floor_N"]) and np.isfinite(r["dip12_lag_N"])]
        axes[0].scatter([p["noise_floor_N"] for p in pts], [p["dip12_lag_N"] for p in pts], s=8, color=col, label=fam, alpha=0.6)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("noise floor RMSE [N]"); axes[0].set_ylabel("peak error, 12 ms dip, no noise [N]")
    axes[0].set_title("noise vs lag trade-off (lower-left better)"); axes[0].legend()
    for fam, col in colors.items():
        r = best_under(rows, fam, 50.0)
        if r:
            axes[1].plot(DIP_DURATIONS_MS, [r[f"dip{d}_noisy_N"] for d in DIP_DURATIONS_MS], "o-", color=col, label=r["label"])
    axes[1].set_xlabel("dip duration [ms] (rate = 1500 pi / D)"); axes[1].set_ylabel("peak error with noise [N]")
    axes[1].set_title("matched noise floor <= 50 N"); axes[1].legend(fontsize=7)
    for fam, col in colors.items():
        r = best_under(rows, fam, 50.0)
        if r:
            axes[2].plot(TOLS, [r[f"t_conv_cont_{t:g}N_ms"] for t in TOLS], "o-", color=col, label=fam)
    axes[2].set_xscale("log"); axes[2].invert_xaxis()
    axes[2].set_xlabel("tolerance [N]"); axes[2].set_ylabel("time to stay within tolerance [ms]")
    axes[2].set_title("convergence from 1000 N error (no noise)"); axes[2].legend()
    fig.tight_layout()
    fig.savefig(out / "observer_benchmark.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Sampling-rate study: at which sensor rate does the STO's exactness survive?
# ---------------------------------------------------------------------------

RATES_HZ = (1000, 2000, 5000, 10000, 20000, 50000)
RATE_DIPS_MS = (8, 12, 30, 80)


def rate_main() -> None:
    """Integration step 10 us; measurement every T_rate. Two noise models:
    'density': fixed sensor noise density, sigma = 0.005 sqrt(fs / 1 kHz) m/s (physical, anti-aliased sensor)
    'fixed'  : sigma = 0.005 m/s per sample at every rate (optimistic: faster sampling averages noise)."""
    global N_SUB, H
    N_SUB = 100
    H = T_S / N_SUB
    cfgs = configs()
    rows = []
    for rate in RATES_HZ:
        every = int(round(1.0 / (rate * H)))
        for model in ("density", "fixed"):
            sigma = NOISE * np.sqrt(rate / 1000.0) if model == "density" else NOISE
            res = [dict(c, rate_hz=rate, noise_model=model, sigma=sigma) for c in cfgs]
            tf = t_fine(0.5)
            est = run(cfgs, np.zeros_like(tf), sigma, every=every)
            for r, v in zip(res, np.sqrt(np.mean(est[100:] ** 2, axis=0))):
                r["noise_floor_N"] = v
            for dur_ms in RATE_DIPS_MS:
                tf = t_fine(0.3)
                d = dip(tf, 0.1, dur_ms / 1e3)
                win = slice(int(0.1 / T_S), int((0.1 + dur_ms / 1e3 + 0.03) / T_S))
                est = run(cfgs, d, sigma, seed=3, every=every)
                err = np.max(np.abs(est[win] - d[N_SUB - 1::N_SUB][win, None]), axis=0)
                for r, v in zip(res, err):
                    r[f"dip{dur_ms}_noisy_N"] = v
            tf = t_fine(0.3)
            est = run(cfgs, np.full_like(tf, 1000.0), 0.0, every=every)
            for i, r in enumerate(res):
                for tol in (10.0, 1.0):
                    r[f"t_conv_{tol:g}N_ms"] = 1e3 * first_time_within(est[:, i] - 1000.0, tol)
            rows += res
            print(f"rate {rate} Hz, {model} done", flush=True)
    out = REPO / "results" / f"observer_rate_study_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "rate_study.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    for model in ("density", "fixed"):
        for floor in (50.0, 100.0):
            print(f"\n== noise model '{model}', matched noise floor <= {floor:g} N; best per family on 12 ms dip")
            print("   rate     family  config                              floor   dip8  dip12  dip30  dip80  conv10N conv1N")
            for rate in RATES_HZ:
                sub = [r for r in rows if r["rate_hz"] == rate and r["noise_model"] == model]
                for fam in ("kf2", "kf3", "sto"):
                    r = best_under(sub, fam, floor, key="dip12_noisy_N")
                    if r is None:
                        print(f"  {rate:6d}  {fam:5s}   none")
                        continue
                    print(f"  {rate:6d}  {fam:5s}   {r['label']:34s} {r['noise_floor_N']:5.1f} "
                          + " ".join(f"{r[f'dip{d}_noisy_N']:6.0f}" for d in RATE_DIPS_MS)
                          + f" {r['t_conv_10N_ms']:7.0f} {r['t_conv_1N_ms']:6.0f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    import sys

    if "--rates" in sys.argv:
        rate_main()
    else:
        main()
