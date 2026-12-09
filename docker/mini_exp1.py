"""Mini version of the paper's Exp. 1 (TAG-K vs RLS / KF baselines).

Closed-loop Crazyflie quadrotor tracking a figure-8 with a payload attach/detach event;
the estimator identifies the 10 inertial parameters online and the LQR is re-linearised
with the estimate. Reports, per estimator over N seeds: failures, mean tracking error,
final parameter error, and mean per-update solve time (Python wrapper -> C++ backend
when available) measured by replaying the recorded (A, b) snapshots.
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

from online_estimators.estimators import _backend
from online_estimators.simulation.trial import make_estimator, run_single_trial

# Defaults follow the paper's Exp-1 scripts (python/run_payload_trials_parallel.py, run_exp1.sh):
# figure-8, T_sim=20 s (payload added at step 200-300, dropped at 600-700), est_freq=50, window=5,
# base seed 12345 -- but with only a few trials instead of 100.
SEEDS = int(os.environ.get("DEMO_SEEDS", "8"))
T_SIM = float(os.environ.get("DEMO_TSIM", "20"))
NOISE = os.environ.get("DEMO_NOISE", "medium")
EST_FREQ = int(os.environ.get("DEMO_EST_FREQ", "50"))
WINDOW = int(os.environ.get("DEMO_WINDOW", "5"))
BASE_SEED, REF = 12345, "figure8"
WORKERS = int(os.environ.get("DEMO_WORKERS", str(min(8, os.cpu_count() or 1))))
ESTS = ["gt", "tagk", "rls_0.8", "rls_0.5", "kf_low", "kf_high", "rk", "grk", "tark"]


def _trial(args):
    name, s = args
    t0 = time.perf_counter()
    r = run_single_trial(name, base_seed=BASE_SEED, seed_offset=s, est_freq=EST_FREQ, window=WINDOW,
                         ref_type=REF, T_sim=T_SIM, noise=NOISE)
    keep = {k: r[k] for k in ("failed", "fail_reason", "abs_mean_pos_err_t", "est_err_t",
                              "A_snapshots", "b_snapshots", "theta_gt_traj")}
    keep["wall"] = time.perf_counter() - t0
    return name, s, keep


def replay_time(name, A_snaps, b_snaps, theta0, reps=20, pure_python=False):
    est = make_estimator(name, theta0, WINDOW, seed=0)
    if pure_python and est is not None and hasattr(est, "_cpp"):
        est._cpp = None  # force the NumPy implementation
    pairs = [(A, b) for A, b in zip(A_snaps, b_snaps) if np.all(np.isfinite(A)) and np.all(np.isfinite(b))]
    if est is None or not pairs:
        return float("nan")
    t0 = time.perf_counter()
    for _ in range(reps):
        for A, b in pairs:
            est.iterate(A, b)
    return (time.perf_counter() - t0) / (reps * len(pairs)) * 1e6


def main() -> int:
    print(f"[mini_exp1] C++ backend: {_backend.HAS_CPP}; seeds={SEEDS}, T_sim={T_SIM}s, "
          f"noise={NOISE}, ref={REF}, est_freq={EST_FREQ}, window={WINDOW}, workers={WORKERS}")
    rows = {}
    snaps = None
    jobs = [(n, s) for n in ESTS for s in range(SEEDS)]
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        results = {(n, s): r for n, s, r in ex.map(_trial, jobs)}
    for name in ESTS:
        pos, est_err, fails, wall, reasons = [], [], 0, 0.0, []
        for s in range(SEEDS):
            r = results[(name, s)]
            wall += r["wall"]
            if r["failed"]:
                fails += 1
                reasons.append(f"seed{s}:{r['fail_reason']}")
                continue
            pos.append(np.nanmean(r["abs_mean_pos_err_t"]))
            ee = np.asarray(r["est_err_t"])
            if np.any(np.isfinite(ee)):
                est_err.append(np.nanmean(ee))
            if name == "tagk" and snaps is None:
                snaps = (r["A_snapshots"], r["b_snapshots"], r["theta_gt_traj"][0])
        rows[name] = dict(fails=fails, pos=np.mean(pos) if pos else np.nan,
                          est=np.mean(est_err) if est_err else np.nan, wall=wall / SEEDS)
        print(f"  {name:<9} done: fails={fails}/{SEEDS} wall/trial={wall / SEEDS:.1f}s {' '.join(reasons)}", flush=True)

    if snaps is not None:
        A_s, b_s, th0 = snaps
        th0 = np.nan_to_num(th0)
        for name in ESTS:
            rows[name]["us"] = replay_time(name, A_s, b_s, th0)
            rows[name]["us_py"] = replay_time(name, A_s, b_s, th0, pure_python=True)

    print()
    print(f"{'Estimator':<10} {'fails':>6} {'mean pos err [m]':>17} {'mean param err':>15} {'us/upd C++':>11} {'us/upd py':>10}")
    print("-" * 74)
    for name, r in rows.items():
        print(f"{name:<10} {r['fails']:>3}/{SEEDS:<2} {r['pos']:>17.4f} {r['est']:>15.4f} {r.get('us', np.nan):>11.1f} {r.get('us_py', np.nan):>10.1f}")

    t = rows["tagk"]
    base = ("rls_0.8", "rls_0.5", "kf_low", "kf_high")
    # Plumbing/sanity criteria (a few seeds cannot reproduce the paper's 100-trial statistics):
    # TAG-K completes most trials, gives finite errors, and its per-update solve is faster
    # than RLS and KF (the paper's main computational claim).
    us_base = min(rows[b].get("us", np.nan) for b in base)
    checks = {
        "tagk_completes_majority": t["fails"] <= SEEDS // 2,
        "tagk_errors_finite": bool(np.isfinite(t["pos"]) and np.isfinite(t["est"]) and t["pos"] < 0.3),
        "tagk_faster_than_rls_kf": bool(t.get("us", np.nan) < us_base),
    }
    for k, v in checks.items():
        print(f"[mini_exp1] check {k}: {'ok' if v else 'FAIL'}")
    print(f"[mini_exp1] TAG-K update {t.get('us', np.nan):.1f} us vs fastest RLS/KF {us_base:.1f} us "
          f"(speed-up x{us_base / t.get('us', np.nan):.1f})")
    ok = all(checks.values())
    base_pos = min(rows[b]["pos"] for b in base)
    base_est = min(rows[b]["est"] for b in base)
    print(f"\n[mini_exp1] TAG-K pos err {t['pos']:.4f} vs best RLS/KF {base_pos:.4f}; "
          f"param err {t['est']:.4f} vs best RLS/KF {base_est:.4f}")
    print(f"[mini_exp1] {'OK' if ok else 'NOT OK'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
