"""Run the whole project end-to-end:  python src/main.py

1. Benchmarks serial vs. parallel Monte-Carlo estimation of pi (Option 3)
   for p in {1,2,4,8}, n in {1e6,1e7,1e8}, 5 runs each -> results/raw_timings.csv
2. Computes metrics                                      -> results/metrics.csv
3. Draws all figures                                     -> figures/

Options:  --quick   tiny sizes/runs for a smoke test (does NOT overwrite results/)
"""
import argparse
import csv
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import metrics  # noqa: E402
import plot     # noqa: E402

WORKLOAD = "monte_carlo_pi"
CHUNK = 1 << 20          # samples per numpy batch (keeps arrays cache/RAM friendly)
BASE_SEED = 12345


# --------------------------------------------------------------------------
# Kernel: count random points (x,y) in the unit square that fall inside the
# quarter circle x^2 + y^2 <= 1.  pi ~= 4 * hits / n
# --------------------------------------------------------------------------
def count_hits(n, seed_seq):
    rng = np.random.default_rng(seed_seq)
    hits = 0
    remaining = n
    while remaining > 0:
        m = CHUNK if remaining > CHUNK else remaining
        x = rng.random(m)
        y = rng.random(m)
        x *= x
        y *= y
        x += y
        hits += int(np.count_nonzero(x <= 1.0))
        remaining -= m
    return hits


def serial_pi(n, run):
    """Fastest single-threaded version (vectorised NumPy, T_S)."""
    seed = np.random.SeedSequence([BASE_SEED, run])
    return 4.0 * count_hits(n, seed) / n


def _worker(args):
    n_local, seed_seq = args
    return count_hits(n_local, seed_seq)


def parallel_pi(pool, n, p, run):
    """Split n samples over p worker processes; each gets an independent RNG stream."""
    base, extra = divmod(n, p)
    sizes = [base + (1 if i < extra else 0) for i in range(p)]
    seeds = np.random.SeedSequence([BASE_SEED, run, p]).spawn(p)
    hits = pool.map(_worker, list(zip(sizes, seeds)), chunksize=1)
    return 4.0 * sum(hits) / n


def _noop(_):
    return 0


def check_pi(est, n, label):
    # std error of the estimate ~ 1.64/sqrt(n); 6 sigma is a very safe bound
    tol = 6 * 1.64 / (n ** 0.5)
    if abs(est - np.pi) > tol:
        raise RuntimeError(f"{label}: pi estimate {est} too far from pi (n={n})")


def run_benchmarks(ns, ps, runs, out_csv):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cores = os.cpu_count() or 1
    print(f"Detected {cores} logical CPUs. Benchmarking {WORKLOAD}: "
          f"n={ns}, p={ps}, runs={runs}")
    rows = []

    # --- serial baseline (T_S): workload "serial", p = 1 ---
    for n in ns:
        for r in range(1, runs + 1):
            t0 = time.perf_counter()
            est = serial_pi(n, r)
            dt = time.perf_counter() - t0
            check_pi(est, n, "serial")
            rows.append(("serial", n, 1, r, dt))
        print(f"  serial   n={n:>11,d} done")

    # --- parallel runs: workload "parallel" ---
    for p in ps:
        if p > cores:
            print(f"  WARNING: p={p} exceeds {cores} logical CPUs; expect poor speedup.")
        # Pool start-up is excluded from timing (one-off cost, and very expensive on
        # Windows 'spawn'); task dispatch + result collection ARE timed.
        with mp.Pool(processes=p) as pool:
            pool.map(_noop, range(p), chunksize=1)   # warm-up: start workers, import numpy
            for n in ns:
                for r in range(1, runs + 1):
                    t0 = time.perf_counter()
                    est = parallel_pi(pool, n, p, r)
                    dt = time.perf_counter() - t0
                    check_pi(est, n, f"parallel p={p}")
                    rows.append(("parallel", n, p, r, dt))
                print(f"  parallel n={n:>11,d} p={p} done")

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workload", "n", "p", "run", "time_sec"])
        for wl, n, p, r, t in rows:
            w.writerow([wl, n, p, r, f"{t:.6f}"])
    print(f"Saved {len(rows)} measurements to {out_csv}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="smoke test with small sizes")
    args = ap.parse_args()

    if args.quick:
        ns, ps, runs = [10**5, 10**6], [1, 2, 4], 2
        results = ROOT / "results_quick"
        figures = ROOT / "figures_quick"
    else:
        ns, ps, runs = [10**6, 10**7, 10**8], [1, 2, 4, 8], 5
        results = ROOT / "results"
        figures = ROOT / "figures"

    raw_csv = results / "raw_timings.csv"
    metrics_csv = results / "metrics.csv"

    run_benchmarks(ns, ps, runs, raw_csv)
    metrics.main(raw_csv, metrics_csv)
    plot.main(metrics_csv, figures)


if __name__ == "__main__":
    mp.freeze_support()          # needed for Windows executables / spawn
    main()
