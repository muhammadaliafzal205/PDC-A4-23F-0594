"""Metrics engine: reads results/raw_timings.csv, writes results/metrics.csv.

For every (n, p):   T_S = median serial time for that n
                    T_P = median parallel time with p workers
    Speedup            S   = T_S / T_P
    Efficiency         E   = S / p
    Cost               C   = p * T_P
    Total overhead     T_o = p * T_P - T_S
    Serial fraction    f   = (1/S - 1/p) / (1 - 1/p)     (Karp-Flatt / Amdahl; undefined for p = 1)
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


# ---- the five metric functions -------------------------------------------
def speedup(t_s, t_p):
    return t_s / t_p


def efficiency(s, p):
    return s / p


def cost(p, t_p):
    return p * t_p


def total_overhead(p, t_p, t_s):
    return p * t_p - t_s


def serial_fraction(s, p):
    if p == 1:
        return float("nan")          # formula divides by (1 - 1/p) = 0
    return (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)


# ---- computation -----------------------------------------------------------
def compute(raw_csv):
    raw = pd.read_csv(raw_csv)
    med = raw.groupby(["workload", "n", "p"])["time_sec"].median().reset_index()
    t_serial = med[med.workload == "serial"].set_index("n")["time_sec"]
    par = med[med.workload == "parallel"]

    rows = []
    for _, r in par.sort_values(["n", "p"]).iterrows():
        n, p, t_p = int(r.n), int(r.p), float(r.time_sec)
        t_s = float(t_serial[n])
        s = speedup(t_s, t_p)
        rows.append({
            "n": n, "p": p, "T_S": t_s, "T_P": t_p,
            "speedup": s,
            "efficiency": efficiency(s, p),
            "cost": cost(p, t_p),
            "overhead": total_overhead(p, t_p, t_s),
            "serial_fraction": serial_fraction(s, p),
        })
    return pd.DataFrame(rows)


def print_table(df):
    hdr = (f"{'n':>12} {'p':>3} {'T_S(s)':>9} {'T_P(s)':>9} {'Speedup':>8} "
           f"{'Effic.':>7} {'Cost(s)':>9} {'T_o(s)':>9} {'SerialFrac':>10}")
    print("\n" + hdr)
    print("-" * len(hdr))
    last_n = None
    for _, r in df.iterrows():
        if last_n is not None and r.n != last_n:
            print()
        last_n = r.n
        f = "   n/a" if math.isnan(r.serial_fraction) else f"{r.serial_fraction:10.4f}"
        print(f"{int(r.n):>12,d} {int(r.p):>3d} {r.T_S:9.4f} {r.T_P:9.4f} {r.speedup:8.3f} "
              f"{r.efficiency:7.3f} {r.cost:9.4f} {r.overhead:9.4f} {f:>10}")
    print()


def isoefficiency_estimate(df, target=0.6):
    """Bonus: problem size needed to keep E >= target as p doubles.

    Model (per p): T_S = c * n   (fit through origin over all n)
                   T_o = a_p + b_p * n   (least-squares line over the measured n)
    E = T_S / (T_S + T_o) >= target   <=>   c*n*(1-target)/target >= a_p + b_p*n
      =>  n >= a_p / ( c*(1-target)/target - b_p )      if the denominator > 0.
    If the denominator <= 0, overhead grows at least as fast as the work, so E < target
    for every n at that p (on this machine).
    """
    k = (1.0 - target) / target
    base = df.drop_duplicates("n")
    c = float((base.T_S * base.n).sum() / (base.n ** 2).sum())   # seconds per sample
    print(f"Bonus - problem size needed for E >= {target} as p doubles "
          f"(model: T_S = {c:.3e}*n s, T_o = a_p + b_p*n):")
    prev = None
    for p in sorted(df.p.unique()):
        if p == 1:
            continue
        sub = df[df.p == p]
        if len(sub) < 2:
            continue
        b, a = np.polyfit(sub.n.values.astype(float), sub.overhead.values, 1)
        denom = c * k - b
        if denom <= 0:
            msg = "not reachable (overhead grows as fast as the work)"
            n_req = None
        else:
            n_req = max(a, 0.0) / denom
            msg = f"n >= {n_req:,.0f}"
        grow = ""
        if prev is not None and n_req and prev[1]:
            grow = f"   (x{n_req / prev[1]:.2f} vs p={prev[0]})"
        print(f"  p = {p:>2d}: a_p = {a:+.4f} s, b_p = {b:+.3e} s/sample -> {msg}{grow}")
        prev = (p, n_req)
    print("  Measured E is shown in the table above; compare with the 0.6 target.\n")


def main(raw_csv=None, out_csv=None):
    raw_csv = Path(raw_csv) if raw_csv else ROOT / "results" / "raw_timings.csv"
    out_csv = Path(out_csv) if out_csv else ROOT / "results" / "metrics.csv"
    df = compute(raw_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, float_format="%.6f")
    print_table(df)
    isoefficiency_estimate(df)
    print(f"Saved metrics to {out_csv}")
    return df


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*(a[:2]))
