"""Plot script: reads results/metrics.csv, saves figures to figures/.

  1_time_vs_p.png, 2_speedup_vs_p.png, 3_efficiency_vs_p.png, 4_overhead_vs_p.png
  5_dashboard.png   (all four as subplots)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # headless backend: works without a display
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def _label(n):
    exp = len(str(int(n))) - 1
    return f"n = $10^{{{exp}}}$"


def plot_time(ax, df):
    for n, g in df.groupby("n"):
        ax.plot(g.p, g.T_P, marker="o", label=_label(n))
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(sorted(df.p.unique())); ax.set_xticklabels(sorted(df.p.unique()))
    ax.set_title("Execution time vs. number of processes")
    ax.set_xlabel("Processes p (count)"); ax.set_ylabel("Parallel time $T_P$ (seconds)")
    ax.grid(True, which="both", alpha=0.3); ax.legend(title="Problem size")


def plot_speedup(ax, df):
    for n, g in df.groupby("n"):
        ax.plot(g.p, g.speedup, marker="o", label=_label(n))
    ps = sorted(df.p.unique())
    ax.plot(ps, ps, "k--", label="Ideal linear speedup (S = p)")
    ax.set_xticks(ps)
    ax.set_title("Speedup vs. number of processes")
    ax.set_xlabel("Processes p (count)"); ax.set_ylabel("Speedup S = $T_S / T_P$ (dimensionless)")
    ax.grid(True, alpha=0.3); ax.legend(title="Problem size")


def plot_eff(ax, df):
    for n, g in df.groupby("n"):
        ax.plot(g.p, g.efficiency, marker="o", label=_label(n))
    ax.axhline(1.0, color="k", ls="--", lw=1, label="Ideal (E = 1)")
    ax.set_xticks(sorted(df.p.unique()))
    ax.set_title("Efficiency vs. number of processes")
    ax.set_xlabel("Processes p (count)"); ax.set_ylabel("Efficiency E = S / p (dimensionless)")
    ax.grid(True, alpha=0.3); ax.legend(title="Problem size")


def plot_overhead(ax, df):
    for n, g in df.groupby("n"):
        ax.plot(g.p, g.overhead, marker="o", label=_label(n))
    ax.axhline(0.0, color="k", ls=":", lw=1, label="Zero overhead")
    ax.set_xticks(sorted(df.p.unique()))
    ax.set_title("Total overhead vs. number of processes")
    ax.set_xlabel("Processes p (count)"); ax.set_ylabel("Total overhead $T_o = pT_P - T_S$ (seconds)")
    ax.grid(True, alpha=0.3); ax.legend(title="Problem size")


PLOTS = [
    ("1_time_vs_p.png", plot_time),
    ("2_speedup_vs_p.png", plot_speedup),
    ("3_efficiency_vs_p.png", plot_eff),
    ("4_overhead_vs_p.png", plot_overhead),
]


def main(metrics_csv=None, out_dir=None):
    metrics_csv = Path(metrics_csv) if metrics_csv else ROOT / "results" / "metrics.csv"
    out_dir = Path(out_dir) if out_dir else ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(metrics_csv).sort_values(["n", "p"])

    for name, fn in PLOTS:                         # individual figures
        fig, ax = plt.subplots(figsize=(7, 4.5))
        fn(ax, df)
        fig.tight_layout(); fig.savefig(out_dir / name, dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))   # dashboard
    for ax, (_, fn) in zip(axes.ravel(), PLOTS):
        fn(ax, df)
    fig.suptitle("Parallel Performance Analyzer - Monte-Carlo estimation of $\\pi$", fontsize=15)
    fig.tight_layout(); fig.savefig(out_dir / "5_dashboard.png", dpi=150); plt.close(fig)
    print(f"Saved 5 figures to {out_dir}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*(a[:2]))
