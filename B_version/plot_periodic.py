"""Plot B4's periodic evaluation (periodic_eval.csv): greedy and eps=0.05 mean max_x vs training step.

Usage:
  python plot_periodic.py runs/B4/periodic_eval.csv
  python plot_periodic.py runs/B4/periodic_eval.csv --out runs/B4/periodic_eval.png
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_train import LANDMARKS, SERIES, TEXT, TEXT2, style

MODES = [("greedy", "greedy (official eval rule)"), ("eps0.05", "eps = 0.05 (auxiliary)")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", type=Path)
    p.add_argument("--out", type=Path, help="output PNG (default: periodic_eval.png next to the csv)")
    args = p.parse_args()
    with open(args.csv, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    top = 0
    for i, (mode, label) in enumerate(MODES):
        sel = [r for r in rows if r["mode"] == mode]
        steps = [int(r["step"]) / 1000 for r in sel]
        means = [float(r["mean_max_x"]) for r in sel]
        clears = [int(r["clears"]) for r in sel]
        top = max([top, *means])
        ax.plot(steps, means, color=SERIES[i], linewidth=2, marker="o", markersize=4,
                label=f"{label}: mean max_x of 10 episodes")
        for s, m, c in zip(steps, means, clears):
            if c:
                ax.annotate(f"{c}/10 clear", (s, m), textcoords="offset points", xytext=(0, 7),
                            ha="center", fontsize=8, color=SERIES[i])
    for x, name in LANDMARKS:
        if x <= max(top * 1.15, 900):
            ax.axhline(x, color=TEXT2, linewidth=0.8, linestyle=(0, (3, 3)), alpha=0.6)
            ax.text(ax.get_xlim()[1], x, f" {name}", color=TEXT2, fontsize=8, va="center")
    ax.set_title("Periodic evaluation every checkpoint (seeds 1000-1009, 5000-frame cap)",
                 color=TEXT, fontsize=12, loc="left")
    ax.set_xlabel("training steps / decisions (thousands)", color=TEXT2)
    ax.set_ylabel("mean max_x", color=TEXT2)
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=TEXT)
    fig.tight_layout()
    out = args.out or args.csv.parent / "periodic_eval.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
