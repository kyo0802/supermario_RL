"""Plot training curves from one or more train.csv files.

Usage:
  python plot_train.py runs/A/train.csv
  python plot_train.py runs/A/train.csv ../B/runs/B/train.csv --out compare.png
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894"]          # fixed order: A, B, C
LIGHT = ["#84b9f3", "#f9b58f", "#7fdcc9"]           # same hues, lighter for raw dots
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# 1-1 landmarks measured on 2026-12-15 (x where Mario is blocked / pit edges)
LANDMARKS = [(434, "pipe 1"), (594, "pipe 2"), (722, "pipe 3"), (898, "pipe 4"),
             (1100, "pit 1"), (1380, "pit 2"), (3161, "flag")]


def load(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    # B 版有 env_frames（畫面格數）；A 版一步 = 一格畫面。橫軸統一用畫面格數，兩版才可比。
    step = [int(r.get("env_frames") or r["env_step"]) / 1000 for r in rows]
    max_x = [int(r["max_x"]) for r in rows]
    ret = [float(r["custom_return"]) for r in rows]
    name = rows[0]["run_name"] if rows else Path(path).parent.name
    return name, step, max_x, ret


def rolling(values, window):
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+", type=Path)
    p.add_argument("--window", type=int, default=30, help="rolling-mean window in episodes")
    p.add_argument("--out", type=Path, help="output PNG (default: train_curve.png next to the first csv)")
    args = p.parse_args()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})
    for i, path in enumerate(args.csv):
        name, step, max_x, ret = load(path)
        c, lc = SERIES[i % 3], LIGHT[i % 3]
        ax1.scatter(step, max_x, s=9, color=lc, alpha=0.6, linewidths=0)
        ax1.plot(step, rolling(max_x, args.window), color=c, linewidth=2,
                 label=f"{name}: {args.window}-episode mean max_x")
        ax2.plot(step, rolling(ret, args.window), color=c, linewidth=2,
                 label=f"{name}: {args.window}-episode mean custom return")

    top = ax1.get_ylim()[1]
    for x, label in LANDMARKS:
        if x <= max(top, 900):
            ax1.axhline(x, color=TEXT2, linewidth=0.8, linestyle=(0, (3, 3)), alpha=0.6)
            ax1.text(ax1.get_xlim()[1], x, f" {label}", color=TEXT2, fontsize=8, va="center")

    ax1.set_title("Training curve: farthest x per episode (dots) and rolling mean (line)",
                  color=TEXT, fontsize=12, loc="left")
    ax1.set_ylabel("max_x (game x position)", color=TEXT2)
    ax2.set_ylabel("custom return per episode", color=TEXT2)
    ax2.set_xlabel("game frames seen in training (thousands)", color=TEXT2)
    for ax in (ax1, ax2):
        style(ax)
        ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=TEXT)
    fig.tight_layout()
    out = args.out or args.csv[0].parent / "train_curve.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
