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

# fixed order, one distinct color per run (no cycling, up to 16 runs)
SERIES = ["#257de0", "#f47230", "#00b894", "#e84393", "#6c5ce7", "#fdcb6e", "#8d6e63", "#2d3436", "#d63031", "#74b9ff", "#0a3d62", "#b33771", "#38ada9", "#f8a5c2", "#78e08f", "#e58e26"]


def lighten(hex_color, amount=0.5):
    """Same hue mixed toward white, for the raw per-episode dots."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(c + (255 - c) * amount):02x}" for c in (r, g, b))


LIGHT = [lighten(c) for c in SERIES]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# 1-1 landmarks measured on 2026-12-15 (x where Mario is blocked / pit edges)
LANDMARKS = [(434, "pipe 1"), (594, "pipe 2"), (722, "pipe 3"), (898, "pipe 4"),
             (1100, "pit 1"), (1380, "pit 2"), (3161, "flag")]


def load(path, x="steps"):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    # B11 有部分回合從後段存檔開始（start_x 欄），那些回合的最遠距離不能和從頭開始的比，只畫從頭開始的回合。
    name = rows[0]["run_name"] if rows else Path(path).parent.name
    if rows and "start_type" in rows[0]:  # B14、B15：只畫從頭開始（scratch）的回合
        rows = [r for r in rows if r["start_type"] == "scratch"]
        name += " (scratch starts)"
    elif rows and "start_x" in rows[0]:
        first_x = min(int(r["start_x"]) for r in rows)
        rows = [r for r in rows if int(r["start_x"]) == first_x]
        name += " (normal starts)"
    # 橫軸預設用決策步數（env_step，A、B 都是 100 萬步）；--x frames 改用畫面格數
    # （B 版有 env_frames；A 版一步 = 一格畫面）。
    key = "env_step" if x == "steps" else "env_frames"
    step = [int(r.get(key) or r["env_step"]) / 1000 for r in rows]
    max_x = [int(r["max_x"]) for r in rows]
    ret = [float(r["custom_return"]) for r in rows]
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
    p.add_argument("--x", choices=("steps", "frames"), default="steps",
                   help="x axis: decisions (default, A and B both 1M) or game frames")
    p.add_argument("--out", type=Path, help="output PNG (default: train_curve.png next to the first csv)")
    args = p.parse_args()
    if len(args.csv) > len(SERIES):
        p.error(f"at most {len(SERIES)} runs per figure (one distinct color each)")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})
    for i, path in enumerate(args.csv):
        name, step, max_x, ret = load(path, args.x)
        c, lc = SERIES[i], LIGHT[i]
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
    ax2.set_xlabel("training decisions / steps (thousands)" if args.x == "steps"
                   else "game frames seen in training (thousands)", color=TEXT2)
    for ax in (ax1, ax2):
        style(ax)
        ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=TEXT)
    fig.tight_layout()
    out = args.out or args.csv[0].parent / "train_curve.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
