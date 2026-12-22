"""簡報用圖：模型實際輸入、7 個動作、A 與 B15 逐回合結果。在 B_version 內執行。"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT  # noqa: E402
from utils import FrameStack, jump_release_first, make_env, on_ground, preprocess_frame, skip_step  # noqa: E402

plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
OUT = Path("../report_assets/figures")
INK, MUTED, BLUE, ORANGE = "#1f2937", "#6b7280", "#2a7de1", "#f07c2c"


def model_inputs(take=45):
    """用 B15 正式權重、正式 eval 第 2 回合的開局（種子 1001、先不動 1 格）跑 greedy，取第 take 個決策前後的畫面。"""
    import torch
    from DQN import greedy_action
    from model import CustomCNN
    snap = torch.load("runs/B15/model.pt", map_location="cpu", weights_only=True)
    net = CustomCNN((4, 84, 84), 7, dueling=True); net.load_state_dict(snap["state_dict"]); net.eval()
    env = make_env()
    obs, info = env.reset(seed=1001)
    obs, _r, _t, _tr, info = env.step(0)
    stack = FrameStack(4)
    state = stack.reset(obs)
    raws, prev = [], None
    for _ in range(take):
        a = greedy_action(net, state, torch.device("cpu"))
        first = jump_release_first(prev, a, on_ground(env))  # B15 的動作介面含 B6 的跳躍放開
        obs, *_x, info, _n, _mx, _cl = skip_step(env, a, 4, info, first_action=first)
        prev = a
        state = stack.push(obs)
        raws.append(obs.copy())
    print("input frame x =", info["x_pos"])
    env.close()
    frames = [preprocess_frame(o)[0] for o in raws[-4:]]
    fig, axes = plt.subplots(1, 6, figsize=(15, 3.6), dpi=160, gridspec_kw={"width_ratios": [1.6, 1, 1, 1, 1, 1]})
    axes[0].imshow(raws[-1]); axes[0].set_title("遊戲原始畫面\n240×256×3 RGB", color="white", fontsize=13, bbox=dict(boxstyle="round,pad=0.35", fc=INK, ec="none"))
    axes[1].imshow(frames[-1], cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("A 版輸入\n1×84×84 灰階", color="white", fontsize=13, bbox=dict(boxstyle="round,pad=0.35", fc=BLUE, ec="none"))
    for i in range(4):
        axes[2 + i].imshow(frames[i], cmap="gray", vmin=0, vmax=255)
        axes[2 + i].set_title((f"B 版輸入 t−{3 - i}" if i < 3 else "B 版輸入 t（當下）") + "\n4×84×84 第 %d 張" % (i + 1),
                              color="white", fontsize=12, bbox=dict(boxstyle="round,pad=0.35", fc=ORANGE, ec="none"))
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#d1d5db")
    fig.suptitle("B 版：每個決策連按 4 格畫面（最後 2 格取最大值），堆疊最近 4 個決策的畫面 → 看得到速度與方向",
                 color=INK, fontsize=13, y=0.03, va="bottom", bbox=dict(boxstyle="round,pad=0.4", fc="#e5eef0", ec="none"))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(OUT / "model_input_A_vs_B.png"); plt.close(fig)
    for i, f in enumerate(frames):
        plt.imsave(OUT / f"input_B_frame{i}.png", np.kron(f, np.ones((4, 4))), cmap="gray", vmin=0, vmax=255)
    plt.imsave(OUT / "input_raw_rgb.png", raws[-1])


def table(path, header, rows, widths, title=None, highlight=None, fs=11):
    n = len(rows) + 1
    fig, ax = plt.subplots(figsize=(sum(widths), 0.42 * n + (0.5 if title else 0.1)), dpi=160)
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=header, colWidths=[w / sum(widths) for w in widths],
                 loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(fs); t.scale(1, 1.55)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#e5e7eb")
        if r == 0:
            cell.set_facecolor("#0f3d3e"); cell.get_text().set_color("white"); cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#f3f8f8" if r % 2 == 0 else "white")
            if highlight and highlight(r - 1, c):
                cell.get_text().set_weight("bold"); cell.get_text().set_color("#0b7a3e")
    if title:
        ax.set_title(title, color=INK, fontsize=12, loc="left")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def actions():
    desc = ["不動", "向右走", "向右跳", "向右跑", "向右跑＋跳", "原地跳", "向左走"]
    rows = [[str(i), " + ".join(b), d] for i, (b, d) in enumerate(zip(SIMPLE_MOVEMENT, desc))]
    table(OUT / "actions_7.png", ["索引", "按鍵（SIMPLE_MOVEMENT）", "意義"], rows, [1.0, 3.2, 2.2], fs=12)


def read(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def episodes():
    a = read("../A_version/runs/A/eval_episodes.csv")
    b = read("runs/B15/eval_episodes.csv")

    def end(r):
        if r["clear"] == "1":
            return "通關"
        return "超時" if r["truncated"] == "1" else "死亡"
    rows = []
    for ra, rb in zip(a, b):
        rows.append([ra["episode"], ra["initial_noops"], ra["max_x"], end(ra), rb["max_x"], end(rb)])
    ma = sum(int(r["max_x"]) for r in a) / 10; mb = sum(int(r["max_x"]) for r in b) / 10
    ca = sum(int(r["clear"]) for r in a); cb = sum(int(r["clear"]) for r in b)
    rows.append(["合計", "", f"平均 {ma:.1f}", f"{ca}/10", f"平均 {mb:.1f}", f"{cb}/10"])
    table(OUT / "eval_episodes_A_vs_B15.png", ["回合", "開局不動格數", "A max_x", "A 結果", "B15 max_x", "B15 結果"],
          rows, [0.9, 1.5, 1.4, 1.1, 1.5, 1.1],
          title="正式 eval：種子 1000+i、先不動 i 格、greedy、上限 5,000 格畫面",
          highlight=lambda r, c: (c == 5 and rows[r][5] == "通關") or r == len(rows) - 1)


if __name__ == "__main__":
    model_inputs(); actions(); episodes()
    print("done")
