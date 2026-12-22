"""B6 協作案例的重跑檢查：真環境連續選 right+A，量三種動作介面的跳躍高度。

  hold  ：一直按住（B1～B5 的動作介面）
  buggy ：第一版規則——上一個與這一個決策都含 A 就在第一格放開 A（不看是否在空中）
  fixed ：修正版——只有站在地面上（RAM 0x1D == 0）才放開（utils.jump_release_first）

預期：fixed 的最高跳躍不低於 hold（約 64 像素），buggy 明顯較低；fixed 落地後會再跳。
用法（在 B_version 內）：python ../report_assets/scripts/b6_jump_check.py [--plot OUT.png]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from utils import RELEASE_A, jump_release_first, make_env, on_ground, skip_step  # noqa: E402

GROUND_Y = 79  # 站在地面時 info["y_pos"]


def buggy_release(prev, action):
    if prev is not None and prev in RELEASE_A and action in RELEASE_A:
        return RELEASE_A[action]
    return None


def run(mode, decisions=24):
    env = make_env()
    obs, info = env.reset(seed=0)
    for _ in range(10):
        obs, _r, _t, _tr, info = env.step(0)
    prev, ys = None, []
    for _ in range(decisions):
        if mode == "hold":
            first = None
        elif mode == "buggy":
            first = buggy_release(prev, 2)
        else:
            first = jump_release_first(prev, 2, on_ground(env))
        obs, *_x, info, _n, _mx, _cl = skip_step(env, 2, 4, info, first_action=first)
        prev = 2
        ys.append(int(info["y_pos"]) - GROUND_Y)
    env.close()
    return ys


if __name__ == "__main__":
    res = {m: run(m) for m in ("hold", "buggy", "fixed")}
    for m, ys in res.items():
        print(f"{m:5s} 最高跳躍 {max(ys):3d} 像素  每個決策的高度: {ys}")
    ok = res["fixed"] and max(res["fixed"]) >= max(res["hold"]) and max(res["buggy"]) < 50
    print("檢查：", "通過（修正版跳得和按住一樣高，第一版明顯較低）" if ok else "不符預期")
    if "--plot" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
        fig, ax = plt.subplots(figsize=(8, 3.6), dpi=160)
        lab = {"hold": "一直按住（B5）", "buggy": "第一版：每個決策都放開 A", "fixed": "修正版：只在地面上放開"}
        col = {"hold": "#888888", "buggy": "#d64545", "fixed": "#2a7de1"}
        for m, ys in res.items():
            ax.plot(range(1, len(ys) + 1), ys, marker="o", ms=3, color=col[m], label=f"{lab[m]}  最高 {max(ys)} px")
        ax.set_xlabel("決策（每個 4 格畫面），一直選 right+A")
        ax.set_ylabel("Mario 離地高度（像素）")
        ax.grid(alpha=.3)
        ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        out = sys.argv[sys.argv.index("--plot") + 1]
        fig.savefig(out)
        print("saved", out)
