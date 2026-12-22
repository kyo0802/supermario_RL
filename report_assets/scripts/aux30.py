"""30 回合輔助評估（不是正式成績）：開局種子 1000+i、先單格不動 i 格，i = 0～29；前 10 回合就是正式 eval。

B 版直接呼叫 B_version/eval.py 的 run_episodes（只把回合數 10 改成 30）；
A 版照 A_version/eval.py 的迴圈逐行重寫（A 的 eval 迴圈寫在 evaluate() 裡、回合數寫死 10）。
用法：在 A_version 或 B_version 內執行  python ../report_assets/scripts/aux30.py OUT.csv runs/X/model.pt ...
"""
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd()))
import eval as ev  # noqa: E402
from utils import make_env  # noqa: E402

torch.set_num_threads(2)
out = Path(sys.argv[1])
rows = []
for ck in sys.argv[2:]:
    snap = torch.load(ck, map_location="cpu", weights_only=True)
    name = snap.get("run_name", Path(ck).parent.name)
    env = make_env()
    if hasattr(ev, "run_episodes"):
        cfg = snap["config"]
        net = ev.CustomCNN((cfg["frame_stack"], 84, 84), 7, dueling=cfg.get("dueling", False))
        net.load_state_dict(snap["state_dict"]); net.eval()
        ev.EVAL_EPISODES = 30
        eps = ev.run_episodes(env, net, torch.device("cpu"), cfg["frame_skip"], cfg["frame_stack"],
                              run_name=name, jump_release=cfg.get("jump_release", False))
    else:
        from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
        from DQN import greedy_action
        from utils import preprocess_frame
        net = ev.CustomCNN(ev.INPUT_SHAPE, 7); net.load_state_dict(snap["state_dict"]); net.eval()
        noop = SIMPLE_MOVEMENT.index(["NOOP"]); eps = []
        for index in range(30):
            obs, info = env.reset(seed=1000 + index)
            max_x = int(info.get("x_pos", 0)); cleared = bool(info.get("flag_get", False))
            steps = 0; terminated = truncated = False
            while not (terminated or truncated):
                action = noop if steps < index else greedy_action(net, preprocess_frame(obs), torch.device("cpu"))
                obs, r, terminated, truncated, info = env.step(action)
                steps += 1; max_x = max(max_x, int(info["x_pos"])); cleared |= bool(info["flag_get"])
            eps.append({"episode": index + 1, "max_x": max_x, "clear": int(cleared),
                        "terminated": int(terminated), "truncated": int(truncated), "run_name": name})
    env.close()
    for e in eps:
        rows.append({k: e[k] for k in ("run_name", "episode", "max_x", "clear", "terminated", "truncated")})
    print(name, "official10", sum(e["clear"] for e in eps[:10]), "all30", sum(e["clear"] for e in eps),
          "mean30", round(sum(e["max_x"] for e in eps) / 30, 1), flush=True)
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
