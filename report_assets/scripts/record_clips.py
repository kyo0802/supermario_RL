"""用正式權重與「原封不動的 eval.py」錄下指定回合的 mp4（不覆蓋正式 CSV）。

做法：只替換 eval.py 的畫面顯示函式（display_frame）與環境的 reset，把每一格畫面寫進影片；
評估邏輯、種子、開局等待、greedy 選擇都由原本的 eval.py 執行。評估結果寫到 --csv-out，
之後與正式 eval_episodes.csv 比對 max_x / clear，確認錄到的就是正式那幾回合。

用法（在 A_version 或 B_version 資料夾內執行）：
  python ../report_assets/scripts/record_clips.py --checkpoint runs/B15/model.pt --label B15 \
      --episodes 1 2 --out ../report_assets/clips --csv-out ../report_assets/clips/B15_eval
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path.cwd()))
import utils  # noqa: E402
import eval as ev  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--label", required=True)
p.add_argument("--episodes", type=int, nargs="+", required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--csv-out", type=Path, required=True)
p.add_argument("--fps", type=int, default=60)
p.add_argument("--scale", type=int, default=2)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

state = {"ep": 0, "writer": None, "frame": 0, "base": None, "path": None}


def close():
    if state["writer"] is not None:
        state["writer"].release()
        print(f"saved {state['path']} ({state['frame']} frames)")
    state["writer"] = None


def write(frame):
    w = state["writer"]
    if w is None:
        return
    base = state["base"]
    x = int(base._x_position)
    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_NEAREST)
    text = f"{a.label}  ep {state['ep']}  x={x}  frame {state['frame']}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
    cv2.rectangle(img, (0, 0), (tw + 16, th + 18), (20, 20, 20), -1)
    cv2.putText(img, text, (8, th + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    w.write(img)
    state["frame"] += 1


orig_make_env = ev.make_env


def make_env(*args, **kw):
    env = orig_make_env(*args, **kw)
    state["base"] = env.unwrapped
    orig_reset = env.reset

    def reset(*r_args, **r_kw):
        close()
        state["ep"] += 1
        obs, info = orig_reset(*r_args, **r_kw)
        if state["ep"] in a.episodes:
            state["path"] = a.out / f"{a.label}_ep{state['ep']}.mp4"
            h, wd = obs.shape[:2]
            size = (wd * a.scale, h * a.scale)
            wr = cv2.VideoWriter(str(state["path"]), cv2.VideoWriter_fourcc(*"avc1"), a.fps, size)
            if not wr.isOpened():
                wr = cv2.VideoWriter(str(state["path"]), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, size)
            state["writer"], state["frame"] = wr, 0
            write(obs)
        return obs, info

    env.reset = reset
    return env


ev.make_env = make_env
ev.display_frame = write
utils.display_frame = write
try:
    ev.evaluate(argparse.Namespace(checkpoint=a.checkpoint, out=a.csv_out, render=True,
                                   max_episode_steps=utils.MAX_EPISODE_STEPS))
finally:
    close()
