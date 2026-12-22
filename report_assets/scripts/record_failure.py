"""錄製「卡住」型失敗片段：照 eval.py 原本的流程跑正式 10 回合，只錄指定回合，並把卡住的部分剪短。

在 B_version 執行，例如：
  python ../report_assets/scripts/record_failure.py --checkpoint runs/B5/model.pt --label B5 \
      --episode 1 --name B5_ep1_stuck_left --csv-out ../report_assets/clips/check_B5

左上角標出版本、回合、x、畫面格數與「這一步選的動作」。
片段從 Mario 第一次到達本回合最遠位置前 --before 秒開始，錄到之後 --after 秒，
畫面下方註明「卡住直到時間上限，後段省略」。之後與正式 eval_episodes.csv 比對 max_x / 結果。
"""
import argparse
import collections
import sys
from pathlib import Path

import cv2
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

sys.path.insert(0, str(Path.cwd()))
import eval as ev  # noqa: E402
import utils  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--label", required=True)
p.add_argument("--episode", type=int, required=True)
p.add_argument("--name", required=True)
p.add_argument("--out", type=Path, default=Path("../report_assets/clips"))
p.add_argument("--csv-out", type=Path, required=True)
p.add_argument("--before", type=float, default=5.0)
p.add_argument("--after", type=float, default=9.0)
p.add_argument("--fps", type=int, default=60)
p.add_argument("--scale", type=int, default=2)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

NOTE = "（卡住直到 5,000 格時間上限，後段省略）"
try:
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np
    FONT = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 21)
except Exception:  # 沒有 PIL 或字型時改用英文
    FONT = None
st = {"ep": 0, "frame": 0, "base": None, "action": "NOOP", "max_x": -1, "t_max": None,
      "buf": collections.deque(maxlen=int(a.before * a.fps)), "writer": None, "written": 0, "done": False}
path = a.out / f"{a.name}.mp4"


def render(frame, x, note=False):
    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_NEAREST)
    lines = [(f"{a.label}  ep {st['ep']}  x={x}  frame {st['frame']}", (255, 255, 255)),
             (f"action: {st['action']}", (80, 230, 255))]
    sizes = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)[0] for t, _ in lines]
    tw, th = max(w for w, _ in sizes), sizes[0][1]
    cv2.rectangle(img, (0, 0), (tw + 16, 2 * th + 28), (20, 20, 20), -1)
    for k, (t, col) in enumerate(lines):
        cv2.putText(img, t, (8, th + 9 + k * (th + 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, col, 2, cv2.LINE_AA)
    if note:
        h = img.shape[0]
        if FONT is not None:
            cv2.rectangle(img, (0, h - 36), (24 + 21 * len(NOTE), h), (20, 20, 20), -1)
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ImageDraw.Draw(pil).text((8, h - 32), NOTE, font=FONT, fill=(255, 220, 0))
            img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        else:
            msg = "(stuck until the 5,000-frame limit; rest omitted)"
            cv2.rectangle(img, (0, h - 30), (12 + 10 * len(msg), h), (0, 0, 0), -1)
            cv2.putText(img, msg, (6, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1, cv2.LINE_AA)
    return img


def open_writer(shape):
    h, w = shape[:2]
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), a.fps, (w, h))
    if not wr.isOpened():
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
    return wr


def write(frame):
    if st["ep"] != a.episode or st["done"]:
        return
    x = int(st["base"]._x_position)
    if x > st["max_x"]:
        st["max_x"], st["t_max"] = x, st["frame"]
    stuck_for = st["frame"] - st["t_max"]
    if stuck_for < 60:  # 還在前進：先放進緩衝（最多 before 秒）
        if st["writer"] is not None:  # 已開始錄，表示之前曾以為卡住、其實又前進了
            st["writer"].write(render(frame, x)); st["written"] += 1
        else:
            st["buf"].append(render(frame, x))
    else:
        if st["writer"] is None:
            img = render(frame, x, note=True)
            st["writer"] = open_writer(img.shape)
            for b in st["buf"]:
                st["writer"].write(b); st["written"] += 1
        st["writer"].write(render(frame, x, note=True)); st["written"] += 1
        if stuck_for >= a.after * a.fps:
            st["done"] = True
    st["frame"] += 1


orig_skip = ev.skip_step


def skip_step(env, action, *args, **kw):
    st["action"] = "+".join(SIMPLE_MOVEMENT[action])
    return orig_skip(env, action, *args, **kw)


orig_make_env = ev.make_env


def make_env(*args, **kw):
    env = orig_make_env(*args, **kw)
    st["base"] = env.unwrapped
    orig_reset = env.reset

    def reset(*r, **k):
        st["ep"] += 1
        st["frame"], st["action"] = 0, "NOOP"
        obs, info = orig_reset(*r, **k)
        write(obs)
        return obs, info

    env.reset = reset
    return env


ev.skip_step = skip_step
ev.make_env = make_env
ev.display_frame = write
utils.display_frame = write
try:
    ev.evaluate(argparse.Namespace(checkpoint=a.checkpoint, out=a.csv_out, render=True,
                                   max_episode_steps=utils.MAX_EPISODE_STEPS))
finally:
    if st["writer"] is not None:
        st["writer"].release()
        print(f"saved {path} ({st['written']} frames, first reached max x={st['max_x']} at frame {st['t_max']})")
    else:
        print("episode never got stuck; nothing written")
