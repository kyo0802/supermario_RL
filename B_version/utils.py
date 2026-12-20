"""訓練與測試共用環境建置及影像前處理。"""
from pathlib import Path
import csv
import os
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import gymnasium as gym
import gym_super_mario_bros  # 匯入時註冊 SuperMarioBros 環境
from gym_super_mario_bros import smb_env
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

ENV_ID = "SuperMarioBros-1-1-v0"
# A 版的單張輸入形狀。B 版的輸入形狀由 config.py 的 frame_stack 決定：(frame_stack, 84, 84)。
INPUT_SHAPE = (1, 84, 84)
# 單一回合上限，以「畫面格數」計（TimeLimit 包在跳幀之內），A、B 兩版相同。
MAX_EPISODE_STEPS = 5000


def make_env(max_episode_steps=MAX_EPISODE_STEPS):
    # 顯示 RGB 影格由 OpenCV 處理，避免 pyglet 舊版視窗和 CPython 3.13 不相容。
    options = {"max_episode_steps": max_episode_steps}
    rom = Path(smb_env.smb1_rom_path())
    if os.name == "nt" and not str(rom).isascii():
        # nes-py 9.0.1 的 Windows 原生載入器需要 ASCII 路徑。只在本機初始化時
        # 使用已安裝套件的素材，完成後立即移除暫存副本。
        with TemporaryDirectory(prefix="mario-", dir=".") as directory:
            temp_rom = Path(directory) / "level.nes"
            shutil.copyfile(rom, temp_rom)
            with patch.object(smb_env, "smb1_rom_path", return_value=os.path.relpath(temp_rom)):
                env = gym.make(ENV_ID, **options)
    else:
        env = gym.make(ENV_ID, **options)
    # 將動作索引對應到按鍵組合。訓練與測試必須沿用相同的動作順序。
    return JoypadSpace(env, SIMPLE_MOVEMENT)


def preprocess_frame(frame):
    """(H,W,3) RGB → (1,84,84) uint8，模型收到 batch 後才正規化。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    # 灰階影像只有高和寬。[None, :, :] 在最前方加上通道維度，批次維度由 DQN.py 補上。
    return cv2.resize(gray, (84, 84))[None, :, :]


def display_frame(frame):
    cv2.imshow("Mario RL", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    if cv2.waitKey(1) & 0xff in (27, ord("q")):
        raise KeyboardInterrupt


def write_csv(path, rows):
    """先完整寫好再更新既有檔案。"""
    path = Path(path)
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


# ---------------- B 版新增：跳幀與畫面堆疊 ----------------
from collections import deque

import numpy as np


def gray84(frame):
    """(H,W,3) RGB → (84,84) uint8 灰階。B 版堆疊時每張畫面只存一次。"""
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (84, 84))


class FrameStack:
    """保存最近 k 個決策步的灰階畫面。reset 時用第一張畫面填滿，避免沿用上一回合的歷史。"""

    def __init__(self, k):
        self.k = k
        self.frames = deque(maxlen=k)

    def reset(self, frame):
        gray = gray84(frame)
        self.frames.clear()
        for _ in range(self.k):
            self.frames.append(gray)
        return self.state()

    def push(self, frame):
        self.frames.append(gray84(frame))
        return self.state()

    def state(self):
        # 回傳 k 張畫面的參照（tuple），不複製像素；Replay Buffer 因此每張畫面只佔一份記憶體。
        return tuple(self.frames)


def _without_a(buttons):
    """把按鍵組合拿掉 A 後，對應回 SIMPLE_MOVEMENT 的索引（只剩空組合時是 NOOP）。"""
    rest = [b for b in buttons if b != "A"] or ["NOOP"]
    return SIMPLE_MOVEMENT.index(rest)


# 含 A 的動作 → 同一動作去掉 A：right+A → right、right+A+B → right+B、A → NOOP。
RELEASE_A = {i: _without_a(b) for i, b in enumerate(SIMPLE_MOVEMENT) if "A" in b}


PLAYER_FLOAT_STATE = 0x001D  # NES RAM：Mario 的空中狀態，0 = 站在地面，1 = 跳躍中，2 = 下落


class LateStarts:
    """B11：訓練用的後段起點。用 nes-py 的 dump_state / load_state 自己保存與還原整台模擬器狀態，
    不碰 reset() 用來回到關卡開頭的備份槽，所以 env.reset() 仍會回到 1-1 開頭。

    observe()：每個決策後呼叫。本回合最遠位置第一次越過某個門檻後，在 Mario 第一次站在地面上、
    且沒有在死亡動畫時存檔（每個門檻最多 keep 份，滿了用 random 隨機替換一份）。
    start()：reset 後把模擬器還原到隨機一份存檔，並讓環境的獎勵計算（最遠位置、分數、時間等）從存檔處重新起算。
    """

    def __init__(self, thresholds, keep):
        self.thresholds = tuple(thresholds)
        self.keep = keep
        self.pool = {t: [] for t in self.thresholds}
        self.pending = set()

    def __len__(self):
        return sum(len(v) for v in self.pool.values())

    def new_episode(self):
        self.pending = set()

    def observe(self, env, max_x_before, max_x_after, info):
        import random
        for t in self.thresholds:
            if max_x_before < t <= max_x_after:
                self.pending.add(t)
        if not self.pending or info.get("is_dying") or info.get("is_dead") or info.get("flag_get"):
            return None
        if not on_ground(env):
            return None
        saved = []
        for t in sorted(self.pending):
            snap = (env.unwrapped.dump_state(), int(info["x_pos"]))
            if len(self.pool[t]) < self.keep:
                self.pool[t].append(snap)
            else:
                self.pool[t][random.randrange(self.keep)] = snap
            saved.append(t)
        self.pending = set()
        return saved

    def start(self, env, seed):
        import random
        snaps = [s for t in self.thresholds for s in self.pool[t]]
        state, _x = random.choice(snaps)
        return restore_start(env, seed, state)


def restore_start(env, seed, state):
    """B11、B14 共用：reset（重設 TimeLimit 計數與 done 旗標）後把模擬器還原到 state，
    再讓環境的最遠位置、分數、時間等追蹤值從還原後的 RAM 重新起算。不碰 reset() 用的備份槽。"""
    env.reset(seed=seed)
    base = env.unwrapped
    base.load_state(state)
    base._did_reset()
    return base.screen.copy(), base._get_info()


class RestartPool:
    """B14：失敗點重來池（只在訓練）。

    observe()：每個決策後呼叫；每 every 個決策、Mario 站在地面且沒在死亡動畫時存一份狀態（只留最近幾份）。
    episode_end(died)：回合以死亡或 stuck_death 結束時，把「結束前約 back 個決策」的存檔放進池子
    （取決策編號 ≤ 結束 − back 的最近一份；回合太短沒有這樣的存檔就不放）。池子最多 cap 份，滿了用 random 隨機替換。
    start()：從池中隨機一份開始。
    """

    def __init__(self, cap, back, every=5):
        from collections import deque
        self.cap, self.back, self.every = cap, back, every
        self.recent = deque(maxlen=back // every + 3)
        self.pool = []
        self.t = 0

    def __len__(self):
        return len(self.pool)

    def new_episode(self):
        self.recent.clear()
        self.t = 0

    def observe(self, env, info):
        self.t += 1
        if self.t % self.every or info.get("is_dying") or info.get("is_dead") or info.get("flag_get"):
            return
        if on_ground(env):
            self.recent.append((self.t, env.unwrapped.dump_state(), int(info["x_pos"])))

    def episode_end(self, died):
        import random
        if not died:
            return None
        older = [s for s in self.recent if s[0] <= self.t - self.back]
        if not older:
            return None
        snap = older[-1][1:]
        if len(self.pool) < self.cap:
            self.pool.append(snap)
        else:
            self.pool[random.randrange(self.cap)] = snap
        return snap[1]

    def start(self, env, seed):
        import random
        state, _x = random.choice(self.pool)
        return restore_start(env, seed, state)


def on_ground(env):
    """決策當下 Mario 是否站在地面上（讀 NES RAM 0x1D）。"""
    return int(env.unwrapped.ram[PLAYER_FLOAT_STATE]) == 0


def jump_release_first(prev_action, action, grounded):
    """B6 跳躍自動放開：上一個與這一個決策都含 A、而且 Mario 此刻站在地面上時，
    回傳第一格要按的「去掉 A」動作，否則 None。

    NES 的 A 要放開再按才會再跳；落地後連續選含 A 的動作時，在這一步的第一格放開 A，讓「一直選跳」真的會再跳。
    在空中不放開：跳多高取決於 A 按住多久，空中放開會把長跳切斷（第一版沒有這個條件，最高只跳 33 像素，
    按住可跳 64 像素，過不了高水管；見 experiments.md）。
    這是代理人的動作介面（和跳幀一樣），訓練與 eval 都要套用，不是改測試規則。
    """
    if grounded and prev_action is not None and prev_action in RELEASE_A and action in RELEASE_A:
        return RELEASE_A[action]
    return None


def skip_step(env, action, skip, prev_info, reward_fn=None, render=False, first_action=None):
    """同一個動作連按 skip 格畫面（first_action 不為 None 時，第一格改按 first_action：B6 的放開 A）。

    - 原始獎勵逐格加總；若給 reward_fn（custom_reward），也逐格以 (前一格, 這一格) 計算再加總，
      所以 A 版 reward.py 的每條規則在 B 版的意義完全相同（例如停滯仍是每格 -0.1）。
    - 回傳畫面為最後 2 格的像素最大值，消除 NES 精靈閃爍。
    - 途中終止或截斷就提早結束。
    """
    raw = shaped = 0.0
    last = []
    info = prev_info
    terminated = truncated = False
    frames = 0
    max_x = int(prev_info.get("x_pos", 0))
    cleared = False
    for i in range(skip):
        obs, r, terminated, truncated, new_info = env.step(first_action if i == 0 and first_action is not None
                                                            else action)
        frames += 1
        if render:
            display_frame(obs)
        raw += r
        if reward_fn is not None:
            shaped += reward_fn(r, info, new_info)
        info = new_info
        max_x = max(max_x, int(info["x_pos"]))
        cleared |= bool(info["flag_get"])
        last = (last + [obs])[-2:]
        if terminated or truncated:
            break
    obs = np.maximum(last[0], last[-1]) if len(last) == 2 else last[-1]
    return obs, raw, shaped, terminated, truncated, info, frames, max_x, cleared


if __name__ == "__main__":
    # 直接執行本檔可檢查環境、影像與動作。這一步不會訓練模型。
    env = make_env()
    try:
        observation, info = env.reset(seed=123)
        print("reset RGB:", observation.shape, observation.dtype)
        print("reset 回傳的 info 欄位", sorted(info))
        observation, reward, terminated, truncated, info = env.step(0)
        print("step 回傳的 info 欄位", sorted(info))
        print("model input:", preprocess_frame(observation).shape)
        print("actions:", env.action_space.n, "raw reward:", reward)
        print("terminated:", terminated, "truncated:", truncated,
              "x_pos:", info["x_pos"], "flag_get:", info["flag_get"])
    finally:
        env.close()
