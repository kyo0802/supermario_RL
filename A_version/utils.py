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
# 訓練與測試共用單筆輸入的形狀。若改用多張影像，兩邊的堆疊順序和重設方式也要一致。
INPUT_SHAPE = (1, 84, 84)
# 這是單一回合的步數上限。run.py 的 --steps 則是所有訓練回合合計的步數。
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
