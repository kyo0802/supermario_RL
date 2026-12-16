"""B 版新增功能的檢查：跳幀、最大值池化、畫面堆疊、逐格獎勵加總、Replay Buffer 疊圖。

執行：python test_b.py            （只需 numpy 與 opencv）
      python test_b.py --env      （另用真的 Mario 環境驗證跳幀的獎勵加總）
      python test_b.py --torch    （另檢查 DQN 的批次形狀，需要 torch）
"""
import argparse

import numpy as np

from utils import FrameStack, skip_step


class FakeEnv:
    """每格畫面 x_pos +1、原始獎勵 +1；第 term_at 格終止。畫面像素值 = 格數，方便檢查池化。"""

    def __init__(self, term_at=99):
        self.t, self.term_at = 0, term_at

    def step(self, action):
        self.t += 1
        obs = np.full((240, 256, 3), self.t % 256, dtype=np.uint8)
        info = {"x_pos": 40 + self.t, "flag_get": False}
        return obs, 1.0, self.t >= self.term_at, False, info


def check(name, cond):
    if not cond:
        raise SystemExit(f"[失敗] {name}")
    print(f"[通過] {name}")


def unit_tests():
    env = FakeEnv()
    calls = []
    fn = lambda r, prev, info: calls.append((prev["x_pos"], info["x_pos"])) or 0.5
    obs, raw, shaped, term, trunc, info, frames, max_x, clear = skip_step(
        env, 0, 4, {"x_pos": 40, "flag_get": False}, reward_fn=fn)
    check("跳幀連按 4 格", frames == 4 and env.t == 4)
    check("原始獎勵逐格加總", raw == 4.0)
    check("自訂獎勵逐格以 (前一格, 這一格) 計算", calls == [(40, 41), (41, 42), (42, 43), (43, 44)] and shaped == 2.0)
    check("畫面取最後 2 格最大值", int(obs[0, 0, 0]) == 4)
    check("max_x 為 4 格中最遠", max_x == 44)

    env = FakeEnv(term_at=2)
    obs, raw, shaped, term, *_rest = skip_step(env, 0, 4, {"x_pos": 40, "flag_get": False})
    check("途中終止就停止", env.t == 2 and term and raw == 2.0)

    fs = FrameStack(4)
    first = np.zeros((240, 256, 3), np.uint8)
    s0 = fs.reset(first)
    check("reset 用第一張畫面填滿 4 格", len(s0) == 4 and all(f is s0[0] for f in s0))
    s1 = fs.push(np.full((240, 256, 3), 200, np.uint8))
    check("push 後最新畫面在最後、最舊的被移除", int(s1[-1][0, 0]) == 200 and int(s1[0][0, 0]) == 0 and len(s1) == 4)
    check("堆疊後形狀 (4, 84, 84) uint8", np.stack(s1).shape == (4, 84, 84) and np.stack(s1).dtype == np.uint8)
    check("相鄰狀態共用畫面（省記憶體）", s1[2] is s0[3])
    s2 = fs.reset(first)
    check("新回合 reset 清掉上一回合的歷史", all(int(f[0, 0]) == 0 for f in s2))


def config_test():
    from config import PRESETS
    b1, b2 = PRESETS["B1"], PRESETS["B2"]
    same = [k for k in ("frame_skip", "frame_stack", "lr", "target_sync", "batch", "gamma") if b1[k] != b2[k]]
    check("B2 只改 buffer / ε / 暖身 / 卡住截斷，其餘同 B1", not same)
    check("B2 設定值", b2["buffer"] == 100_000 and b2["eps_start"] == 1.0 and b2["eps_end"] == 0.05
          and b2["eps_decay_steps"] == 100_000 and b2["learning_starts"] == 10_000 and b2["stuck_limit"] == 100)
    eps = lambda step, c: c["eps_start"] + min(1.0, (step - 1) / max(1, c["eps_decay_steps"])) * (c["eps_end"] - c["eps_start"])
    check("B1 的 ε 固定 0.3", all(abs(eps(t, b1) - 0.3) < 1e-12 for t in (1, 2, 1000, 250000)))
    check("B2 的 ε：第 1 步 1.0、第 50,001 步 0.525、10 萬步後 0.05",
          abs(eps(1, b2) - 1.0) < 1e-12 and abs(eps(50_001, b2) - 0.525) < 1e-12 and abs(eps(200_000, b2) - 0.05) < 1e-12)


def env_test():
    from reward import custom_reward
    from utils import make_env
    env = make_env()
    obs, info = env.reset(seed=0)
    # 同一串動作：逐格累加的自訂獎勵，必須等於 skip_step 回傳的總和。
    env2 = make_env()
    obs2, info2 = env2.reset(seed=0)
    prev, total = info, 0.0
    for _ in range(4):
        _, r, *_x, i = env.step(3)
        total += custom_reward(r, prev, i)
        prev = i
    _, raw, shaped, *_rest = skip_step(env2, 3, 4, info2, reward_fn=custom_reward)
    check("真環境：跳幀的自訂獎勵 = 逐格加總", abs(total - shaped) < 1e-9)
    env.close(); env2.close()


def torch_test():
    from DQN import DQN, ReplayMemory, greedy_action
    from model import CustomCNN
    import torch
    fs = FrameStack(4)
    s = fs.reset(np.zeros((240, 256, 3), np.uint8))
    mem = ReplayMemory(100)
    for _ in range(40):
        n = fs.push(np.random.randint(0, 255, (240, 256, 3), np.uint8))
        mem.push(s, 1, 0.5, n, False)
        s = n
    dqn = DQN(CustomCNN((4, 84, 84), 7), 7, torch.device("cpu"))
    dqn.train_per_step(mem.sample(32))
    check("DQN 可用堆疊狀態更新一次", dqn.update_count == 1)
    check("greedy_action 接受堆疊狀態", 0 <= greedy_action(dqn.q_net, s, torch.device("cpu")) < 7)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", action="store_true")
    p.add_argument("--torch", action="store_true")
    a = p.parse_args()
    unit_tests()
    config_test()
    if a.env:
        env_test()
    if a.torch:
        torch_test()
    print("全部通過")
