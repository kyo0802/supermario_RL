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


def b3_config_test():
    from config import PRESETS
    b2, b3 = PRESETS["B2"], PRESETS["B3"]
    changed = sorted(k for k in b3 if b3[k] != b2[k])
    check("B3 只改演算法與學習相關設定", changed == sorted(
        ["double", "dueling", "n_step", "loss", "reward_scale", "grad_clip", "lr", "target_sync"]))
    check("B3 設定值", b3["double"] and b3["dueling"] and b3["n_step"] == 3 and b3["loss"] == "huber"
          and b3["reward_scale"] == 0.1 and b3["grad_clip"] == 10.0 and b3["lr"] == 1e-4 and b3["target_sync"] == 1000)


def b4_config_test():
    from config import PRESETS, epsilon_at, lr_at
    b3, b4 = PRESETS["B3"], PRESETS["B4"]
    changed = sorted(k for k in b4 if b4.get(k) != b3.get(k))
    check("B4 只改 ε 週期、學習率衰減、定期評估", changed == sorted(
        ["eps_decay_steps", "lr_decay_start", "lr_end", "eval_every"]))
    check("B4 設定值", b4["eps_decay_steps"] == 500_000 and b4["lr_decay_start"] == 500_000
          and b4["lr_end"] == 2.5e-5 and b4["eval_every"] == 50_000 and b4["lr"] == 1e-4)
    close = lambda a, b: abs(a - b) < 1e-12
    check("B4 的 ε：第 1 步 1.0、第 250,001 步 0.525、第 500,001 步起 0.05",
          close(epsilon_at(1, b4), 1.0) and close(epsilon_at(250_001, b4), 0.525)
          and close(epsilon_at(500_001, b4), 0.05) and close(epsilon_at(1_000_000, b4), 0.05))
    check("B3 的 ε 不受影響：第 100,001 步已是 0.05", close(epsilon_at(100_001, b3), 0.05))


def lr_schedule_test():
    from config import PRESETS, lr_at
    b4 = PRESETS["B4"]
    close = lambda a, b: abs(a - b) < 1e-15
    check("LR：50 萬步（含）以前固定 1e-4",
          close(lr_at(1, b4, 1_000_000), 1e-4) and close(lr_at(500_000, b4, 1_000_000), 1e-4))
    check("LR：75 萬步為 1e-4 與 2.5e-5 的中點 6.25e-5", close(lr_at(750_000, b4, 1_000_000), 6.25e-5))
    check("LR：第 100 萬步降到 2.5e-5", close(lr_at(1_000_000, b4, 1_000_000), 2.5e-5))
    check("LR：單調不增", all(lr_at(t, b4, 1_000_000) >= lr_at(t + 10_000, b4, 1_000_000)
                              for t in range(1, 990_001, 10_000)))
    check("LR：總步數不超過衰減起點時（例如短測試）維持固定", close(lr_at(2_000, b4, 2_000), 1e-4))
    check("B1～B3 的學習率全程固定", all(close(lr_at(t, PRESETS[n], 1_000_000), PRESETS[n]["lr"])
                                    for n in ("B1", "B2", "B3") for t in (1, 500_001, 1_000_000)))


def b5_config_test():
    from config import PRESETS, stuck_outcome
    from reward import DEATH_PENALTY
    b3, b5 = PRESETS["B3"], PRESETS["B5"]
    changed = sorted(k for k in b5 if b5.get(k) != b3.get(k))
    check("B5 只比 B3 多「卡住 = 死亡」兩個設定", changed == ["stuck_penalty", "stuck_terminal"])
    check("B5 設定值：卡住 terminated、扣分 = reward.DEATH_PENALTY",
          b5["stuck_terminal"] is True and b5["stuck_penalty"] == DEATH_PENALTY == -25.0 and b5["stuck_limit"] == 100)
    check("B1～B4 沒有開啟 stuck_terminal", not any(PRESETS[n].get("stuck_terminal") for n in ("B1", "B2", "B3", "B4")))
    # (cfg, since_progress, terminated, truncated, shaped) -> (terminated, truncated, shaped, reason)
    check("B5：未達 100 步不處理", stuck_outcome(b5, 99, False, False, 1.0) == (False, False, 1.0, None))
    check("B5：第 100 步 → terminated、扣 25 一次、原因 stuck_death",
          stuck_outcome(b5, 100, False, False, 1.0) == (True, False, -24.0, "stuck_death"))
    check("B5：本來就死亡的那一步不再加扣", stuck_outcome(b5, 100, True, False, -50.0) == (True, False, -50.0, None))
    check("B3：卡住仍是 truncated、不扣分（行為與之前相同）",
          stuck_outcome(b3, 100, False, False, 1.0) == (False, True, 1.0, "stuck"))
    check("B1：沒有卡住截斷", stuck_outcome(PRESETS["B1"], 10_000, False, False, 1.0) == (False, False, 1.0, None))
    # 「只扣一次」：模擬 B5 一個回合，卡住後回合結束，整回合只會有一步帶扣分。
    since, penalties = 0, 0
    for _ in range(300):
        since += 1
        term, _trunc, shaped, reason = stuck_outcome(b5, since, False, False, 0.0)
        penalties += shaped == -25.0
        if term:
            break
    check("B5：一個回合只扣一次（卡住當步回合就結束）", penalties == 1 and since == 100)


class RecordEnv(FakeEnv):
    """記下每一格實際按下的動作，用來檢查 B6 的「第一格放開 A」。"""

    def __init__(self, term_at=99):
        super().__init__(term_at)
        self.actions = []

    def step(self, action):
        self.actions.append(action)
        return super().step(action)


def b6_b7_test():
    from config import PRESETS, explore_epsilon
    from utils import RELEASE_A, jump_release_first
    b5, b6, b7 = PRESETS["B5"], PRESETS["B6"], PRESETS["B7"]
    check("B6 只比 B5 多 jump_release", sorted(k for k in b6 if b6.get(k) != b5.get(k)) == ["jump_release"]
          and b6["jump_release"] is True)
    check("B7 只比 B5 多卡住探索兩個設定",
          sorted(k for k in b7 if b7.get(k) != b5.get(k)) == ["stuck_explore_after", "stuck_explore_eps"]
          and b7["stuck_explore_after"] == 30 and b7["stuck_explore_eps"] == 0.3)
    check("B1～B5 沒有開 jump_release / 卡住探索",
          not any(PRESETS[n].get("jump_release") or PRESETS[n].get("stuck_explore_after") for n in ("B1", "B2", "B3", "B4", "B5")))
    # SIMPLE_MOVEMENT：0 NOOP、1 right、2 right+A、3 right+B、4 right+A+B、5 A、6 left
    check("去掉 A 的對應：right+A→right、right+A+B→right+B、A→NOOP", RELEASE_A == {2: 1, 4: 3, 5: 0})
    check("在地面上，只有上一步和這一步都含 A 才放開",
          jump_release_first(2, 2, True) == 1 and jump_release_first(5, 4, True) == 3
          and jump_release_first(4, 5, True) == 0 and jump_release_first(None, 2, True) is None
          and jump_release_first(1, 2, True) is None and jump_release_first(2, 1, True) is None
          and jump_release_first(6, 6, True) is None)
    check("在空中連續選 A 不放開（保留長跳）", all(jump_release_first(p, a, False) is None
                                               for p in (2, 4, 5) for a in (2, 4, 5)))
    env = RecordEnv()
    skip_step(env, 2, 4, {"x_pos": 40, "flag_get": False}, first_action=jump_release_first(2, 2, True))
    check("B6 只改 4 格中的第一格", env.actions == [1, 2, 2, 2])
    env = RecordEnv()
    skip_step(env, 2, 4, {"x_pos": 40, "flag_get": False}, first_action=jump_release_first(1, 2, True))
    check("上一步不含 A 時 4 格都照原動作", env.actions == [2, 2, 2, 2])

    check("B7：卡住 30 步以內 ε 照排程", abs(explore_epsilon(600_000, b7, 30) - 0.05) < 1e-12)
    check("B7：卡住超過 30 步 ε 至少 0.3", abs(explore_epsilon(600_000, b7, 31) - 0.3) < 1e-12)
    check("B7：排程 ε 本來就更高時取較高者", abs(explore_epsilon(1, b7, 50) - 1.0) < 1e-12)
    check("B7：有前進（since_progress 歸零）就回到排程 ε", abs(explore_epsilon(600_001, b7, 0) - 0.05) < 1e-12)
    check("B5、B6 卡住時 ε 不變", all(abs(explore_epsilon(600_000, PRESETS[n], 99) - 0.05) < 1e-12 for n in ("B5", "B6")))


def b8_b9_test():
    from config import PRESETS, make_reward_fn
    from reward import custom_reward
    b6, b8, b9 = PRESETS["B6"], PRESETS["B8"], PRESETS["B9"]
    check("B8 只比 B6 多 train_noop_max=30", sorted(k for k in b8 if b8.get(k) != b6.get(k)) == ["train_noop_max"]
          and b8["train_noop_max"] == 30)
    check("B9 只比 B6 多 sprint_rate=0.1", sorted(k for k in b9 if b9.get(k) != b6.get(k)) == ["sprint_rate"]
          and b9["sprint_rate"] == 0.1)
    check("B1～B7 沒有開 train_noop_max / sprint_rate",
          not any(PRESETS[n].get("train_noop_max") or PRESETS[n].get("sprint_rate") is not None
                  for n in ("B1", "B2", "B3", "B4", "B5", "B6", "B7")))
    check("沒有 sprint_rate 的設定直接用 reward.custom_reward", make_reward_fn(b6) is custom_reward)
    b10 = PRESETS["B10"]
    check("B10 只比 B8 多 B7 的卡住探索（30 步、ε 0.3）",
          sorted(k for k in b10 if b10.get(k) != b8.get(k)) == ["stuck_explore_after", "stuck_explore_eps"]
          and b10["stuck_explore_after"] == PRESETS["B7"]["stuck_explore_after"] == 30
          and b10["stuck_explore_eps"] == PRESETS["B7"]["stuck_explore_eps"] == 0.3
          and b10["jump_release"] and b10["train_noop_max"] == 30 and b10.get("sprint_rate") is None)
    base = {"coins": 0, "flag_get": False, "is_dying": False, "is_dead": False, "powerup_level": 0, "y_pos": 79}
    prev = dict(base, x_pos=300, x_pos_max=300)
    sprint = dict(base, x_pos=303, x_pos_max=303)   # 單格 dx = 3（跑步）
    walk = dict(base, x_pos=302, x_pos_max=302)     # 單格 dx = 2（走路）
    f6, f9 = make_reward_fn(b6), make_reward_fn(b9)
    check("dx=3：B6 每格 +1.2（0.4×3）、B9 +0.3（0.1×3）",
          abs(f6(0.0, prev, sprint) - 1.2) < 1e-9 and abs(f9(0.0, prev, sprint) - 0.3) < 1e-9)
    check("dx=2（走路）：B6 與 B9 相同 +0.2", abs(f6(0.0, prev, walk) - 0.2) < 1e-9 and abs(f9(0.0, prev, walk) - 0.2) < 1e-9)
    dead = dict(base, x_pos=300, x_pos_max=300, is_dying=True)
    check("其他規則（死亡、原始獎勵）B9 與 B6 相同",
          f9(-25.0, prev, dead) == f6(-25.0, prev, dead) == custom_reward(-25.0, prev, dead))


def b11_b12_test():
    from config import PRESETS
    b3, b4, b10, b11, b12 = (PRESETS[n] for n in ("B3", "B4", "B10", "B11", "B12"))
    check("B11 只比 B10 多後段開局三個設定",
          sorted(k for k in b11 if b11.get(k) != b10.get(k)) == ["late_start_keep", "late_start_prob", "late_start_x"]
          and b11["late_start_x"] == (2200, 2600) and b11["late_start_prob"] == 0.3 and b11["late_start_keep"] == 10)
    b4_diff = {k: b4[k] for k in b4 if b3.get(k) != b4[k]}
    check("B12 相對 B10 的改動 = B4 相對 B3 的改動（ε 50 萬步、LR 衰減到 1/4、每 5 萬步評估）",
          {k: b12[k] for k in b12 if b10.get(k) != b12[k]} == b4_diff
          and b4_diff == {"eps_decay_steps": 500_000, "lr_decay_start": 500_000, "lr_end": 2.5e-5, "eval_every": 50_000}
          and b12["lr_end"] == b12["lr"] / 4)
    check("B1～B10 沒有開後段開局", not any(PRESETS[n].get("late_start_x") for n in PRESETS if n not in ("B11",)))


def b13_b15_test():
    from config import PRESETS
    b10, b12, b13, b14, b15 = (PRESETS[n] for n in ("B10", "B12", "B13", "B14", "B15"))
    diff = lambda a, b: sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    restart = ["restart_back_decisions", "restart_pool_cap", "restart_pool_p"]
    check("B13 只比 B12 多 ema_decay=0.99998", diff(b13, b12) == ["ema_decay"] and b13["ema_decay"] == 0.99998)
    check("B14 只比 B10 多失敗點重來三個設定（0.2、50、45）", diff(b14, b10) == restart
          and (b14["restart_pool_p"], b14["restart_pool_cap"], b14["restart_back_decisions"]) == (0.2, 50, 45))
    check("B15 = B13 + B14 的三個設定", diff(b15, b13) == restart and all(b15[k] == b14[k] for k in restart))
    check("B1～B12 沒有開 EMA / 失敗點重來",
          not any(PRESETS[n].get("ema_decay") or PRESETS[n].get("restart_pool_p")
                  for n in PRESETS if n not in ("B13", "B14", "B15")))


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

    # B6：連續選 right+A 時，放開版仍要跳得和一直按住一樣高（約 64 像素），落地後還會再跳。
    from utils import jump_release_first, on_ground
    heights = {}
    for release in (False, True):
        env = make_env()
        obs, info = env.reset(seed=0)
        for _ in range(10):
            obs, _r, _t, _tr, info = env.step(0)
        prev, ys = None, []
        for _ in range(24):
            first = jump_release_first(prev, 2, on_ground(env)) if release else None
            obs, *_x, info, _n, _mx, _cl = skip_step(env, 2, 4, info, first_action=first)
            prev = 2
            ys.append(int(info["y_pos"]))
        env.close()
        heights[release] = ys
    hold, rel = heights[False], heights[True]
    check(f"真環境：B6 放開版的最高跳躍 {max(rel) - 79} 像素，不低於一直按住的 {max(hold) - 79} 像素",
          max(rel) - 79 >= 60 and max(rel) >= max(hold))
    landed = rel.index(79) if 79 in rel else len(rel)
    check("真環境：B6 落地後一直選 right+A 會再跳；一直按住則停在地面",
          any(y > 79 for y in rel[landed + 1:]) and all(y == 79 for y in hold[hold.index(79):]))


def restart_pool_env_test():
    """B14：失敗點重來池，用真實環境檢查。"""
    from utils import RestartPool, make_env, skip_step
    env = make_env()
    try:
        obs0, info0 = env.reset(seed=0)
        start_x0, start_screen = int(info0["x_pos"]), obs0.copy()
        pool = RestartPool(cap=2, back=10, every=5)
        pool.new_episode()
        info, xs = info0, []
        for _ in range(25):  # 往右走 25 個決策（第一隻栗寶寶之前）
            obs, r, _, term, trunc, info, n, mx, cl = skip_step(env, 1, 4, info)
            pool.observe(env, info)
            xs.append(int(info["x_pos"]))
        check("每 5 個決策、站在地面時存一份", [t for t, _, _ in pool.recent] == [5, 10, 15, 20, 25])
        check("回合不是死亡結束時不放進池子", pool.episode_end(False) is None and len(pool) == 0)
        x = pool.episode_end(True)
        check("死亡結束：放入結束前 ≥10 個決策的最近一份（第 15 個決策時的位置）", len(pool) == 1 and x == xs[14])
        obs, info = pool.start(env, seed=1)
        check("從池中存檔開始：x 與最遠位置 = 存檔處", int(info["x_pos"]) == x == int(info["x_pos_max"]))
        obs, r, _, term, trunc, info2, n, mx, cl = skip_step(env, 1, 4, info)
        check("從池中存檔開始後可以正常往前、獎勵正常", not term and int(info2["x_pos"]) > x and 0 < r < 30)
        obs1, info1 = env.reset(seed=0)
        check("還原過池中存檔後，env.reset() 仍回到 1-1 開頭", int(info1["x_pos"]) == start_x0
              and np.array_equal(obs1, start_screen))
        short = RestartPool(cap=2, back=45, every=5)
        short.new_episode()
        for _ in range(20):
            short.t += 1
        check("回合太短（不到 back 個決策）時不放進池子", short.episode_end(True) is None)
        import random as _random
        full = RestartPool(cap=2, back=0, every=1)
        full.pool = [("a", 1), ("b", 2)]
        full.recent.append((0, "c", 3))
        _random.seed(0)
        full.episode_end(True)
        check("池子滿了隨機替換一份，大小不變", len(full) == 2 and ("c", 3) in full.pool)
    finally:
        env.close()


def late_start_env_test():
    """B11：用真實環境檢查存檔／還原。門檻改成 x=100（第一隻栗寶寶之前），按住右走過去。"""
    import random as _random
    from utils import LateStarts, make_env, on_ground, skip_step
    env = make_env()
    try:
        obs0, info0 = env.reset(seed=0)
        start_x0, start_screen = int(info0["x_pos"]), obs0.copy()
        late = LateStarts((100,), keep=2)
        info, max_x, saved = info0, start_x0, None
        for _ in range(200):
            obs, r, _, term, trunc, info, n, step_max_x, cl = skip_step(env, 1, 4, info)
            saved = late.observe(env, max_x, step_max_x, info) or saved
            max_x = max(max_x, step_max_x)
            if saved or term or trunc:
                break
        check("跑過門檻後，第一次站在地面時存檔", saved == [100] and len(late) == 1 and on_ground(env))
        snap_x = late.pool[100][0][1]
        _random.seed(0)
        obs, info = late.start(env, seed=1)
        check("從存檔開始：x = 存檔處的 x，最遠位置也從那裡起算",
              int(info["x_pos"]) == snap_x >= 100 and int(info["x_pos_max"]) == snap_x)
        obs, r, _, term, trunc, info2, n, mx, cl = skip_step(env, 1, 4, info)
        check("從存檔開始後可以正常往前，原始獎勵沒有因為「瞬間移動」暴增",
              not term and int(info2["x_pos"]) > snap_x and 0 < r < 30)
        obs1, info1 = env.reset(seed=0)
        check("還原過存檔之後，env.reset() 仍回到 1-1 開頭（同樣的 x 與畫面）",
              int(info1["x_pos"]) == start_x0 and np.array_equal(obs1, start_screen))
    finally:
        env.close()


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

    # ---- B3：n-step ----
    from DQN import NStepBuffer
    mem = ReplayMemory(100)
    nb = NStepBuffer(3, 0.9)
    for t in range(5):
        nb.push(mem, f"s{t}", t, 1.0, f"s{t+1}", t == 4, episode_end=(t == 4))
    first = mem.memory[0]
    check("n-step：第一筆 = (s0, 0, 1+0.9+0.81, s3, 未終止, 0.9^3)",
          first[0] == "s0" and abs(first[2] - 2.71) < 1e-9 and first[3] == "s3" and not first[4] and abs(first[5] - 0.729) < 1e-9)
    check("n-step：回合結束時剩下的經驗全部送出，且都接到終止狀態",
          len(mem) == 5 and [m[3] for m in list(mem.memory)[2:]] == ["s5"] * 3 and all(m[4] for m in list(mem.memory)[2:]))
    check("n-step：最後一筆只累加 1 步", abs(mem.memory[-1][2] - 1.0) < 1e-9 and abs(mem.memory[-1][5] - 0.9) < 1e-9)

    # ---- B3：Dueling 與 Double ----
    net = CustomCNN((4, 84, 84), 7, dueling=True)
    out = net(torch.zeros(2, 4, 84, 84, dtype=torch.uint8))
    check("Dueling 輸出形狀 (2, 7)", tuple(out.shape) == (2, 7))
    dqn = DQN(CustomCNN((4, 84, 84), 7, dueling=True), 7, torch.device("cpu"), lr=1e-4,
              double=True, loss="huber", grad_clip=10.0, target_sync=1000)
    fs = FrameStack(4)
    s = fs.reset(np.zeros((240, 256, 3), np.uint8))
    mem = ReplayMemory(100)
    nb = NStepBuffer(3, 0.99)
    for t in range(40):
        n = fs.push(np.random.randint(0, 255, (240, 256, 3), np.uint8))
        nb.push(mem, s, 1, 0.05, n, False, episode_end=False)
        s = n
    dqn.train_per_step(mem.sample(32))
    check("B3（Double + Dueling + Huber + n-step + 梯度裁切）可以更新一次", dqn.update_count == 1)
    mem2 = ReplayMemory(2)
    mem2.push(None, 0, 1.25, None, False)
    check("舊的 push 寫法仍可用（check_reward --replay）", mem2.memory[-1][2] == 1.25 and mem2.memory[-1][5] is None)


    # ---- B13：EMA ----
    from DQN import EMA
    torch.manual_seed(0)
    net = CustomCNN((4, 84, 84), 7, dueling=True)
    ema = EMA(net, 0.75)
    before = {k: v.clone() for k, v in ema.net.state_dict().items()}
    with torch.no_grad():
        for p in net.parameters():
            p.add_(1.0)
    net.train()
    net(torch.zeros(2, 4, 84, 84, dtype=torch.uint8))  # 更新 BatchNorm 統計量與 num_batches_tracked
    online = {k: v.clone() for k, v in net.state_dict().items()}
    ema.update(net)
    after = ema.net.state_dict()
    ok = all(torch.allclose(after[k], 0.75 * before[k] + 0.25 * online[k]) for k in after if after[k].dtype.is_floating_point)
    ok_int = all(torch.equal(after[k], online[k]) for k in after if not after[k].dtype.is_floating_point)
    check("EMA：浮點參數與 BN 統計量 = 0.75·舊 + 0.25·主網路；整數 buffer 直接複製", ok and ok_int)
    check("EMA 更新不改主網路權重", all(torch.equal(net.state_dict()[k], online[k]) for k in online))
    check("EMA 網路不需要梯度", not any(p.requires_grad for p in ema.net.parameters()))

    def train_twice(use_ema):
        torch.manual_seed(1)
        np.random.seed(1)
        import random as _random
        _random.seed(1)
        d = DQN(CustomCNN((4, 84, 84), 7, dueling=True), 7, torch.device("cpu"), lr=1e-4,
                double=True, loss="huber", grad_clip=10.0, target_sync=2)
        fs = FrameStack(4)
        s0 = fs.reset(np.zeros((240, 256, 3), np.uint8))
        m = ReplayMemory(100)
        rng = np.random.RandomState(3)
        for _ in range(40):
            n = fs.push(rng.randint(0, 255, (240, 256, 3)).astype(np.uint8))
            m.push(s0, 1, 0.5, n, False)
            s0 = n
        e = None
        for _ in range(5):
            d.train_per_step(m.sample(8))
            if use_ema:
                e = EMA(d.q_net, 0.99) if e is None else e.update(d.q_net) or e
        return d
    a1, a2 = train_twice(False), train_twice(True)
    check("有沒有 EMA，主網路與目標網路的訓練結果完全相同",
          all(torch.equal(a1.q_net.state_dict()[k], a2.q_net.state_dict()[k]) for k in a1.q_net.state_dict())
          and all(torch.equal(a1.tgt_q_net.state_dict()[k], a2.tgt_q_net.state_dict()[k]) for k in a1.tgt_q_net.state_dict()))

    # ---- B6：eval.run_episodes 依權重設定套用放開 A ----
    from eval import run_episodes

    class AlwaysJump(torch.nn.Module):
        def forward(self, x):
            q = torch.zeros(x.shape[0], 7)
            q[:, 2] = 1.0  # 永遠選 right+A
            return q

    class EvalEnv(RecordEnv):
        class action_space:
            n = 7

        class unwrapped:  # 假環境：Mario 一直站在地面（RAM 0x1D = 0）
            ram = np.zeros(0x800, np.uint8)

        def reset(self, seed=None):
            self.t, self.actions = 0, []
            return np.zeros((240, 256, 3), np.uint8), {"x_pos": 40, "flag_get": False}

    # 每回合 reset 會清空紀錄，所以 env.actions 是第 10 回合：開局等待 9 格 NOOP，再 3 個決策（12 格）後終止。
    env = EvalEnv(term_at=9 + 12)
    run_episodes(env, AlwaysJump(), torch.device("cpu"), 4, 4, jump_release=True)
    first = env.actions
    check("eval（jump_release）：開局 NOOP 後第一個決策不放開，之後每個決策第一格放開 A",
          first == [0] * 9 + [2, 2, 2, 2] + [1, 2, 2, 2] + [1, 2, 2, 2])
    env = EvalEnv(term_at=9 + 12)
    run_episodes(env, AlwaysJump(), torch.device("cpu"), 4, 4, jump_release=False)
    check("eval（沒有 jump_release，B1～B5）：動作不變", env.actions[9:] == [2] * 12)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", action="store_true")
    p.add_argument("--torch", action="store_true")
    a = p.parse_args()
    unit_tests()
    config_test()
    b3_config_test()
    b4_config_test()
    lr_schedule_test()
    b5_config_test()
    b6_b7_test()
    b8_b9_test()
    b11_b12_test()
    b13_b15_test()
    if a.env:
        env_test()
        late_start_env_test()
        restart_pool_env_test()
    if a.torch:
        torch_test()
    print("全部通過")
