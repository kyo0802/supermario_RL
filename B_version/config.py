"""B 版的實驗設定。用 run.py --preset 選擇，設定會一起存進權重檔，eval.py 依權重檔重建相同的輸入。

步數對齊（決策數對齊）：A 版與 B 版都訓練 1,000,000 個決策步。A 版 1 步 = 1 格畫面；
B 版 1 步 = FRAME_SKIP（4）格畫面，所以 B 版約看到 4,000,000 格畫面。
早期「畫面數對齊」（B 版 250,000 步 ≈ 1,000,000 格）的結果保留在 git tag B1-done / B2-done / B3-done。
每回合上限仍是 5,000 格畫面（由環境的 TimeLimit 以畫面計算），與 A 版相同。
"""

# B1：只改輸入（跳幀 + 堆疊），DQN 的所有超參數維持與 A 版相同。
B1 = dict(
    frame_skip=4,         # 每個決策連按 4 格畫面
    frame_stack=4,        # 網路輸入為最近 4 個決策步的灰階畫面 (4, 84, 84)
    buffer=10_000,        # 同 A
    eps_start=0.3,        # 同 A：固定 ε = 0.3
    eps_end=0.3,
    eps_decay_steps=1,
    learning_starts=32,   # 同 A：Buffer 有 32 筆就開始更新
    stuck_limit=0,        # 0 = 不使用卡住截斷
    lr=1e-5,              # 同 A
    target_sync=50,       # 同 A：每 50 次梯度更新同步目標網路
    batch=32,             # 同 A
    gamma=0.99,           # 同 A
    double=False,         # 同 A：標準 DQN 目標
    dueling=False,        # 同 A：單一輸出層
    n_step=1,             # 同 A：1-step TD
    loss="mse",           # 同 A
    reward_scale=1.0,     # 同 A：存進 Buffer 的獎勵不縮放
    grad_clip=None,       # 同 A：不裁切梯度
)

# B2：在 B1 之上改「資料與探索」，演算法與學習率仍同 A。
B2 = dict(
    B1,
    buffer=100_000,       # 10 萬筆（每張畫面只存一份，約 0.7 GB）→ 減少「學了又忘」
    eps_start=1.0,        # ε 由 1.0 線性降到 0.05
    eps_end=0.05,
    eps_decay_steps=100_000,  # 前 10 萬步（100 萬步的 10%）完成遞減，之後固定 0.05
    learning_starts=10_000,   # 前 1 萬步只收集經驗、不更新網路
    stuck_limit=100,      # 訓練時連續 100 步（400 格畫面）沒有刷新本回合最遠位置 → 截斷（truncated，不是終止）
)

# B3：在 B2 之上改「演算法與學習」。
B3 = dict(
    B2,
    double=True,          # Double DQN
    dueling=True,         # Dueling 輸出：V(s) + A(s,a)
    n_step=3,             # 3-step TD（= 12 格畫面），讓「起跳 → 過水管」的回饋更快傳回
    loss="huber",         # Huber loss
    reward_scale=0.1,     # 存進 Buffer 前總獎勵 ÷10（規則數值不變，只縮小量級讓梯度穩定）
    grad_clip=10.0,       # 梯度範數上限 10
    lr=1e-4,              # 學習率 1e-5 → 1e-4
    target_sync=1000,     # 目標網路每 1000 次更新才同步，目標值更穩定
)

# B4：在 B3 之上改「長跑的穩定性」，其餘完全同 B3。
B4 = dict(
    B3,
    eps_decay_steps=500_000,  # ε 1.0 → 0.05 拉長到前 50 萬步（B3 只用前 10 萬步）
    lr_decay_start=500_000,   # 前 50 萬步學習率固定 1e-4，之後線性降到 lr_end（第 100 萬步）
    lr_end=2.5e-5,            # = 1e-4 的 1/4，降低後期 Q 值震盪
    eval_every=50_000,        # 每 5 萬步存一份獨立權重，並在另一個環境跑 greedy 與 ε=0.05 各 10 回合
)

# B5：在 B3 之上只改一件事（與 B3 單一變因比較）：訓練時「卡住」不再是 truncated，
# 而是 terminated（不 bootstrap）並額外扣一次死亡分數。動機：B3 的 greedy eval 會在第一座階梯前
# 停下不動到 5,000 格用完——停滯每步只扣一點，折扣加總後和「跳失敗死亡」差不多，原地不動成了局部最佳。
# 讓「卡住」在訓練中等同死亡，模型才會知道原地不動的代價。eval 與 reward.py 都不變。
B5 = dict(
    B3,
    stuck_terminal=True,      # 卡住 stuck_limit 步 → 回合以 terminated 結束（TD 目標不 bootstrap）
    stuck_penalty=-25.0,      # = reward.DEATH_PENALTY，在 reward_scale 之前加到自訂獎勵，每回合最多一次
)

# B6：在 B5 之上只改「動作介面」：連續兩個決策都含 A 時，這一步的第一格先放開 A（right+A → right…）。
# 對應 B5 eval 中「頂著牆一直按住右 + 跳」的卡法：一直按住 A 不會再跳。訓練與 eval 都套用（像跳幀一樣），
# 不是改測試規則。
B6 = dict(B5, jump_release=True)

# B7：在 B5 之上只改「卡住時的探索」（只在訓練）：連續超過 30 步沒有刷新最遠位置時，
# ε 至少 0.3，直到有前進或回合結束。對應 B5 eval 中「卡在階梯凹槽一直按左」：
# 脫困要「助跑 + 長跳」一串動作，ε=0.05 幾乎湊不出來。eval 仍是 greedy，不變。
B7 = dict(B5, stuck_explore_after=30, stuck_explore_eps=0.3)

# B8：在 B6 之上只改「訓練開局」：每個訓練回合 reset 後先隨機不動 0～30 格（單格 NOOP），
# 讓敵人的時間點每回合不同。NES 是決定性的（不同種子 reset 後 RAM 完全相同），B6 因此背了一條全速路線，
# 敵人相位對上才通關。0～30 涵蓋 eval 的開局等待 0～9 格；這只打亂開局相位，不是用測試結果挑模型。eval 不變。
B8 = dict(B6, train_noop_max=30)

# B9：在 B6 之上只改「跑步溢價」：規則 2 的破紀錄前進不論 dx 都用 0.1/像素（原本 dx ≥ 3 時 0.4）。
# 只在 B 版用設定覆寫，reward.py（A 版規則）不改；B1～B8 不受影響。
B9 = dict(B6, sprint_rate=0.1)

# B10：在 B8 之上只加 B7 的「卡住時提高探索」（只在訓練）：卡住超過 30 步時 ε 至少 0.3。
# 目的：B8 在 eval 有 11/30 回合站在階梯前一直按 right+B 不跳（greedy 定點循環），讓它在階梯前多試跳。
B10 = dict(B8, stuck_explore_after=30, stuck_explore_eps=0.3)

# B11：在 B10 之上只改「訓練回合的起點分布」：訓練中 Mario 第一次走過 x=2200、2600 時存下遊戲狀態
# （各保留最多 10 份，滿了隨機替換，讓敵人相位多樣），之後每個訓練回合有 30% 機率從其中一份存檔開始。
# 目的：B10 的兩個瓶頸（第二座階梯 x=2402 卡住、終點前 x≈2760 撞怪）都在後段，訓練回合平均只到 x≈1960，
# 那裡的經驗太少，Q 值分不出好壞。只用在訓練；eval 完全不變（一律從 1-1 開頭）。
B11 = dict(B10, late_start_x=(2200, 2600), late_start_prob=0.3, late_start_keep=10)

# B12：在 B10 之上只加 B4 的長跑設定（與 B4 相對 B3 的改動完全相同）：ε 在 50 萬步內遞減、
# 50 萬步後 LR 線性降到 1/4、每 5 萬步存 checkpoint 並定期評估。正式成績仍用第 100 萬步的 model.pt。
B12 = dict(B10, **{key: value for key, value in B4.items() if B3.get(key) != value})

# B13：在 B12 之上只加「權重滑動平均（EMA）」：每次梯度更新後，EMA ← 0.99998·EMA + 0.00002·主網路
# （有效視窗約 5 萬次更新），從第一次更新（learning_starts）開始。訓練過程（主網路、目標網路、探索）與 B12 完全相同，
# EMA 只是旁邊多存的一份權重。事先定好：model.pt = EMA 權重（正式成績），model_online.pt = 主網路權重（輔助對照）。
# 目的：B12 的策略在每 5 萬步之間 greedy 成績 0～7/10 跳動，最後停在哪一步影響很大；EMA 把最後幾萬步平均起來。
B13 = dict(B12, ema_decay=0.99998)

# B14：在 B10 之上只加「失敗點重來」（只在訓練）：回合中每 5 個決策、Mario 站在地面且沒在死亡動畫時存一份
# 模擬器狀態（只留最近的幾份）。回合以死亡或 stuck_death 結束時，把結束前約 45 個決策（約 3 秒）的存檔放進
# 重來池（最多 50 份，滿了隨機替換）。之後每個訓練回合有 20% 機率從池中隨機一份開始，其餘照常從頭開始（含 0～30 格等待）。
# 和 B11 不同：起點不是固定的後段位置，而是「實際失敗的地方」，中段失敗也會被練到。eval 完全不變。
B14 = dict(B10, restart_pool_p=0.2, restart_pool_cap=50, restart_back_decisions=45)

# B15：B13（EMA）與 B14（失敗點重來）的組合 = B12 設定 + EMA + 失敗點重來。
# 注意：B14 的基底是 B10，B13、B15 的基底是 B12（B12 = B10 + B4 長跑設定）。
B15 = dict(B13, restart_pool_p=0.2, restart_pool_cap=50, restart_back_decisions=45)

PRESETS = {"B1": B1, "B2": B2, "B3": B3, "B4": B4, "B5": B5, "B6": B6, "B7": B7, "B8": B8, "B9": B9,
           "B10": B10, "B11": B11, "B12": B12, "B13": B13, "B14": B14, "B15": B15}


def make_reward_fn(cfg):
    """訓練用的逐格自訂獎勵。沒有 sprint_rate 的設定直接用 reward.custom_reward（A 版規則）；
    B9 只把規則 2 的跑步費率換成 sprint_rate，其餘規則與數值完全相同。"""
    from reward import PROGRESS_CAP, SPRINT_DX, SPRINT_RATE, custom_reward
    rate = cfg.get("sprint_rate")
    if rate is None:
        return custom_reward

    def reward_fn(env_reward, prev_info, info):
        value = custom_reward(env_reward, prev_info, info)
        gain = int(info["x_pos"]) - int(prev_info["x_pos_max"])
        if gain > 0 and int(info["x_pos"]) - int(prev_info["x_pos"]) >= SPRINT_DX:
            value += (rate - SPRINT_RATE) * min(gain, PROGRESS_CAP)
        return value

    return reward_fn


def epsilon_at(step, cfg):
    """第 step 步（從 1 起算）的 ε：前 eps_decay_steps 步線性遞減，之後固定 eps_end。"""
    frac = min(1.0, (step - 1) / max(1, cfg["eps_decay_steps"]))
    return cfg["eps_start"] + frac * (cfg["eps_end"] - cfg["eps_start"])


def explore_epsilon(step, cfg, since_progress):
    """訓練時這一步的 ε：排程值；B7 卡住超過 stuck_explore_after 步時至少 stuck_explore_eps。"""
    eps = epsilon_at(step, cfg)
    after = cfg.get("stuck_explore_after")
    if after is not None and since_progress > after:
        eps = max(eps, cfg["stuck_explore_eps"])
    return eps


def stuck_outcome(cfg, since_progress, terminated, truncated, shaped):
    """訓練時的卡住處理。回傳 (terminated, truncated, shaped, reason)；reason 為 None 表示沒卡住。

    B2～B4：連續 stuck_limit 步沒有刷新最遠位置 → truncated（仍 bootstrap），reason="stuck"。
    B5（stuck_terminal=True）：改成 terminated 並在自訂獎勵加 stuck_penalty 一次，reason="stuck_death"。
    回合本來就因死亡結束時不算卡住。沒有 stuck_terminal 的設定行為與之前完全相同。
    """
    if not cfg["stuck_limit"] or since_progress < cfg["stuck_limit"] or terminated:
        return terminated, truncated, shaped, None
    if cfg.get("stuck_terminal", False):
        return True, truncated, shaped + cfg["stuck_penalty"], "stuck_death"
    return terminated, True, shaped, "stuck"


def lr_at(step, cfg, total_steps):
    """第 step 步的學習率。沒有 lr_decay_start 的設定（B1～B3）一律固定 lr。

    有設定時：step <= lr_decay_start 為 lr，之後線性降到第 total_steps 步的 lr_end。
    """
    start = cfg.get("lr_decay_start")
    if start is None or step <= start or total_steps <= start:
        return cfg["lr"]
    frac = min(1.0, (step - start) / (total_steps - start))
    return cfg["lr"] + frac * (cfg["lr_end"] - cfg["lr"])

DEFAULT_PRESET = "B1"
DEFAULT_STEPS = 1_000_000     # 決策數對齊 A 版 100 萬步（約 4,000,000 格畫面）
