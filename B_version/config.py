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

PRESETS = {"B1": B1, "B2": B2, "B3": B3, "B4": B4}


def epsilon_at(step, cfg):
    """第 step 步（從 1 起算）的 ε：前 eps_decay_steps 步線性遞減，之後固定 eps_end。"""
    frac = min(1.0, (step - 1) / max(1, cfg["eps_decay_steps"]))
    return cfg["eps_start"] + frac * (cfg["eps_end"] - cfg["eps_start"])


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
