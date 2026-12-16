"""B 版的實驗設定。用 run.py --preset 選擇，設定會一起存進權重檔，eval.py 依權重檔重建相同的輸入。

步數對齊：A 版 1 步 = 1 格畫面，共 100 萬格。B 版 1 步 = FRAME_SKIP 格畫面，
所以 B 版訓練 250,000 步 = 1,000,000 格畫面，兩版看到的遊戲畫面數相同。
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
)

# B2：在 B1 之上改「資料與探索」，演算法與學習率仍同 A。
B2 = dict(
    B1,
    buffer=100_000,       # 10 萬筆（每張畫面只存一份，約 0.7 GB）→ 減少「學了又忘」
    eps_start=1.0,        # ε 由 1.0 線性降到 0.05
    eps_end=0.05,
    eps_decay_steps=100_000,  # 前 10 萬步（40%）完成遞減，之後固定 0.05
    learning_starts=10_000,   # 前 1 萬步只收集經驗、不更新網路
    stuck_limit=100,      # 訓練時連續 100 步（400 格畫面）沒有刷新本回合最遠位置 → 截斷（truncated，不是終止）
)

PRESETS = {"B1": B1, "B2": B2}

DEFAULT_PRESET = "B1"
DEFAULT_STEPS = 250_000       # = 1,000,000 格畫面
