# B1 實驗紀錄

## 改動（相對 A 版）
只改輸入：frame_skip=4（每決策連按 4 格，最後 2 格取 max）、frame_stack=4（輸入 (4,84,84)）。
DQN 超參數全部同 A：buffer=10,000、ε 固定 0.3、learning_starts=32、lr=1e-5、target_sync=50、batch=32、γ=0.99、無卡住截斷。
獎勵：custom（同 A 版 reward.py）。

## 訓練
指令：`run.py --preset B1 --reward custom --steps 250000 --seed 42 --out runs/B1 --no-render`
- 250,000 步 = 997,593 格畫面，耗時 00:33:58（122.6 步/秒），updates=249,969
- 回合數 2,165；結束原因 terminated 2,164、budget 1
- best_x=2693，通關 0 次
- 每 1/4 訓練平均 max_x：658.1 → 668.1 → 649.6 → 711.3（最佳 1980 / 2469 / 2476 / 2693）
- 每 500 回合平均 max_x：651.8 / 681.1 / 644.9 / 681.2 / 746.7（最後 165 回合）

## 正式 eval（eval.py 預設，10 回合，ε=0 greedy）
mean_max_x=306.5，clears=0/10。10 回合全部在 x≈306~307、約 32 步就 terminated（同一位置死亡，推測撞第一隻栗寶寶）。

## 觀察
- 訓練中（ε=0.3）平均 max_x 約 650~750、偶爾到 2,000+，但 greedy 策略固定在 x≈306 死亡 → 學到的 Q 值沒有反映「探索時走得到的地方」。
- 跳幀解決了 A 版 eval 卡在水管前 5,000 步的問題（eval 不再超時），但策略本身仍很差。
- 下一步 B2：加大 buffer（10 萬）、ε 1.0→0.05 遞減、前 1 萬步暖身、卡住 100 步截斷。

比較圖：compare_A_B1.png；log：runs/B1_train.log
