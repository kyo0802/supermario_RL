# Super Mario 1-1 強化學習期末專題（方案一）

成大電機「電腦視覺深度學習實作與應用」115-1 期末專題。
用 DQN 訓練 Mario 通過 Super Mario Bros. 1-1：先做**基準版 A**，再做**改良版 B**，以相同的訓練畫面數與相同的 10 組測試開局比較兩版。

- 成果簡報錄影（Google 雲端）：**TODO：上傳後貼連結**
- 詳細實驗紀錄：[`experiments.md`](experiments.md)

## 結果摘要

| 版本 | 改動（相對前一組） | 訓練畫面 | eval mean_max_x | eval 通關 | 權重 |
|---|---|---|---|---|---|
| A | 起始程式的 DQN、單張灰階 (1,84,84)，只改 `reward.py`（10 條規則） | 1,000,000 | 271.8 | 0/10 | `A_version/runs/A/model.pt` |
| B1 | + 跳幀 4（最後 2 格取最大值）+ 堆疊 4 張 (4,84,84) | 997,593 | 306.5 | 0/10 | `B_version/runs/B1/model.pt` |
| B2 | + Buffer 10 萬、ε 1.0→0.05、暖身 1 萬步、訓練卡住截斷 | 997,828 | 435.8 | 0/10 | `B_version/runs/B2/model.pt` |
| B3 | + Double DQN、Dueling、n-step 3、Huber、獎勵 ÷10、lr 1e-4、目標同步 1000、梯度裁切 | 997,727 | **676.3** | 0/10 | `B_version/runs/B3/model.pt` |

比較順序：先比通關次數，再比 `mean_max_x`（10 回合各自最遠 x 的平均），最後對照同一開局的錄影。
訓練曲線（橫軸為遊戲畫面數）：`A_version/runs/A/train_curve.png`、`B_version/runs/B2/compare_A_B1_B2.png`、`B_version/runs/B3/compare_A_B1_B2_B3.png`。

## 資料夾結構

```
A_version/            A 版（凍結，不再修改）
  reward.py           10 條獎勵規則（金幣 + 9 條自訂）
  check_reward.py     規則的單元測試（33 個案例）
  runs/A/             權重、train.csv、eval_episodes.csv、eval_summary.csv、訓練曲線
B_version/            B 版（同一份程式，用 --preset 切換 B1 / B2 / B3）
  config.py           各組實驗的超參數設定
  utils.py            新增 skip_step（跳幀，獎勵逐格加總）與 FrameStack（畫面堆疊）
  DQN.py / run.py     ε 遞減、暖身、卡住截斷、Double / n-step 等
  eval.py             依權重檔記錄的設定重建輸入，開局條件與 A 版相同
  test_b.py           B 版新增功能的測試
  runs/B1, B2, ...    各組結果
2026_RL_Mario_Starter/  原始起始程式（含 A 版開發時的試跑 runs/A_try）
experiments.md        每組實驗的指令、數據與分析
author.md             作業要求整理（依課程說明 PDF）
```

課程說明 PDF 不放在 repo 中。

## 環境安裝（Windows，uv）

需要 64 位元 CPython 3.13。A、B 兩個資料夾各自建立環境：

```powershell
cd A_version   # 或 B_version
uv venv --python 3.13 .venv
uv pip install --python .venv torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128   # 有 NVIDIA GPU 時
uv pip install --python .venv -r requirements.txt matplotlib
```

實際使用的套件版本見各資料夾的 `environment.txt`（Python 3.13.1、torch 2.9.1+cu128、gym-super-mario-bros 9.1.0、nes-py 9.0.1、gymnasium 1.2.2）。開發機：RTX 5070 Ti。

## 重跑

以下指令都在對應資料夾內執行（`python` 可換成 `.\.venv\Scripts\python.exe -X utf8`）。

**A 版**（1 步 = 1 格畫面）
```powershell
python check_reward.py --replay --expect-coin 0.25
python run.py --reward custom --steps 1000000 --seed 42 --out runs/A --no-render
python eval.py --checkpoint runs/A/model.pt
```

**B 版**（1 步 = 4 格畫面，所以 250,000 步 = 1,000,000 格畫面，與 A 版對齊）
```powershell
python test_b.py --env --torch
python check_reward.py --replay --expect-coin 0.25
python run.py --preset B1 --reward custom --steps 250000 --seed 42 --out runs/B1 --no-render
python eval.py --checkpoint runs/B1/model.pt
# B2、B3 同上，把 B1 換成 B2 / B3
```

**只看權重怎麼玩**（不覆蓋正式結果）
```powershell
python eval.py --checkpoint runs/B2/model.pt --render --out runs/demo
```

**畫訓練曲線**
```powershell
python plot_train.py ..\A_version\runs\A\train.csv runs\B1\train.csv runs\B2\train.csv runs\B3\train.csv --out compare.png
```

## 公平比較的設定

- 同一關卡（SuperMarioBros-1-1-v0）、同一份 `reward.py`、`--reward custom`、seed 42。
- 訓練量以**遊戲畫面數**對齊：A 100 萬步 × 1 格；B 25 萬步 × 4 格。
- 測試：`eval.py` 預設值，10 組開局（種子 1000+i，先以單格畫面不動 i 格），每回合上限 5,000 格畫面，固定選最大 Q 值（不加隨機）。
- B 版的跳幀把原始獎勵與自訂獎勵都逐格計算再加總，所以規則的意義和 A 版相同。
- 「訓練卡住截斷」只在訓練時使用，eval 不變。

## A 版獎勵規則（`reward.py`）

| # | 規則 | 觸發條件 | 分值 |
|---|---|---|---|
| 1 | 金幣（必備） | 本步金幣數增加 | 每枚 +0.25 |
| 2 | 破紀錄前進 | `x_pos` 超過動作前的 `x_pos_max` | +0.1/px，單步 dx≥3（衝刺）+0.4/px，單步最多計 15px |
| 3 | 通關 | `flag_get` 由 False 變 True | +100 |
| 4 | 死亡 | `is_dying` 或 `is_dead` 由 False 變 True | −25 |
| 5 | 停滯 | `x_pos` 沒有增加（未死亡、未通關） | −0.1 |
| 6 | 吃蘑菇／花 | `powerup_level` 增加 | 每級 +2 |
| 7 | 受傷降級 | `powerup_level` 減少且未死亡 | −16 |
| 8 | 落後 | `x_pos` 落後 `x_pos_max` 超過 48px | −0.05 |
| 9 | 障礙里程碑 | 最遠位置第一次越過 490、650、780、955、1150、1440、2500 | 每個 +15 |
| 10 | 掉坑預警 | `y_pos` 由 ≥60 往下穿越到 <60 | −20 |

這些規則加在 gym-super-mario-bros 9.1.0 的原始獎勵之上（原始獎勵已包含前進、時間、分數、金幣、變身 ±5、通關 +50、死亡 −25）。設計理由與驗證方式見成果簡報的規則表。

## Coding Agent 協作案例

**TODO**：簡報選定案例後補上重跑方法。候選：「掉坑預警」規則——原本推論掉坑時會立刻判死、預警沒有提前效果；讀套件原始碼並實測後發現 `is_dying` 要等 Mario 掉出畫面底部才成立，預警會在判死前約 12 格畫面觸發，因此修正判斷並保留此規則。可用 `python check_reward.py` 中「往下穿越 y=60」等案例重跑驗證。
