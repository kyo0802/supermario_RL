# Super Mario 1-1 強化學習期末專題（方案一）

成大電機「電腦視覺深度學習實作與應用」115-1 期末專題。
用 DQN 訓練 Mario 通過 Super Mario Bros. 1-1：先做**基準版 A**，再做**改良版 B**，以相同的決策數（每版 100 萬步）與相同的 10 組測試開局比較兩版。

- 成果簡報錄影（Google 雲端）：**TODO：上傳後貼連結**
- 詳細實驗紀錄：[`experiments.md`](experiments.md)

## 結果摘要

每一版都訓練 **1,000,000 個決策**。A 版 1 個決策 = 1 格畫面；B 版跳幀 4，約 4,000,000 格畫面。
B1～B3 是逐步加入改良的消融實驗（每組只比前一組多一類改動）；B4、B5 都是在 B3 之上各改一類設定的對照；B6、B7 都是在 B5 之上各改一項；B8、B9 都是在 B6 之上各改一項；B10 是 B8 再加 B7 的卡住探索；B11、B12 都是在 B10 之上各改一項；B13 = B12 + EMA 權重、B14 = B10 + 失敗點重來、B15 = B13 + B14。所有版本用同一份 eval.py、同樣的測試規則。

| 版本 | 改動（相對前一組） | 決策 / 畫面 | 訓練通關 | eval mean_max_x | eval 通關 | 權重 |
|---|---|---|---|---|---|---|
| A | 起始程式的 DQN、單張灰階 (1,84,84)，只改 `reward.py`（10 條規則） | 1,000,000 / 1,000,000 | 0 | 271.8 | 0/10 | `A_version/runs/A/model.pt` |
| B1 | + 跳幀 4（最後 2 格取最大值）+ 堆疊 4 張 (4,84,84) | 1,000,000 / 3,991,440 | 1 | 435.0 | 0/10 | `B_version/runs/B1/model.pt` |
| B2 | + Buffer 10 萬、ε 1.0→0.05、暖身 1 萬步、訓練卡住截斷 | 1,000,000 / 3,992,237 | 0 | 417.7 | 0/10 | `B_version/runs/B2/model.pt` |
| B3 | + Double DQN、Dueling、n-step 3、Huber、獎勵 ÷10、lr 1e-4、目標同步 1000、梯度裁切 | 1,000,000 / 3,992,513 | 28 | 1708.8 | 0/10 | `B_version/runs/B3/model.pt` |
| B4 | B3 + ε 遞減拉長到 50 萬步、後半段 LR 線性降到 1/4、每 5 萬步存檔 + 定期評估 | 1,000,000 / 3,993,161 | 1 | 1982.5 | 0/10 | `B_version/runs/B4/model.pt` |
| B5 | B3 + 訓練中「卡住 100 步 = 死亡」（terminated、扣一次 −25） | 1,000,000 / 3,992,502 | 23 | **2268.5** | 0/10 | `B_version/runs/B5/model.pt` |
| B6 | B5 + 地面上連續選跳時自動放開 A（動作介面，eval 同樣套用） | 1,000,000 / 3,993,310 | **416** | 2131.2 | **1/10** | `B_version/runs/B6/model.pt` |
| B7 | B5 + 訓練中卡住超過 30 步時 ε 至少 0.3 | 1,000,000 / 3,992,776 | 122 | 2183.6 | 0/10 | `B_version/runs/B7/model.pt` |
| B8 | B6 + 訓練回合開局先隨機不動 0～30 格（eval 不變） | 1,000,000 / 4,080,777 | **614** | **2653.4** | **4/10** | `B_version/runs/B8/model.pt` |
| B9 | B6 + 拿掉跑步溢價（跑步也只算 0.1/像素，A 版 reward.py 不變） | 1,000,000 / 3,993,338 | 529 | 1706.2 | 1/10 | `B_version/runs/B9/model.pt` |
| B10 | B8 + 訓練中卡住超過 30 步時 ε 至少 0.3（同 B7） | 1,000,000 / 4,082,950 | 552 | **2817.1** | **5/10** | `B_version/runs/B10/model.pt` |
| B11 | B10 + 訓練回合 30% 從後段存檔（x≈2200、2600）開始（eval 不變） | 1,000,000 / 4,069,282 | 1,882 | 2340.2 | 2/10 | `B_version/runs/B11/model.pt` |
| B12 | B10 + B4 長跑設定（ε 50 萬步、後半 LR 衰減、每 5 萬步存檔） | 1,000,000 / 4,081,702 | 471 | 2088.5 | 2/10 | `B_version/runs/B12/model.pt` |
| B13 | B12 + EMA 權重當正式模型（主網路權重另存 model_online.pt） | 1,000,000 / 4,081,574 | 310 | 1968.1 | 2/10 | `B_version/runs/B13/model.pt` |
| B14 | B10 + 訓練回合 20% 從失敗點存檔開始（eval 不變） | 1,000,000 / 4,070,894 | 631 | 2927.7 | 6/10 | `B_version/runs/B14/model.pt` |
| **B15** | B13 + B14（B12 設定 + EMA + 失敗點重來） | 1,000,000 / 4,067,685 | 689 | **3120.1** | **9/10** | `B_version/runs/B15/model.pt` |

比較順序：先比通關次數，再比 `mean_max_x`（10 回合各自最遠 x 的平均），最後對照同一開局的錄影。正式成績最好的是 **B15**（通關 9/10、mean_max_x 3120.1）。30 回合輔助數字（開局等 0～29 格）：B15 11/30、B14 15/30、B10 15/30，詳見 experiments.md。
訓練曲線（橫軸為決策步數）：`A_version/runs/A/train_curve.png`、`B_version/runs/compare_A_B1_B15.png`（全部）、`B_version/runs/compare_B10_B12_B15.png`、`B_version/runs/compare_A_B1_B12.png`、`B_version/runs/compare_B10_B11_B12.png`、`B_version/runs/compare_A_B1_B10.png`、`B_version/runs/compare_B6_B8_B10.png`、`B_version/runs/compare_A_B1_B9.png`、`B_version/runs/compare_B6_B8_B9.png`、`B_version/runs/compare_A_B1_B7.png`、`B_version/runs/compare_B5_B6_B7.png`、`B_version/runs/compare_A_B1_B5.png`、`B_version/runs/compare_A_B3_B4_B5.png`、`B_version/runs/B3/compare_A_B1_B2_B3.png`；B4 定期評估：`B_version/runs/B4/periodic_eval.png`。
早期「畫面數對齊」（B 版 250,000 步 ≈ 100 萬格）的結果保留在 git tag `B1-done` / `B2-done` / `B3-done`，數據見 `experiments.md` 附錄。

## 資料夾結構

```
A_version/            A 版（凍結，不再修改）
  reward.py           10 條獎勵規則（金幣 + 9 條自訂）
  check_reward.py     規則的單元測試（33 個案例）
  runs/A/             權重、train.csv、eval_episodes.csv、eval_summary.csv、訓練曲線
B_version/            B 版（同一份程式，用 --preset 切換 B1～B15）
  config.py           各組實驗的超參數設定
  utils.py            新增 skip_step（跳幀，獎勵逐格加總）與 FrameStack（畫面堆疊）
  DQN.py / run.py     ε 遞減、暖身、卡住截斷、Double / n-step、LR 排程、定期存檔與評估等
  eval.py             依權重檔記錄的設定重建輸入，開局條件與 A 版相同
  test_b.py           B 版新增功能的測試
  plot_train.py       訓練曲線比較圖；plot_periodic.py 畫 B4 的定期評估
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

**B 版**（1 步 = 4 格畫面；100 萬步約 400 萬格畫面，決策數與 A 版對齊）
```powershell
python test_b.py --env --torch
python check_reward.py --replay --expect-coin 0.25
python run.py --preset B1 --reward custom --steps 1000000 --seed 42 --out runs/B1 --no-render
python eval.py --checkpoint runs/B1/model.pt
# B2～B15 同上，把 B1 換成 B2～B15（B6 的動作介面由 eval.py 依權重設定自動套用）（B4 會另外產生 runs/B4/ckpt/ 與 periodic_eval.csv）
python plot_periodic.py runs/B4/periodic_eval.csv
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
- 訓練量以**決策數**對齊：A、B 都是 100 萬個決策（網路更新次數相同）；A 1 個決策 = 1 格畫面，B 跳幀 4 所以約看到 400 萬格畫面，這是跳幀本身的效果。
- 測試：`eval.py` 預設值，10 組開局（種子 1000+i，先以單格畫面不動 i 格），每回合上限 5,000 格畫面，固定選最大 Q 值（不加隨機）。
- B 版的跳幀把原始獎勵與自訂獎勵都逐格計算再加總，所以規則的意義和 A 版相同。
- 「訓練卡住截斷」只在訓練時使用，eval 不變。
- 每一版的正式成績都是訓練結束時的最終 `model.pt`。B4 的定期評估用同一組測試種子，只當輔助觀察，不拿來挑模型。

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
