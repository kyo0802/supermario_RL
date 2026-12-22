# Super Mario 1-1 強化學習期末專題（方案一）

成大電機「電腦視覺深度學習實作與應用」115-1 期末專題。
用 DQN 訓練 Mario 通過 Super Mario Bros. 1-1：先做**基準版 A**，再做**改良版 B**，以相同的決策數（每版 100 萬步）與相同的 10 組測試開局比較兩版。

- 成果簡報錄影與簡報檔：隨課程繳交（ZIP 與 Google 雲端），不放在這個 repo
- **最終 B 版 = B15**（`B_version/runs/B15/model.pt`）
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

比較順序：先比通關次數，再比 `mean_max_x`（10 回合各自最遠 x 的平均），最後對照同一開局的錄影。依事先定好的規則，報告採用的**最終 B 版是 B15**（通關 9/10、mean_max_x 3120.1）。

**變異說明**：10 回合的樣本很小。另用 30 個開局（種子 1000+i、先不動 i 格，i = 0～29；前 10 回合即正式 eval）做輔助測試：B15 11/30、B14 15/30、B10 15/30、A 0/30。B15 在正式 10 個開局通關 9 次，另外 20 個開局只有 2 次，所以 9/10 有一部分來自這 10 個開局的敵人相位對它有利；單一改動中最穩定有效的是 B14 的「失敗點重來」。輔助數字不取代正式成績，重跑方法見下方「報告素材」。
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
2026_RL_Mario_Starter/  原始起始程式（只附程式，試跑紀錄不放進 ZIP）
experiments.md        每組實驗的指令、數據與分析
report_assets/        簡報用的圖、測試錄影、30 回合輔助評估與產生它們的腳本
author.md             作業要求整理（依課程說明 PDF）
```

課程說明 PDF 不放在 repo 中。ZIP 不含虛擬環境（.venv）、訓練 log、中途存檔（runs/*/ckpt/）與測試用的 smoke runs；正式權重與三份 CSV 都在各版的 `runs/<版本>/`。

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
python eval.py --checkpoint runs/A/model.pt --out runs/A_rerun   # 加 --out 就不會覆蓋正式結果；與 runs/A/ 的兩份 CSV 逐位元相同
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

**案例：B6「跳鍵自動放開」的缺陷與修正**（工具：Claude Code）。完整紀錄見 `experiments.md`「第一版的缺陷與修正」與 `B_version/runs/B6_buggy_partial/README.md`。

| 步驟 | 內容 |
|---|---|
| 問題 | B5 的測試錄影中，Mario 頂著階梯一直按住 right+A，卻永遠不會再跳 |
| Agent 的建議 | NES 要放開 A 再按才會再跳；連續兩個決策都含 A 時，在 4 格中的第一格自動放開 A |
| 第一版測試 | 單元測試（放開的對應、只改第一格、eval 依設定套用）全部通過，開始訓練 |
| 異常 | 44 萬步最遠只到 x = 798；每 10 萬步平均 max_x 545→665，同期 B5 710→1290 |
| 預期 vs 實測 | 真環境連續選 right+A：一直按住最高 64 px；第一版只有 **33 px**（空中也放開 A，把長跳切斷）；修正版 68 px，落地後會再跳 |
| 判斷 | 採用但修正：只在站在地面上（RAM 0x1D == 0）時放開。第一版停在 466,161 步，修正版從頭重跑；B6 成為第一個在正式 eval 通關的版本，訓練中通關 23 → 416 次 |

**重跑驗證**（在 `B_version` 內）：

```powershell
python ../report_assets/scripts/b6_jump_check.py           # 印出一直按住 / 第一版 / 修正版的最高跳躍：64 / 33 / 68 像素
python test_b.py --env                                     # 含兩項真環境檢查：修正版跳躍高度不低於按住、落地後會再跳
```

## 報告素材（`report_assets/`）

| 路徑 | 內容 | 產生方式（在 `B_version` 內執行，A 版的片段在 `A_version` 內） |
|---|---|---|
| `clips/A_ep1.mp4`、`B15_ep1.mp4`、`B15_ep2.mp4`、`B15_ep5.mp4`、`B10_ep3.mp4`（影片不放在 repo，用右欄指令重錄） | 正式 eval 回合的錄影（60 fps，左上角標版本、回合、x） | `python ../report_assets/scripts/record_clips.py --checkpoint runs/B15/model.pt --label B15 --episodes 1 2 --out ../report_assets/clips --csv-out ../report_assets/clips/check_B15` |
| `clips/B5_ep1_stuck_left.mp4`、`B5_ep5_stuck_right.mp4`（同上，用右欄指令重錄） | B5 正式第 1、5 回合的卡住片段（左上角另標每一步選的動作；卡住後段省略），與正式 eval 一致 | `python ../report_assets/scripts/record_failure.py --checkpoint runs/B5/model.pt --label B5 --episode 1 --name B5_ep1_stuck_left --csv-out ../report_assets/clips/check_B5`（在 B_version 執行；第 5 回合改 `--episode 5 --name B5_ep5_stuck_right`） |
| `clips/check_*/` | 錄影時的評估結果，與正式 `eval_episodes.csv` 逐回合相同 | 同上 |
| `figures/` | 簡報用圖：模型輸入、訓練曲線、B6 跳躍高度、失敗分析 | `scripts/make_figures.py`、`b6_jump_check.py --plot`、`failure_frames.py`、`plot_train.py` |
| `data/aux30_*.csv` | 30 個開局的輔助評估（A、B1～B15） | `python ../report_assets/scripts/aux30.py OUT.csv runs/B15/model.pt ...` |
| `scripts/build_deck.py` | 產生簡報初稿 `report/RL_Mario_final.pptx`（簡報檔不放在 repo；封面姓名用環境變數 `REPORT_AUTHOR`） | 需 `python-pptx`（另建 `report_assets/.venv-report`，不影響訓練環境） |

錄影腳本只替換 eval.py 的畫面顯示函式，評估邏輯完全由原本的 eval.py 執行，所以錄到的就是正式那幾回合。
