# Mario 強化學習期末作業起始程式

方案一的目標是讓 Mario 在 Super Mario Bros. 1-1 更常通關、走得更遠。先完成 A 版的獎勵設計，再提出 B 版的改良方法。用相同的測試條件比較兩版，並用遊戲錄影解釋結果。

## 在 VS Code 按執行

完成下方環境安裝後，用 VS Code 開啟本專案資料夾，再開啟 `run.py`，按右上角的 **▶ 執行 Python 檔案** 即可。也可按 **Ctrl+F5** 使用專案附帶的「執行 Mario 訓練」設定。無須手動輸入終端機指令。

預設使用目前 `reward.py` 的自訂獎勵、訓練 20,000 步、種子 42，並開啟 Mario RL 遊戲視窗。進度會顯示在 VS Code 下方的終端機，每次自動在專案 `runs` 下建立 `custom_日期_時間` 資料夾；同秒重跑時另加序號。正常完成後，該資料夾包含 `train.csv` 與 `model.pt`。

要調整步數、種子、獎勵模式或畫面開關，直接修改 `run.py` 上方的 `DEFAULT_*` 設定、存檔，再按 ▶。在遊戲視窗按 `Q`／`Esc` 或在終端機按 `Ctrl+C` 可停止。提前停止時不會儲存最終權重。

Windows 專案設定使用 `.venv/Scripts/python.exe`。若 VS Code 曾經選過其他 Python，請點右下角 Python 版本，選本專案的 `.venv`；WSL/Linux 則選 `.venv/bin/python`。命令列參數仍可使用，會覆蓋對應的 `DEFAULT_*` 設定。

## A 版必須在 `reward.py` 實作至少 7 項規則

A 版沿用起始程式的 DQN 和單張灰階影像 `(1, 84, 84)`。保留 `coin_bonus` 的金幣規則，再自行設計並實作至少 6 項不同的獎勵或懲罰規則。`custom_reward` 會把每項規則的增減值加到原始獎勵。訓練 A 版時要啟用全部規則。遊戲原始獎勵不計入 7 項。

起始程式只提供 1 項金幣規則。完成其餘規則後，用 `--reward custom` 訓練 A 版。`--reward base` 只用遊戲原始獎勵，無法啟用 A 版的自訂規則。

### 如何填寫規則

1. 先在表格中寫下預期行為與可驗證的觸發條件。用 `python utils.py` 查看動作前後可用的遊戲資訊欄位。
2. 在 `reward.py` 的 `rule_2` 到 `rule_7` 中，將 `return NotImplemented` 換成自己的判斷式。每個函式只回傳該項的增減值。加分用正數，扣分用負數，未觸發時回傳 `0.0`。
3. `prev_info` 是動作前的資訊，`info` 是動作後的資訊。若同一步觸發多項規則，`custom_reward` 只加一次原始獎勵。請勿在各規則中重複加入原始獎勵。
4. 六個範本已列在 `RULES` 中。若另加規則或更改函式名稱，同步更新 `RULES` 和 `check_reward.py` 的案例。每完成一項，先手算並測試，再開始訓練。

**起始程式可以試跑。** 尚未填寫的範本會略過，只有一項金幣規則。測試通過只代表已列出的案例符合預期，請另外核對自己的七項規則。

### 成果簡報必填的規則表

**請在繳交的 PowerPoint 中逐項列出 A 版的所有規則。每項規則都要填齊下列四個欄位。** 可以複製簡報第 42 頁的表格或下表，依需要增加列數或分頁。第 1 列以金幣規則示範，請依實際程式與驗證方式填寫。

| 規則 | 觸發條件 | 獎勵或懲罰值 | 設計理由與預期行為 | 驗證方式 |
| --- | --- | --- | --- | --- |
| 1 金幣 | 這一步的金幣數比前一步多 | 每新增 1 枚加 0.25 分 | 鼓勵沿途收集金幣，預期 Mario 會順路跳起取幣。 | 金幣從 2 變 3 時檢查加分為 0.25，維持 3 時檢查加分為 0。從錄影觀察是否為了拿金幣而繞路。 |
| 2 |  |  |  |  |
| 3 |  |  |  |  |
| 4 |  |  |  |  |
| 5 |  |  |  |  |
| 6 |  |  |  |  |
| 7 |  |  |  |  |

## B 版可自行選擇改良方式

你可以調整模型架構、輸入方式、學習演算法或獎勵設計，也可組合多項改動。B 版可沿用 A 版的整組規則，無須另外設計 7 項。若只比較模型或輸入，兩版都用相同的 `reward.py` 和 `--reward custom`。在成果簡報中說明改動的理由和預期效果。

## 如何比較兩個版本

- 自行選擇兩版共用的訓練總步數。一次 `env.step(action)` 算一步。從重設遊戲到終止或截斷算一回合（episode），每回合預設最多 5,000 步。
- `--steps 20000` 表示這一版累計訓練 20,000 步。回合結束後繼續下一回合，步數持續累加。假設每回合恰好 1,000 步，就能訓練 20 回合。預算也可能在回合中途用完。
- 訓練完成後執行 `eval.py`。兩版分別載入自己的權重，固定權重各測試 10 回合，兩版合計 20 個測試回合。先比較通關次數，再比較平均最遠位置，最後對照同一開局的行為。
- 使用 Coding Agent 協助開發。選一個實際案例，在成果簡報及錄影說明指令、修改內容、預期和實測結果，以及採用、修正或拒絕的理由。

## 如何保存兩個版本

完成 A 版後，將程式檔複製到另一個目錄，再修改 B 版。兩版分別在各自的程式目錄執行訓練和測試。用 `--out runs/A` 和 `--out runs/B` 區分訓練結果。評估時用各自的程式和相符的權重，記錄版本、輸入格式、訓練步數與重跑指令。

若將單張影像改成四張連續灰階影像，每筆狀態會是 (4, 84, 84)。需在訓練和測試時建立相同的影格序列，每次重設遊戲時清空上一回合的歷史，並同步調整 `INPUT_SHAPE`、網路輸入與權重載入設定。

`--reward custom` 會使用目前程式目錄下 `reward.py` 的自訂獎勵。`--out` 只指定輸出目錄，不會替你切換程式或改變獎勵。權重與三份 CSV 都會記下訓練輸出目錄的最後一層名稱 `run_name`，讓你核對資料來源。

| 執行位置 | 訓練參數範例 | run_name | mode |
| --- | --- | --- | --- |
| A 版程式目錄 | `--reward custom --out runs/A` | A | custom |
| B 版程式目錄 | `--reward custom --out runs/B` | B | custom |

`mode` 是獎勵模式，兩版都使用自訂獎勵時，該欄都會顯示 `custom`。評估時另外指定輸出目錄，`run_name` 仍會沿用權重中的訓練名稱。

## 建立環境

使用 64 位元 CPython 3.13。請先解壓縮 ZIP，於包含 run.py 的目錄開啟終端機。Windows PowerShell 和 WSL 使用各自的虛擬環境。

若已安裝 Python 3.13，請在 Windows PowerShell 中執行下列指令。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

若環境限制啟用 PowerShell 腳本，可直接用 `.\.venv\Scripts\python.exe` 代替下列所有 `python` 指令。在裝有 Python 3.13 的 WSL/Linux 中，請在專案目錄執行下列指令。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

上課若使用 VS Code 搭配 WSL，在 WSL 終端機執行 `code .`，並在 VS Code 選取本目錄 `.venv/bin/python`。若未安裝編譯器或平台缺少 nes-py 的預編譯檔，請參考套件專案的安裝說明。

程式在可用時自動選擇 CUDA，其餘情形使用 CPU。使用相容的 NVIDIA GPU 與驅動程式時，可在安裝 requirements 之前先執行 `python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128`。以 `python -m pip freeze > environment.txt` 保存自己的環境供重現。

## 如何驗證獎勵規則

### 第一步　先跑金幣案例

執行下列指令只需要 Python，不必先安裝遊戲套件。

```text
python check_reward.py
```

程式會檢查取得一枚、數量不變、數量減少及一次取得兩枚金幣。每個案例都會比較分項分值和總獎勵。第一次執行時，會看到四個案例通過，以及六個尚未實作的範本名稱。

### 第二步　加入自己的測試

`check_reward.py` 的 `BASE_INFO` 提供共用的模擬資料，例如 `x_pos`、`coins`、`life` 和 `time`。在 `test_cases` 的清單中，每列依序填入案例名稱、動作前欄位、動作後欄位、原始獎勵與各項預期增減值。

```python
("取得一枚金幣", {"coins": 2}, {"coins": 3}, 1.0, {"coin_bonus": coin}),
```

- 前後兩筆資料分別從 `BASE_INFO` 複製再套用列出的欄位。若某個值前後都要維持在相同的非預設值，兩邊都要填寫。
- 最後的字典以函式名稱為鍵。未列出的規則預期貢獻 0 分。同一個動作觸發多項時，列出每項預期增減值。請先依規格手算，保留足以發現實作錯誤的測試。
- 建議為每項規則測試會觸發和不會觸發的情況，再檢查多項規則同時觸發的總和。若新增規則影響原有金幣案例，也請依設計補上對應預期值。
- 遇到缺少欄位的訊息，先確認欄位拼字與實際遊戲環境一致，再於 `BASE_INFO` 或該案例補齊資料。若出現預期值與實測值不同，對照觸發條件和計分方式找出差異。

### 第三步　核對訓練實際使用的獎勵

安裝套件後執行下列指令。第一個指令印出環境資訊、影像形狀與動作數。第二個指令以每枚金幣 0.25 分為驗證標準，逐一核對每個案例寫入 ReplayMemory 的值。

```text
python utils.py
python check_reward.py --replay --expect-coin 0.25
```

若原始獎勵為 1.0，金幣從 2 枚增至 3 枚且其他規則未觸發，`base` 會存入 1.0，`custom` 會存入 1.25。實際訓練時可加上 `--trace`，查看環境回傳的獎勵、自訂獎勵及寫入經驗回放的值。

`--expect-coin` 只設定測試的預期值，不改變訓練程式。省略此參數時，測試會採用 `reward.py` 的 `COIN_VALUE`。若想核對程式設定與原訂規格是否一致，請明確指定預期分值。

## 金幣獎勵的比較示例

假設 A 版已完成至少 7 項規則。A 版每新增 1 枚金幣加 0.25 分。若採用簡報第 15、39 頁的示例，只在 B 版的 `reward.py` 將 `COIN_VALUE` 改為 `0.50`，其餘規則與設定相同。在 B 版目錄驗證這個設計。

```text
python check_reward.py --replay --expect-coin 0.50
```

若只改模型或輸入，保留 A 版的金幣分值與其餘規則，使用對應的預期值驗證即可。

可從測試錄影逐回合統計取得的金幣數，或自行加入紀錄欄位。用測試 CSV 中的 `clear` 和 `max_x` 比較通關次數與平均最遠位置。若金幣變多、平均最遠位置卻下降，回看相同開局的路線與起跳時機，找出可能的原因。

## 訓練指令範例

在完成全部規則的 A 版目錄執行以下指令。

```text
python run.py --reward custom --steps 20000 --seed 42 --out runs/A
```

在改良後的 B 版目錄執行以下指令。此例的 B 版已在程式中調整金幣加分。

```text
python run.py --reward custom --steps 20000 --seed 42 --out runs/B
```

20,000 是可調整的示例環境步數。請讓兩版的環境、步數預算與隨機種子相同。每執行一次 env.step 就消耗一個訓練步數。起始程式在訓練期間固定 ε = 0.3，網路輸入為單張灰階影像，並在模型內除以 255。每次抽樣 32 筆，每 50 次梯度更新同步目標網路。每回合最多 5,000 步。截斷時結束回合，TD 目標仍可 bootstrap。真正終止時才遮蔽未來 Q 值。

A 版將權重存入 `runs/A/model.pt`，B 版存入 `runs/B/model.pt`。同目錄的 `train.csv` 記錄每回合的原始總獎勵、自訂總獎勵、最遠位置與結束原因。最後一列若為 budget，代表訓練步數在該回合中途用完。重跑時可用 `--out runs/B_v2` 建立另一個資料夾。加上 `--trace` 可查看前三步及自訂獎勵與原始獎勵不同時存入 Replay Buffer 的值。

訓練開始時會顯示 CPU 或 CUDA 裝置，之後約每 2 秒在終端機顯示一組訓練數據。第一步、回合結束及最後一步也會更新：

- **本回合**：從這回合開始累積的 reward、原始 `raw` 與自訂 `custom` reward、目前位置 `x`、本回合最遠位置 `max_x`。
- **全程**：從這次按 ▶ 開始，跨所有回合累積的 reward（包含目前回合）、全程最遠位置 `best_x`、通關回合數。重設遊戲時不歸零，同一回合最多計一次通關。
- **進度**：累計步數、完成百分比、目前回合、本回合步數、耗時、每秒步數與預估剩餘時間。

`reward(base)` 採用原始獎勵，`reward(custom)` 採用自訂獎勵。`custom` 已包含原始獎勵，不應再把 raw 與 custom 相加。累積 reward 包含負分，可能下降；`max_x` 與 `best_x` 記錄到過的最遠位置，不會因後退而降低。`max_x` 在新回合重設，`best_x` 則跨回合保留。全程累積 reward 用來追蹤本次訓練，不能單靠總和判斷模型是否進步，仍須依相同條件評估各回合表現。

`train.csv` 保留原有每回合欄位，另加 `total_raw_return`、`total_custom_return`、`best_x`、`clears`，表示該列記錄當下的全程統計。`budget` 仍代表步數預算用完的部分回合。預估剩餘時間會隨訓練速度變動，初期尚未開始更新權重時可能偏短。

在終端機按 `Ctrl+C`，或在 `--render` 遊戲視窗按 `Q`／`Esc`，會顯示最後完整處理步數的數據與停止訊息。已寫入 CSV 的回合紀錄會保留；中途停止的回合不另補寫 CSV，最終 `model.pt` 只在全部訓練步數正常完成後儲存。

## 訓練後各測試 10 回合並錄影

在 A 版目錄執行以下指令。

```text
python eval.py --checkpoint runs/A/model.pt
```

在 B 版目錄執行以下指令。

```text
python eval.py --checkpoint runs/B/model.pt
```

評估程式會在各版的權重目錄產生兩個檔案。

- `eval_episodes.csv` 保留各回合的開局條件、步數、最遠水平位置 max_x、是否通關與停止原因。
- `eval_summary.csv` 保留十回合的平均最遠位置 mean_max_x、通關次數 clears 與通關率 clear_rate。

兩版使用相同的 10 組條件，第 i 組（i = 0 到 9）的種子為 1000+i，重設後先不動 i 步，再一律選最大 Q 值的動作。每個測試回合預設最多 5,000 步。若要調整，可用 `--max-episode-steps` 為兩版指定相同的測試上限（10 到 5,000 步），並在報告中註明。即使不同開局仍會生成相同的行為，也請據實報告。

訓練預設會開啟 OpenCV 的 Mario RL 視窗；評估錄影時則在指令末尾加 `--render`，再以錄影軟體擷取遊戲與終端機。WSL 需有圖形介面才能開窗；無圖形介面時，訓練加 `--no-render`，評估維持預設不開窗。若只想示範權重行為，重跑 eval 時可加 `--out runs/demo`，避免覆寫正式測試結果。選一段失敗或行為改變的片段，對照 CSV 中相應的測試條件與數據解說。

## 繳交前核對

方案一繳交一份 ZIP，請確認內容齊全。

- **成果簡報（.pptx）** 須附 A 版至少 7 項規則的完整表格，每項均填寫觸發條件、獎勵或懲罰值、設計理由與預期行為、驗證方式。另列出兩版設計差異、訓練曲線、測試結果、行為分析和 1 個 Coding Agent 驗證案例。
- 附兩版的完整程式（含修改後的 `reward.py`）、套件版本與至少一份標明版本的最終權重。
- 兩版各附 `train.csv`、`eval_episodes.csv` 和 `eval_summary.csv`。
- 在 `README.md` 寫明版本差異、安裝與重跑步驟、權重路徑和 Coding Agent 案例的驗證方法。將有旁白的簡報錄影上傳 Google 雲端硬碟，連結放入 `README.md`，確認教師與助教可檢視。

## 程式定位

| 檔案 | 功能 |
| --- | --- |
| run.py | 選擇訓練用獎勵、收集遊戲互動、更新權重、寫入訓練記錄 |
| reward.py | 金幣規則、六個待實作函式與自訂獎勵加總 |
| model.py | 課程的 CustomCNN 與殘差卷積 |
| DQN.py | ReplayMemory、ε-greedy、DQN 目標與梯度更新 |
| utils.py | 遊戲建置、前處理、畫面顯示與 CSV |
| eval.py | 載入權重、共同開局、逐回合與彙總評估 |
| check_reward.py | 各規則的測試輸入、預期增減值、總獎勵與經驗回放檢查 |

## 版本與參考

Windows 的短程驗證採 Python 3.13.12、PyTorch 2.9.1+cu128 與 requirements.txt 中的遊戲套件。記錄的短程運行只檢查環境、參數更新、權重存取和評估輸出，無法據此推估最終通關能力。WSL 安裝命令供使用相同版本者參考。

- 套件版本與遊戲資訊：https://pypi.org/project/gym-super-mario-bros/9.1.0/
- 終止與截斷：https://gymnasium.farama.org/introduction/migration_guide/
- PyTorch 安裝選項：https://pytorch.org/get-started/previous-versions/
- VS Code 連線 WSL：https://code.visualstudio.com/docs/remote/wsl
