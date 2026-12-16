"""一次性的排程腳本（B1～B4 決策數對齊 100 萬步）。與 Claude 的對話工作階段無關，獨立在背景執行。

1. 等 B1 / B2 / B3（已在跑）任一組結束 → 空出位置就開始 B4（runs/B4）。
2. 每組結束後：確認 log 有 [完成]；把 runs/X_1M 移成 runs/X（舊的 250k 結果在 git tag Bx-done 裡）、
   run_name 改回 X，再用 eval.py 跑正式評估（10 組種子、5000 格上限）。
   另可用 --launch B5（或 --launch B6 B7）開新的組、--b4-only PID 只監看已在跑的 B4。
3. 若某組沒有正常完成，換到新資料夾重跑一次；再失敗就記錄並放棄。
狀態寫在 runs/orchestrate_status.txt。
"""
import csv
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
PY = str(HERE / ".venv" / "Scripts" / "python.exe")
STATUS = RUNS / "orchestrate_status.txt"


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def alive(pid):
    # tasklist 的訊息是系統語系（cp950），以位元組比對，避免 UTF-8 解碼失敗。
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"], capture_output=True).stdout
    return f'"{pid}"'.encode() in out


def launch(preset, out_dir, log_path, extra=()):
    out_dir.mkdir(parents=True, exist_ok=True)
    f = open(log_path, "w", encoding="utf-8")
    p = subprocess.Popen([PY, "-X", "utf8", "run.py", "--preset", preset, "--steps", "1000000", "--seed", "42",
                          "--no-render", "--out", str(out_dir.relative_to(HERE)), *extra],
                         cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    log(f"啟動 {preset} pid={p.pid} out={out_dir.name}")
    return p


def completed(log_path):
    try:
        return "[完成]" in log_path.read_text(encoding="utf-8", errors="replace")[-5000:]
    except FileNotFoundError:
        return False


def rename_run(folder, name):
    """把 train.csv 的 run_name 欄與 model.pt 的 run_name 改成正式名稱（B3_1M → B3）。"""
    path = folder / "train.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    i = rows[0].index("run_name")
    for r in rows[1:]:
        r[i] = name
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)
    snap = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    snap["run_name"] = name
    torch.save(snap, folder / "model.pt")


def finalize(name, tmp_dir, tmp_log):
    final = RUNS / name
    if tmp_dir != final:
        old_logs = RUNS / "_old_250k_logs"
        old_logs.mkdir(exist_ok=True)
        for p in RUNS.glob(f"{name}_train*"):
            if p.is_file():
                shutil.move(str(p), old_logs / p.name)
        if final.exists():
            shutil.rmtree(final)  # 舊的 250k 結果已在 git（tag {name}-done）
        shutil.move(str(tmp_dir), final)
        shutil.move(str(final / tmp_log.name), final / f"{name}_train.log")
        rename_run(final, name)
    r = subprocess.run([PY, "-X", "utf8", "eval.py", "--checkpoint", str(final / "model.pt")],
                       cwd=HERE, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (final / f"{name}_eval.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    log(f"{name} 評估完成 rc={r.returncode}: {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]}")


def main():
    # name -> [pid or Popen, tmp_dir, tmp_log, retried, preset_args]
    if sys.argv[1] == "--launch":
        # 新開一組（例如 B5）：訓練到 runs/X_1M，完成後移到 runs/X 並評估。
        # 可一次給多組：--launch B6 B7（同時開跑）。
        jobs = {}
        for name in sys.argv[2:]:
            tmp = RUNS / f"{name}_1M"
            tmp_log = tmp / f"{name}_1M_train.log"
            jobs[name] = [launch(name, tmp, tmp_log), tmp, tmp_log, False]
        pending = []
    elif sys.argv[1] == "--b4-only":
        # B1～B3 已收尾；只監看已在跑的 B4（pid = argv[2]），結束後評估。
        jobs = {"B4": [int(sys.argv[2]), RUNS / "B4", RUNS / "B4" / "B4_train.log", False]}
        pending = []
    else:
        jobs = None
        pending = ["B4"]
    jobs = jobs or {
        "B1": [int(sys.argv[1]), RUNS / "B1_1M", RUNS / "B1_1M" / "B1_1M_train.log", False],
        "B2": [int(sys.argv[2]), RUNS / "B2_1M", RUNS / "B2_1M" / "B2_1M_train.log", False],
        "B3": [int(sys.argv[3]), RUNS / "B3_1M", RUNS / "B3_1M" / "B3_1M_train.log", False],
    }
    log(f"排程開始，監看 {[(k, v[0]) for k, v in jobs.items()]}")
    while jobs or pending:
        for name in list(jobs):
            proc, tmp_dir, tmp_log, retried = jobs[name]
            running = proc.poll() is None if isinstance(proc, subprocess.Popen) else alive(proc)
            if running:
                continue
            del jobs[name]
            if completed(tmp_log):
                log(f"{name} 訓練完成")
                try:
                    finalize(name, tmp_dir, tmp_log)
                except Exception as e:  # noqa: BLE001
                    log(f"{name} 收尾失敗：{e!r}")
            elif not retried:
                failed = tmp_dir.with_name(tmp_dir.name + "_failed")
                if failed.exists():
                    shutil.rmtree(failed)
                tmp_dir.rename(failed)
                log(f"{name} 未正常完成（log 已移到 {failed.name}），重跑一次")
                new_log = tmp_dir / tmp_log.name
                p = launch(name, tmp_dir, new_log)
                jobs[name] = [p, tmp_dir, new_log, True]
            else:
                log(f"{name} 重跑後仍未完成，放棄")
        if pending and len(jobs) < 3:
            name = pending.pop(0)
            out = RUNS / name
            p = launch(name, out, out / f"{name}_train.log")
            jobs[name] = [p, out, out / f"{name}_train.log", False]
        time.sleep(30)
    log("全部結束")


if __name__ == "__main__":
    main()
