"""A、B 兩版均可使用 --reward custom。請在各版目錄中執行對應的程式。"""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from DQN import DQN, ReplayMemory
from model import CustomCNN
from reward import custom_reward
from utils import ENV_ID, INPUT_SHAPE, display_frame, make_env, preprocess_frame


# 直接按 VS Code 右上角「執行 Python 檔案」時，使用這組設定。
# 想調整訓練長度或關閉遊戲視窗，可修改下列數值後再按執行。
DEFAULT_REWARD = "custom"
DEFAULT_STEPS = 20_000
DEFAULT_SEED = 42
DEFAULT_RENDER = True
PROJECT_DIR = Path(__file__).resolve().parent


def create_run_folder(reward):
    """每次直接執行都建立新資料夾；同一時間啟動時以序號區分。"""
    runs_dir = PROJECT_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    name = f"{reward}_{datetime.now():%Y%m%d_%H%M%S}"
    suffix = 0
    while True:
        folder = runs_dir / (name if suffix == 0 else f"{name}_{suffix}")
        try:
            folder.mkdir(exist_ok=False)
            return folder
        except FileExistsError:
            suffix += 1


def format_duration(seconds):
    """將耗時或預估剩餘秒數顯示為 時:分:秒。"""
    if seconds is None:
        return "--:--:--"
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def print_progress(step, total, episode, episode_steps, elapsed, *, mode,
                   raw_return, custom_return, total_raw_return, total_custom_return,
                   current_x, max_x, best_x, clears):
    speed = step / elapsed if elapsed > 0 else 0.0
    remaining = (total - step) / speed if speed > 0 else None
    episode_reward = raw_return if mode == "base" else custom_return
    total_reward = total_raw_return if mode == "base" else total_custom_return
    print(
        f"\n[回合 {episode}] 累積 reward({mode})={episode_reward:.2f}"
        f" | raw={raw_return:.2f} | custom={custom_return:.2f}"
        f" | x={current_x} | max_x={max_x}\n"
        f"[全程] 累積 reward({mode})={total_reward:.2f}"
        f" | raw={total_raw_return:.2f} | custom={total_custom_return:.2f}"
        f" | best_x={best_x} | 通關回合={clears}\n"
        f"[進度] {step:,}/{total:,} 步 ({100 * step / total:.1f}%)"
        f" | 回合 {episode}，本回合 {episode_steps:,} 步"
        f" | 耗時 {format_duration(elapsed)}"
        f" | {speed:.1f} 步/秒 | 預估剩餘 {format_duration(remaining)}",
        flush=True,
    )


def train(args):
    if args.steps < 1:
        raise ValueError("--steps 必須大於 0")
    # --out 只指定輸出位置。必須先切換到對應的程式目錄，才會套用該版本的設計。
    folder = args.out if args.out is not None else create_run_folder(args.reward)
    run_name = folder.resolve().name
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "model.pt"
    log = folder / "train.csv"
    if checkpoint.exists() or log.exists():
        raise FileExistsError(f"{folder} 已有訓練結果。用 --out 指定新資料夾即可保留兩次結果。")

    # 讓 A、B 版採用相同的起始種子和訓練步數，再用 eval.py 比較遊戲表現。
    print(f"本次訓練 {run_name}，獎勵模式 {args.reward}，輸出目錄 {folder}", flush=True)
    if args.reward == "custom":
        print("custom 使用目前 reward.py 中的規則，會略過尚未實作的範本。可用 check_reward.py 檢查。", flush=True)
    else:
        print("base 只把遊戲原始獎勵存入 Replay Buffer。方案一 A 版請用 --reward custom。", flush=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 小型 CNN 在 CPU 上用少量執行緒通常更適合作即時互動。
    if device.type == "cpu":
        torch.set_num_threads(min(2, torch.get_num_threads()))

    print(f"[初始化] device={device}，正在建立遊戲環境與 DQN。", flush=True)
    last_progress = None
    env = make_env()
    try:
        n_actions = env.action_space.n
        dqn = DQN(CustomCNN(INPUT_SHAPE, n_actions), n_actions, device)
        memory = ReplayMemory(10000)
        episode = 0
        new_episode = True
        # 全程統計跨回合保留；本回合的 return 和 max_x 仍在 reset 時歸零。
        total_raw_return = total_custom_return = 0.0
        best_x = 0
        clears = 0
        print(f"[開始] 共 {args.steps:,} 步，約每 2 秒顯示進度。按 Ctrl+C 可停止。", flush=True)
        print("[指標] x=目前位置，max_x=本回合最遠位置，best_x=本次訓練最遠位置。", flush=True)
        started_at = last_report = perf_counter()
        # 每個回合結束時記一列。env_step 跨回合累計，可作為訓練曲線的橫軸。
        fields = ("env_step", "episode", "episode_steps", "raw_return",
                  "custom_return", "max_x", "clear", "end_reason", "run_name", "mode",
                  "total_raw_return", "total_custom_return", "best_x", "clears")

        with log.open("x", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(fields)
            file.flush()
            for step in range(1, args.steps + 1):
                if new_episode:
                    # 新回合從 reset 的資訊開始，避免拿上一回合的最後一步計算獎勵。
                    obs, prev_info = env.reset(seed=args.seed + episode)
                    state = preprocess_frame(obs)
                    episode += 1
                    ep_steps = 0
                    raw_return = shaped_return = 0.0
                    max_x = int(prev_info.get("x_pos", 0))
                    best_x = max(best_x, max_x)
                    cleared = False
                    new_episode = False

                action = dqn.take_action(state)
                obs, env_reward, terminated, truncated, info = env.step(action)
                if args.render:
                    display_frame(obs)
                next_state = preprocess_frame(obs)
                # 兩種模式都計算自訂值供記錄，只有 custom 會用它更新 DQN。
                # A、B 版都能用 custom。實際規則取決於各自目錄中的 reward.py。
                shaped = custom_reward(env_reward, prev_info, info)
                train_reward = float(env_reward if args.reward == "base" else shaped)
                memory.push(state, action, train_reward, next_state, terminated)
                # --trace 直接讀回最新一筆經驗的 reward，確認訓練使用的值。
                if args.trace and (step <= 3 or shaped != env_reward):
                    stored = memory.memory[-1][2]
                    print(f"step={step} env={env_reward} custom={shaped} replay={stored}", flush=True)
                if len(memory) >= 32:
                    dqn.train_per_step(memory.sample(32))
                ep_steps += 1
                raw_return += env_reward
                shaped_return += shaped
                total_raw_return += env_reward
                total_custom_return += shaped
                current_x = int(info["x_pos"])
                max_x = max(max_x, current_x)
                best_x = max(best_x, max_x)
                # 同一回合若連續回報 flag_get，只計一次通關。
                if bool(info["flag_get"]) and not cleared:
                    clears += 1
                    cleared = True
                # 到這一步才更新 prev_info，讓規則能比較動作前後的兩筆資訊。
                state, prev_info = next_state, info
                new_episode = bool(terminated or truncated)
                now = perf_counter()
                # 保存最後完整處理的一步；中止時不混入尚未計分的下一張畫面。
                last_progress = dict(
                    step=step, total=args.steps, episode=episode, episode_steps=ep_steps,
                    elapsed=now - started_at, mode=args.reward,
                    raw_return=raw_return, custom_return=shaped_return,
                    total_raw_return=total_raw_return, total_custom_return=total_custom_return,
                    current_x=current_x, max_x=max_x, best_x=best_x, clears=clears,
                )
                # 換行且立即輸出，終端機與 log 都可閱讀，也不會蓋掉 --trace 訊息。
                if step == 1 or step == args.steps or new_episode or now - last_report >= 2.0:
                    print_progress(**last_progress)
                    last_report = now
                if new_episode or step == args.steps:
                    reason = ("terminated" if terminated else
                              "truncated" if truncated else "budget")
                    writer.writerow((step, episode, ep_steps, raw_return,
                                     shaped_return, max_x, int(cleared), reason, run_name, args.reward,
                                     total_raw_return, total_custom_return, best_x, clears))
                    file.flush()
                    print(
                        f"[回合紀錄] 回合 {episode} | {ep_steps:,} 步"
                        f" | 原始獎勵 {raw_return:.2f} | 自訂獎勵 {shaped_return:.2f}"
                        f" | 最遠位置 {max_x} | 通關 {'是' if cleared else '否'}"
                        f" | 結束原因 {reason}",
                        flush=True,
                    )
        # 將本次訓練的名稱和設定一起存入權重檔，評估時可追溯來源。
        print("[儲存] 訓練步數已完成，正在儲存模型。", flush=True)
        snapshot = {"run_name": run_name, "state_dict": dqn.q_net.state_dict(), "input_shape": INPUT_SHAPE,
                    "n_actions": int(n_actions), "env_id": ENV_ID,
                    "mode": args.reward, "seed": args.seed, "steps": args.steps,
                    "updates": dqn.update_count}
        partial = checkpoint.with_suffix(".tmp")
        torch.save(snapshot, partial)
        partial.replace(checkpoint)
        print(f"[完成] device={device} steps={args.steps} updates={dqn.update_count} checkpoint={checkpoint}", flush=True)
    except KeyboardInterrupt:
        completed_steps = last_progress["step"] if last_progress is not None else 0
        if last_progress is not None:
            print_progress(**last_progress)
        model_status = (f"模型已儲存於 {checkpoint}。" if checkpoint.exists()
                        else "本次未儲存最終模型。")
        print(
            f"\n[已停止] 已完成 {completed_steps:,}/{args.steps:,} 步。"
            f"已寫入的回合紀錄保留於 {log}；{model_status}",
            flush=True,
        )
        raise SystemExit(130) from None
    finally:
        env.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="可直接執行 run.py；預設值見檔案上方 DEFAULT_*。A 版仍須完成至少 7 項規則。",
    )
    parser.add_argument("--reward", choices=("base", "custom"), default=DEFAULT_REWARD,
                        help="custom 使用目前的 reward.py，base 只用遊戲原始獎勵")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="跨回合累計的環境步數")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="訓練用隨機種子")
    parser.add_argument("--out", type=Path, help="訓練輸出目錄；未指定時自動在專案 runs 下建立日期時間資料夾")
    parser.add_argument("--trace", action="store_true", help="顯示前三步以及自訂獎勵改變的步驟")
    parser.add_argument("--render", action=argparse.BooleanOptionalAction, default=DEFAULT_RENDER,
                        help="顯示遊戲畫面；--no-render 可關閉視窗")
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
