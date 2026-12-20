"""B 版訓練程式。用 --preset 選擇 config.py 中的實驗設定（B1：跳幀 4 + 堆疊 4，其餘同 A）。

--steps 以「決策步」計；一步 = frame_skip 格畫面。train.csv 另記 env_frames 供與 A 版以畫面數對齊比較。
"""
import argparse
from copy import deepcopy
import csv
from datetime import datetime
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from DQN import EMA, DQN, NStepBuffer, ReplayMemory
from model import CustomCNN
from config import DEFAULT_PRESET, DEFAULT_STEPS, PRESETS, explore_epsilon, lr_at, make_reward_fn, stuck_outcome
from eval import run_episodes
from utils import ENV_ID, FrameStack, LateStarts, RestartPool, jump_release_first, make_env, on_ground, skip_step


# 直接按 VS Code 右上角「執行 Python 檔案」時，使用這組設定。
# 想調整訓練長度或關閉遊戲視窗，可修改下列數值後再按執行。
DEFAULT_REWARD = "custom"
DEFAULT_SEED = 42
DEFAULT_RENDER = False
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


def print_progress(step, total, episode, episode_steps, elapsed, *, mode, frames, epsilon,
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
        f" | 畫面 {frames:,} 格 | ε={epsilon:.3f} | 回合 {episode}，本回合 {episode_steps:,} 步"
        f" | 耗時 {format_duration(elapsed)}"
        f" | {speed:.1f} 步/秒 | 預估剩餘 {format_duration(remaining)}",
        flush=True,
    )


PERIODIC_FIELDS = ("step", "env_frames", "mode", "mean_max_x", "clears",
                   *[f"ep{i}_max_x" for i in range(1, 11)])


def make_snapshot(run_name, dqn, input_shape, n_actions, args, step, env_frames, cfg, net=None, weights="online"):
    """權重檔內容。最終 model.pt 與 B4 的定期 checkpoint 同格式，eval.py 都能直接讀。
    B13：net 傳入 EMA 網路時存 EMA 權重（weights="ema"）。"""
    net = dqn.q_net if net is None else net
    return {"run_name": run_name, "state_dict": deepcopy(net.state_dict()), "input_shape": input_shape,
            "weights": weights,
            "n_actions": int(n_actions), "env_id": ENV_ID,
            "mode": args.reward, "seed": args.seed, "steps": step,
            "env_frames": env_frames, "updates": dqn.update_count,
            "preset": args.preset, "config": dict(cfg)}


def periodic_eval(eval_env, dqn, device, skip, k, step, env_frames, run_name, writer, jump_release=False, ema=None):
    """B4：在獨立的評估環境上跑 greedy 與 ε=0.05 各 10 回合（開局同 eval.py）。
    B13（有 EMA）：改成主網路 greedy 與 EMA greedy 各 10 回合（省略 ε=0.05）。只供觀察，不用來挑模型。

    用網路的副本推論，隨機數用獨立的 random.Random，不碰訓練環境、全域亂數與 Replay Buffer。
    """
    online = deepcopy(dqn.q_net).eval()
    if ema is None:
        plans = (("greedy", online, 0.0), ("eps0.05", online, 0.05))
    else:
        plans = (("greedy", online, 0.0), ("ema_greedy", deepcopy(ema.net).eval(), 0.0))
    results = []
    for mode, net, eps in plans:
        rows = run_episodes(eval_env, net, device, skip, k, epsilon=eps,
                            rng=random.Random(step), run_name=run_name, jump_release=jump_release)
        xs = [r["max_x"] for r in rows]
        clears = sum(r["clear"] for r in rows)
        writer.writerow((step, env_frames, mode, sum(xs) / len(xs), clears, *xs))
        results.append(f"{mode} mean_max_x={sum(xs) / len(xs):.1f} clears={clears}/10")
    return " | ".join(results)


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

    cfg = PRESETS[args.preset]
    skip, k = cfg["frame_skip"], cfg["frame_stack"]
    input_shape = (k, 84, 84)
    eval_every = args.eval_every if args.eval_every is not None else cfg.get("eval_every", 0)
    print(f"[設定] preset={args.preset} {cfg}", flush=True)
    if eval_every:
        print(f"[定期評估] 每 {eval_every:,} 步存 checkpoint 並跑 greedy / ε=0.05 各 10 回合", flush=True)
    print(f"[初始化] device={device}，正在建立遊戲環境與 DQN。", flush=True)
    last_progress = None
    env = make_env()
    eval_env = make_env() if eval_every else None
    periodic_file = None
    try:
        n_actions = env.action_space.n
        dqn = DQN(CustomCNN(input_shape, n_actions, dueling=cfg["dueling"]), n_actions, device, lr=cfg["lr"],
                  gamma=cfg["gamma"], epsilon=cfg["eps_start"], target_sync=cfg["target_sync"],
                  double=cfg["double"], loss=cfg["loss"], grad_clip=cfg["grad_clip"])
        memory = ReplayMemory(cfg["buffer"])
        nstep = NStepBuffer(cfg["n_step"], cfg["gamma"]) if cfg["n_step"] > 1 else None
        stack = FrameStack(k)
        episode = 0
        new_episode = True
        total_raw_return = total_custom_return = 0.0
        best_x = 0
        clears = 0
        env_frames = 0
        print(f"[開始] 共 {args.steps:,} 步（約 {args.steps * skip:,} 格畫面），約每 2 秒顯示進度。按 Ctrl+C 可停止。", flush=True)
        jump_release = cfg.get("jump_release", False)  # B6 起
        reward_fn = make_reward_fn(cfg)  # B9 只換跑步費率；其他版本就是 reward.custom_reward
        train_noop_max = cfg.get("train_noop_max", 0)  # B8：訓練開局隨機不動 0～N 格
        late = LateStarts(cfg["late_start_x"], cfg["late_start_keep"]) if cfg.get("late_start_x") else None  # B11
        late_episodes = late_clears = 0
        pool = (RestartPool(cfg["restart_pool_cap"], cfg["restart_back_decisions"])
                if cfg.get("restart_pool_p") else None)  # B14：失敗點重來
        pool_episodes = pool_clears = 0
        ema = None  # B13：第一次梯度更新時建立
        ema_decay = cfg.get("ema_decay")
        lr_schedule = cfg.get("lr_decay_start") is not None  # 只有 B4 會改學習率；B1～B3 維持固定
        periodic_writer = None
        if eval_every:
            (folder / "ckpt").mkdir(exist_ok=True)
            periodic_file = (folder / "periodic_eval.csv").open("x", newline="", encoding="utf-8-sig")
            periodic_writer = csv.writer(periodic_file)
            periodic_writer.writerow(PERIODIC_FIELDS)
            periodic_file.flush()
        started_at = last_report = perf_counter()
        fields = ("env_step", "env_frames", "episode", "episode_steps", "episode_frames", "raw_return",
                  "custom_return", "max_x", "clear", "end_reason", "run_name", "mode", "preset",
                  "total_raw_return", "total_custom_return", "best_x", "clears")
        if late is not None:
            fields += ("start_x",)  # B11：本回合起點（從存檔開始時為存檔的 x）
        if pool is not None:
            fields += ("start_x", "start_type")  # B14：起點與類型（scratch = 從頭、pool = 從失敗點存檔）

        with log.open("x", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(fields)
            file.flush()
            for step in range(1, args.steps + 1):
                if new_episode:
                    # B11：已有後段存檔時，以 late_start_prob 機率從隨機一份存檔開始（不再加開局等待）。
                    late_start = late is not None and len(late) > 0 and random.random() < cfg["late_start_prob"]
                    if late is not None:
                        late.new_episode()
                    # B14：池中已有失敗點存檔時，以 restart_pool_p 機率從其中隨機一份開始。
                    pool_start = (not late_start and pool is not None and len(pool) > 0
                                  and random.random() < cfg["restart_pool_p"])
                    if pool is not None:
                        pool.new_episode()
                    if pool_start:
                        obs, prev_info = pool.start(env, seed=args.seed + episode)
                        noops = 0
                        pool_episodes += 1
                    elif late_start:
                        obs, prev_info = late.start(env, seed=args.seed + episode)
                        noops = 0
                        late_episodes += 1
                    else:
                        obs, prev_info = env.reset(seed=args.seed + episode)
                        # B8：先以單格 NOOP 等待隨機 0～train_noop_max 格（亂數取自以 --seed 設定的 random），
                        # 這些格不存進 Replay Buffer、不計獎勵，只改變敵人相位。
                        noops = random.randint(0, train_noop_max) if train_noop_max else 0
                        for _ in range(noops):
                            obs, _r, _te, _tr, prev_info = env.step(0)
                    start_x = int(prev_info.get("x_pos", 0))
                    env_frames += noops
                    state = stack.reset(obs)
                    episode += 1
                    ep_steps = 0
                    ep_frames = noops
                    raw_return = shaped_return = 0.0
                    max_x = int(prev_info.get("x_pos", 0))
                    best_x = max(best_x, max_x)
                    cleared = False
                    new_episode = False
                    since_progress = 0
                    prev_action = None  # B6：新回合的第一個決策不放開 A

                # ε 線性遞減：前 eps_decay_steps 步由 eps_start 降到 eps_end（B1 兩者相同 = 固定 0.3）。
                # B7：卡住超過 stuck_explore_after 步時 ε 至少 stuck_explore_eps（只在訓練）。
                dqn.epsilon = explore_epsilon(step, cfg, since_progress)
                if lr_schedule:
                    for group in dqn.optimizer.param_groups:
                        group["lr"] = lr_at(step, cfg, args.steps)
                action = dqn.take_action(state)
                # 連按 skip 格畫面；原始獎勵與自訂獎勵都逐格計算後加總（reward.py 與 A 版相同）。
                obs, env_reward, shaped, terminated, truncated, info, frames, step_max_x, step_clear = skip_step(
                    env, action, skip, prev_info, reward_fn=reward_fn, render=args.render,
                    first_action=jump_release_first(prev_action, action, on_ground(env)) if jump_release else None)
                prev_action = action
                next_state = stack.push(obs)
                # 卡住截斷（只在訓練）：連續 stuck_limit 步沒有刷新本回合最遠位置就結束回合。
                # B2～B4 設為 truncated，TD 目標仍會 bootstrap；B5 改成 terminated 並扣一次死亡分數（見 config.B5）。
                if pool is not None:
                    pool.observe(env, info)
                if late is not None:
                    saved = late.observe(env, max_x, step_max_x, info)
                    if saved:
                        print(f"[後段存檔] x={info['x_pos']} 門檻 {saved}，存檔數 "
                              f"{ {t: len(v) for t, v in late.pool.items()} }", flush=True)
                if step_max_x > max_x:
                    since_progress = 0
                else:
                    since_progress += 1
                terminated, truncated, shaped, stuck = stuck_outcome(cfg, since_progress, terminated, truncated, shaped)
                train_reward = float(env_reward if args.reward == "base" else shaped)
                train_reward *= cfg["reward_scale"]
                if nstep is None:
                    memory.push(state, action, train_reward, next_state, terminated)
                else:
                    nstep.push(memory, state, action, train_reward, next_state, terminated,
                               episode_end=bool(terminated or truncated))
                if args.trace and (step <= 3 or shaped != env_reward) and len(memory):
                    stored = memory.memory[-1][2]
                    print(f"step={step} frames={frames} env={env_reward} custom={shaped} replay={stored}", flush=True)
                if len(memory) >= max(cfg["batch"], cfg["learning_starts"]):
                    dqn.train_per_step(memory.sample(cfg["batch"]))
                    if ema_decay:
                        if ema is None:
                            ema = EMA(dqn.q_net, ema_decay)
                        else:
                            ema.update(dqn.q_net)
                ep_steps += 1
                ep_frames += frames
                env_frames += frames
                raw_return += env_reward
                shaped_return += shaped
                total_raw_return += env_reward
                total_custom_return += shaped
                current_x = int(info["x_pos"])
                max_x = max(max_x, step_max_x)
                best_x = max(best_x, max_x)
                if step_clear and not cleared:
                    clears += 1
                    cleared = True
                    late_clears += int(late is not None and late_start)
                    pool_clears += int(pool is not None and pool_start)
                state, prev_info = next_state, info
                new_episode = bool(terminated or truncated)
                now = perf_counter()
                last_progress = dict(
                    step=step, total=args.steps, episode=episode, episode_steps=ep_steps,
                    elapsed=now - started_at, mode=args.reward, frames=env_frames, epsilon=dqn.epsilon,
                    raw_return=raw_return, custom_return=shaped_return,
                    total_raw_return=total_raw_return, total_custom_return=total_custom_return,
                    current_x=current_x, max_x=max_x, best_x=best_x, clears=clears,
                )
                if step == 1 or step == args.steps or new_episode or now - last_report >= 2.0:
                    print_progress(**last_progress)
                    last_report = now
                if new_episode or step == args.steps:
                    reason = (stuck if stuck else "terminated" if terminated else
                              "truncated" if truncated else "budget")
                    row = (step, env_frames, episode, ep_steps, ep_frames, raw_return,
                           shaped_return, max_x, int(cleared), reason, run_name, args.reward,
                           args.preset, total_raw_return, total_custom_return, best_x, clears)
                    extra = ()
                    if late is not None:
                        extra = (start_x,)
                    if pool is not None:
                        extra = (start_x, "pool" if pool_start else "scratch")
                        died = (terminated and not cleared) or stuck == "stuck_death"
                        pool.episode_end(died if new_episode else False)
                    writer.writerow(row + extra)
                    file.flush()
                    print(
                        f"[回合紀錄] 回合 {episode} | {ep_steps:,} 步 / {ep_frames:,} 格"
                        f" | 原始獎勵 {raw_return:.2f} | 自訂獎勵 {shaped_return:.2f}"
                        f" | 最遠位置 {max_x} | 通關 {'是' if cleared else '否'}"
                        f" | 結束原因 {reason}",
                        flush=True,
                    )
                if eval_every and step % eval_every == 0:
                    ckpt = folder / "ckpt" / f"step_{step:07d}.pt"
                    if ema is not None:
                        torch.save(make_snapshot(run_name, dqn, input_shape, n_actions, args, step, env_frames, cfg,
                                                 net=ema.net, weights="ema"), ckpt)
                        torch.save(make_snapshot(run_name, dqn, input_shape, n_actions, args, step, env_frames, cfg),
                                   ckpt.with_name(ckpt.stem + "_online.pt"))
                    else:
                        torch.save(make_snapshot(run_name, dqn, input_shape, n_actions, args, step, env_frames, cfg), ckpt)
                    summary = periodic_eval(eval_env, dqn, device, skip, k, step, env_frames, run_name,
                                            periodic_writer, jump_release=jump_release, ema=ema)
                    periodic_file.flush()
                    print(f"[定期評估] 第 {step:,} 步 | lr={dqn.optimizer.param_groups[0]['lr']:.2e}"
                          f" | {summary} | checkpoint={ckpt}", flush=True)
        if late is not None:
            print(f"[後段開局] 共 {late_episodes:,} 回合從存檔開始，其中通關 {late_clears:,} 次", flush=True)
        if pool is not None:
            print(f"[失敗點重來] 共 {pool_episodes:,} 回合從池中存檔開始，其中通關 {pool_clears:,} 次；"
                  f"池中 {len(pool)} 份", flush=True)
        print("[儲存] 訓練步數已完成，正在儲存模型。", flush=True)
        if ema is not None:
            # B13：事先定好 model.pt = EMA 權重（正式），model_online.pt = 主網路權重（輔助對照）。
            torch.save(make_snapshot(run_name, dqn, input_shape, n_actions, args, args.steps, env_frames, cfg),
                       folder / "model_online.pt")
            snapshot = make_snapshot(run_name, dqn, input_shape, n_actions, args, args.steps, env_frames, cfg,
                                     net=ema.net, weights="ema")
        else:
            snapshot = make_snapshot(run_name, dqn, input_shape, n_actions, args, args.steps, env_frames, cfg)
        partial = checkpoint.with_suffix(".tmp")
        torch.save(snapshot, partial)
        partial.replace(checkpoint)
        print(f"[完成] device={device} steps={args.steps} frames={env_frames} updates={dqn.update_count} checkpoint={checkpoint}", flush=True)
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
        if eval_env is not None:
            eval_env.close()
        if periodic_file is not None:
            periodic_file.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="可直接執行 run.py；預設值見檔案上方 DEFAULT_*。A 版仍須完成至少 7 項規則。",
    )
    parser.add_argument("--reward", choices=("base", "custom"), default=DEFAULT_REWARD,
                        help="custom 使用目前的 reward.py，base 只用遊戲原始獎勵")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="跨回合累計的決策步數（一步 = frame_skip 格畫面）")
    parser.add_argument("--preset", choices=sorted(PRESETS), default=DEFAULT_PRESET, help="config.py 中的實驗設定")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="訓練用隨機種子")
    parser.add_argument("--out", type=Path, help="訓練輸出目錄；未指定時自動在專案 runs 下建立日期時間資料夾")
    parser.add_argument("--eval-every", type=int,
                        help="每幾步存 checkpoint 並定期評估；預設依 preset（B4 = 50,000，其餘 0 = 不做）")
    parser.add_argument("--trace", action="store_true", help="顯示前三步以及自訂獎勵改變的步驟")
    parser.add_argument("--render", action=argparse.BooleanOptionalAction, default=DEFAULT_RENDER,
                        help="顯示遊戲畫面；--no-render 可關閉視窗")
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
