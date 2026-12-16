"""以十組共同開局與固定權重進行 greedy 評估（B 版：依權重檔的 frame_skip / frame_stack 重建輸入）。

開局條件與 A 版完全相同：第 i 組種子 1000+i，先以「單格畫面」不動 i 格，之後才開始跳幀決策。
--max-episode-steps 以畫面格數計，預設 5,000 格，與 A 版相同。
"""
import argparse
from pathlib import Path
from statistics import mean

import torch
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

from DQN import greedy_action
from model import CustomCNN
from utils import (ENV_ID, MAX_EPISODE_STEPS, FrameStack, display_frame, jump_release_first, make_env, on_ground,
                   skip_step, write_csv)


EVAL_EPISODES = 10


def run_episodes(env, network, device, skip, k, *, epsilon=0.0, rng=None, run_name="", render=False,
                 jump_release=False):
    """跑 10 組共同開局（種子 1000+i、先單格不動 i 格），回傳每回合一列的 dict。

    epsilon=0 為正式的 greedy 評估。epsilon>0 只給 B4 的「微幅隨機 Eval」輔助指標用，
    隨機數一律取自傳入的 rng（random.Random），不碰全域 random，因此不影響訓練的亂數序列。
    jump_release=True（B6 權重）時套用與訓練相同的「連續跳躍第一格放開 A」動作介面。
    """
    noop = SIMPLE_MOVEMENT.index(["NOOP"])
    n_actions = env.action_space.n
    rows = []
    # 每一版都使用相同的 10 組種子和起始等待步數，方便逐回合對照。
    for index in range(EVAL_EPISODES):
        seed, initial_noops = 1000 + index, index
        obs, info = env.reset(seed=seed)
        max_x = int(info.get("x_pos", 0))
        cleared = bool(info.get("flag_get", False))
        steps, frames, raw_return = 0, 0, 0.0
        terminated = truncated = False
        # 開局等待以「單格畫面」計，與 A 版完全相同。
        for _ in range(initial_noops):
            obs, r, terminated, truncated, info = env.step(noop)
            if render:
                display_frame(obs)
            frames += 1
            raw_return += r
            max_x = max(max_x, int(info["x_pos"]))
            cleared |= bool(info["flag_get"])
            if terminated or truncated:
                break
        stack = FrameStack(k)
        state = stack.reset(obs)
        prev_action = None  # 開局等待的 NOOP 不含 A，所以第一個決策不會被放開
        while not (terminated or truncated):
            # 正式評估固定選最大 Q 值的動作，不加任何隨機性（與 A 版相同）。
            if epsilon > 0 and rng.random() < epsilon:
                action = rng.randrange(n_actions)
            else:
                action = greedy_action(network, state, device)
            first = jump_release_first(prev_action, action, on_ground(env)) if jump_release else None
            obs, r, _, terminated, truncated, info, n, step_max_x, step_clear = skip_step(
                env, action, skip, info, render=render, first_action=first)
            prev_action = action
            state = stack.push(obs)
            steps += 1
            frames += n
            raw_return += r
            max_x = max(max_x, step_max_x)
            cleared |= step_clear
        rows.append({"episode": index + 1, "seed": seed, "initial_noops": initial_noops,
                     "steps": steps, "frames": frames, "max_x": max_x, "clear": int(cleared),
                     "raw_return": raw_return, "terminated": int(terminated),
                     "truncated": int(truncated), "run_name": run_name})
    return rows


def evaluate(args):
    if not 10 <= args.max_episode_steps <= MAX_EPISODE_STEPS:
        raise ValueError(f"--max-episode-steps 必須在 10 到 {MAX_EPISODE_STEPS} 之間")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(2, torch.get_num_threads()))
    snapshot = torch.load(args.checkpoint, map_location=device, weights_only=True)
    # 優先採用訓練時保存的名稱。舊版權重沒有此欄位時，改用權重所在的資料夾名稱。
    run_name = snapshot.get("run_name", args.checkpoint.resolve().parent.name)
    print(f"評估 {run_name}，訓練獎勵模式 {snapshot['mode']}，權重檔 {args.checkpoint}")
    env = make_env(max_episode_steps=args.max_episode_steps)
    try:
        n_actions = env.action_space.n
        cfg = snapshot.get("config", {"frame_skip": 1, "frame_stack": 1})
        skip, k = cfg["frame_skip"], cfg["frame_stack"]
        input_shape = (k, 84, 84)
        if (snapshot["env_id"] != ENV_ID or snapshot["n_actions"] != n_actions
                or tuple(snapshot["input_shape"]) != input_shape):
            raise ValueError("權重檔的環境、觀測或動作空間與評估環境不符")
        print(f"preset={snapshot.get('preset', 'A')} frame_skip={skip} frame_stack={k}")
        network = CustomCNN(input_shape, n_actions, dueling=cfg.get("dueling", False)).to(device)
        network.load_state_dict(snapshot["state_dict"])
        network.eval()
        if cfg.get("jump_release", False):
            print("jump_release=True：站在地面上又連續選含 A 的動作時，第一格放開 A（與訓練相同的動作介面）")
        rows = run_episodes(env, network, device, skip, k, run_name=run_name, render=args.render,
                            jump_release=cfg.get("jump_release", False))
        for r in rows:
            print(f"episode={r['episode']} max_x={r['max_x']} clear={r['clear']} steps={r['steps']} frames={r['frames']}")
    finally:
        env.close()

    # 錄影時另指定 --out runs/demo，可保留正式評估的 CSV 和原本的訓練名稱。
    folder = args.out or args.checkpoint.parent
    folder.mkdir(parents=True, exist_ok=True)
    summary = {"mode": snapshot["mode"], "preset": snapshot.get("preset", "A"),
               "training_frames": snapshot.get("env_frames", snapshot["steps"]), "training_seed": snapshot["seed"],
               "training_steps": snapshot["steps"], "max_episode_steps": args.max_episode_steps,
               "episodes": len(rows), "mean_max_x": mean(r["max_x"] for r in rows),
               "clears": sum(r["clear"] for r in rows)}
    summary["clear_rate"] = summary["clears"] / len(rows)
    summary["run_name"] = run_name
    write_csv(folder / "eval_episodes.csv", rows)
    write_csv(folder / "eval_summary.csv", [summary])
    print(f"mean_max_x={summary['mean_max_x']:.2f}  clears={summary['clears']}/{len(rows)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="評估輸出目錄，預設為權重檔所在處")
    parser.add_argument("--render", action="store_true", help="開啟遊戲畫面供錄影")
    parser.add_argument("--max-episode-steps", type=int, default=MAX_EPISODE_STEPS)
    evaluate(parser.parse_args())
