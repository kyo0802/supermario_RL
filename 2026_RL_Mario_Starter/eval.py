"""以十組共同開局與固定權重進行 greedy 評估。"""
import argparse
from pathlib import Path
from statistics import mean

import torch
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

from DQN import greedy_action
from model import CustomCNN
from utils import (ENV_ID, INPUT_SHAPE, MAX_EPISODE_STEPS, display_frame, make_env,
                   preprocess_frame, write_csv)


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
        if (snapshot["env_id"] != ENV_ID or snapshot["n_actions"] != n_actions
                or tuple(snapshot["input_shape"]) != INPUT_SHAPE):
            raise ValueError("權重檔的環境、觀測或動作空間與評估環境不符")
        network = CustomCNN(INPUT_SHAPE, n_actions).to(device)
        network.load_state_dict(snapshot["state_dict"])
        network.eval()
        noop = SIMPLE_MOVEMENT.index(["NOOP"])
        rows = []

        # 每一版都使用相同的 10 組種子和起始等待步數，方便逐回合對照。
        for index in range(10):
            seed, initial_noops = 1000 + index, index
            obs, info = env.reset(seed=seed)
            max_x = int(info.get("x_pos", 0))
            cleared = bool(info.get("flag_get", False))
            steps, raw_return = 0, 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                if steps < initial_noops:
                    action = noop
                else:
                    # 開局等待後固定選最大 Q 值的動作。若改成多幀輸入，須同步修改這裡。
                    action = greedy_action(network, preprocess_frame(obs), device)
                obs, r, terminated, truncated, info = env.step(action)
                if args.render:
                    display_frame(obs)
                steps += 1
                raw_return += r
                # 保留整回合最遠的位置。即使之後後退或死亡，也不以最後一步的位置取代。
                max_x = max(max_x, int(info["x_pos"]))
                cleared |= bool(info["flag_get"])
            rows.append({"episode": index + 1, "seed": seed, "initial_noops": initial_noops,
                         "steps": steps, "max_x": max_x, "clear": int(cleared),
                         "raw_return": raw_return, "terminated": int(terminated),
                         "truncated": int(truncated), "run_name": run_name})
            print(f"episode={index + 1} max_x={max_x} clear={int(cleared)} steps={steps}")
    finally:
        env.close()

    # 錄影時另指定 --out runs/demo，可保留正式評估的 CSV 和原本的訓練名稱。
    folder = args.out or args.checkpoint.parent
    folder.mkdir(parents=True, exist_ok=True)
    summary = {"mode": snapshot["mode"], "training_seed": snapshot["seed"],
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
