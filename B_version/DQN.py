"""課堂 DQN。固定 ε 的探索策略、均勻經驗回放及延遲目標網路。

B 版：狀態可以是「k 張畫面參照組成的 tuple」（見 utils.FrameStack），用到時才疊成 (k, 84, 84)。
超參數改由 config.py 傳入；B1 的數值與 A 版相同。
"""
from collections import deque
from copy import deepcopy
import random

import numpy as np
import torch
import torch.nn.functional as F


class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, terminated):
        # 每筆經驗對應一次 env.step()。reward 是 run.py 選定的訓練獎勵。
        self.memory.append((state, action, float(reward), next_state, bool(terminated)))

    def sample(self, batch_size):
        # 隨機抽樣，降低同一回合連續畫面之間的相關性對更新的影響。
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


def stack_array(state):
    """B 版的狀態是 k 張 (84,84) 畫面的 tuple，在這裡才疊成 (k,84,84)；A 版的 ndarray 原樣回傳。"""
    if isinstance(state, tuple):
        return np.stack(state)
    return state


@torch.no_grad()
def greedy_action(net, state, device):
    # 推論時使用固定的 BatchNorm 統計量，避免逐格選動作時更動 running_mean。
    net.eval()
    # state[None] 增加批次維度。單筆 (C, H, W) 變成 (1, C, H, W)。
    batch = torch.as_tensor(stack_array(state)[None], device=device)
    return int(net(batch).argmax(dim=1).item())


class DQN:
    def __init__(self, network, n_actions, device, lr=1e-5, gamma=0.99, epsilon=0.3, target_sync=50):
        self.device = device
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.target_sync = target_sync
        self.q_net = network.to(device)
        # 目標網路保存主網路的獨立副本，兩次同步之間保持固定。
        self.tgt_q_net = deepcopy(self.q_net).eval()
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.update_count = 0

    def take_action(self, state):
        # 訓練時以 30% 機率隨機探索。評估時 eval.py 直接呼叫 greedy_action。
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        return greedy_action(self.q_net, state, self.device)

    def train_per_step(self, batch):
        self.q_net.train()
        states, actions, rewards, next_states, terminated = zip(*batch)
        states = torch.as_tensor(np.stack([stack_array(s) for s in states]), device=self.device)
        next_states = torch.as_tensor(np.stack([stack_array(s) for s in next_states]), device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        terminal = torch.as_tensor(terminated, dtype=torch.bool, device=self.device)

        # 主網路輸出每個動作的 Q 值。gather 只取每筆經驗當時執行的動作，得到 Q(s, a)。
        predicted = self.q_net(states).gather(1, actions[:, None]).squeeze(1)
        # 計算 TD 目標時固定目標網路。梯度只經由 predicted 更新主網路。
        with torch.no_grad():
            next_value = self.tgt_q_net(next_states).amax(dim=1)
            # 真正終止時，目標只含本步獎勵。若僅因步數上限截斷，仍計入下一狀態的折扣價值。
            target = rewards + self.gamma * (~terminal).float() * next_value

        loss = F.mse_loss(predicted, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.update_count += 1
        # 同步間隔以梯度更新次數計算。回放資料還不夠抽出一批時，計數器不會增加。
        if self.update_count % self.target_sync == 0:
            self.tgt_q_net.load_state_dict(self.q_net.state_dict())
