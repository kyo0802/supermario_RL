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

    def push(self, state, action, reward, next_state, terminated, discount=None):
        # 每筆經驗對應一次 env.step()。reward 是 run.py 選定的訓練獎勵。
        # discount：計算 TD 目標時乘在下一狀態價值上的折扣。1-step 為 γ（None 時由 DQN 補上），
        # B3 的 n-step 經驗為 γ^k（k = 實際累加的步數）。
        self.memory.append((state, action, float(reward), next_state, bool(terminated), discount))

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


class NStepBuffer:
    """B3：把連續 n 步合成一筆經驗 (s_t, a_t, Σγ^i r_{t+i}, s_{t+n}, done, γ^n)。回合結束時把剩下的也送出。"""

    def __init__(self, n, gamma):
        self.n, self.gamma = n, gamma
        self.steps = deque()

    def _emit(self, memory):
        reward, discount = 0.0, 1.0
        for _, _, r, _, _ in self.steps:
            reward += discount * r
            discount *= self.gamma
        state, action = self.steps[0][0], self.steps[0][1]
        next_state, terminated = self.steps[-1][3], self.steps[-1][4]
        memory.push(state, action, reward, next_state, terminated, discount)
        self.steps.popleft()

    def push(self, memory, state, action, reward, next_state, terminated, episode_end):
        self.steps.append((state, action, reward, next_state, terminated))
        if len(self.steps) >= self.n:
            self._emit(memory)
        if episode_end:
            while self.steps:
                self._emit(memory)


class EMA:
    """B13：主網路權重的指數滑動平均。只在旁邊多存一份權重，不影響主網路、目標網路與訓練。
    浮點參數與 BatchNorm 統計量：ema ← decay·ema + (1−decay)·online；整數 buffer（num_batches_tracked）直接複製。"""

    def __init__(self, network, decay):
        self.decay = decay
        self.net = deepcopy(network).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, network):
        online = network.state_dict()
        for name, value in self.net.state_dict().items():
            src = online[name]
            if value.dtype.is_floating_point:
                value.mul_(self.decay).add_(src, alpha=1.0 - self.decay)
            else:
                value.copy_(src)


class DQN:
    def __init__(self, network, n_actions, device, lr=1e-5, gamma=0.99, epsilon=0.3, target_sync=50,
                 double=False, loss="mse", grad_clip=None):
        self.device = device
        self.double = double
        self.loss = loss
        self.grad_clip = grad_clip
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
        states, actions, rewards, next_states, terminated, discounts = zip(*batch)
        discounts = torch.as_tensor([self.gamma if d is None else d for d in discounts],
                                    dtype=torch.float32, device=self.device)
        states = torch.as_tensor(np.stack([stack_array(s) for s in states]), device=self.device)
        next_states = torch.as_tensor(np.stack([stack_array(s) for s in next_states]), device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        terminal = torch.as_tensor(terminated, dtype=torch.bool, device=self.device)

        # 主網路輸出每個動作的 Q 值。gather 只取每筆經驗當時執行的動作，得到 Q(s, a)。
        predicted = self.q_net(states).gather(1, actions[:, None]).squeeze(1)
        # 計算 TD 目標時固定目標網路。梯度只經由 predicted 更新主網路。
        with torch.no_grad():
            if self.double:
                # Double DQN：主網路選下一步動作，目標網路評估該動作的價值，降低 Q 值高估。
                next_actions = self.q_net(next_states).argmax(dim=1, keepdim=True)
                next_value = self.tgt_q_net(next_states).gather(1, next_actions).squeeze(1)
            else:
                next_value = self.tgt_q_net(next_states).amax(dim=1)
            # 真正終止時，目標只含本步獎勵。若僅因步數上限截斷，仍計入下一狀態的折扣價值。
            target = rewards + discounts * (~terminal).float() * next_value

        # B3 用 Huber（smooth L1）：誤差大時梯度不再線性放大，遇到死亡／通關這種大獎勵比較穩。
        loss = F.smooth_l1_loss(predicted, target) if self.loss == "huber" else F.mse_loss(predicted, target)
        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip:
            torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.grad_clip)
        self.optimizer.step()
        self.update_count += 1
        # 同步間隔以梯度更新次數計算。回放資料還不夠抽出一批時，計數器不會增加。
        if self.update_count % self.target_sync == 0:
            self.tgt_q_net.load_state_dict(self.q_net.state_dict())
