"""Deep Q-Network agent (PyTorch): Q-network, replay buffer and the learning update."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class DQNConfig:
    gamma: float = 0.99
    lr: float = 5e-4
    batch_size: int = 64
    buffer_size: int = 50_000
    learning_starts: int = 1_000  # random steps before learning begins
    train_every: int = 1
    target_update_every: int = 500  # hard sync of the target network (steps)
    eps_start: float = 1.0
    eps_end: float = 0.02
    eps_decay_steps: int = 10_000
    hidden: int = 128
    double_dqn: bool = True  # pick a' with the online net, evaluate it with the target net
    grad_clip: float = 10.0


class QNetwork(nn.Module):
    def __init__(self, n_states: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_states, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, terminated) -> None:
        self.buffer.append((state, action, reward, next_state, terminated))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, terminated = map(np.array, zip(*batch, strict=True))
        return (
            torch.as_tensor(states, dtype=torch.float32),
            torch.as_tensor(actions, dtype=torch.int64),
            torch.as_tensor(rewards, dtype=torch.float32),
            torch.as_tensor(next_states, dtype=torch.float32),
            torch.as_tensor(terminated, dtype=torch.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    def __init__(self, n_states: int, n_actions: int, config: DQNConfig | None = None):
        self.cfg = config or DQNConfig()
        self.n_actions = n_actions
        self.online = QNetwork(n_states, n_actions, self.cfg.hidden)
        self.target = QNetwork(n_states, n_actions, self.cfg.hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.cfg.lr)
        self.buffer = ReplayBuffer(self.cfg.buffer_size)
        self.steps = 0

    @property
    def epsilon(self) -> float:
        frac = min(1.0, self.steps / self.cfg.eps_decay_steps)
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    @torch.no_grad()
    def act(self, state, greedy: bool = False) -> int:
        if not greedy and (self.steps < self.cfg.learning_starts or random.random() < self.epsilon):
            return random.randrange(self.n_actions)
        q = self.online(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax(1).item())

    def learn(self) -> float | None:
        if self.steps < self.cfg.learning_starts or len(self.buffer) < self.cfg.batch_size:
            return None
        states, actions, rewards, next_states, terminated = self.buffer.sample(self.cfg.batch_size)
        q = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if self.cfg.double_dqn:
                next_actions = self.online(next_states).argmax(1, keepdim=True)
                next_q = self.target(next_states).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.target(next_states).max(1).values
            # only a *real* terminal state stops bootstrapping; time-limit truncation does not
            target = rewards + self.cfg.gamma * (1.0 - terminated) * next_q
        loss = nn.functional.smooth_l1_loss(q, target)  # Huber loss: robust to large TD errors
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        return loss.item()

    def step(self, state, action, reward, next_state, terminated) -> float | None:
        self.buffer.push(state, action, reward, next_state, terminated)
        self.steps += 1
        loss = self.learn() if self.steps % self.cfg.train_every == 0 else None
        if self.steps % self.cfg.target_update_every == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss

    def save(self, path) -> None:
        torch.save({"state_dict": self.online.state_dict(), "config": self.cfg.__dict__}, path)

    def load(self, path) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.online.load_state_dict(ckpt["state_dict"])
        self.target.load_state_dict(ckpt["state_dict"])
