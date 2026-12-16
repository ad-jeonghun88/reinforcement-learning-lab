"""
PyTorch Deep Q-Network (DQN) with Layer Activation Logging for HUD Visualizer.
Supports Replay Buffer, Double DQN Target Network, and Model Export/Load (.pth).
"""

from collections import deque
import math
import os
import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class DQNNetwork(nn.Module):
    """
    Multi-layer Perceptron Q-Network with activation caching for real-time visualizer.
    """

    def __init__(self, state_dim: int = 9, action_dim: int = 5, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

        # Cache for HUD visualizer
        self.last_input: Optional[torch.Tensor] = None
        self.last_h1: Optional[torch.Tensor] = None
        self.last_h2: Optional[torch.Tensor] = None
        self.last_q_values: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.last_input = x.detach().clone()
        h1 = F.relu(self.fc1(x))
        self.last_h1 = h1.detach().clone()

        h2 = F.relu(self.fc2(h1))
        self.last_h2 = h2.detach().clone()

        q = self.fc3(h2)
        self.last_q_values = q.detach().clone()
        return q


class ReplayBuffer:
    """Experience replay memory buffer."""

    def __init__(self, capacity: int = 50000):
        self.memory = deque(maxlen=capacity)

    def push(
        self,
        state: List[float],
        action: int,
        reward: float,
        next_state: List[float],
        done: bool,
    ):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        s_tensor = torch.tensor(states, dtype=torch.float32)
        a_tensor = torch.tensor(actions, dtype=torch.int64).unsqueeze(1)
        r_tensor = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        ns_tensor = torch.tensor(next_states, dtype=torch.float32)
        d_tensor = torch.tensor(dones, dtype=torch.float32).unsqueeze(1)

        return s_tensor, a_tensor, r_tensor, ns_tensor, d_tensor

    def __len__(self) -> int:
        return len(self.memory)


class DQNAgent:
    """
    Double DQN Agent with Adam optimizer and model checkpointing.
    """

    def __init__(
        self,
        state_dim: int = 10,
        action_dim: int = 5,
        hidden_dim: int = 64,
        lr: float = 0.00035,
        gamma: float = 0.98,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.08,
        epsilon_decay: float = 0.995,
        buffer_size: int = 50000,
        batch_size: int = 64,
        target_update_freq: int = 500,
        tau: float = 0.0,
        reward_scale: float = 1.0,
        target_clip: Optional[Tuple[float, float]] = None,
        weight_decay: float = 0.0,
        device: Optional[str] = None,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.lr_init = lr
        self.epsilon_start = epsilon_start
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.tau = tau
        self.reward_scale = reward_scale
        self.target_clip = target_clip
        self.steps_done = 0

        # Select Device (Priority: NVIDIA CUDA -> Apple Silicon MPS -> CPU)
        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        # Build Networks
        self.policy_net = DQNNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net = DQNNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr, weight_decay=weight_decay)
        self.memory = ReplayBuffer(capacity=buffer_size)

        self.last_loss = 0.0

    def select_action(self, state: List[float], explore: bool = True) -> int:
        """Selects action via epsilon-greedy strategy."""
        if explore and random.random() < self.epsilon:
            return random.randrange(self.action_dim)

        state_t = torch.tensor([state], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            q_values = self.policy_net(state_t)
            return q_values.argmax(dim=1).item()

    def train_step(self) -> float:
        """Samples mini-batch and updates policy network via Double DQN."""
        if len(self.memory) < self.batch_size:
            return 0.0

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Current Q(s, a)
        curr_q = self.policy_net(states).gather(1, actions)

        # Double DQN Target: r_scaled + gamma * Q_target(s', argmax_a Q_online(s', a))
        scaled_rewards = rewards * self.reward_scale
        with torch.no_grad():
            best_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states).gather(1, best_actions)
            target_q = scaled_rewards + (1.0 - dones) * self.gamma * next_q
            if self.target_clip is not None:
                target_q = torch.clamp(target_q, self.target_clip[0], self.target_clip[1])

        # Smooth L1 (Huber) Loss
        loss = F.smooth_l1_loss(curr_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.steps_done += 1
        if self.tau > 0.0:
            with torch.no_grad():
                for target_p, policy_p in zip(self.target_net.parameters(), self.policy_net.parameters()):
                    target_p.data.mul_(1.0 - self.tau).add_(policy_p.data, alpha=self.tau)
        elif self.steps_done % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        self.last_loss = loss.item()
        return self.last_loss

    def decay_epsilon(self):
        """Decays exploration probability."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def update_epsilon_linear(
        self,
        epoch: int,
        total_epochs: int,
        epsilon_start: Optional[float] = None,
    ):
        """Linearly schedules exploration from epsilon_start down to epsilon_min."""
        start = self.epsilon_start if epsilon_start is None else epsilon_start
        progress = min(1.0, epoch / max(1, total_epochs * 0.80))
        self.epsilon = max(self.epsilon_min, start - progress * (start - self.epsilon_min))

    def update_lr_cosine(
        self,
        epoch: int,
        total_epochs: int,
        lr_start: Optional[float] = None,
        lr_min: float = 3e-5,
    ) -> float:
        """Smoothly decays learning rate with a cosine schedule to prevent late-stage oscillation."""
        start = self.lr_init if lr_start is None else lr_start
        progress = min(1.0, max(0.0, epoch / max(1, total_epochs)))
        new_lr = lr_min + 0.5 * (start - lr_min) * (1.0 + math.cos(math.pi * progress))
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = new_lr
        return new_lr

    @staticmethod
    def mirror_transition(
        state: List[float],
        action: int,
        reward: float,
        next_state: List[float],
        done: bool,
    ) -> Tuple[List[float], int, float, List[float], bool]:
        """
        Left-right exact symmetry augmentation for 10D lidar+speed+lookahead state
        and 5 discrete actions (Left <-> Right).
        """
        def _mirror_state(s: List[float]) -> List[float]:
            if len(s) < 10:
                return list(s)
            return list(reversed(s[:7])) + [s[7], -s[8], -s[9]] + list(s[10:])

        action_map = {0: 1, 1: 0, 2: 2, 3: 3, 4: 4}
        return (
            _mirror_state(state),
            action_map.get(action, action),
            reward,
            _mirror_state(next_state),
            done,
        )

    def save(self, filepath: str):
        """Saves model weights (.pth)."""
        parent = os.path.dirname(filepath)
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(
            {
                "policy_state_dict": self.policy_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "steps_done": self.steps_done,
            },
            filepath,
        )

    def load(
        self,
        filepath: str,
        load_optimizer: bool = True,
        lr: Optional[float] = None,
        load_epsilon: bool = True,
    ) -> bool:
        """Loads model weights (.pth) with optional fine-tuning overrides."""
        if not os.path.exists(filepath):
            return False
        checkpoint = torch.load(filepath, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_state_dict"])
        if load_optimizer and "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if lr is not None:
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr
        if load_epsilon and "epsilon" in checkpoint:
            self.epsilon = checkpoint["epsilon"]
        return True
