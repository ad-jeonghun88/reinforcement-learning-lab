"""
PPO Agent for Super Mario Bros Discrete Vision Control.
"""

import os
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from models.cnn_network import MarioNatureCNN


class PPOMemory:
    def __init__(self):
        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.dones: List[bool] = []
        self.values: List[float] = []

    def push(self, state: np.ndarray, action: int, log_prob: float, reward: float, done: bool, value: float):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()

    def __len__(self) -> int:
        return len(self.states)


class MarioPPOAgent:
    """
    PPO Agent with Nature CNN for Super Mario Bros.
    """
    def __init__(
        self,
        in_channels: int = 8,
        num_actions: int = 6,
        lr: float = 0.00025,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.20,
        epochs_per_update: int = 4,
        batch_size: int = 64,
        reward_scale: float = 0.1,
        value_coef: float = 0.5,
        entropy_coef: float = 0.040,
        max_grad_norm: float = 0.8,
        device: Optional[str] = None,
    ):
        self.in_channels = in_channels
        self.num_actions = num_actions
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.epochs_per_update = epochs_per_update
        self.batch_size = batch_size
        # Same as SuperMario-MultiPPO. Raw rewards (death -500, clear +thousands) left the critic
        # far behind the returns, and the policy collapsed within ~200 episodes on 1-1 (every
        # episode walked into the left wall until the stuck timeout).
        self.reward_scale = reward_scale
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm

        # Select Device (Priority: NVIDIA CUDA -> Apple Silicon MPS -> CPU)
        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.network = MarioNatureCNN(in_channels=in_channels, num_actions=num_actions).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)
        self.memory = PPOMemory()

        self.last_loss = 0.0

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> Tuple[int, float, float]:
        """
        Input state: (4, 84, 84) numpy array -> Returns (action_int, log_prob, value).
        """
        state_t = torch.tensor(np.array([state]), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            action, log_prob_t, value_t = self.network.get_action(state_t, deterministic=deterministic)

        return action, log_prob_t.item(), value_t.item()

    def train(self) -> float:
        """
        PPO Clipped Surrogate Loss update with GAE Advantages.
        """
        if len(self.memory) < self.batch_size:
            return 0.0

        states = torch.tensor(np.array(self.memory.states), dtype=torch.float32, device=self.device)
        actions = torch.tensor(np.array(self.memory.actions), dtype=torch.int64, device=self.device)
        old_log_probs = torch.tensor(np.array(self.memory.log_probs), dtype=torch.float32, device=self.device)
        rewards = [r * self.reward_scale for r in self.memory.rewards]
        dones = self.memory.dones
        values = self.memory.values

        # GAE Advantage Calculation
        advantages = []
        gae = 0.0
        next_value = 0.0

        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * next_value * (1.0 - float(dones[t])) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1.0 - float(dones[t])) * gae
            advantages.insert(0, gae)
            next_value = values[t]

        advantages = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        returns = advantages + torch.tensor(values, dtype=torch.float32, device=self.device)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # PPO Epochs
        dataset_size = len(states)
        total_loss = 0.0
        batches = 0

        for _ in range(self.epochs_per_update):
            indices = np.random.permutation(dataset_size)
            for start in range(0, dataset_size, self.batch_size):
                end = start + self.batch_size
                b_idx = indices[start:end]

                b_states = states[b_idx]
                b_actions = actions[b_idx]
                b_old_log_probs = old_log_probs[b_idx]
                b_advantages = advantages[b_idx]
                b_returns = returns[b_idx]

                new_log_probs, new_values, entropy = self.network.evaluate(b_states, b_actions)

                # Ratio
                ratios = torch.exp(new_log_probs - b_old_log_probs)

                # Clipped Loss
                surr1 = ratios * b_advantages
                surr2 = torch.clamp(ratios, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * b_advantages
                actor_loss = -torch.min(surr1, surr2).mean()

                # Critic Loss
                critic_loss = F.smooth_l1_loss(new_values, b_returns)

                # Total Loss (with enhanced exploration entropy bonus to prevent single action mode collapse)
                loss = (
                    actor_loss + self.value_coef * critic_loss
                    - self.entropy_coef * entropy.mean()
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=self.max_grad_norm)
                self.optimizer.step()

                total_loss += loss.item()
                batches += 1

        self.memory.clear()
        self.last_loss = total_loss / max(1, batches)
        return self.last_loss

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(
            {
                "network_state_dict": self.network.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            filepath,
        )

    def load(self, filepath: str) -> bool:
        if not os.path.exists(filepath):
            return False
        try:
            ckpt = torch.load(filepath, map_location=self.device, weights_only=True)
            self.network.load_state_dict(ckpt["network_state_dict"])
            if "optimizer_state_dict" in ckpt:
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            return True
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return False
