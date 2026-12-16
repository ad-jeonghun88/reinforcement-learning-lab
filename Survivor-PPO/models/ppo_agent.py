"""
PPO Agent Implementation for Bullet Hell Vampire Survivor.
Features:
- Generalized Advantage Estimation (GAE-λ = 0.95)
- Clipped Surrogate Objective (ε = 0.20)
- Entropy Regularization for fluid 360-degree exploratory dodging
- Adam Optimizer with Weight Decay (1e-4) to prevent weight explosion
"""

import os
from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from models.survivor_net import SurvivorActorCritic


class PPOMemory:
    def __init__(self):
        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.dones: List[bool] = []
        self.values: List[float] = []

    def push(self, state, action, log_prob, reward, done, value):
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


class SurvivorPPOAgent:
    def __init__(
        self,
        in_features: int = 64,
        num_actions: int = 9,
        lr: float = 0.0003,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.20,
        c_val: float = 0.5,
        c_ent: float = 0.02,
        epochs_per_update: int = 4,
        batch_size: int = 64,
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.c_val = c_val
        self.c_ent = c_ent
        self.epochs_per_update = epochs_per_update
        self.batch_size = batch_size

        # Select Device (Priority: NVIDIA CUDA -> Apple Silicon MPS -> CPU)
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.network = SurvivorActorCritic(in_features=in_features, num_actions=num_actions).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr, weight_decay=1e-4, eps=1e-5)
        self.memory = PPOMemory()
        self.last_loss = 0.0

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> Tuple[int, float, float]:
        state_t = torch.FloatTensor(state).to(self.device)
        with torch.no_grad():
            action, log_prob, value = self.network.get_action(state_t, deterministic=deterministic)
        return action, log_prob, value

    def compute_gae(self, rewards: List[float], values: List[float], dones: List[bool], next_value: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
        advantages = []
        gae = 0.0
        vals = values + [next_value]

        for step in reversed(range(len(rewards))):
            mask = 1.0 - float(dones[step])
            delta = rewards[step] + self.gamma * vals[step + 1] * mask - vals[step]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages.insert(0, gae)

        returns = [adv + v for adv, v in zip(advantages, values)]
        adv_t = torch.FloatTensor(advantages).to(self.device)
        ret_t = torch.FloatTensor(returns).to(self.device)

        if len(adv_t) > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        return adv_t, ret_t

    def train(self) -> float:
        if len(self.memory.states) < 32:
            return 0.0

        states_t = torch.FloatTensor(np.array(self.memory.states)).to(self.device)
        actions_t = torch.LongTensor(self.memory.actions).to(self.device)
        old_log_probs_t = torch.FloatTensor(self.memory.log_probs).to(self.device)

        adv_t, ret_t = self.compute_gae(self.memory.rewards, self.memory.values, self.memory.dones)

        dataset_size = len(self.memory.states)
        total_loss = 0.0
        num_updates = 0

        for _ in range(self.epochs_per_update):
            indices = np.arange(dataset_size)
            np.random.shuffle(indices)

            for start in range(0, dataset_size, self.batch_size):
                end = min(start + self.batch_size, dataset_size)
                batch_idx = indices[start:end]

                b_states = states_t[batch_idx]
                b_actions = actions_t[batch_idx]
                b_old_log_probs = old_log_probs_t[batch_idx]
                b_adv = adv_t[batch_idx]
                b_ret = ret_t[batch_idx]

                new_log_probs, values, entropy = self.network.evaluate_actions(b_states, b_actions)

                ratios = torch.exp(new_log_probs - b_old_log_probs)
                surr1 = ratios * b_adv
                surr2 = torch.clamp(ratios, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * b_adv
                actor_loss = -torch.min(surr1, surr2).mean()

                critic_loss = F.smooth_l1_loss(values, b_ret)
                loss = actor_loss + self.c_val * critic_loss - self.c_ent * entropy.mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=0.5)
                self.optimizer.step()

                total_loss += loss.item()
                num_updates += 1

        self.last_loss = total_loss / max(1, num_updates)
        self.memory.clear()
        return self.last_loss

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "model_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
