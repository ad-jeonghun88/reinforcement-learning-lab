"""
Vectorized Multi-Environment PPO Agent for Super Mario Bros.
Handles simultaneous batched inference and parallel GAE rollout optimization across N environments.
"""

import math
import os
from typing import List, Tuple, Dict, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from models.cnn_network import MarioNatureCNN


class MultiEnvRolloutBuffer:
    def __init__(self, num_envs: int = 8, rollout_steps: int = 128):
        self.num_envs = num_envs
        self.rollout_steps = rollout_steps
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []

    def push(self, states, actions, log_probs, rewards, dones, values):
        self.states.append(states)          # (num_envs, 8, 84, 84)
        self.actions.append(actions)        # (num_envs,)
        self.log_probs.append(log_probs)    # (num_envs,)
        self.rewards.append(rewards)        # (num_envs,)
        self.dones.append(dones)            # (num_envs,)
        self.values.append(values)          # (num_envs,)

    def compute_gae(self, gamma: float = 0.99, gae_lambda: float = 0.95, next_values: np.ndarray = None):
        """
        Computes GAE-λ across all N environments simultaneously.
        """
        num_steps = len(self.rewards)
        advantages = np.zeros((num_steps, self.num_envs), dtype=np.float32)
        gae = np.zeros(self.num_envs, dtype=np.float32)

        vals = np.array(self.values) # (num_steps, num_envs)
        if next_values is None:
            next_values = np.zeros(self.num_envs, dtype=np.float32)

        extended_vals = np.vstack([vals, next_values[np.newaxis, :]]) # (num_steps + 1, num_envs)

        for t in reversed(range(num_steps)):
            mask = 1.0 - self.dones[t].astype(np.float32)
            delta = self.rewards[t] + gamma * extended_vals[t + 1] * mask - extended_vals[t]
            gae = delta + gamma * gae_lambda * mask * gae
            advantages[t] = gae

        returns = advantages + vals
        return advantages, returns

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()


class MultiMarioPPOAgent:
    def __init__(
        self,
        in_channels: int = 8,
        num_actions: int = 8,
        num_envs: int = 8,
        lr: float = 0.00025,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.20,
        c_val: float = 0.5,
        c_ent: float = 0.07,
        epochs_per_update: int = 4,
        batch_size: int = 64,
        reward_scale: float = 0.1,
        device: str = None,
    ):
        self.num_envs = num_envs
        self.lr_init = lr
        self.c_ent_init = c_ent
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.c_val = c_val
        self.c_ent = c_ent
        self.epochs_per_update = epochs_per_update
        self.batch_size = batch_size
        self.reward_scale = reward_scale

        # Universal Device Selection (Priority: NVIDIA CUDA -> Apple Silicon MPS -> CPU)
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
        self.buffer = MultiEnvRolloutBuffer(num_envs=num_envs)
        self.last_loss = 0.0

    def select_actions(self, states: np.ndarray, deterministic: bool = False) -> Tuple[List[int], List[float], List[float]]:
        """
        Batched action selection for N environments in a single GPU pass.
        Input states: (N, 8, 84, 84)
        """
        states_t = torch.FloatTensor(states).to(self.device)
        with torch.no_grad():
            actions_t, log_probs_t, values_t = self.network.get_action(states_t, deterministic=deterministic)

        if self.num_envs == 1 and actions_t.dim() == 0:
            actions = [actions_t.item()]
            log_probs = [log_probs_t.item()]
            values = [values_t.item()]
        else:
            actions = actions_t.cpu().numpy().tolist()
            log_probs = log_probs_t.cpu().numpy().tolist()
            values = values_t.cpu().numpy().flatten().tolist()

        return actions, log_probs, values

    def train(self, next_states: np.ndarray, progress_cb=None) -> float:
        """PPO update. progress_cb(done_minibatches, total_minibatches) is called after each
        minibatch so a GUI can keep pumping window events during the update."""
        if len(self.buffer.states) == 0:
            return 0.0

        # Compute next state values for GAE bootstrapping
        with torch.no_grad():
            next_st_t = torch.FloatTensor(next_states).to(self.device)
            _, next_vals_t = self.network(next_st_t)
            next_values = next_vals_t.cpu().numpy().flatten()

        # Scale rewards internally for clean Critic/GAE stability
        if self.reward_scale != 1.0:
            self.buffer.rewards = [r * self.reward_scale for r in self.buffer.rewards]

        advantages, returns = self.buffer.compute_gae(
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            next_values=next_values,
        )

        # Flatten (T, N, ...) into (T * N, ...)
        b_states = np.array(self.buffer.states).reshape(-1, 8, 84, 84)
        b_actions = np.array(self.buffer.actions).reshape(-1)
        b_log_probs = np.array(self.buffer.log_probs).reshape(-1)
        b_advs = advantages.reshape(-1)
        b_rets = returns.reshape(-1)

        # Normalize advantages
        b_advs = (b_advs - b_advs.mean()) / (b_advs.std() + 1e-8)

        # Convert to Tensors
        states_t = torch.FloatTensor(b_states).to(self.device)
        actions_t = torch.LongTensor(b_actions).to(self.device)
        old_log_probs_t = torch.FloatTensor(b_log_probs).to(self.device)
        adv_t = torch.FloatTensor(b_advs).to(self.device)
        ret_t = torch.FloatTensor(b_rets).to(self.device)

        dataset_size = len(b_states)
        total_loss = 0.0
        num_updates = 0
        total_minibatches = self.epochs_per_update * ((dataset_size + self.batch_size - 1) // self.batch_size)

        for _ in range(self.epochs_per_update):
            indices = np.arange(dataset_size)
            np.random.shuffle(indices)

            for start in range(0, dataset_size, self.batch_size):
                end = min(start + self.batch_size, dataset_size)
                batch_idx = indices[start:end]

                mb_states = states_t[batch_idx]
                mb_actions = actions_t[batch_idx]
                mb_old_log_probs = old_log_probs_t[batch_idx]
                mb_adv = adv_t[batch_idx]
                mb_ret = ret_t[batch_idx]

                new_log_probs, values, entropy = self.network.evaluate_actions(mb_states, mb_actions)

                # Ratio for PPO Clipped Surrogate
                ratios = torch.exp(new_log_probs - mb_old_log_probs)
                surr1 = ratios * mb_adv
                surr2 = torch.clamp(ratios, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * mb_adv
                actor_loss = -torch.min(surr1, surr2).mean()

                # Critic Loss
                critic_loss = F.smooth_l1_loss(values, mb_ret)

                loss = actor_loss + self.c_val * critic_loss - self.c_ent * entropy.mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=0.5)
                self.optimizer.step()

                total_loss += loss.item()
                num_updates += 1
                if progress_cb is not None:
                    progress_cb(num_updates, total_minibatches)

        self.last_loss = total_loss / max(1, num_updates)
        self.buffer.clear()
        return self.last_loss

    def update_lr_cosine(self, update: int, total_updates: int, lr_min: float = 3e-5) -> float:
        progress = min(1.0, max(0.0, update / max(1, total_updates)))
        new_lr = lr_min + 0.5 * (self.lr_init - lr_min) * (1.0 + math.cos(math.pi * progress))
        for pg in self.optimizer.param_groups:
            pg["lr"] = new_lr
        return new_lr

    def update_entropy_linear(self, update: int, total_updates: int, ent_end: float = 0.008) -> float:
        progress = min(1.0, max(0.0, update / max(1, total_updates * 0.85)))
        self.c_ent = max(ent_end, self.c_ent_init - progress * (self.c_ent_init - ent_end))
        return self.c_ent

    def save(self, path: str):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save({
            "network_state_dict": self.network.state_dict(),
            "model_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        if "network_state_dict" in checkpoint:
            self.network.load_state_dict(checkpoint["network_state_dict"])
        elif "model_state_dict" in checkpoint:
            self.network.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.network.load_state_dict(checkpoint)

        if "optimizer_state_dict" in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            except Exception:
                pass


# Backward compatibility alias
MarioPPOAgent = MultiMarioPPOAgent
