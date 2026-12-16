"""
Actor-Critic Neural Network for Bullet Hell Survivor PPO Agent.
Processes 64-dimensional radar & spatial state into 9 movement action logits & state value V(s).
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class SurvivorActorCritic(nn.Module):
    def __init__(self, in_features: int = 64, num_actions: int = 9, hidden_dim: int = 256):
        super().__init__()
        self.in_features = in_features
        self.num_actions = num_actions

        # Shared Backbone Feature Extractor
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)

        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

        self.fc3 = nn.Linear(hidden_dim, 128)
        self.ln3 = nn.LayerNorm(128)

        # Actor Head (Movement Policy)
        self.actor_head = nn.Linear(128, num_actions)

        # Critic Head (State-Value Estimation V(s))
        self.critic_head = nn.Linear(128, 1)

        # Orthogonal Initialization
        self._init_weights()

    def _init_weights(self):
        for m in [self.fc1, self.fc2, self.fc3]:
            nn.init.orthogonal_(m.weight, gain=1.414)
            nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.zeros_(self.actor_head.bias)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.zeros_(self.critic_head.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 1:
            x = x.unsqueeze(0)

        h = F.leaky_relu(self.ln1(self.fc1(x)), 0.01)
        h = F.leaky_relu(self.ln2(self.fc2(h)), 0.01)
        features = F.leaky_relu(self.ln3(self.fc3(h)), 0.01)

        raw_logits = self.actor_head(features)
        value = self.critic_head(features)
        return raw_logits, value

    def get_action(self, x: torch.Tensor, deterministic: bool = False):
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)

        if deterministic:
            action = torch.argmax(logits, dim=-1)
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        return action.item(), log_prob.item(), value.squeeze(-1).item()

    def evaluate_actions(self, x: torch.Tensor, actions: torch.Tensor):
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, value.squeeze(-1), entropy
