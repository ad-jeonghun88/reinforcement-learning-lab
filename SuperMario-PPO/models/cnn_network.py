"""
DeepMind Nature CNN (Convolutional Neural Network) Architecture for Mario Vision RL.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class MarioNatureCNN(nn.Module):
    """
    Standard DeepMind Atari / Mario CNN:
    Input (4, 84, 84) -> Conv(32, 8x8, s4) -> Conv(64, 4x4, s2) -> Conv(64, 3x3, s1) -> FC(512)
    Outputs:
    - Actor: Categorical policy distribution over 7 Joypad actions
    - Critic: State value V(s)
    """
    def __init__(self, in_channels: int = 8, num_actions: int = 6):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        # 84x84 -> 20x20 -> 9x9 -> 7x7
        self.fc = nn.Linear(64 * 7 * 7, 512)

        # Actor & Critic Heads
        self.actor_head = nn.Linear(512, num_actions)
        self.critic_head = nn.Linear(512, 1)

        # Standard DeepMind / OpenAI Orthogonal Initialization
        for m in [self.conv1, self.conv2, self.conv3, self.fc]:
            nn.init.orthogonal_(m.weight, nn.init.calculate_gain('relu'))
            nn.init.constant_(m.bias, 0.0)

        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.constant_(self.actor_head.bias, 0.0)

        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.constant_(self.critic_head.bias, 0.0)

        # Activation caching for Live Vision HUD
        self.last_conv1: Optional[torch.Tensor] = None
        self.last_conv3: Optional[torch.Tensor] = None
        self.last_fc: Optional[torch.Tensor] = None
        self.last_logits: Optional[torch.Tensor] = None
        self.last_value: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> Tuple[Categorical, torch.Tensor]:
        """
        Forward pass from stacked image frames (B, 4, 84, 84) -> (Action Distribution, Value).
        """
        c1 = F.relu(self.conv1(x))
        self.last_conv1 = c1

        c2 = F.relu(self.conv2(c1))

        c3 = F.relu(self.conv3(c2))
        self.last_conv3 = c3

        flattened = c3.reshape(c3.size(0), -1)
        feat = F.relu(self.fc(flattened))
        self.last_fc = feat

        raw_logits = self.actor_head(feat)
        self.last_logits = raw_logits
        dist = Categorical(logits=raw_logits)

        value = self.critic_head(feat)
        self.last_value = value

        return dist, value

    def get_action(self, x: torch.Tensor, deterministic: bool = False) -> Tuple[int, torch.Tensor, torch.Tensor]:
        dist, value = self.forward(x)
        if deterministic:
            action = dist.probs.argmax(dim=-1)
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        return action.item(), log_prob, value

    def evaluate(self, x: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, value = self.forward(x)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, value.squeeze(-1), entropy
