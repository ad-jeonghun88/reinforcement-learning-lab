"""
Policy network for behavior cloning: the 11 Snake inputs -> scores for the 3 relative actions.
"""

import pathlib
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from env.snake_env import STATE_SIZE, Action

HIDDEN_SIZE = 128


@dataclass
class NetworkTrace:
    """One forward pass: layers[0] is the input, layers[-1] the output logits."""

    layers: list[np.ndarray]
    weights: list[np.ndarray]  # weights[k] has shape (len(layers[k + 1]), len(layers[k]))
    probabilities: np.ndarray


class SnakePolicy(nn.Module):
    def __init__(self, state_size: int = STATE_SIZE, num_actions: int = len(Action)):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_size, HIDDEN_SIZE), nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE), nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, num_actions),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Action logits, shape (batch, num_actions)."""
        return self.layers(states)

    def probabilities(self, state) -> torch.Tensor:
        """Action probabilities for one state (numpy array or tensor), shape (num_actions,)."""
        with torch.no_grad():
            logits = self(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
        return torch.softmax(logits, dim=1)[0]

    def trace(self, state) -> 'NetworkTrace':
        """Every layer's values for one state, with the weights, to draw the signal flow."""
        linears = [layer for layer in self.layers if isinstance(layer, nn.Linear)]
        with torch.no_grad():
            values = [torch.as_tensor(state, dtype=torch.float32)]
            for index, linear in enumerate(linears):
                out = linear(values[-1])
                values.append(out if index == len(linears) - 1 else torch.relu(out))
        return NetworkTrace(
            layers=[v.numpy() for v in values],
            weights=[linear.weight.detach().numpy() for linear in linears],
            probabilities=torch.softmax(values[-1], dim=0).numpy(),
        )

    def save(self, path: str | pathlib.Path, meta: dict):
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({'state_dict': self.state_dict(), 'meta': meta}, path)

    @classmethod
    def load(cls, path: str | pathlib.Path) -> tuple['SnakePolicy', dict]:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        policy = cls()
        policy.load_state_dict(checkpoint['state_dict'])
        policy.eval()
        return policy, checkpoint.get('meta', {})
