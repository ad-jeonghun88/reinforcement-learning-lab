"""
Preprocessing Wrappers: Grayscale Resizing (84x84), 4-Frame Stacking, and Reward Shaping.
"""

from collections import deque
from typing import Tuple, List, Dict, Any, Optional
import numpy as np


def rgb2gray_resize84(frame: np.ndarray) -> np.ndarray:
    """
    Downsamples RGB frame to 84x84 Grayscale normalized to [0.0, 1.0].
    Uses fast numpy slicing/interpolation without heavy external OpenCV dependency.
    """
    # 1. Convert to grayscale: Y = 0.299 R + 0.587 G + 0.114 B
    if len(frame.shape) == 3 and frame.shape[2] >= 3:
        gray = 0.299 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.114 * frame[:, :, 2]
    else:
        gray = frame.squeeze()

    # 2. Fast Resample to 84x84
    h, w = gray.shape[:2]
    row_idx = np.linspace(0, h - 1, 84).astype(int)
    col_idx = np.linspace(0, w - 1, 84).astype(int)
    resized = gray[row_idx[:, None], col_idx]

    # 3. Normalize to [0.0, 1.0]
    return (resized / 255.0).astype(np.float32)


class FrameStackWrapper:
    """
    Stacks 8 consecutive 84x84 grayscale frames into an (8, 84, 84) state tensor.
    This enables CNN to perceive extended velocity, acceleration, and jumping trajectories.
    """
    def __init__(self, num_stack: int = 8):
        self.num_stack = num_stack
        self.frames = deque([], maxlen=num_stack)

    def reset(self, initial_frame: np.ndarray) -> np.ndarray:
        gray84 = rgb2gray_resize84(initial_frame)
        for _ in range(self.num_stack):
            self.frames.append(gray84)
        return self._get_stacked()

    def step(self, new_frame: np.ndarray) -> np.ndarray:
        gray84 = rgb2gray_resize84(new_frame)
        self.frames.append(gray84)
        return self._get_stacked()

    def _get_stacked(self) -> np.ndarray:
        # Returns shape: (4, 84, 84)
        return np.array(self.frames, dtype=np.float32)
