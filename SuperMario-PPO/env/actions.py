"""
NES Joypad Action Definitions for Super Mario Bros RL.
"""

from typing import List

# 6 Standard NES Mario Movement Actions (Forward-Optimized)
ACTIONS_NAMES = [
    "정지 (NOOP)",
    "우측 이동 (Right)",
    "우측 점프 (Right+A)",
    "우측 대시 (Right+B)",
    "대시 점프 (Right+A+B)",
    "제자리 점프 (Jump A)",
]

# Raw Joypad button masks for NES Emulator
NES_ACTIONS = [
    ['NOOP'],
    ['right'],
    ['right', 'A'],
    ['right', 'B'],
    ['right', 'A', 'B'],
    ['A'],
]

NUM_ACTIONS = len(NES_ACTIONS)
