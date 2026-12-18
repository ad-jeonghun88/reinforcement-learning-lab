"""
NES Joypad Action Definitions for Super Mario Bros RL.
"""

from typing import List

# 8 Standard NES Movement Actions (including Left Jump)
ACTIONS_NAMES = [
    "정지 (NOOP)",
    "우측 걷기 (Right)",
    "우측 점프 (Right+A)",
    "우측 대시 (Right+B)",
    "대시 점프 (Right+A+B)",
    "제자리 점프 (Jump A)",
    "좌측 이동 (Left)",
    "좌측 점프 (Left+A)",
]

# Raw Joypad button masks for NES Emulator
NES_ACTIONS = [
    ['NOOP'],
    ['right'],
    ['right', 'A'],
    ['right', 'B'],
    ['right', 'A', 'B'],
    ['A'],
    ['left'],
    ['left', 'A'],
]

NUM_ACTIONS = len(NES_ACTIONS)
