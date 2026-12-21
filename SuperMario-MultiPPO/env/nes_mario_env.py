"""
Real NES Super Mario Bros environment (gym-super-mario-bros + nes-py) with the same interface as
env.mario_env.MarioEnvironment, so train.py / play.py can switch with --nes.

Only the rewards that can be computed from what the game reports (x_pos, y_pos, life, status,
flag_get, time) are ported from the custom engine. Pit / goomba / stomp / pipe / block bonuses
and the near-obstacle jump discount need object positions the game does not expose.
"""

import pathlib
from typing import Any, Dict, Final

import numpy as np
import yaml

from env.actions import NES_ACTIONS
from env.wrappers import FrameStackWrapper

# Display only (progress %): x_pos where 1-1 ends. Other stages use the same scale until their
# end positions are measured.
STAGE_END_X: Final = {'1-1': 3161.0}
DEFAULT_STAGE_END_X: Final = 3161.0

FRAME_STACK: Final = 8

NES_REWARD_PATH: Final = pathlib.Path(__file__).with_name('nes_reward.yaml')
NES_REWARD_KEYS: Final = (
    'progress_per_px', 'velocity_per_px', 'min_forward_px', 'not_moving_cost',
    'no_progress_cost', 'new_max_x_margin_px', 'ground_run', 'mushroom', 'super_hit',
    'death', 'stuck', 'stuck_limit_frames', 'clear', 'clear_super', 'score_per_point',
)


def load_nes_reward(path: str | pathlib.Path | None = None) -> dict[str, float]:
    """Read the NES reward values (env/nes_reward.yaml, shared by the single and multi trainers).

    Raises:
        ValueError: if a reward key is missing.
    """
    reward_path = pathlib.Path(path) if path is not None else NES_REWARD_PATH
    with reward_path.open(encoding='utf-8') as reward_file:
        reward = yaml.safe_load(reward_file) or {}
    missing = [key for key in NES_REWARD_KEYS if key not in reward]
    if missing:
        raise ValueError(f'{reward_path}: missing rewards {", ".join(missing)}')
    return reward

# SMB RAM 0x001D: Mario's float state (0 on the ground, 1 jumping, 2 falling, 3 flagpole).
# Source: https://datacrystal.tcrf.net/wiki/Super_Mario_Bros./RAM_map
RAM_FLOAT_STATE: Final = 0x001D
FLOAT_STATE_GROUNDED: Final = 0


def _without_a_button(actions: list[list[str]]) -> list[int]:
    """For each action index, the index of the same buttons without A (itself if it has no A)."""
    def strip_a(buttons: list[str]) -> list[str]:
        rest = [b for b in buttons if b != 'A']
        return rest or ['NOOP']
    return [actions.index(strip_a(buttons)) for buttons in actions]


A_RELEASED_ACTION: Final = _without_a_button(NES_ACTIONS)


class NesMarioEnvironment:
    """Real NES Super Mario Bros, one stage, with frame skip and the 8-frame grayscale stack."""

    def __init__(
        self, stage: str = '1-1', frame_skip: int = 4, reward: dict[str, float] | None = None,
        auto_release_jump: bool = True,
    ):
        """
        Args:
            stage: World-stage such as '1-1'. 'all' is not supported.
            frame_skip: NES frames to repeat each action for.
            reward: Reward values. None reads env/nes_reward.yaml.
            auto_release_jump: Release A for one frame when Mario lands with A held. The game
                only jumps on a new A press, so an agent that keeps choosing a jump action would
                otherwise stand still against a tall pipe after the first jump (#32).

        Raises:
            ValueError: if stage is 'all'.
        """
        if stage == 'all':
            raise ValueError("--nes trains one stage at a time; pick 1-1 .. 1-4")
        self.stage = stage
        self.frame_skip = max(1, int(frame_skip))
        self.auto_release_jump = auto_release_jump
        self.reward = reward if reward is not None else load_nes_reward()
        self.frame_stacker = FrameStackWrapper(num_stack=FRAME_STACK)
        self.current_rgb_frame: np.ndarray | None = None
        self.gym_env = self._make_gym_env(stage)
        self.reset()

    @staticmethod
    def _make_gym_env(stage: str):
        import gym_super_mario_bros
        from nes_py.wrappers import JoypadSpace
        raw_env = gym_super_mario_bros.make(
            f'SuperMarioBros-{stage}-v0', apply_api_compatibility=True, render_mode=None)
        return JoypadSpace(raw_env, NES_ACTIONS)

    def _ram(self) -> np.ndarray:
        env = self.gym_env
        while not hasattr(env, 'ram'):
            env = env.env
        return env.ram

    def _is_grounded(self) -> bool:
        return int(self._ram()[RAM_FLOAT_STATE]) == FLOAT_STATE_GROUNDED

    def _frame_action(self, action: int) -> int:
        """The action to send this NES frame: without A on the frame Mario lands."""
        is_grounded = self._is_grounded()
        has_landed = is_grounded and not self.was_grounded
        self.was_grounded = is_grounded
        if self.auto_release_jump and has_landed:
            return A_RELEASED_ACTION[action]
        return action

    def set_stage(self, stage: str):
        """Switch to another stage (rebuilds the emulator)."""
        self.gym_env.close()
        self.stage = stage
        self.gym_env = self._make_gym_env(stage)

    def reset(self) -> np.ndarray:
        obs, info = self.gym_env.reset()
        self.current_rgb_frame = obs
        self.max_x = float(info.get('x_pos', 0))
        self.prev_x = self.max_x
        self.prev_y = float(info.get('y_pos', 0))
        self.prev_status = info.get('status', 'small')
        self.prev_score = int(info.get('score', 0))
        self.start_life = info.get('life', 2)
        self.stuck_frames = 0
        self.was_grounded = True
        return self.frame_stacker.reset(obs)

    def _frame_reward(self, info: Dict[str, Any]) -> tuple[float, bool]:
        """Shaped reward for one NES frame. Returns (reward, is_stuck)."""
        rw = self.reward
        x = float(info['x_pos'])
        y = float(info['y_pos'])
        dx = x - self.prev_x
        progress = 0.0
        if x > self.max_x + rw['new_max_x_margin_px']:
            progress = x - self.max_x
            self.max_x = x
            self.stuck_frames = 0
        else:
            self.stuck_frames += 1

        reward = progress * rw['progress_per_px']
        reward += dx * rw['velocity_per_px'] if dx > rw['min_forward_px'] else -rw['not_moving_cost']
        if progress <= 0:
            reward -= rw['no_progress_cost']
        # No ground flag from the game: same height as the previous frame counts as grounded
        # (also true for one frame at the top of a jump).
        if progress > 0 and y == self.prev_y:
            reward += rw['ground_run']

        status = info.get('status', 'small')
        if self.prev_status == 'small' and status != 'small':
            reward += rw['mushroom']
        elif self.prev_status != 'small' and status == 'small':
            reward -= rw['super_hit']
        self.prev_status = status
        # Game score: stomping a goomba +100, coin +200, brick +50. The only signal for enemies
        # the game gives without reading object positions from RAM (#45).
        score = int(info.get('score', self.prev_score))
        reward += max(0, score - self.prev_score) * rw['score_per_point']
        self.prev_score = score
        self.prev_x, self.prev_y = x, y
        return reward, self.stuck_frames >= rw['stuck_limit_frames']

    def step(self, action: int) -> tuple[np.ndarray, float, bool, Dict[str, Any]]:
        total_reward = 0.0
        done = False
        is_stuck = False
        is_dead = False
        info: Dict[str, Any] = {}
        for _ in range(self.frame_skip):
            obs, _, terminated, truncated, info = self.gym_env.step(self._frame_action(action))
            self.current_rgb_frame = obs
            reward, is_stuck = self._frame_reward(info)
            total_reward += reward
            is_dead = info.get('life', self.start_life) < self.start_life or (
                (terminated or truncated) and not info.get('flag_get', False)
                and info.get('time', 1) > 0)
            if info.get('flag_get', False):
                is_small = info.get('status') == 'small'
                total_reward += self.reward['clear'] if is_small else self.reward['clear_super']
                done = True
            elif is_dead:
                total_reward -= self.reward['death']
                done = True
            elif is_stuck:
                total_reward -= self.reward['stuck']
                done = True
            elif terminated or truncated:
                done = True
            if done:
                break

        stacked_state = self.frame_stacker.step(self.current_rgb_frame)
        end_x = STAGE_END_X.get(self.stage, DEFAULT_STAGE_END_X)
        out_info = {
            'x_pos': float(info.get('x_pos', 0)),
            'flag': bool(info.get('flag_get', False)),
            'dead': is_dead,
            'stuck': is_stuck,
            'is_super': info.get('status', 'small') != 'small',
            'stage': self.stage,
            'score': int(info.get('score', 0)),
            'coins': int(info.get('coins', 0)),
            'time': int(info.get('time', 0)),
            'progress': min(100.0, float(info.get('x_pos', 0)) / end_x * 100.0),
            'rgb_screen': self.current_rgb_frame,
        }
        return stacked_state, total_reward, done, out_info
