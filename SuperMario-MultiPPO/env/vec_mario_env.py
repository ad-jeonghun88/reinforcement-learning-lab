"""
Vectorized Multi-Environment Manager for Super Mario Bros.
Manages N parallel independent Mario environments, executing simultaneous batch steps
and automatic individual environment resets.
"""

from typing import List, Tuple, Dict, Any
import numpy as np

from env.mario_env import MarioEnvironment


ALL_STAGES = ["1-1", "1-2", "1-3", "1-4"]


def end_cause(info: Dict[str, Any]) -> str:
    """Classifies a terminal step: 'clear', 'pit', 'enemy' (any other death) or 'stuck'."""
    if info.get("flag"):
        return "clear"
    if info.get("pit_death"):
        return "pit"
    if info.get("dead"):
        return "enemy"
    return "stuck"


class VectorizedMarioEnv:
    def __init__(
        self,
        num_envs: int = 8,
        stage: str = "1-1",
        stages: List[str] = None,
        frame_skip: int = 4,
        nes: bool = False,
    ):
        """
        Args:
            nes: Real NES game (gym-super-mario-bros), one emulator process per env.
                False uses the custom engine in this process.
        """
        self.num_envs = num_envs
        self.nes = nes
        self.stage = stage
        self.frame_skip = max(1, int(frame_skip))
        if stages is not None and len(stages) > 0:
            self.env_stages = [stages[i % len(stages)] for i in range(num_envs)]
        elif stage == "all":
            self.env_stages = [ALL_STAGES[i % len(ALL_STAGES)] for i in range(num_envs)]
        else:
            self.env_stages = [stage for _ in range(num_envs)]

        if nes:
            from env.nes_worker import NesSubprocEnv
            self.envs = [NesSubprocEnv(stage=st, frame_skip=self.frame_skip) for st in self.env_stages]
        else:
            self.envs = [MarioEnvironment(stage=st, frame_skip=self.frame_skip) for st in self.env_stages]

        # Tracking state
        self.current_states = np.zeros((num_envs, 8, 84, 84), dtype=np.float32)
        self.last_infos = [{} for _ in range(num_envs)]
        self.ep_rewards = np.zeros(num_envs, dtype=np.float32)
        self.episodes_completed = 0
        # How each env's last episode ended and how many steps ago, so the viewer can flash the
        # cell even when it only draws every Nth step (speed x5 / x20) and misses the death step.
        self.last_end_causes: list[str | None] = [None] * num_envs
        self.steps_since_end = [0] * num_envs

    def set_stage(self, stage: str):
        self.stage = stage
        if stage == "all":
            self.env_stages = [ALL_STAGES[i % len(ALL_STAGES)] for i in range(self.num_envs)]
        else:
            self.env_stages = [stage for _ in range(self.num_envs)]
        for env, st in zip(self.envs, self.env_stages):
            env.set_stage(st)

    def reset(self) -> np.ndarray:
        """Resets all N environments and returns batched state (N, 8, 84, 84)."""
        for i, env in enumerate(self.envs):
            self.current_states[i] = env.reset()
            self.last_infos[i] = {"x_pos": 40.0, "progress": 0.0, "score": 0, "time": 400, "stage": self.env_stages[i]}
            self.ep_rewards[i] = 0.0
        return self.current_states.copy()

    def step(self, actions: List[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """
        Executes 1 simultaneous step across all N environments.
        Returns:
            - next_states: (N, 8, 84, 84)
            - rewards: (N,)
            - dones: (N,)
            - infos: List of N info dicts
        Auto-resets any individual environment where done == True.
        """
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos = []

        if self.nes:
            # Start every emulator before waiting for any, so they run at the same time.
            for env, action in zip(self.envs, actions):
                env.step_async(action)
            results = [env.step_wait() for env in self.envs]
        else:
            results = [env.step(action) for env, action in zip(self.envs, actions)]

        for i, (env, (next_state, reward, done, info)) in enumerate(zip(self.envs, results)):
            rewards[i] = reward
            dones[i] = done
            self.ep_rewards[i] += reward
            self.last_infos[i] = info

            self.steps_since_end[i] += 1
            if done:
                self.last_end_causes[i] = end_cause(info)
                self.steps_since_end[i] = 0
            info["last_end"] = self.last_end_causes[i]
            info["steps_since_end"] = self.steps_since_end[i]

            if done:
                # Individual environment auto-reset
                self.episodes_completed += 1
                info["episode_reward"] = float(self.ep_rewards[i])
                info["episode_x_pos"] = float(info.get("x_pos", 0.0))
                self.ep_rewards[i] = 0.0
                next_state = env.reset()

            self.current_states[i] = next_state
            infos.append(info)

        return self.current_states.copy(), rewards, dones, infos

    def close(self):
        """Stops the emulator processes (NES only; the custom engine has nothing to stop)."""
        for env in self.envs:
            if hasattr(env, "close"):
                env.close()

    def get_rgb_frames(self) -> List[np.ndarray]:
        """Returns the list of N (240, 256, 3) RGB screen arrays for GUI multi-rendering."""
        return [env.current_rgb_frame for env in self.envs]
