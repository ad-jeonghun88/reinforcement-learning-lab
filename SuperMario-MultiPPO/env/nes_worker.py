"""
Runs one real NES emulator (NesMarioEnvironment) in its own process.

One emulator steps about 230 times a second on one core, so 8 emulators stepped one after
another in the training process would be 8 times slower than one. Each worker steps its own
emulator, and VectorizedMarioEnv sends all actions before waiting for any result.
"""

import multiprocessing as mp
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

# 'spawn' on every OS: fork after torch / pygame have started threads can deadlock.
_CONTEXT = mp.get_context('spawn')


def _worker(conn: Connection, stage: str, frame_skip: int, auto_release_jump: bool):
    from env.nes_mario_env import NesMarioEnvironment
    env = NesMarioEnvironment(
        stage=stage, frame_skip=frame_skip, auto_release_jump=auto_release_jump)
    try:
        while True:
            command, payload = conn.recv()
            if command == 'step':
                state, reward, done, info = env.step(payload)
                info.pop('rgb_screen', None)  # sent only on request (get_frame), it is 180 KB
                conn.send((state, reward, done, info))
            elif command == 'reset':
                conn.send(env.reset())
            elif command == 'get_frame':
                conn.send(env.current_rgb_frame)
            elif command == 'set_stage':
                env.set_stage(payload)
                conn.send(None)
            elif command == 'close':
                break
    finally:
        env.gym_env.close()
        conn.close()


class NesSubprocEnv:
    """NesMarioEnvironment in a child process, with the same reset / step / set_stage calls.

    step_async + step_wait let the caller run several workers at once.
    """

    def __init__(self, stage: str = '1-1', frame_skip: int = 4, auto_release_jump: bool = True):
        self.stage = stage
        self.conn, child_conn = _CONTEXT.Pipe()
        self.process = _CONTEXT.Process(
            target=_worker, args=(child_conn, stage, frame_skip, auto_release_jump), daemon=True)
        self.process.start()
        child_conn.close()

    def reset(self) -> np.ndarray:
        self.conn.send(('reset', None))
        return self.conn.recv()

    def step_async(self, action: int):
        self.conn.send(('step', int(action)))

    def step_wait(self) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        return self.conn.recv()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        self.step_async(action)
        return self.step_wait()

    def set_stage(self, stage: str):
        self.stage = stage
        self.conn.send(('set_stage', stage))
        self.conn.recv()

    @property
    def current_rgb_frame(self) -> np.ndarray:
        self.conn.send(('get_frame', None))
        return self.conn.recv()

    def close(self):
        if self.process.is_alive():
            try:
                self.conn.send(('close', None))
            except (BrokenPipeError, OSError):
                pass
            self.process.join(timeout=5)
        if self.process.is_alive():
            self.process.terminate()
        self.conn.close()
