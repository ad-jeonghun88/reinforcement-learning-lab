"""
Reinforcement learning (DQN) on the same Snake game, the same 11 inputs and the same network as
the imitation model, to compare how many games each needs. Nobody shows the agent what to do:
it only gets the game's reward (+10 for food, -10 for dying) and learns by trial and error.

    python train_dqn.py                 # 400 games, window on
    python train_dqn.py --games 800

Keys: 1 = watch speed, 2 = fast (default), 3 = turbo (draws less often), SPACE = pause, ESC = stop.
Every --eval-every games the greedy policy plays the same EVAL_GAMES boards as train_bc.py's check,
and the learning curve is saved to logs/dqn_curve.json (plot it with plot_compare.py).
"""

import argparse
import json
import pathlib
import random
from collections.abc import Callable
from typing import Final

import numpy as np
import pygame
import torch
from torch import nn

from env.snake_env import END_CAUSE_NAMES, STATE_SIZE, SnakeEnvironment
from gui.snake_viewer import SnakeViewer
from models.policy_net import SnakePolicy
from train_bc import play_games

HERE: Final = pathlib.Path(__file__).resolve().parent
DEFAULT_MODEL: Final = HERE / 'models' / 'dqn_snake.pth'
DEFAULT_CURVE: Final = HERE / 'logs' / 'dqn_curve.json'

EVAL_GAMES: Final = 50
GAMMA: Final = 0.9
LEARNING_RATE: Final = 1e-3
BATCH_SIZE: Final = 256
BUFFER_SIZE: Final = 100_000
WARMUP_STEPS: Final = 1_000
TARGET_SYNC_STEPS: Final = 500
EPSILON_START: Final = 1.0
EPSILON_END: Final = 0.01
EPSILON_DECAY_GAMES: Final = 150

WATCH_MOVES_PER_SEC: Final = 15
TURBO_DRAW_EVERY_STEPS: Final = 25


class ReplayBuffer:
    """Ring buffer of (state, action, reward, next_state, done)."""

    def __init__(self, capacity: int):
        self.states = np.zeros((capacity, STATE_SIZE), np.float32)
        self.next_states = np.zeros((capacity, STATE_SIZE), np.float32)
        self.actions = np.zeros(capacity, np.int64)
        self.rewards = np.zeros(capacity, np.float32)
        self.dones = np.zeros(capacity, np.float32)
        self.capacity, self.size, self.index = capacity, 0, 0

    def add(self, state, action, reward, next_state, done):
        i = self.index
        self.states[i], self.actions[i], self.rewards[i] = state, action, reward
        self.next_states[i], self.dones[i] = next_state, float(done)
        self.index = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator):
        picks = rng.integers(0, self.size, batch_size)
        return (torch.as_tensor(self.states[picks]), torch.as_tensor(self.actions[picks]),
                torch.as_tensor(self.rewards[picks]), torch.as_tensor(self.next_states[picks]),
                torch.as_tensor(self.dones[picks]))


def epsilon_for(game: int) -> float:
    """Exploration share: from all-random down to EPSILON_END over EPSILON_DECAY_GAMES games."""
    share = min(1.0, game / EPSILON_DECAY_GAMES)
    return EPSILON_START + (EPSILON_END - EPSILON_START) * share


def evaluate(policy: SnakePolicy) -> float:
    """Mean score of the greedy policy on the fixed evaluation boards."""
    policy.eval()
    return float(np.mean(play_games(policy, games=EVAL_GAMES)))


def train_dqn(
    games: int,
    eval_every: int,
    seed: int = 0,
    on_step: Callable[[SnakeEnvironment, int, dict], bool] | None = None,
) -> tuple[SnakePolicy, list[dict]]:
    """Trains for `games` games. on_step(env, action, status) returning False stops early.

    Returns the Q network and the learning curve (one entry per evaluation, including game 0).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    explore = random.Random(seed)
    q_net, target_net = SnakePolicy(), SnakePolicy()
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=LEARNING_RATE)
    buffer = ReplayBuffer(BUFFER_SIZE)
    env = SnakeEnvironment(seed=seed + 1)  # training boards differ from the evaluation boards

    curve = [{'games': 0, 'steps': 0, 'eval_mean': evaluate(q_net)}]
    total_steps, recent_scores = 0, []
    status = {'game': 0, 'epsilon': 1.0, 'recent_mean': 0.0, 'eval_mean': curve[0]['eval_mean'],
              'best': 0, 'last_end': ''}
    for game in range(1, games + 1):
        state, done, info = env.reset(), False, {}
        epsilon = epsilon_for(game - 1)
        status.update(game=game, epsilon=epsilon)
        while not done:
            if explore.random() < epsilon:
                action = explore.randrange(3)
            else:
                q_net.eval()
                with torch.no_grad():
                    action = int(q_net(torch.as_tensor(state).unsqueeze(0)).argmax())
            next_state, reward, done, info = env.step(action)
            buffer.add(state, action, reward, next_state, done)
            state = next_state
            total_steps += 1

            if buffer.size >= WARMUP_STEPS:
                q_net.train()
                states, actions, rewards, next_states, dones = buffer.sample(BATCH_SIZE, rng)
                with torch.no_grad():
                    best_next = target_net(next_states).max(dim=1).values
                    targets = rewards + GAMMA * best_next * (1.0 - dones)
                predicted = q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                loss = nn.functional.smooth_l1_loss(predicted, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if total_steps % TARGET_SYNC_STEPS == 0:
                target_net.load_state_dict(q_net.state_dict())

            if on_step is not None and not on_step(env, action, status):
                return q_net.eval(), curve

        recent_scores = (recent_scores + [info['score']])[-20:]
        status.update(recent_mean=float(np.mean(recent_scores)), best=max(status['best'], info['score']),
                      last_end=f'점수 {info["score"]} ({END_CAUSE_NAMES[info["cause"]]})')
        if game % eval_every == 0 or game == games:
            curve.append({'games': game, 'steps': total_steps, 'eval_mean': evaluate(q_net)})
            status['eval_mean'] = curve[-1]['eval_mean']
            print(f'🐍 {game:4d}판 | 탐색 {epsilon:4.0%} | 최근 20판 평균 {status["recent_mean"]:5.1f} | '
                  f'평가 {EVAL_GAMES}판 평균 {status["eval_mean"]:5.1f} | {total_steps:,}스텝', flush=True)
    return q_net.eval(), curve


class TrainingWindow:
    """Draws the training game and handles the speed keys; returns False from step() to stop."""

    def __init__(self, viewer: SnakeViewer, total_games: int):
        self.viewer, self.total_games = viewer, total_games
        self.mode, self.is_paused, self.steps = 2, False, 0

    def _handle_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return False
            if event.key == pygame.K_SPACE:
                self.is_paused = not self.is_paused
            elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                self.mode = event.key - pygame.K_0
        return True

    def step(self, env: SnakeEnvironment, action: int, status: dict) -> bool:
        self.steps += 1
        if self.mode == 3 and self.steps % TURBO_DRAW_EVERY_STEPS:
            return self._handle_events()
        while True:
            if not self._handle_events():
                return False
            self._draw(env, action, status)
            if not self.is_paused:
                break
            self.viewer.clock.tick(30)
        self.viewer.clock.tick(WATCH_MOVES_PER_SEC if self.mode == 1 else 0)
        return True

    def _draw(self, env, action, status):
        speed = {1: '보기 (15칸/초)', 2: '빠르게', 3: '최고 속도'}[self.mode]
        self.viewer.draw(
            env,
            mode_text='강화학습 (DQN) 학습 중',
            lines=[
                ('판', f'{status["game"]} / {self.total_games}'),
                ('점수', str(env.score)),
                ('무작위 탐색 비율', f'{status["epsilon"]:.0%}'),
                ('최근 20판 평균', f'{status["recent_mean"]:.1f}'),
                (f'평가 {EVAL_GAMES}판 평균', f'{status["eval_mean"]:.1f}'),
                ('최고 점수', str(status['best'])),
                ('속도', speed),
            ],
            chosen_action=action,
            footer=[status['last_end'], '보상만 보고 스스로 배움 (사람 기록 없음)',
                    '1 / 2 / 3 속도 | SPACE 일시정지 | ESC 종료'],
        )


def main():
    parser = argparse.ArgumentParser(description='DQN on Snake, to compare with imitation learning')
    parser.add_argument('--games', type=int, default=400)
    parser.add_argument('--eval-every', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--save', type=str, default=str(DEFAULT_MODEL))
    parser.add_argument('--curve', type=str, default=str(DEFAULT_CURVE))
    args = parser.parse_args()

    torch.set_num_threads(2)  # small network; leave the CPU to other jobs
    viewer = SnakeViewer(SnakeEnvironment().grid_size, 'Snake 강화학습 (DQN) - 학습 중')
    window = TrainingWindow(viewer, args.games)
    q_net, curve = train_dqn(args.games, args.eval_every, args.seed, on_step=window.step)
    viewer.close()

    q_net.save(args.save, {'games': curve[-1]['games'], 'steps': curve[-1]['steps'], 'method': 'dqn'})
    curve_path = pathlib.Path(args.curve)
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    curve_path.write_text(json.dumps(curve, indent=1))
    print(f'저장: {args.save}, 학습 곡선: {curve_path} ({curve[-1]["games"]}판, '
          f'마지막 평가 평균 {curve[-1]["eval_mean"]:.1f})', flush=True)


if __name__ == '__main__':
    main()
