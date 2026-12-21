"""
Snake on a square grid: eat the red food to grow by one cell, hitting a wall or your own body
ends the game.

Actions are relative to the current heading (straight / turn right / turn left), so the same
situation always maps to the same action whichever way the snake is facing. That makes the
human demonstrations easier to imitate.
"""

import random
from enum import IntEnum
from typing import Final

import numpy as np

GRID_SIZE: Final = 15

# Headings in clockwise order, as (dx, dy) with y growing downwards.
HEADINGS: Final = ((0, -1), (1, 0), (0, 1), (-1, 0))  # up, right, down, left
HEADING_NAMES: Final = ('위', '오른쪽', '아래', '왼쪽')

FOOD_REWARD: Final = 10.0
DEATH_PENALTY: Final = 10.0
# Backup end for a game that wanders too long without eating.
STARVE_STEPS_PER_CELL: Final = 100

END_CAUSE_NAMES: Final = {
    'wall': '벽에 부딪힘', 'body': '몸에 부딪힘', 'loop': '같은 자리 맴돌기', 'starve': '너무 오래 못 먹음',
}

STATE_SIZE: Final = 11


class Action(IntEnum):
    STRAIGHT = 0
    RIGHT = 1
    LEFT = 2


ACTION_NAMES: Final = ('직진', '오른쪽으로 꺾기', '왼쪽으로 꺾기')

STATE_NAMES: Final = (
    '앞 위험', '오른쪽 위험', '왼쪽 위험',
    '위로 이동 중', '오른쪽 이동 중', '아래로 이동 중', '왼쪽 이동 중',
    '먹이가 위', '먹이가 오른쪽', '먹이가 아래', '먹이가 왼쪽',
)


def turn(heading: int, action: int) -> int:
    """Heading index after taking a relative action."""
    if action == Action.RIGHT:
        return (heading + 1) % len(HEADINGS)
    if action == Action.LEFT:
        return (heading - 1) % len(HEADINGS)
    return heading


def relative_action(heading: int, wanted_heading: int) -> int:
    """The relative action that turns `heading` towards an absolute direction (arrow key).

    Pressing the arrow of the current or the opposite direction goes straight: the snake cannot
    reverse into its own neck.
    """
    if wanted_heading == (heading + 1) % len(HEADINGS):
        return Action.RIGHT
    if wanted_heading == (heading - 1) % len(HEADINGS):
        return Action.LEFT
    return Action.STRAIGHT


class SnakeEnvironment:
    """One game of Snake. `reset()` starts a game, `step(action)` moves one cell."""

    def __init__(self, grid_size: int = GRID_SIZE, seed: int | None = None):
        self.grid_size = grid_size
        self.rng = random.Random(seed)
        self.reset()

    def reset(self) -> np.ndarray:
        center = self.grid_size // 2
        self.heading = 1  # right
        self.body: list[tuple[int, int]] = [(center, center), (center - 1, center), (center - 2, center)]
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.seen_since_food: set[tuple] = set()
        self.done = False
        self.end_cause = ''
        self._place_food()
        return self.state()

    def _place_food(self):
        free = [
            (x, y) for x in range(self.grid_size) for y in range(self.grid_size)
            if (x, y) not in self.body
        ]
        self.food = self.rng.choice(free) if free else self.body[0]

    def _is_collision(self, cell: tuple[int, int]) -> bool:
        x, y = cell
        if not (0 <= x < self.grid_size and 0 <= y < self.grid_size):
            return True
        # The tail moves away this step, so it is not an obstacle.
        return cell in self.body[:-1]

    def _next_cell(self, heading: int) -> tuple[int, int]:
        dx, dy = HEADINGS[heading]
        head_x, head_y = self.body[0]
        return head_x + dx, head_y + dy

    def state(self) -> np.ndarray:
        """11 yes/no features: danger ahead / right / left, heading, which side the food is on."""
        danger = [
            self._is_collision(self._next_cell(turn(self.heading, action)))
            for action in (Action.STRAIGHT, Action.RIGHT, Action.LEFT)
        ]
        heading = [self.heading == index for index in range(len(HEADINGS))]
        head_x, head_y = self.body[0]
        food_x, food_y = self.food
        food = [food_y < head_y, food_x > head_x, food_y > head_y, food_x < head_x]
        return np.array(danger + heading + food, dtype=np.float32)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        if self.done:
            raise RuntimeError('game is over: call reset()')
        self.heading = turn(self.heading, int(action))
        head = self._next_cell(self.heading)
        self.steps += 1
        self.steps_since_food += 1

        if self._is_collision(head):
            self.done, self.end_cause = True, 'wall' if self._outside(head) else 'body'
            return self.state(), -DEATH_PENALTY, True, self.info()

        self.body.insert(0, head)
        reward = 0.0
        if head == self.food:
            self.score += 1
            self.steps_since_food = 0
            self.seen_since_food.clear()
            reward = FOOD_REWARD
            self._place_food()
        else:
            self.body.pop()

        # The exact same board again without eating: an always-best-action policy will repeat
        # this cycle forever (an imitated policy often circles), so end the game.
        board = (tuple(self.body), self.heading)
        if board in self.seen_since_food:
            self.done, self.end_cause = True, 'loop'
        elif self.steps_since_food >= STARVE_STEPS_PER_CELL * len(self.body):
            self.done, self.end_cause = True, 'starve'
        self.seen_since_food.add(board)
        return self.state(), reward, self.done, self.info()

    def _outside(self, cell: tuple[int, int]) -> bool:
        x, y = cell
        return not (0 <= x < self.grid_size and 0 <= y < self.grid_size)

    def info(self) -> dict:
        return {
            'score': self.score,
            'length': len(self.body),
            'steps': self.steps,
            'cause': self.end_cause,
        }
