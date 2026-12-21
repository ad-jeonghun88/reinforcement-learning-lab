"""
Play Snake with the arrow keys and record every step (what the AI would see -> which way you
went). Each finished game is saved to demos/ as one .npz file for train_bc.py.

    python record_demos.py            # 7 moves per second
    python record_demos.py --speed 5  # slower

Keys: arrows = move, SPACE = pause, - / + = slower / faster, ESC = quit.
"""

import argparse
import datetime
import pathlib
from typing import Final

import numpy as np
import pygame

from env.snake_env import END_CAUSE_NAMES, GRID_SIZE, SnakeEnvironment, relative_action
from gui.snake_viewer import SnakeViewer

DEMO_DIR: Final = pathlib.Path(__file__).resolve().parent / 'demos'
ARROW_HEADINGS: Final = {
    pygame.K_UP: 0, pygame.K_RIGHT: 1, pygame.K_DOWN: 2, pygame.K_LEFT: 3,
}
MIN_SPEED: Final = 2
MAX_SPEED: Final = 15
FPS: Final = 60


def save_demo(states: list[np.ndarray], actions: list[int], score: int) -> pathlib.Path:
    DEMO_DIR.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    path = DEMO_DIR / f'demo_{stamp}_score{score:02d}.npz'
    np.savez_compressed(path, states=np.array(states, dtype=np.float32),
                        actions=np.array(actions, dtype=np.int64), score=score)
    return path


def demo_totals() -> tuple[int, int]:
    """(games, steps) already recorded in demos/."""
    files = sorted(DEMO_DIR.glob('demo_*.npz')) if DEMO_DIR.is_dir() else []
    steps = sum(len(np.load(path)['actions']) for path in files)
    return len(files), steps


def main():
    parser = argparse.ArgumentParser(description='Record human Snake games for imitation learning')
    parser.add_argument('--speed', type=int, default=7, help='Moves per second (2-15)')
    parser.add_argument('--grid', type=int, default=GRID_SIZE, help='Board size in cells')
    args = parser.parse_args()

    env = SnakeEnvironment(grid_size=args.grid)
    viewer = SnakeViewer(args.grid, 'Snake 모방학습 - 사람 플레이 기록')
    speed = max(MIN_SPEED, min(MAX_SPEED, args.speed))
    games, total_steps = demo_totals()
    best = 0
    states: list[np.ndarray] = []
    actions: list[int] = []
    pending: list[int] = []  # arrow presses not used yet, one per move so quick turns work
    is_started = False
    is_paused = False
    last_action: int | None = None
    message = '방향키를 누르면 시작'
    move_timer_ms = 0.0

    running = True
    while running:
        move_timer_ms += viewer.clock.tick(FPS)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in ARROW_HEADINGS:
                    pending.append(ARROW_HEADINGS[event.key])
                    if not is_started:
                        is_started, message = True, ''
                elif event.key == pygame.K_SPACE:
                    is_paused = not is_paused
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    speed = max(MIN_SPEED, speed - 1)
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    speed = min(MAX_SPEED, speed + 1)

        if is_started and not is_paused and move_timer_ms >= 1000.0 / speed:
            move_timer_ms = 0.0
            wanted = pending.pop(0) if pending else env.heading
            action = relative_action(env.heading, wanted)
            states.append(env.state())
            actions.append(action)
            last_action = action
            _, _, done, info = env.step(action)
            if done:
                path = save_demo(states, actions, info['score'])
                games += 1
                total_steps += len(actions)
                best = max(best, info['score'])
                print(f'💾 {games}판째 저장: 점수 {info["score"]}, {len(actions)}스텝 -> {path.name}', flush=True)
                states, actions, pending = [], [], []
                env.reset()
                is_started = False
                message = f'점수 {info["score"]} ({END_CAUSE_NAMES[info["cause"]]}) - 방향키로 다음 판'

        viewer.draw(
            env,
            mode_text='사람 플레이 기록 중',
            lines=[
                ('점수', str(env.score)),
                ('길이', str(len(env.body))),
                ('이번 실행 최고', str(best)),
                ('기록한 판 (전체)', str(games)),
                ('기록한 스텝 (전체)', f'{total_steps:,}'),
                ('속도', f'{speed}칸/초'),
            ],
            chosen_action=last_action,
            footer=[message or ('일시정지 (SPACE)' if is_paused else ''),
                    '방향키 이동 | SPACE 일시정지', '- / + 속도 | ESC 종료'],
        )

    viewer.close()
    print(f'기록 완료: 전체 {games}판, {total_steps:,}스텝 ({DEMO_DIR})', flush=True)


if __name__ == '__main__':
    main()
