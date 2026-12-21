"""
Watch the imitation-learned AI play Snake.

    python play.py                          # models/bc_snake.pth
    python play.py --model models/other.pth

Keys: SPACE = pause, - / + = slower / faster, D = always-best vs sampled action, ESC = quit.
"""

import argparse
import pathlib
from typing import Final

import pygame
import torch

from env.snake_env import END_CAUSE_NAMES, GRID_SIZE, SnakeEnvironment
from gui.snake_viewer import SnakeViewer, match_key
from models.policy_net import SnakePolicy

DEFAULT_MODEL: Final = pathlib.Path(__file__).resolve().parent / 'models' / 'bc_snake.pth'
MIN_SPEED: Final = 2
MAX_SPEED: Final = 60
FPS: Final = 60
END_PAUSE_MS: Final = 1200


def main():
    parser = argparse.ArgumentParser(description='Watch the imitation-learned Snake AI')
    parser.add_argument('--model', type=str, default=str(DEFAULT_MODEL))
    parser.add_argument('--speed', type=int, default=10, help='Moves per second')
    args = parser.parse_args()

    policy, meta = SnakePolicy.load(args.model)
    env = SnakeEnvironment(grid_size=GRID_SIZE)
    viewer = SnakeViewer(GRID_SIZE, 'Snake 모방학습 - AI 플레이', show_network=True)
    speed = max(MIN_SPEED, min(MAX_SPEED, args.speed))
    is_paused, is_sampling = False, False
    games, best, scores = 0, 0, []
    trace = policy.trace(env.state())
    probs = torch.as_tensor(trace.probabilities)
    action: int | None = None
    message = ''
    move_timer_ms, end_timer_ms = 0.0, 0.0

    running = True
    while running:
        elapsed = viewer.clock.tick(FPS)
        move_timer_ms += elapsed
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    is_paused = not is_paused
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    speed = max(MIN_SPEED, speed - 2)
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    speed = min(MAX_SPEED, speed + 2)
                elif match_key(event, pygame.K_d, pygame.KSCAN_D):
                    is_sampling = not is_sampling

        if env.done:
            end_timer_ms += elapsed
            if end_timer_ms >= END_PAUSE_MS:
                env.reset()
                end_timer_ms, message = 0.0, ''
        elif not is_paused and move_timer_ms >= 1000.0 / speed:
            move_timer_ms = 0.0
            trace = policy.trace(env.state())
            probs = torch.as_tensor(trace.probabilities)
            action = int(torch.multinomial(probs, 1)) if is_sampling else int(probs.argmax())
            _, _, done, info = env.step(action)
            if done:
                games += 1
                scores.append(info['score'])
                best = max(best, info['score'])
                message = f'점수 {info["score"]} ({END_CAUSE_NAMES[info["cause"]]})'
                print(f'🐍 {games}판: 점수 {info["score"]}, {info["steps"]}스텝, 끝: {END_CAUSE_NAMES[info["cause"]]}', flush=True)

        human = meta.get('human_mean_score')
        viewer.draw(
            env,
            mode_text='AI 플레이 (모방학습)',
            lines=[
                ('점수', str(env.score)),
                ('판 수 / 최고', f'{games} / {best}'),
                ('AI 평균 점수', f'{sum(scores) / len(scores):.1f}' if scores else '-'),
                ('사람 평균 점수 (기록)', f'{human:.1f}' if human is not None else '-'),
                ('배운 기록', f'{meta.get("games", "?")}판 · {meta.get("train_steps", 0):,}스텝'),
                ('행동 고르기', '확률대로 뽑기' if is_sampling else '가장 높은 것'),
                ('속도', f'{speed}칸/초'),
            ],
            chosen_action=action,
            action_probs=probs.numpy(),
            network_trace=trace,
            footer=[message, 'SPACE 일시정지 | D 고르기 방식', '- / + 속도 | ESC 종료'],
        )

    viewer.close()


if __name__ == '__main__':
    main()
