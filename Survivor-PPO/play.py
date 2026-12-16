"""
60 FPS Autonomous Bullet Hell Vampire Survival Demonstration & Manual Joypad Mode.
"""

import os
import sys
import time
import argparse
import pygame

from env.survivor_env import SurvivorEnvironment
from models.ppo_agent import SurvivorPPOAgent
from gui.survivor_viewer import SurvivorViewer


def run_playback(
    model_path: str = "models/champion_survivor.pth",
    human_mode: bool = False,
):
    print("=" * 70)
    print("🧛  Survivor-PPO: 360° 탄막 뱀파이어 서바이벌 60 FPS 자율 생존 시연")
    print("=" * 70, flush=True)

    env = SurvivorEnvironment(max_steps=None)  # Endless survival until death
    agent = SurvivorPPOAgent(in_features=64, num_actions=9)

    if not os.path.exists(model_path) and os.path.exists("models/best_survivor.pth"):
        model_path = "models/best_survivor.pth"

    if os.path.exists(model_path):
        agent.load(model_path)
        print(f"✓ 챔피언 서바이버 모델 로드 성공: {model_path} (자연스러운 확률 탐색 모드)", flush=True)
    else:
        print(f"⚠️ 모델 파일({model_path})이 없습니다. 초기 상태로 시작합니다.", flush=True)

    viewer = SurvivorViewer()
    speed_multiplier = 1
    is_paused = False
    is_human = human_mode
    is_deterministic = False
    ep = 1
    best_time = 0.0
    running = True
    step_count = 0

    try:
        while running:
            state = env.reset()
            ep_reward = 0.0
            done = False
            last_info = {"time_alive": 0.0, "kill_count": 0, "level": 1, "hp": 100.0}
            chosen_action = 0

            while not done and running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                        break
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_SPACE:
                            is_paused = not is_paused
                        elif event.key == pygame.K_1:
                            speed_multiplier = 1
                        elif event.key == pygame.K_2:
                            speed_multiplier = 5
                        elif event.key == pygame.K_3:
                            speed_multiplier = 20
                        elif event.key == pygame.K_h:
                            is_human = not is_human
                            mode_name = "인간 수동 키보드" if is_human else "AI PPO 자율 회피"
                            print(f"🎮 모드 전환: {mode_name}", flush=True)
                        elif event.key == pygame.K_d:
                            is_deterministic = not is_deterministic
                            mode_str = "결정론적 1등 (Argmax)" if is_deterministic else "자연스러운 확률 탐색 (Sampling)"
                            print(f"🎯 AI 추론 모드 전환: {mode_str}", flush=True)
                        elif event.key == pygame.K_r:
                            done = True

                if not running:
                    break

                if is_paused:
                    viewer.draw_frame(
                        env=env,
                        agent=agent,
                        selected_action=chosen_action,
                        epoch=ep,
                        ep_reward=ep_reward,
                        best_reward=best_time,
                        speed_mult=speed_multiplier,
                        is_human=is_human,
                        is_paused=True,
                    )
                    time.sleep(0.05)
                    continue

                # Action Selection
                if is_human:
                    keys = pygame.key.get_pressed()
                    is_up = keys[pygame.K_UP] or keys[pygame.K_w]
                    is_down = keys[pygame.K_DOWN] or keys[pygame.K_s]
                    is_left = keys[pygame.K_LEFT] or keys[pygame.K_a]
                    is_right = keys[pygame.K_RIGHT] or keys[pygame.K_d]

                    if is_up and is_right:
                        chosen_action = 2
                    elif is_down and is_right:
                        chosen_action = 4
                    elif is_down and is_left:
                        chosen_action = 6
                    elif is_up and is_left:
                        chosen_action = 8
                    elif is_up:
                        chosen_action = 1
                    elif is_right:
                        chosen_action = 3
                    elif is_down:
                        chosen_action = 5
                    elif is_left:
                        chosen_action = 7
                    else:
                        chosen_action = 0
                else:
                    chosen_action, _, _ = agent.select_action(state, deterministic=is_deterministic)

                next_state, reward, done, info = env.step(chosen_action)
                ep_reward += reward
                last_info = info
                state = next_state

                step_count += 1
                if speed_multiplier == 1 or (step_count % speed_multiplier == 0):
                    viewer.draw_frame(
                        env=env,
                        agent=agent,
                        selected_action=chosen_action,
                        epoch=ep,
                        ep_reward=ep_reward,
                        best_reward=best_time,
                        speed_mult=speed_multiplier,
                        is_human=is_human,
                        is_paused=False,
                    )

            t_alive = last_info["time_alive"]
            if t_alive > best_time:
                best_time = t_alive

            mins = int(t_alive // 60)
            secs = t_alive % 60
            b_mins = int(best_time // 60)
            b_secs = best_time % 60
            print(
                f"에포크 {ep:3d} | 💀 사망 (버틴 시간: {mins:02d}:{secs:04.1f} / 최고 기록: {b_mins:02d}:{b_secs:04.1f}) | "
                f"처치: {last_info['kill_count']:3d}마리 | 레벨: Lv.{last_info['level']:2d} | 누적 보상: {ep_reward:+6.1f}",
                flush=True,
            )
            ep += 1
            time.sleep(0.5)

    finally:
        viewer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Survivor-PPO Playback")
    parser.add_argument("--model", type=str, default="models/champion_survivor.pth", help="Model checkpoint path")
    parser.add_argument("--human", action="store_true", help="Manual keyboard WASD/Arrow joypad mode")

    args = parser.parse_args()
    run_playback(
        model_path=args.model,
        human_mode=args.human,
    )
