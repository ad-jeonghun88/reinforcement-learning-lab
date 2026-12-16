"""
PPO Training Pipeline for 360° Bullet Hell Vampire Survivor Agent.
Supports Real-time GUI Visualization & Headless Ultra-Speed Training.
"""

import os
import sys
import time
import argparse
import pygame

from env.survivor_env import SurvivorEnvironment
from models.ppo_agent import SurvivorPPOAgent
from gui.survivor_viewer import SurvivorViewer


def run_survivor_training(
    episodes: int = 300,
    lr: float = 0.0003,
    model_save_path: str = "models/best_survivor.pth",
    checkpoint_load_path: str = None,
    headless: bool = False,
):
    print("=" * 70)
    mode_tag = "파인튜닝(Fine-Tuning)" if checkpoint_load_path else "신규 훈련"
    print(f"🧛  Survivor-PPO: 360° 탄막 뱀파이어 서바이벌 딥 강화학습 {mode_tag} 시작")
    print(f"• 목표 에포크: {episodes} | 학습률(LR): {lr} | 상태 벡터: 64차원 (360° 레이더)")
    print("=" * 70, flush=True)

    env = SurvivorEnvironment(max_steps=None)  # Endless survival until death
    agent = SurvivorPPOAgent(
        in_features=64,
        num_actions=9,
        lr=lr,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.20,
        epochs_per_update=4,
        batch_size=64,
    )

    if checkpoint_load_path and os.path.exists(checkpoint_load_path):
        agent.load(checkpoint_load_path)
        print(f"✓ 지정된 체크포인트 로드 완료: {checkpoint_load_path}", flush=True)
    elif os.path.exists("models/champion_survivor.pth"):
        agent.load("models/champion_survivor.pth")
        print("✓ 기존 챔피언 서바이버 지능(models/champion_survivor.pth) 로드 완료!", flush=True)
    elif os.path.exists(model_save_path):
        agent.load(model_save_path)
        print(f"✓ 기존 체크포인트 로드 완료: {model_save_path}", flush=True)

    viewer = None
    if not headless:
        viewer = SurvivorViewer()

    best_reward = -float("inf")
    best_survival_time = 0.0
    speed_multiplier = 1
    is_paused = False
    is_human = False
    step_count = 0

    try:
        for ep in range(1, episodes + 1):
            state = env.reset()
            ep_reward = 0.0
            done = False
            last_info = {"time_alive": 0.0, "kill_count": 0, "level": 1, "hp": 100.0}
            chosen_action = 0

            while not done:
                if not headless:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            print("\n사용자가 훈련을 중단했습니다.")
                            agent.save("models/checkpoint_survivor_latest.pth")
                            return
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
                            elif event.key == pygame.K_s:
                                agent.save("models/champion_survivor.pth")
                                agent.save(model_save_path)
                                print("💾 챔피언 서바이버 모델 수동 저장 완료! (champion_survivor.pth)")
                            elif event.key == pygame.K_r:
                                done = True

                    if is_paused:
                        viewer.draw_frame(
                            env=env,
                            agent=agent,
                            selected_action=chosen_action,
                            epoch=ep,
                            ep_reward=ep_reward,
                            best_reward=best_reward,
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
                    log_prob, val = 0.0, 0.0
                else:
                    chosen_action, log_prob, val = agent.select_action(state, deterministic=False)

                next_state, reward, done, info = env.step(chosen_action)

                # Store Transition
                if not is_human:
                    agent.memory.push(state, chosen_action, log_prob, reward, done, val)

                state = next_state
                ep_reward += reward
                last_info = info

                # Online incremental training every 128 steps during long endless survival
                if not is_human and len(agent.memory.states) >= 128:
                    agent.train()
                    agent.memory.clear()

                step_count += 1
                if not headless and viewer:
                    if speed_multiplier == 1 or (step_count % speed_multiplier == 0):
                        viewer.draw_frame(
                            env=env,
                            agent=agent,
                            selected_action=chosen_action,
                            epoch=ep,
                            ep_reward=ep_reward,
                            best_reward=best_reward,
                            speed_mult=speed_multiplier,
                            is_human=is_human,
                            is_paused=False,
                        )

            # End of Episode: Train remaining steps
            if not is_human and len(agent.memory.states) >= 32:
                agent.train()
                agent.memory.clear()

            t_alive = last_info["time_alive"]
            new_record = False
            if t_alive > best_survival_time or ep_reward > best_reward:
                if t_alive > best_survival_time:
                    best_survival_time = t_alive
                if ep_reward > best_reward:
                    best_reward = ep_reward
                agent.save(model_save_path)
                agent.save("models/champion_survivor.pth")
                new_record = True

            mins = int(t_alive // 60)
            secs = t_alive % 60
            b_mins = int(best_survival_time // 60)
            b_secs = best_survival_time % 60

            save_msg = " 👑 [★ 챔피언 신기록 저장!]" if new_record else ""
            print(
                f"에포크 {ep:3d}/{episodes} | 💀 사망 (버틴 시간: {mins:02d}:{secs:04.1f} / 최장: {b_mins:02d}:{b_secs:04.1f}) | "
                f"처치: {last_info['kill_count']:3d}마리 | 레벨: Lv.{last_info['level']:2d} | "
                f"보상: {ep_reward:+6.1f}{save_msg}",
                flush=True,
            )

    finally:
        if viewer:
            viewer.close()

    # Final Save
    final_path = model_save_path.replace(".pth", "_final.pth")
    agent.save(final_path)
    print(f"\n✓ 훈련 완료! 최고 챔피언 서바이버 모델({model_save_path})이 안전하게 저장되었습니다.\n", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Survivor-PPO 360° Training Pipeline")
    parser.add_argument(
        "-n",
        "--epochs",
        "--episodes",
        "--updates",
        dest="epochs",
        type=int,
        default=300,
        help="Total training epochs/episodes count (e.g. -n 500, --episodes 100, --epochs 300)",
    )
    parser.add_argument("--lr", type=float, default=0.0003, help="Learning rate (default: 0.0003)")
    parser.add_argument("--load", type=str, default=None, help="Base model checkpoint path to resume training")
    parser.add_argument("--save", type=str, default="models/best_survivor.pth", help="Model checkpoint save path")
    parser.add_argument("--headless", action="store_true", help="Launch ultra-speed headless training (no GUI)")

    args = parser.parse_args()
    run_survivor_training(
        episodes=args.epochs,
        lr=args.lr,
        model_save_path=args.save,
        checkpoint_load_path=args.load,
        headless=args.headless,
    )
