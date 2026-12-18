"""
60 FPS Super Mario Bros Playback & Demonstration.
- Default Mode: Single-screen full high-res Retro Viewport with 8-Frame Vision HUD & Action Probabilities.
- Multi Mode (--multi): 8-Screen simultaneous split-grid demonstration.
- Human Mode (--human): Manual keyboard joypad controls.
"""

import os
import sys
import time
import argparse
import pygame
import numpy as np

from env.mario_env import MarioEnvironment
from env.vec_mario_env import VectorizedMarioEnv
from models.ppo_agent import MultiMarioPPOAgent
from gui.screen_viewer import MarioScreenViewer
from gui.multi_screen_viewer import MultiMarioViewer, match_key


def run_single_playback(
    stage: str = "1-1",
    model_path: str = "models/champion_multi_mario.pth",
    human_mode: bool = False,
):
    print("=" * 75)
    print(f"🍄  SuperMario-MultiPPO: [{stage}] 60 FPS 단일 챔피언 마리오 자율 플레이 시연")
    print("=" * 75, flush=True)

    env = MarioEnvironment(stage=stage)
    agent = MultiMarioPPOAgent(in_channels=8, num_actions=8, num_envs=1)

    if not os.path.exists(model_path) and os.path.exists("models/best_multi_mario.pth"):
        model_path = "models/best_multi_mario.pth"
    elif not os.path.exists(model_path) and os.path.exists("../SuperMario-PPO/models/champion_mario.pth"):
        model_path = "../SuperMario-PPO/models/champion_mario.pth"

    if os.path.exists(model_path):
        agent.load(model_path)
        print(f"✓ 8-병렬 학습으로 탄생한 챔피언 모델 로드: {model_path} (결정론적 모드)", flush=True)
    else:
        print(f"⚠️ 모델 파일({model_path})이 없습니다. 초기 상태로 시작합니다.", flush=True)

    viewer = MarioScreenViewer()
    speed_multiplier = 1
    is_paused = False
    is_human = human_mode
    is_deterministic = False
    ep = 1
    best_x = 0.0
    running = True

    try:
        while running:
            state = env.reset()
            ep_reward = 0.0
            done = False
            last_info = {"x_pos": 40.0, "progress": 0.0, "score": 0, "time": 400}
            chosen_action = 0

            while not done and running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                        break
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        viewer.handle_mouse_click(event.pos)
                    elif event.type == pygame.KEYDOWN:
                        if match_key(event, pygame.K_SPACE, pygame.KSCAN_SPACE):
                            is_paused = not is_paused
                        elif match_key(event, pygame.K_1, pygame.KSCAN_1):
                            speed_multiplier = 1
                        elif match_key(event, pygame.K_2, pygame.KSCAN_2):
                            speed_multiplier = 5
                        elif match_key(event, pygame.K_3, pygame.KSCAN_3):
                            speed_multiplier = 20
                        elif match_key(event, pygame.K_c, pygame.KSCAN_C):
                            viewer.toggle_recording()
                        elif match_key(event, pygame.K_h, pygame.KSCAN_H):
                            is_human = not is_human
                            mode_name = "인간 수동 조이패드" if is_human else "8-병렬 PPO 챔피언 AI"
                            print(f"🎮 모드 전환: {mode_name}", flush=True)
                        elif match_key(event, pygame.K_d, pygame.KSCAN_D):
                            is_deterministic = not is_deterministic
                            mode_str = "결정론적 1등 (Argmax)" if is_deterministic else "자연스러운 확률 탐색 (Sampling)"
                            print(f"🎯 AI 추론 모드 전환: {mode_str}", flush=True)
                        elif match_key(event, pygame.K_r, pygame.KSCAN_R):
                            done = True

                if not running:
                    break

                if is_paused:
                    viewer.draw_frame(
                        rgb_screen=env.current_rgb_frame,
                        stacked_state=state,
                        agent=agent,
                        selected_action=chosen_action,
                        x_pos=last_info["x_pos"],
                        progress=last_info["progress"],
                        score=last_info["score"],
                        time_left=last_info["time"],
                        epoch=ep,
                        ep_reward=ep_reward,
                        best_reward=best_x,
                        speed_mult=speed_multiplier,
                        is_human=is_human,
                        is_paused=True,
                    )
                    time.sleep(0.05)
                    continue

                # Action Selection
                if is_human:
                    keys = pygame.key.get_pressed()
                    is_right = keys[pygame.K_RIGHT]
                    is_left = keys[pygame.K_LEFT]
                    is_jump = keys[pygame.K_z] or keys[pygame.K_UP] or keys[pygame.K_SPACE]
                    is_dash = keys[pygame.K_x]

                    if is_right and is_jump and is_dash:
                        chosen_action = 4
                    elif is_right and is_jump:
                        chosen_action = 2
                    elif is_right and is_dash:
                        chosen_action = 3
                    elif is_right:
                        chosen_action = 1
                    elif is_left and is_jump:
                        chosen_action = 7
                    elif is_left:
                        chosen_action = 6
                    elif is_jump:
                        chosen_action = 5
                    else:
                        chosen_action = 0
                else:
                    actions, _, _ = agent.select_actions(np.array([state]), deterministic=is_deterministic)
                    chosen_action = actions[0]

                next_state, reward, done, info = env.step(chosen_action)
                ep_reward += reward
                last_info = info
                state = next_state

                viewer.draw_frame(
                    rgb_screen=env.current_rgb_frame,
                    stacked_state=state,
                    agent=agent,
                    selected_action=chosen_action,
                    x_pos=last_info["x_pos"],
                    progress=last_info["progress"],
                    score=last_info["score"],
                    time_left=last_info["time"],
                    epoch=ep,
                    ep_reward=ep_reward,
                    best_reward=best_x,
                    speed_mult=speed_multiplier,
                    is_human=is_human,
                    is_paused=False,
                )

            x_pos = last_info["x_pos"]
            if x_pos > best_x:
                best_x = x_pos

            status_str = "🏁 골인 성공!" if last_info.get("flag") else ("💀 사망" if last_info.get("dead") else "타임아웃")
            print(
                f"[에피소드 {ep:3d}] [{stage}] X: {x_pos:5.0f}px ({last_info['progress']:4.1f}%) | "
                f"보상: {ep_reward:+6.1f} | {status_str}",
                flush=True,
            )
            ep += 1
            time.sleep(0.5)

    finally:
        viewer.close()


def run_multi_playback(
    num_envs: int = 8,
    stage: str = "1-1",
    model_path: str = "models/champion_multi_mario.pth",
):
    print("=" * 75)
    print(f"🍄  SuperMario-MultiPPO: [{num_envs}개 동시 분할 화면] [{stage}] 60 FPS 자율 플레이 시연")
    print("=" * 75, flush=True)

    vec_env = VectorizedMarioEnv(num_envs=num_envs, stage=stage)
    agent = MultiMarioPPOAgent(in_channels=8, num_actions=8, num_envs=num_envs)

    if not os.path.exists(model_path) and os.path.exists("models/best_multi_mario.pth"):
        model_path = "models/best_multi_mario.pth"
    elif not os.path.exists(model_path) and os.path.exists("../SuperMario-PPO/models/champion_mario.pth"):
        model_path = "../SuperMario-PPO/models/champion_mario.pth"

    if os.path.exists(model_path):
        agent.load(model_path)
        print(f"✓ 챔피언 모델 로드 성공: {model_path} (확률 선택 모드, D 키로 결정론적 전환)", flush=True)
    else:
        print(f"⚠️ 모델 파일({model_path})이 없습니다. 초기 상태로 시작합니다.", flush=True)

    viewer = MultiMarioViewer()
    speed_multiplier = 1
    is_paused = False
    # Sample like training and evaluation do. Argmax showed behaviour the evaluation never does:
    # v18 kept walking into the 1-1 / 1-3 pipes (walk-right 0.27-0.47 beat every single jump
    # action, though jumps together had 0.26-0.31) until the stuck timeout.
    is_deterministic = False
    best_distance = 0.0
    running = True

    states = vec_env.reset()

    try:
        while running:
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
                    elif event.key == pygame.K_r:
                        states = vec_env.reset()
                    elif event.key == pygame.K_d:
                        is_deterministic = not is_deterministic
                        mode_str = "결정론적 1등 (Argmax)" if is_deterministic else "확률 선택 (Sampling)"
                        print(f"🎯 AI 추론 모드 전환: {mode_str}", flush=True)

            if not running:
                break

            if is_paused:
                viewer.draw_frame(
                    rgb_frames=vec_env.get_rgb_frames(),
                    actions=[0] * num_envs,
                    infos=vec_env.last_infos,
                    ep_rewards=vec_env.ep_rewards,
                    global_episodes=vec_env.episodes_completed,
                    best_distance=best_distance,
                    mean_reward=float(np.mean(vec_env.ep_rewards)),
                    last_loss=agent.last_loss,
                    device_name=agent.device.type,
                    speed_mult=speed_multiplier,
                    is_paused=True,
                )
                time.sleep(0.05)
                continue

            actions, _, _ = agent.select_actions(states, deterministic=is_deterministic)
            next_states, rewards, dones, infos = vec_env.step(actions)
            states = next_states

            for info in infos:
                cur_x = info.get("x_pos", 0.0)
                if cur_x > best_distance:
                    best_distance = cur_x

            viewer.draw_frame(
                rgb_frames=vec_env.get_rgb_frames(),
                actions=actions,
                infos=infos,
                ep_rewards=vec_env.ep_rewards,
                global_episodes=vec_env.episodes_completed,
                best_distance=best_distance,
                mean_reward=float(np.mean(vec_env.ep_rewards)),
                last_loss=agent.last_loss,
                device_name=agent.device.type,
                speed_mult=speed_multiplier,
                is_paused=False,
            )

    finally:
        viewer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SuperMario-MultiPPO Playback")
    parser.add_argument("--stage", type=str, default="all", choices=["1-1", "1-2", "1-3", "1-4", "all"], help="World stage")
    parser.add_argument("--model", type=str, default="models/champion_multi_mario.pth", help="Model checkpoint path")
    parser.add_argument("--load", type=str, default=None, help="Model checkpoint path (alias for --model)")
    parser.add_argument("--multi", action="store_true", help="Launch 8-screen split-grid playback mode")
    parser.add_argument("--num_envs", type=int, default=8, help="Number of parallel environments for multi mode")
    parser.add_argument("--frame-skip", type=int, default=4, help="Frame skip matching trained model (default: 4)")
    parser.add_argument("--human", action="store_true", help="Manual keyboard joypad mode")

    args = parser.parse_args()
    model_to_load = args.load if args.load is not None else args.model

    if args.multi:
        run_multi_playback(
            num_envs=args.num_envs,
            stage=args.stage,
            model_path=model_to_load,
        )
    else:
        run_single_playback(
            stage=args.stage,
            model_path=model_to_load,
            human_mode=args.human,
        )
