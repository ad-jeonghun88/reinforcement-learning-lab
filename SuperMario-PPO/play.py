"""
60 FPS Autonomous Super Mario Bros Playback & Multi-Stage Demonstration.
Supports World 1-1, 1-2 (Underground), 1-4 (Bowser Castle), and Keyboard Joypad Mode.
"""

import os
import sys
import time
import argparse
import pygame

from config import load_config, override
from env.mario_env import MarioEnvironment
from models.ppo_agent import MarioPPOAgent
from gui.keys import is_held, match_key
from gui.screen_viewer import MarioScreenViewer


def run_playback(
    stage: str | None = None,
    model_path: str = "models/champion_mario.pth",
    human_mode: bool = False,
    frame_skip: int | None = None,
    use_nes: bool | None = None,
    config_path: str | None = None,
):
    """Play with config.yaml values; stage / frame_skip / use_nes override the file when set."""
    config = load_config(config_path)
    train_cfg = override(config['train'], stage=stage, frame_skip=frame_skip, nes=use_nes)
    stage, frame_skip, use_nes = train_cfg['stage'], train_cfg['frame_skip'], train_cfg['nes']
    print("=" * 70)
    print(f"🍄  SuperMario-PPO: [{stage}] 60 FPS 마리오 자율 플레이 시연 시작")
    print("=" * 70, flush=True)

    from env.actions import ACTIONS_NAMES
    if use_nes:
        from env.nes_mario_env import NesMarioEnvironment
        env = NesMarioEnvironment(
            stage=stage, frame_skip=frame_skip, reward=config['nes_reward'],
            auto_release_jump=config['train']['nes_auto_release_jump'])
    else:
        env = MarioEnvironment(stage=stage, frame_skip=frame_skip)
    agent = MarioPPOAgent(in_channels=8, num_actions=len(ACTIONS_NAMES))

    if not os.path.exists(model_path) and os.path.exists("models/best_mario.pth"):
        model_path = "models/best_mario.pth"

    if os.path.exists(model_path):
        if not agent.load(model_path):
            # 옛 6 행동 모델이면 무작위 가중치로 "로드 성공"처럼 보이지 않게 멈춘다.
            raise SystemExit(f"❌ 모델 로드 실패: {model_path} (6 행동으로 학습된 옛 모델은 8 행동 환경에서 쓸 수 없습니다. 새로 학습하세요.)")
        print(f"✓ 학습된 챔피언 마리오 모델 로드 성공: {model_path} (결정론적 모드)", flush=True)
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
                    elif event.type == pygame.KEYDOWN:
                        if match_key(event, pygame.K_SPACE, pygame.KSCAN_SPACE):
                            is_paused = not is_paused
                        elif match_key(event, pygame.K_1, pygame.KSCAN_1):
                            speed_multiplier = 1
                        elif match_key(event, pygame.K_2, pygame.KSCAN_2):
                            speed_multiplier = 5
                        elif match_key(event, pygame.K_3, pygame.KSCAN_3):
                            speed_multiplier = 20
                        elif match_key(event, pygame.K_h, pygame.KSCAN_H):
                            is_human = not is_human
                            mode_name = "인간 수동 조이패드" if is_human else "AI CNN PPO 자율 플레이"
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
                    is_right = is_held(keys, pygame.K_RIGHT, pygame.KSCAN_RIGHT)
                    is_left = is_held(keys, pygame.K_LEFT, pygame.KSCAN_LEFT)
                    is_jump = (
                        is_held(keys, pygame.K_z, pygame.KSCAN_Z)
                        or is_held(keys, pygame.K_UP, pygame.KSCAN_UP)
                        or is_held(keys, pygame.K_SPACE, pygame.KSCAN_SPACE))
                    is_dash = is_held(keys, pygame.K_x, pygame.KSCAN_X)

                    if is_right and is_jump and is_dash:
                        chosen_action = 4
                    elif is_right and is_jump:
                        chosen_action = 2
                    elif is_right and is_dash:
                        chosen_action = 3
                    elif is_right:
                        chosen_action = 1
                    elif is_jump:
                        chosen_action = 5
                    else:
                        chosen_action = 0
                else:
                    chosen_action, _, _ = agent.select_action(state, deterministic=is_deterministic)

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

            status_str = "🏁 골인/클리어 성공!" if last_info.get("flag") else ("💀 사망" if last_info.get("dead") else "타임아웃")
            print(
                f"[에피소드 {ep:3d}] [{stage}] 마리오 X: {x_pos:5.0f}px (진행도: {last_info['progress']:4.1f}%) | "
                f"보상: {ep_reward:+6.1f} | 상태: {status_str}",
                flush=True,
            )
            ep += 1
            time.sleep(0.5)

    finally:
        viewer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SuperMario-PPO Playback")
    # stage / frame-skip / nes default to None: unset options keep the config.yaml value.
    parser.add_argument("--config", type=str, default=None, help="Settings file (default: config.yaml)")
    parser.add_argument("--stage", type=str, default=None, choices=["1-1", "1-2", "1-3", "1-4"], help="Stage name")
    parser.add_argument("--model", type=str, default="models/champion_mario.pth", help="Model checkpoint path")
    parser.add_argument("--load", type=str, default=None, help="Model checkpoint path (alias for --model)")
    parser.add_argument("--human", action="store_true", help="Manual keyboard joypad mode")
    parser.add_argument("--frame-skip", type=int, default=None, help="Frame skip matching the trained model")
    parser.add_argument("--nes", action="store_true", default=None, help="Play the real NES game (gym-super-mario-bros) instead of the custom engine")

    args = parser.parse_args()
    model_to_load = args.load if args.load is not None else args.model
    run_playback(
        stage=args.stage,
        model_path=model_to_load,
        human_mode=args.human,
        frame_skip=args.frame_skip,
        use_nes=args.nes,
        config_path=args.config,
    )
