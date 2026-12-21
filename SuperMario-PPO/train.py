"""
PPO Training Pipeline for Super Mario Bros (Nature CNN + 8-Frame Stack)
Supports Multi-Stage Transfer Learning & Fine-Tuning (World 1-1, 1-2 Underground, 1-3 Sky Bridges, 1-4 Bowser Castle, 'all').
The game engine and rewards are shared with SuperMario-MultiPPO (env/mario_env.py is kept identical).
"""

import os
import sys
import time
import argparse
import pygame

from config import load_config, override, snapshot_path
from env.mario_env import MarioEnvironment
from models.ppo_agent import MarioPPOAgent
from gui.keys import is_held, match_key
from gui.screen_viewer import MarioScreenViewer


def run_mario_training(
    stage: str | None = None,
    episodes: int | None = None,
    lr: float | None = None,
    model_save_path: str | None = None,
    checkpoint_load_path: str | None = None,
    headless: bool | None = None,
    frame_skip: int | None = None,
    use_nes: bool | None = None,
    config_path: str | None = None,
    snapshot_every: int | None = None,
    snapshot_dir: str | None = None,
):
    """Train with config.yaml values; any argument that is not None overrides the file."""
    config = load_config(config_path)
    train_cfg = override(
        config['train'], stage=stage, epochs=episodes, save=model_save_path, headless=headless,
        frame_skip=frame_skip, nes=use_nes, snapshot_every=snapshot_every,
        snapshot_dir=snapshot_dir,
    )
    ppo_cfg = override(config['ppo'], lr=lr)
    stage = train_cfg['stage']
    episodes = train_cfg['epochs']
    lr = ppo_cfg['lr']
    model_save_path = train_cfg['save']
    headless = train_cfg['headless']
    frame_skip = train_cfg['frame_skip']
    use_nes = train_cfg['nes']

    print("=" * 70)
    mode_tag = "파인튜닝(Fine-Tuning)" if checkpoint_load_path else "신규/전이 훈련"
    game_tag = "실제 NES 게임" if use_nes else "자체 엔진"
    print(f"🍄  SuperMario-PPO: [{stage}] 스테이지 {mode_tag} 시작 ({game_tag})")
    print(f"• 목표 에포크: {episodes} | 학습률(LR): {lr} | 시각 입력: (8 x 84 x 84) | FrameSkip: {frame_skip}")
    print("=" * 70, flush=True)

    from env.actions import ACTIONS_NAMES
    if use_nes:
        from env.nes_mario_env import NesMarioEnvironment
        env = NesMarioEnvironment(
            stage=stage, frame_skip=frame_skip, reward=config['nes_reward'],
            auto_release_jump=config['train']['nes_auto_release_jump'])
    else:
        env = MarioEnvironment(stage=stage, frame_skip=frame_skip)
    agent = MarioPPOAgent(
        in_channels=8,
        num_actions=len(ACTIONS_NAMES),
        lr=lr,
        gamma=ppo_cfg['gamma'],
        gae_lambda=ppo_cfg['gae_lambda'],
        clip_epsilon=ppo_cfg['clip_epsilon'],
        epochs_per_update=ppo_cfg['epochs_per_update'],
        batch_size=ppo_cfg['batch_size'],
        reward_scale=ppo_cfg['reward_scale'],
        value_coef=ppo_cfg['value_coef'],
        entropy_coef=ppo_cfg['entropy_coef'],
        max_grad_norm=ppo_cfg['max_grad_norm'],
    )

    # Checkpoint Loading (only when explicitly requested via --load)
    if checkpoint_load_path and os.path.exists(checkpoint_load_path):
        if not agent.load(checkpoint_load_path):
            raise SystemExit(f"❌ 체크포인트 로드 실패: {checkpoint_load_path} (6 행동으로 학습된 옛 모델은 8 행동 환경에서 쓸 수 없습니다. 새로 학습하세요.)")
        print(f"✓ 지정된 파인튜닝 체크포인트 로드 완료: {checkpoint_load_path}", flush=True)
    elif stage != "1-1" and os.path.exists("models/champion_mario.pth"):
        if agent.load("models/champion_mario.pth"):
            print(f"✓ 1-1 챔피언 마리오 지능(models/champion_mario.pth) 자동 계승 완료! (전이 학습)", flush=True)
        else:
            print(f"⚠️ models/champion_mario.pth 를 이어받지 못해 처음부터 학습합니다. (6 행동으로 학습된 옛 모델은 8 행동 환경에서 쓸 수 없습니다. 새로 학습하세요.)", flush=True)

    viewer = None
    if not headless:
        viewer = MarioScreenViewer()

    best_reward = -float("inf")
    best_distance = 0.0
    speed_multiplier = 1
    is_paused = False
    is_human = False
    step_count = 0
    current_stage_idx = 0
    stages_seq = ["1-1", "1-2", "1-3", "1-4"]

    try:
        initial_snapshot = snapshot_path(train_cfg, 0)
        if initial_snapshot is not None:
            agent.save(str(initial_snapshot))
            print(f"📸 학습 전 모델 저장: {initial_snapshot}", flush=True)

        for ep in range(1, episodes + 1):
            if stage == "all":
                cur_s = stages_seq[current_stage_idx]
                env.set_stage(cur_s)
            state = env.reset()
            ep_reward = 0.0
            done = False
            last_info = {"x_pos": 40.0, "progress": 0.0, "score": 0, "time": 400}
            chosen_action = 0

            while not done:
                if not headless:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            print("\n사용자가 훈련을 중단했습니다.")
                            return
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
                            elif match_key(event, pygame.K_s, pygame.KSCAN_S):
                                agent.save("models/champion_mario.pth")
                                print("💾 챔피언 마리오 모델 수동 저장 완료!")
                            elif match_key(event, pygame.K_r, pygame.KSCAN_R):
                                done = True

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
                    elif is_left and is_jump:
                        chosen_action = 7
                    elif is_left:
                        chosen_action = 6
                    elif is_jump:
                        chosen_action = 5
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

                step_count += 1
                if not headless and viewer:
                    if speed_multiplier == 1 or (step_count % speed_multiplier == 0):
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
                            best_reward=best_reward,
                            speed_mult=speed_multiplier,
                            is_human=is_human,
                            is_paused=False,
                        )

            # Train PPO Network when sufficient diverse rollout steps have accumulated
            if not is_human and len(agent.memory.states) >= train_cfg['min_rollout_steps']:
                loss = agent.train()

            # Track Champion Model (ONLY overwritten when a TRUE ALL-TIME RECORD is broken!)
            is_new_record = False
            if ep_reward > best_reward:
                best_reward = ep_reward
                agent.save(model_save_path)
                agent.save("models/champion_mario.pth")
                is_new_record = True

            x_pos = last_info.get("x_pos", 0.0)
            if x_pos > best_distance:
                best_distance = x_pos
                # If it reached a new distance with solid positive reward, save as champion
                if ep_reward >= best_reward * 0.8:
                    agent.save(model_save_path)
                    agent.save("models/champion_mario.pth")
                    is_new_record = True

            # Periodic Auto-Save Every 5 Epochs (Saves to checkpoint_latest, NEVER overwrites champion!)
            episode_snapshot = snapshot_path(train_cfg, ep)
            if episode_snapshot is not None:
                agent.save(str(episode_snapshot))
                print(f"📸 {ep}판 모델 저장: {episode_snapshot}", flush=True)

            is_periodic_save = False
            if ep % 5 == 0:
                agent.save("models/checkpoint_latest.pth")
                is_periodic_save = True

            # Sequential Multi-Stage Progression
            if stage == "all" and last_info.get("flag"):
                print(f"🎉 [{stages_seq[current_stage_idx]}] 스테이지 완벽 클리어! 다음 스테이지로 진출합니다!")
                current_stage_idx = (current_stage_idx + 1) % len(stages_seq)

            status = "🏁 골인" if last_info.get("flag") else ("💀 사망" if last_info.get("dead") else "정체/타임아웃")
            if is_new_record:
                save_tag = f" 👑 [★ 챔피언 신기록 저장! -> champion_mario.pth]"
            elif is_periodic_save:
                save_tag = f" 💾 [정기 백업 -> checkpoint_latest.pth]"
            else:
                save_tag = ""

            print(
                f"에포크 {ep:3d}/{episodes} | 보상: {ep_reward:+6.1f} (최고: {best_reward:+6.1f}) | "
                f"X 위치: {x_pos:5.0f}px (최장: {best_distance:5.0f}px, {last_info['progress']:4.1f}%) | 상태: {status} | "
                f"Loss: {agent.last_loss:.4f}{save_tag}",
                flush=True,
            )

    except KeyboardInterrupt:
        print("\n⚠️ 사용자가 키보드(Ctrl+C)로 훈련을 중단했습니다.")
    finally:
        # Save latest state to checkpoint_latest.pth (Never corrupts champion_mario.pth)
        agent.save("models/checkpoint_latest.pth")
        print(f"\n💾 [안전 백업 완료] 현재까지의 훈련 진행 상태가 models/checkpoint_latest.pth 에 보존되었습니다.\n", flush=True)
        if viewer:
            viewer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SuperMario-PPO Training & Fine-Tuning")
    # Every option defaults to None: unset options keep the config.yaml value.
    parser.add_argument("--config", type=str, default=None, help="Settings file (default: config.yaml)")
    parser.add_argument("--stage", type=str, default=None, choices=["1-1", "1-2", "1-3", "1-4", "all"], help="World stage")
    parser.add_argument("--epochs", type=int, default=None, help="Total training epochs")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (use 0.00005 for fine-tuning)")
    parser.add_argument("--load", type=str, default=None, help="Base checkpoint path to fine-tune from")
    parser.add_argument("--save", type=str, default=None, help="Checkpoint save path")
    parser.add_argument("--headless", action="store_true", default=None, help="Headless ultra-speed mode")
    parser.add_argument("--frame-skip", type=int, default=None, help="Repeat each action for N NES frames (same as SuperMario-MultiPPO)")
    parser.add_argument("--nes", action="store_true", default=None, help="Train on the real NES game (gym-super-mario-bros) instead of the custom engine")
    parser.add_argument("--snapshot-every", type=int, default=None, help="Save a separate model every N games (0 = off)")
    parser.add_argument("--snapshot-dir", type=str, default=None, help="Folder for those models")

    args = parser.parse_args()
    run_mario_training(
        stage=args.stage,
        episodes=args.epochs,
        lr=args.lr,
        model_save_path=args.save,
        checkpoint_load_path=args.load,
        headless=args.headless,
        frame_skip=args.frame_skip,
        use_nes=args.nes,
        config_path=args.config,
        snapshot_every=args.snapshot_every,
        snapshot_dir=args.snapshot_dir,
    )
