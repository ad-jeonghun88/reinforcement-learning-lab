"""
8-Parallel Vectorized Multi-Stage PPO Training Pipeline for Super Mario Bros.
Trains 1 shared Nature CNN weight model simultaneously across 8 parallel Mario environments
(World 1-1 Overworld, 1-2 Underground, 1-3 Sky Bridges, 1-4 Bowser Castle).
Supports periodic 4-stage deterministic evaluation, milestone snapshot saving,
cosine LR & entropy annealing, built-in MP4 recording, and Korean IME hotkeys.
"""

import argparse
import collections
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pygame

from env.mario_env import MarioEnvironment
from env.vec_mario_env import ALL_STAGES, VectorizedMarioEnv
from gui.multi_screen_viewer import MultiMarioViewer, match_key
from models.ppo_agent import MultiMarioPPOAgent


def evaluate_mario_stages(
    agent: MultiMarioPPOAgent,
    stages: List[str],
    max_steps: int = 600,
    deterministic: bool = True,
    frame_skip: int = 4,
) -> Dict[str, Any]:
    """Runs evaluation across all target stages and returns composite generalization metrics."""
    results = []
    cleared = 0
    total_prog = 0.0
    total_rew = 0.0

    for st in stages:
        env = MarioEnvironment(stage=st, frame_skip=frame_skip)
        state = env.reset()
        ep_reward = 0.0
        info = {"x_pos": 40.0, "progress": 0.0, "flag": False}
        steps = 0

        for step in range(max_steps):
            actions, _, _ = agent.select_actions(state[None, ...], deterministic=deterministic)
            state, r, done, info = env.step(int(actions[0]))
            ep_reward += r
            steps = step + 1
            if done:
                break

        is_clear = bool(info.get("flag", False))
        prog = float(info.get("progress", 0.0))
        if is_clear:
            cleared += 1
        total_prog += prog
        total_rew += ep_reward
        results.append(
            {
                "stage": st,
                "cleared": is_clear,
                "x_pos": float(info.get("x_pos", 0.0)),
                "progress": prog,
                "steps": steps,
                "reward": ep_reward,
            }
        )

    n = max(1, len(stages))
    mean_prog = total_prog / n
    mean_rew = total_rew / n
    score_tuple = (cleared, round(mean_prog, 2), round(mean_rew, 1))
    return {
        "results": results,
        "cleared": cleared,
        "total": len(stages),
        "mean_progress": mean_prog,
        "mean_reward": mean_rew,
        "score_tuple": score_tuple,
    }


def print_eval_table(update: int, eval_data: Dict[str, Any], label: str = "EVAL"):
    print("-" * 78, flush=True)
    print(
        f"📊 [{label} | Upd {update:4d}] Stages Cleared: {eval_data['cleared']}/{eval_data['total']} "
        f"| Mean Progress: {eval_data['mean_progress']:5.1f}% | Mean Reward: {eval_data['mean_reward']:+7.1f}",
        flush=True,
    )
    for r in eval_data["results"]:
        icon = "🚩" if r["cleared"] else "❌"
        print(
            f"   {icon} World {r['stage']:4s} | prog={r['progress']:5.1f}% | x={r['x_pos']:6.1f}px "
            f"| steps={r['steps']:4d} | reward={r['reward']:+7.1f}",
            flush=True,
        )
    print("-" * 78, flush=True)


def run_multi_mario_training(
    num_envs: int = 8,
    stage: str = "all",
    total_updates: int = 300,
    rollout_steps: int = 128,
    lr: float = 0.00025,
    model_save_path: str = "models/best_multi_mario.pth",
    checkpoint_load_path: Optional[str] = None,
    headless: bool = False,
    eval_every: int = 20,
    snapshot_every: int = 0,
    snapshot_dir: str = "models/snapshots_mario",
    speed_mult_init: int = 1,
    auto_record: bool = False,
    frame_skip: int = 4,
) -> Dict[str, Any]:
    eval_stages = list(ALL_STAGES) if stage == "all" else [stage]

    print("=" * 78)
    print(f"🍄  SuperMario-MultiPPO: [{num_envs}개 동시 병렬 화면] [{stage}] 멀티스테이지 PPO 훈련")
    print(f"• 스테이지: {', '.join(eval_stages)} | FrameSkip: {frame_skip} (8-Stack = {8 * frame_skip}프레임/{8 * frame_skip / 60:.2f}초) | 업데이트: {total_updates}회")
    print(f"• 롤아웃: {rollout_steps}×{num_envs}={rollout_steps * num_envs}스텝 | LR: {lr} -> 3e-5 (Cosine) | Entropy: 0.070 -> 0.012 | RScale: 0.1")
    if snapshot_every > 0:
        print(f"• 녹화용 스냅샷 저장: 매 {snapshot_every} 업데이트 -> {snapshot_dir}/")
    print("=" * 78, flush=True)

    vec_env = VectorizedMarioEnv(num_envs=num_envs, stage=stage, frame_skip=frame_skip)
    agent = MultiMarioPPOAgent(
        in_channels=8,
        num_actions=8,
        num_envs=num_envs,
        lr=lr,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.20,
        c_ent=0.070,
        epochs_per_update=4,
        batch_size=128,
        reward_scale=0.1,
    )

    if checkpoint_load_path and os.path.exists(checkpoint_load_path):
        agent.load(checkpoint_load_path)
        for pg in agent.optimizer.param_groups:
            pg["lr"] = lr
        print(f"✓ 지정된 체크포인트 로드 완료: {checkpoint_load_path} (LR={lr})", flush=True)

    if snapshot_every > 0:
        init_snap = os.path.join(snapshot_dir, "upd_0000.pth")
        agent.save(init_snap)
        print(f"📸 초기 스냅샷 저장: {init_snap}", flush=True)

    best_eval = evaluate_mario_stages(agent, eval_stages, frame_skip=frame_skip)
    print_eval_table(0, best_eval, label="BASELINE")
    best_score_tuple = best_eval["score_tuple"]

    viewer = None
    if not headless:
        viewer = MultiMarioViewer()
        if auto_record:
            viewer.start_recording()

    best_distance_all_time = max((r["x_pos"] for r in best_eval["results"]), default=0.0)
    recent_completed_rewards = collections.deque(maxlen=40)
    speed_multiplier = speed_mult_init
    is_paused = False
    step_count = 0

    states = vec_env.reset()

    try:
        for update in range(1, total_updates + 1):
            agent.buffer.clear()
            stage_clear_str = f"{best_eval['cleared']}/{best_eval['total']} ({best_eval['mean_progress']:.0f}%)"
            upd_str = f"Upd {update}/{total_updates}"

            for _ in range(rollout_steps):
                if not headless and viewer:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            print("\n사용자가 훈련을 중단했습니다.")
                            agent.save("models/checkpoint_multi_latest.pth")
                            print("💾 [안전 백업 완료] models/checkpoint_multi_latest.pth")
                            return best_eval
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
                            elif match_key(event, pygame.K_s, pygame.KSCAN_S):
                                agent.save("models/champion_multi_mario.pth")
                                agent.save(model_save_path)
                                print("💾 챔피언 멀티 마리오 모델 수동 저장 완료!", flush=True)
                            elif match_key(event, pygame.K_r, pygame.KSCAN_R):
                                states = vec_env.reset()

                    if is_paused:
                        viewer.draw_frame(
                            rgb_frames=vec_env.get_rgb_frames(),
                            actions=[0] * num_envs,
                            infos=vec_env.last_infos,
                            ep_rewards=vec_env.ep_rewards,
                            global_episodes=vec_env.episodes_completed,
                            best_distance=best_distance_all_time,
                            mean_reward=float(np.mean(recent_completed_rewards)) if len(recent_completed_rewards) > 0 else 0.0,
                            last_loss=agent.last_loss,
                            device_name=agent.device.type,
                            speed_mult=speed_multiplier,
                            is_paused=True,
                            update_text=upd_str,
                            stage_clear_text=stage_clear_str,
                        )
                        time.sleep(0.05)
                        continue

                actions, log_probs, values = agent.select_actions(states, deterministic=False)
                next_states, rewards, dones, infos = vec_env.step(actions)
                agent.buffer.push(states, actions, log_probs, rewards, dones, values)
                states = next_states

                for info in infos:
                    cur_x = info.get("x_pos", 0.0)
                    if cur_x > best_distance_all_time:
                        best_distance_all_time = cur_x
                    if "episode_reward" in info:
                        recent_completed_rewards.append(info["episode_reward"])

                step_count += 1
                if not headless and viewer:
                    if speed_multiplier == 1 or (step_count % speed_multiplier == 0):
                        viewer.draw_frame(
                            rgb_frames=vec_env.get_rgb_frames(),
                            actions=actions,
                            infos=infos,
                            ep_rewards=vec_env.ep_rewards,
                            global_episodes=vec_env.episodes_completed,
                            best_distance=best_distance_all_time,
                            mean_reward=float(np.mean(recent_completed_rewards)) if len(recent_completed_rewards) > 0 else 0.0,
                            last_loss=agent.last_loss,
                            device_name=agent.device.type,
                            speed_mult=speed_multiplier,
                            is_paused=False,
                            update_text=upd_str,
                            stage_clear_text=stage_clear_str,
                        )

            # End of Rollout: PPO Update + Cosine LR & Entropy Decay
            loss = agent.train(states)
            agent.update_lr_cosine(update, total_updates, lr_min=3e-5)
            agent.update_entropy_linear(update, total_updates, ent_end=0.012)

            if snapshot_every > 0 and update % snapshot_every == 0:
                snap_path = os.path.join(snapshot_dir, f"upd_{update:04d}.pth")
                agent.save(snap_path)
                print(f"📸 녹화용 스냅샷 저장: {snap_path}", flush=True)

            if update % 5 == 0 or update == total_updates:
                mean_completed_r = float(np.mean(recent_completed_rewards)) if len(recent_completed_rewards) > 0 else 0.0
                progress_pct = min(100.0, (best_distance_all_time / 2800.0) * 100.0)
                print(
                    f"업데이트 {update:3d}/{total_updates} | 완료 에피소드: {vec_env.episodes_completed:4d}회 | "
                    f"최근 평균 보상: {mean_completed_r:+7.1f} | 최고 거리: {best_distance_all_time:5.0f}px ({progress_pct:4.1f}%) | "
                    f"Loss: {loss:.4f} | Ent: {agent.c_ent:.3f}",
                    flush=True,
                )

            if (eval_every > 0 and update % eval_every == 0) or update == total_updates:
                cur_eval = evaluate_mario_stages(agent, eval_stages, frame_skip=frame_skip)
                print_eval_table(update, cur_eval, label="EVAL")
                if cur_eval["score_tuple"] > best_score_tuple:
                    best_score_tuple = cur_eval["score_tuple"]
                    best_eval = cur_eval
                    agent.save(model_save_path)
                    agent.save("models/champion_multi_mario.pth")
                    print(
                        f"👑 멀티스테이지 신기록! [Upd {update}] 클리어: {cur_eval['cleared']}/{cur_eval['total']} "
                        f"| 평균진행도: {cur_eval['mean_progress']:.1f}% -> 저장: {model_save_path}",
                        flush=True,
                    )

    finally:
        if viewer:
            viewer.close()

    final_path = model_save_path.replace(".pth", "_final.pth")
    agent.save(final_path)
    print(
        f"\n✓ 8-병렬 PPO 훈련 완료! 최고 모델: {model_save_path} "
        f"(클리어: {best_eval['cleared']}/{best_eval['total']}, 평균진행도: {best_eval['mean_progress']:.1f}%)\n",
        flush=True,
    )
    return best_eval


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SuperMario-MultiPPO Multi-Stage Training")
    parser.add_argument("--num_envs", type=int, default=8, help="Number of parallel environments (default: 8)")
    parser.add_argument("--stage", type=str, default="all", choices=["1-1", "1-2", "1-3", "1-4", "all"], help="World stage")
    parser.add_argument("--updates", type=int, default=300, help="Total PPO update iterations")
    parser.add_argument("--rollout", type=int, default=128, help="Rollout steps per update per env")
    parser.add_argument("--lr", type=float, default=0.00025, help="Initial learning rate")
    parser.add_argument("--load", type=str, default=None, help="Base checkpoint path")
    parser.add_argument("--save", type=str, default="models/best_multi_mario.pth", help="Checkpoint save path")
    parser.add_argument("--eval-every", type=int, default=20, help="Run multi-stage eval every N updates")
    parser.add_argument("--snapshot-every", type=int, default=25, help="Save milestone snapshot every N updates")
    parser.add_argument("--snapshot-dir", type=str, default="models/snapshots_mario", help="Snapshot directory")
    parser.add_argument("--speed", type=int, default=1, choices=[1, 5, 20], help="Initial GUI speed multiplier")
    parser.add_argument("--frame-skip", type=int, default=4, help="Repeat each action for N NES frames (default: 4)")
    parser.add_argument("--record", action="store_true", help="Auto-start MP4 recording on launch")
    parser.add_argument("--headless", action="store_true", help="Headless ultra-speed mode")

    args = parser.parse_args()
    run_multi_mario_training(
        num_envs=args.num_envs,
        stage=args.stage,
        total_updates=args.updates,
        rollout_steps=args.rollout,
        lr=args.lr,
        model_save_path=args.save,
        checkpoint_load_path=args.load,
        headless=args.headless,
        eval_every=args.eval_every,
        snapshot_every=args.snapshot_every,
        snapshot_dir=args.snapshot_dir,
        speed_mult_init=args.speed,
        auto_record=args.record,
        frame_skip=args.frame_skip,
    )
