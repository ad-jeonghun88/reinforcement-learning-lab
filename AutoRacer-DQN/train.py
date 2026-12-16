"""
Real-time PyTorch Deep Q-Network Training & Multi-Track Fine-Tuning Engine.
Supports multi-circuit rotation, reverse (CCW) tracks, procedural random circuits,
left-right mirror symmetry augmentation, periodic multi-track greedy evaluation,
and milestone snapshot saving for video recording.
"""

import argparse
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import pygame

from game.car import (
    Car,
    ACTION_STEER_LEFT,
    ACTION_STEER_RIGHT,
    ACTION_GAS,
    ACTION_BRAKE,
    ACTION_COAST,
)
from game.track import CORE_TRACK_NAMES, TRACK_NAMES, Track, get_track, rotate_track_start
from gui.renderer import GameRenderer, match_key
from models.dqn import DQNAgent


TrackSpec = Tuple[str, bool]  # (track_name, is_reversed)


def guided_lidar_action(state: List[float], noise: float = 0.08) -> int:
    """
    Lightweight lidar-gap exploratory heuristic used ONLY during off-policy training
    exploration/warmup to help DQN discover rewards past tight chicanes (e.g. Monaco).
    Evaluation and playback always use 100% pure neural Q-network inference.
    """
    left = 0.5 * state[1] + 0.5 * state[2]
    right = 0.5 * state[4] + 0.5 * state[5]
    front = state[3]
    speed_norm = state[7]
    ang1 = state[8]
    steer = 1.15 * (right - left) + 0.40 * ang1 + random.uniform(-noise, noise)
    if front < 0.35 and speed_norm > 0.36:
        return ACTION_BRAKE
    if steer < -0.04:
        return ACTION_STEER_LEFT
    if steer > 0.04:
        return ACTION_STEER_RIGHT
    return ACTION_GAS


def parse_track_specs(
    track_name: str = "grand_prix",
    tracks: Optional[List[str]] = None,
    include_reverse: bool = False,
) -> List[TrackSpec]:
    """Builds a deduplicated list of (track_name, is_reversed) specs."""
    raw_names: List[str] = []
    if tracks:
        for item in tracks:
            for token in item.split(","):
                tok = token.strip().lower().replace("-", "_")
                if not tok:
                    continue
                if tok == "all":
                    raw_names.extend(TRACK_NAMES)
                elif tok == "core":
                    raw_names.extend(CORE_TRACK_NAMES)
                else:
                    raw_names.append(tok)
    else:
        tok = track_name.strip().lower().replace("-", "_")
        if tok == "all":
            raw_names.extend(TRACK_NAMES)
        elif tok == "core":
            raw_names.extend(CORE_TRACK_NAMES)
        else:
            raw_names.append(tok)

    specs: List[TrackSpec] = []
    seen = set()
    for name in raw_names:
        is_rev = False
        base = name
        if base.endswith("_rev") or base.endswith(":rev"):
            base = base[:-4]
            is_rev = True

        pair = (base, is_rev)
        if pair not in seen:
            seen.add(pair)
            specs.append(pair)

        if include_reverse:
            rev_pair = (base, not is_rev)
            if rev_pair not in seen:
                seen.add(rev_pair)
                specs.append(rev_pair)

    return specs or [("grand_prix", False)]


def evaluate_agent_on_tracks(
    agent: DQNAgent,
    eval_specs: List[TrackSpec],
    target_laps: int = 2,
    max_steps: int = 2500,
    random_eval_seeds: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Runs deterministic greedy evaluation (epsilon=0) across all tracks in eval_specs
    plus optional fixed-seed procedural random tracks.
    """
    results = []
    cleared = 0
    total_laps = 0
    total_progress = 0.0
    total_reward = 0.0
    failed_specs: List[TrackSpec] = []

    all_jobs: List[Tuple[str, bool, Optional[int], bool]] = [
        (name, rev, None, True) for name, rev in eval_specs
    ]
    if random_eval_seeds:
        for idx, seed in enumerate(random_eval_seeds):
            all_jobs.append(("random", idx % 2 == 1, seed, False))

    for name, rev, seed, is_primary in all_jobs:
        track = get_track(name, reverse=rev, seed=seed)
        car = Car(track)
        state = car.reset()
        ep_reward = 0.0
        ev = "max_steps"

        for _ in range(max_steps):
            action = agent.select_action(state, explore=False)
            state, r, done, info = car.step(action)
            ep_reward += r
            ev = info["event"]
            if done or car.lap_count >= target_laps:
                break

        num_cp = max(1, len(track.checkpoints))
        progress = min(float(target_laps), car.total_checkpoints_passed / float(num_cp))
        is_cleared = car.lap_count >= target_laps

        tag = f"{name}#{seed}" if seed is not None else name
        if rev:
            tag += "_rev"

        results.append(
            {
                "tag": tag,
                "name": name,
                "reverse": rev,
                "seed": seed,
                "is_primary": is_primary,
                "laps": car.lap_count,
                "cps": car.total_checkpoints_passed,
                "total_cps": num_cp,
                "progress": progress,
                "reward": ep_reward,
                "event": ev,
                "cleared": is_cleared,
            }
        )

        if is_primary:
            if is_cleared:
                cleared += 1
            else:
                failed_specs.append((name, rev))
            total_laps += car.lap_count
            total_progress += progress
            total_reward += ep_reward

    n_primary = max(1, len(eval_specs))
    random_results = [r for r in results if not r["is_primary"]]
    random_cleared = sum(1 for r in random_results if r["cleared"])

    # Lexicographic composite score: prioritize clearing all primary tracks, then random generalization, then progress & reward
    score_tuple = (
        cleared,
        random_cleared,
        round(total_progress / n_primary, 4),
        round(total_reward / n_primary, 2),
    )

    return {
        "results": results,
        "cleared": cleared,
        "total_primary": len(eval_specs),
        "random_cleared": random_cleared,
        "total_random": len(random_results),
        "mean_laps": total_laps / n_primary,
        "mean_progress": total_progress / n_primary,
        "mean_reward": total_reward / n_primary,
        "failed_specs": failed_specs,
        "score_tuple": score_tuple,
    }


def print_eval_summary(ep: int, eval_data: Dict[str, Any], label: str = "EVAL"):
    """Pretty-prints per-track greedy evaluation results."""
    print("-" * 76, flush=True)
    rand_info = ""
    if eval_data["total_random"] > 0:
        rand_info = f" | Random: {eval_data['random_cleared']}/{eval_data['total_random']}"
    print(
        f"📊 [{label} | Ep {ep:4d}] Primary Cleared: {eval_data['cleared']}/{eval_data['total_primary']}"
        f"{rand_info} | Mean Progress: {eval_data['mean_progress']:.2f} laps | Mean Reward: {eval_data['mean_reward']:+7.1f}",
        flush=True,
    )
    for r in eval_data["results"]:
        icon = "✅" if r["cleared"] else "❌"
        print(
            f"   {icon} {r['tag']:18s} | laps={r['laps']} | cps={r['cps']:2d}/{r['total_cps']:2d} "
            f"| reward={r['reward']:+7.1f} | end={r['event']}",
            flush=True,
        )
    print("-" * 76, flush=True)


def run_training(
    track_name: str = "grand_prix",
    episodes: int = 400,
    model_save_path: str = "models/best_car_dqn.pth",
    headless: bool = False,
    checkpoint_load_path: Optional[str] = None,
    tracks: Optional[List[str]] = None,
    include_reverse: bool = False,
    random_track_prob: float = 0.0,
    lr: Optional[float] = None,
    epsilon_start: Optional[float] = None,
    epsilon_end: float = 0.03,
    mirror_aug: bool = True,
    max_laps_per_ep: int = 3,
    max_steps_per_ep: int = 1800,
    eval_every: int = 25,
    eval_laps: int = 2,
    snapshot_every: int = 0,
    snapshot_dir: str = "models/snapshots",
    speed_mult_init: int = 1,
    random_start_prob: Optional[float] = None,
    warmup_steps: Optional[int] = None,
    train_freq: int = 4,
    guided_explore: bool = True,
    auto_record: bool = False,
    reward_scale: Optional[float] = None,
    tau: float = 0.001,
    gamma: float = 0.96,
    lr_min: float = 3e-5,
) -> Dict[str, Any]:
    track_specs = parse_track_specs(track_name=track_name, tracks=tracks, include_reverse=include_reverse)
    is_finetuning = bool(checkpoint_load_path and os.path.exists(checkpoint_load_path))
    is_multitrack = len(track_specs) > 1 or random_track_prob > 0.0

    effective_lr = lr if lr is not None else (0.00008 if is_finetuning else 0.00030)
    effective_eps_start = epsilon_start if epsilon_start is not None else (0.22 if is_finetuning else 1.0)
    # Use 0.1 reward scaling + TD clipping for fresh training to prevent Deadly Triad Q-divergence
    effective_reward_scale = reward_scale if reward_scale is not None else (1.0 if is_finetuning else 0.1)
    effective_target_clip = (-10.0, 40.0) if effective_reward_scale <= 0.2 else (-60.0, 350.0)
    # Rotate start/finish line to a random valid gate on each map change (default ON)
    effective_random_start = random_start_prob if random_start_prob is not None else 1.0
    effective_warmup = warmup_steps if warmup_steps is not None else (3000 if is_finetuning else (2500 if is_multitrack else 0))
    random_eval_seeds = [1001, 1002, 1003, 1004] if random_track_prob > 0.0 else None

    first_track = get_track(track_specs[0][0], reverse=track_specs[0][1])
    car = Car(first_track)

    print("=" * 76, flush=True)
    mode_label = "멀티트랙 파인튜닝 (Fine-Tuning)" if is_finetuning else "신규 강화학습 훈련 (From Scratch)"
    print(f"🏎️  AutoRacer-DQN {mode_label}", flush=True)
    spec_str = ", ".join(f"{n}{'[REV]' if rev else ''}" for n, rev in track_specs)
    print(f"• 트랙 풀 ({len(track_specs)}개): {spec_str}", flush=True)
    print(
        f"• 목표 에포크: {episodes} | LR: {effective_lr} -> {lr_min} (Cosine) | ε: {effective_eps_start:.2f} -> {epsilon_end:.2f}\n"
        f"• RScale: {effective_reward_scale} | γ: {gamma} | τ: {tau} | TrainFreq: {train_freq} | MirrorAug: {mirror_aug} | RandomProb: {random_track_prob:.2f}",
        flush=True,
    )
    if snapshot_every > 0:
        print(f"• 녹화용 스냅샷 저장: 매 {snapshot_every} 에포크 -> {snapshot_dir}/", flush=True)
    print("=" * 76, flush=True)

    # 2. Initialize PyTorch Agent (Stabilized Double DQN: reward scaling, TD clip, slow Polyak tau, weight decay)
    agent = DQNAgent(
        state_dim=10,
        action_dim=5,
        hidden_dim=64,
        lr=effective_lr,
        gamma=gamma,
        epsilon_start=effective_eps_start,
        epsilon_end=epsilon_end,
        buffer_size=150000,
        batch_size=64,
        target_update_freq=500,
        tau=tau,
        reward_scale=effective_reward_scale,
        target_clip=effective_target_clip,
        weight_decay=1e-5,
    )

    if is_finetuning and checkpoint_load_path:
        agent.load(
            checkpoint_load_path,
            load_optimizer=False,
            lr=effective_lr,
            load_epsilon=False,
        )
        agent.epsilon = effective_eps_start
        print(f"✓ 기존 모델 가중치 로드 완료: {checkpoint_load_path} (LR={effective_lr}, ε={agent.epsilon:.3f}, tau={agent.tau})", flush=True)

    # Warmup replay buffer evenly across all tracks before first gradient update (prevents catastrophic forgetting)
    if effective_warmup > 0:
        collected = 0
        w_idx = 0
        while collected < effective_warmup:
            w_name, w_rev = track_specs[w_idx % len(track_specs)]
            w_idx += 1
            w_track = get_track(w_name, reverse=w_rev)
            if effective_random_start > 0.0 and random.random() < effective_random_start:
                cand_track = rotate_track_start(w_track)
                if not Car(cand_track).check_collision():
                    w_track = cand_track
            w_car = Car(w_track)
            w_state = w_car.reset()
            use_guided_ep = guided_explore and (w_idx % 2 == 0)
            for _ in range(450):
                if use_guided_ep:
                    w_act = guided_lidar_action(w_state, noise=0.10) if random.random() < 0.85 else random.randrange(5)
                else:
                    w_act = agent.select_action(w_state, explore=True)
                w_next, w_r, w_done, _ = w_car.step(w_act)
                agent.memory.push(w_state, w_act, w_r, w_next, w_done)
                if mirror_aug:
                    ms, ma, mr, mns, md = DQNAgent.mirror_transition(w_state, w_act, w_r, w_next, w_done)
                    agent.memory.push(ms, ma, mr, mns, md)
                collected += 1
                w_state = w_next
                if w_done or collected >= effective_warmup:
                    break
        print(f"✓ 리플레이 버퍼 균형 워밍업 완료: {len(agent.memory):,} transitions ({len(track_specs)}개 전 코스 분포)", flush=True)

    # Initial baseline evaluation & ep_0000 snapshot
    if snapshot_every > 0:
        init_snap = os.path.join(snapshot_dir, "ep_0000.pth")
        agent.save(init_snap)
        print(f"📸 초기 스냅샷 저장: {init_snap}", flush=True)

    best_eval = evaluate_agent_on_tracks(
        agent,
        eval_specs=track_specs,
        target_laps=eval_laps,
        random_eval_seeds=random_eval_seeds,
    )
    print_eval_summary(0, best_eval, label="BASELINE")
    best_score_tuple = best_eval["score_tuple"]
    best_reward = best_eval["mean_reward"]
    failed_specs: List[TrackSpec] = list(best_eval["failed_specs"])

    # 3. Initialize GUI (if not headless)
    renderer = None
    if not headless:
        renderer = GameRenderer(first_track)
        if auto_record:
            renderer.start_recording()

    speed_multiplier = speed_mult_init
    is_paused = False
    is_human = False
    running = True
    manual_next_track = False
    manual_toggle_rev = False
    manual_random_track = False
    pool_idx = 0
    total_env_steps = 0
    last_end_reason = ""

    try:
        for ep in range(1, episodes + 1):
            # Pick track for this episode
            if manual_random_track:
                track = get_track("random", reverse=random.random() < 0.5)
                manual_random_track = False
            elif manual_toggle_rev:
                cur_base = car.track.track_id
                cur_rev = not car.track.is_reversed
                track = get_track(cur_base, reverse=cur_rev)
                manual_toggle_rev = False
            elif manual_next_track or len(track_specs) > 1 or random_track_prob > 0.0:
                if manual_next_track:
                    manual_next_track = False
                    spec = track_specs[pool_idx % len(track_specs)]
                    pool_idx += 1
                    track = get_track(spec[0], reverse=spec[1])
                elif random_track_prob > 0.0 and random.random() < random_track_prob:
                    track = get_track("random", reverse=random.random() < 0.5)
                elif failed_specs and random.random() < 0.25:
                    # Gentle hard-track focus without starving mastered tracks
                    spec = random.choice(failed_specs)
                    track = get_track(spec[0], reverse=spec[1])
                else:
                    spec = track_specs[pool_idx % len(track_specs)]
                    pool_idx += 1
                    track = get_track(spec[0], reverse=spec[1])
            else:
                spec = track_specs[0]
                track = get_track(spec[0], reverse=spec[1])

            # Rotate the Start/Finish line & spawn gate randomly on each episode (verified collision-free)
            if effective_random_start > 0.0 and random.random() < effective_random_start:
                cand_track = rotate_track_start(track)
                if not Car(cand_track).check_collision():
                    track = cand_track

            car = Car(track)
            if renderer:
                renderer.set_track(track)

            state = car.reset()
            ep_reward = 0.0
            ep_steps = 0
            done = False
            ep_end_reason = ""
            # Off-policy guided exploration episodes for un-cleared hard tracks (decays with epsilon)
            is_failed_track = (track.track_id, track.is_reversed) in failed_specs
            guided_ep_prob = min(0.35, agent.epsilon * 1.5) if (guided_explore and is_failed_track) else 0.0
            use_guided_rollout = random.random() < guided_ep_prob

            while not done:
                # Handle Pygame Events
                if renderer:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            running = False
                            done = True
                            break
                        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                            renderer.handle_mouse_click(event.pos)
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
                            elif match_key(event, pygame.K_t, pygame.KSCAN_T):
                                manual_next_track = True
                                ep_end_reason = "수동 전환 (T)"
                                done = True
                            elif match_key(event, pygame.K_v, pygame.KSCAN_V):
                                manual_toggle_rev = True
                                ep_end_reason = "방향 전환 (V)"
                                done = True
                            elif match_key(event, pygame.K_n, pygame.KSCAN_N):
                                manual_random_track = True
                                ep_end_reason = "랜덤 생성 (N)"
                                done = True
                            elif match_key(event, pygame.K_c, pygame.KSCAN_C):
                                renderer.toggle_recording()
                            elif match_key(event, pygame.K_s, pygame.KSCAN_S):
                                agent.save(model_save_path)
                                print(f"💾 모델 수동 저장 완료: {model_save_path}", flush=True)
                            elif match_key(event, pygame.K_r, pygame.KSCAN_R):
                                ep_end_reason = "수동 리셋 (R)"
                                done = True

                if not running:
                    break

                # Pause handling
                if is_paused and renderer:
                    renderer.draw_frame(
                        car=car,
                        agent=agent,
                        epoch=ep,
                        reward=ep_reward,
                        best_reward=best_reward,
                        lap_count=car.lap_count,
                        speed_mult=speed_multiplier,
                        is_human=is_human,
                        is_paused=True,
                        status_banner=f"Ep {ep}/{episodes}",
                        last_end_reason=last_end_reason,
                    )
                    time.sleep(0.05)
                    continue

                # Action Selection (Human vs AI)
                if is_human:
                    keys = pygame.key.get_pressed()
                    if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                        action = ACTION_STEER_LEFT
                    elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                        action = ACTION_STEER_RIGHT
                    elif keys[pygame.K_UP] or keys[pygame.K_w]:
                        action = ACTION_GAS
                    elif keys[pygame.K_DOWN] or keys[pygame.K_s]:
                        action = ACTION_BRAKE
                    else:
                        action = ACTION_COAST
                else:
                    if use_guided_rollout and random.random() < 0.70:
                        action = guided_lidar_action(state, noise=0.10)
                    elif guided_explore and random.random() < agent.epsilon * 0.45:
                        action = guided_lidar_action(state, noise=0.12)
                    else:
                        action = agent.select_action(state, explore=True)

                # Step Environment
                next_state, reward, env_done, step_info = car.step(action)
                ep_reward += reward
                ep_steps += 1
                total_env_steps += 1

                # Episode truncation (max laps or max steps) is NOT a terminal crash for Q-bootstrapping
                reached_laps = car.lap_count >= max_laps_per_ep
                reached_steps = ep_steps >= max_steps_per_ep
                truncated = reached_laps or reached_steps
                done = env_done or truncated

                if not ep_end_reason and done:
                    if env_done:
                        ev = step_info.get("event", "")
                        rsn = step_info.get("reason", "")
                        if ev == "crash":
                            ep_end_reason = "벽 충돌 (Crash)"
                        elif rsn == "low_speed":
                            ep_end_reason = "저속 정지 (v<0.2)"
                        elif rsn == "stagnation":
                            ep_end_reason = "CP 정체 (Timeout)"
                        else:
                            ep_end_reason = f"종료 ({ev})"
                    elif reached_laps:
                        ep_end_reason = f"목표 {max_laps_per_ep}랩 완주"
                    elif reached_steps:
                        ep_end_reason = "최대 스텝 도달"

                # Store Experience & Mirror Augmentation
                agent.memory.push(state, action, reward, next_state, env_done)
                if mirror_aug:
                    ms, ma, mr, mns, md = DQNAgent.mirror_transition(state, action, reward, next_state, env_done)
                    agent.memory.push(ms, ma, mr, mns, md)

                if not is_human and (total_env_steps % max(1, train_freq) == 0):
                    agent.train_step()

                state = next_state

                # Render Frame (skip intermediate renders at 5x / 20x so macOS 60Hz VSync does not throttle speed)
                if renderer and (done or (ep_steps % max(1, speed_multiplier) == 0)):
                    renderer.draw_frame(
                        car=car,
                        agent=agent,
                        epoch=ep,
                        reward=ep_reward,
                        best_reward=best_reward,
                        lap_count=car.lap_count,
                        speed_mult=speed_multiplier,
                        is_human=is_human,
                        is_paused=False,
                        status_banner=f"Ep {ep}/{episodes} | Clear {best_eval['cleared']}/{best_eval['total_primary']}",
                        last_end_reason=last_end_reason,
                    )

            if not running:
                break

            if ep_end_reason:
                last_end_reason = ep_end_reason

            # Decay exploration rate & cosine-anneal learning rate smoothly
            if not is_human:
                agent.update_epsilon_linear(ep, episodes, epsilon_start=effective_eps_start)
                agent.update_lr_cosine(ep, episodes, lr_start=effective_lr, lr_min=lr_min)

            # Periodic snapshot for video recording
            if snapshot_every > 0 and ep % snapshot_every == 0:
                snap_path = os.path.join(snapshot_dir, f"ep_{ep:04d}.pth")
                agent.save(snap_path)
                print(f"📸 녹화용 스냅샷 저장: {snap_path}", flush=True)

            if ep % 10 == 0 or ep == episodes:
                print(
                    f"에포크 {ep:4d}/{episodes} | 코스: {track.name:26s} | 사유: {last_end_reason:16s} | "
                    f"보상: {ep_reward:+7.1f} | 랩: {car.lap_count} | ε: {agent.epsilon:.3f} | Loss: {agent.last_loss:.4f}",
                    flush=True,
                )

            # Periodic Multi-Track Greedy Evaluation
            if (eval_every > 0 and ep % eval_every == 0) or ep == episodes:
                cur_eval = evaluate_agent_on_tracks(
                    agent,
                    eval_specs=track_specs,
                    target_laps=eval_laps,
                    random_eval_seeds=random_eval_seeds,
                )
                failed_specs = list(cur_eval["failed_specs"])
                print_eval_summary(ep, cur_eval, label="EVAL")

                if cur_eval["score_tuple"] > best_score_tuple:
                    best_score_tuple = cur_eval["score_tuple"]
                    best_eval = cur_eval
                    best_reward = cur_eval["mean_reward"]
                    agent.save(model_save_path)
                    print(
                        f"🔥 멀티트랙 신기록 달성! [에포크 {ep}] 클리어: {cur_eval['cleared']}/{cur_eval['total_primary']} "
                        f"| 평균보상: {best_reward:+7.1f} -> 저장: {model_save_path}",
                        flush=True,
                    )
                    if cur_eval["cleared"] == cur_eval["total_primary"]:
                        champion_path = os.path.join(os.path.dirname(model_save_path) or "models", "champion_model.pth")
                        agent.save(champion_path)
                        print(f"🏆 전 트랙 클리어 챔피언 모델 저장: {champion_path}", flush=True)

    finally:
        if renderer:
            renderer.close()

    # Save final model separately without overwriting the best model
    final_path = model_save_path.replace(".pth", "_final.pth")
    agent.save(final_path)
    print(
        f"\n✓ 훈련 완료! 최고 모델: {model_save_path} "
        f"(Primary 클리어: {best_eval['cleared']}/{best_eval['total_primary']}, 평균보상: {best_eval['mean_reward']:+7.1f})\n",
        flush=True,
    )
    return best_eval


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoRacer-DQN Training & Multi-Track Fine-Tuning")
    parser.add_argument(
        "--track",
        type=str,
        default="grand_prix",
        choices=["grand_prix", "oval", "monaco", "mountain", "dragon", "hairpin", "chicane", "narrow90", "random", "core", "all"],
        help="Single track or preset group ('core' = 4 tracks, 'all' = 7 tracks)",
    )
    parser.add_argument(
        "--tracks",
        type=str,
        default=None,
        help="Comma-separated list of tracks (e.g. 'grand_prix,oval,monaco,mountain' or 'all')",
    )
    parser.add_argument("--reverse", action="store_true", help="Also train on counter-clockwise [REV] versions of all tracks")
    parser.add_argument("--random-tracks", action="store_true", help="Mix procedural random circuits during training (default prob 0.25)")
    parser.add_argument("--random-prob", type=float, default=None, help="Probability of sampling a procedural random track (0.0~1.0)")
    parser.add_argument("--epochs", type=int, default=300, help="Total training episodes")
    parser.add_argument("--save", type=str, default="models/best_car_dqn.pth", help="Path to save best checkpoint")
    parser.add_argument("--load", type=str, default=None, help="Path to pretrained checkpoint for fine-tuning")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (default: 0.00015 fine-tune, 0.00035 scratch)")
    parser.add_argument("--epsilon-start", type=float, default=None, help="Initial epsilon (default: 0.28 fine-tune, 1.0 scratch)")
    parser.add_argument("--epsilon-end", type=float, default=0.03, help="Final minimum epsilon")
    parser.add_argument("--no-mirror-aug", action="store_true", help="Disable left-right mirror symmetry augmentation")
    parser.add_argument("--no-guided-explore", action="store_true", help="Disable off-policy lidar-guided exploration")
    parser.add_argument("--no-random-start", action="store_true", help="Keep fixed Start/Finish position instead of rotating randomly per map")
    parser.add_argument("--reward-scale", type=float, default=None, help="Internal TD reward scaling (default: 0.1 scratch, 1.0 fine-tune)")
    parser.add_argument("--tau", type=float, default=0.001, help="Soft Polyak target update rate")
    parser.add_argument("--gamma", type=float, default=0.96, help="Discount factor")
    parser.add_argument("--train-freq", type=int, default=4, help="Gradient update every N environment steps")
    parser.add_argument("--max-laps", type=int, default=3, help="Max laps per training episode before rotating track")
    parser.add_argument("--max-steps", type=int, default=1800, help="Max steps per training episode")
    parser.add_argument("--eval-every", type=int, default=25, help="Run full multi-track greedy evaluation every N episodes")
    parser.add_argument("--eval-laps", type=int, default=2, help="Target laps per track during greedy evaluation")
    parser.add_argument("--snapshot-every", type=int, default=0, help="Save milestone snapshot .pth every N episodes for video recording")
    parser.add_argument("--snapshot-dir", type=str, default="models/snapshots", help="Directory for milestone snapshots")
    parser.add_argument("--speed", type=int, default=1, choices=[1, 5, 20], help="Initial GUI simulation speed multiplier")
    parser.add_argument("--record", action="store_true", help="Automatically start MP4 video recording on launch")
    parser.add_argument("--headless", action="store_true", help="Run fast training without Pygame window")

    args = parser.parse_args()
    rand_prob = args.random_prob if args.random_prob is not None else (0.25 if args.random_tracks else 0.0)
    tracks_list = [args.tracks] if args.tracks else None

    run_training(
        track_name=args.track,
        tracks=tracks_list,
        include_reverse=args.reverse,
        random_track_prob=rand_prob,
        episodes=args.epochs,
        model_save_path=args.save,
        checkpoint_load_path=args.load,
        lr=args.lr,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        mirror_aug=not args.no_mirror_aug,
        guided_explore=not args.no_guided_explore,
        random_start_prob=0.0 if args.no_random_start else 1.0,
        reward_scale=args.reward_scale,
        tau=args.tau,
        gamma=args.gamma,
        train_freq=args.train_freq,
        max_laps_per_ep=args.max_laps,
        max_steps_per_ep=args.max_steps,
        eval_every=args.eval_every,
        eval_laps=args.eval_laps,
        snapshot_every=args.snapshot_every,
        snapshot_dir=args.snapshot_dir,
        speed_mult_init=args.speed,
        auto_record=args.record,
        headless=args.headless,
    )
