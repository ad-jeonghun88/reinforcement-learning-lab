"""
Autonomous AI Playback, Multi-Track Showcase (Video Recording Mode) & Human Racing Mode.
Loads trained PyTorch model (.pth) and drives autonomously at 60 FPS.
"""

import argparse
import os
import random
import time
from typing import List, Optional, Tuple
import pygame

from game.car import (
    Car,
    ACTION_STEER_LEFT,
    ACTION_STEER_RIGHT,
    ACTION_GAS,
    ACTION_BRAKE,
    ACTION_COAST,
)
from game.track import CORE_TRACK_NAMES, TRACK_NAMES, get_track, rotate_track_start
from gui.renderer import GameRenderer, match_key
from models.dqn import DQNAgent


def _build_showcase_queue(
    tracks_arg: Optional[str],
    include_reverse: bool,
    random_count: int = 0,
) -> List[Tuple[str, bool, Optional[int]]]:
    raw: List[str] = []
    if tracks_arg:
        for tok in tracks_arg.split(","):
            t = tok.strip().lower().replace("-", "_")
            if t == "all":
                raw.extend(TRACK_NAMES)
            elif t == "core":
                raw.extend(CORE_TRACK_NAMES)
            elif t:
                raw.append(t)
    else:
        raw.extend(TRACK_NAMES)

    queue: List[Tuple[str, bool, Optional[int]]] = []
    for name in raw:
        is_rev = False
        base = name
        if base.endswith("_rev") or base.endswith(":rev"):
            base = base[:-4]
            is_rev = True
        queue.append((base, is_rev, None))
        if include_reverse:
            queue.append((base, not is_rev, None))

    for i in range(random_count):
        queue.append(("random", i % 2 == 1, 2001 + i))

    return queue or [("grand_prix", False, None)]


def run_playback(
    model_path: str = "models/best_car_dqn.pth",
    track_name: str = "grand_prix",
    human_mode: bool = False,
    reverse: bool = False,
    seed: Optional[int] = None,
    showcase: bool = False,
    tracks: Optional[str] = None,
    laps_per_track: int = 1,
    random_count: int = 0,
    speed_mult_init: int = 1,
    auto_record: bool = False,
    random_start: bool = False,
):
    curr_track_name = track_name.lower().replace("-", "_")
    curr_reverse = reverse
    if curr_track_name.endswith("_rev") or curr_track_name.endswith(":rev"):
        curr_track_name = curr_track_name[:-4]
        curr_reverse = True

    showcase_queue: List[Tuple[str, bool, Optional[int]]] = []
    showcase_idx = 0
    if showcase:
        showcase_queue = _build_showcase_queue(tracks_arg=tracks, include_reverse=reverse or True, random_count=random_count)
        first_name, first_rev, first_seed = showcase_queue[0]
        curr_track_name = first_name
        curr_reverse = first_rev
        track = get_track(first_name, reverse=first_rev, seed=first_seed)
    else:
        if curr_track_name != "random" and curr_track_name not in TRACK_NAMES:
            curr_track_name = "grand_prix"
        track = get_track(curr_track_name, reverse=curr_reverse, seed=seed)

    if random_start:
        cand = rotate_track_start(track)
        if not Car(cand).check_collision():
            track = cand
    curr_track_idx = TRACK_NAMES.index(curr_track_name) if curr_track_name in TRACK_NAMES else 0
    car = Car(track)

    print("=" * 76)
    mode_tag = f"전 코스 쇼케이스 ({len(showcase_queue)}코스, 각 {laps_per_track}랩)" if showcase else f"현재 트랙: {track.name}"
    print(f"🏎️  AutoRacer-DQN: 자율주행 60 FPS 시연 | {mode_tag}")
    print("• [단축키] [C]: MP4 녹화 | [T]: 다음 트랙 | [V]: 역주행 | [N]: 랜덤 | [H]: 인간/AI | [SPACE]: 정지 | [1/2/3]: 배속 | [R]: 리셋")
    print("=" * 76)

    agent = DQNAgent(state_dim=10, action_dim=5, hidden_dim=64)
    if not os.path.exists(model_path) and os.path.exists("models/champion_model.pth"):
        model_path = "models/champion_model.pth"

    if os.path.exists(model_path):
        agent.load(model_path)
        agent.epsilon = 0.0  # 100% Deterministic Greedy mode
        print(f"✓ 학습된 모델 가중치 로드 성공: {model_path} (탐색률 ε = 0.0)")
    else:
        print(f"⚠️ 모델 파일({model_path})이 없습니다. 훈련되지 않은 초기 상태로 시작합니다.")
        agent.epsilon = 0.0

    renderer = GameRenderer(track)
    if auto_record:
        renderer.start_recording()
    best_reward = 0.0
    ep = 1
    speed_multiplier = speed_mult_init
    is_paused = False
    running = True
    model_short = os.path.basename(model_path)
    last_end_reason = ""

    try:
        while running:
            state = car.reset()
            ep_reward = 0.0
            ep_steps = 0
            done = False
            manual_switched = False
            ep_end_reason = ""

            while not done and running:
                # Event handling
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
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
                            human_mode = not human_mode
                            mode_name = "인간 수동 운전" if human_mode else "AI 자율주행"
                            print(f"🎮 모드 전환: {mode_name}")
                        elif match_key(event, pygame.K_t, pygame.KSCAN_T):
                            curr_track_idx = (curr_track_idx + 1) % len(TRACK_NAMES)
                            curr_track_name = TRACK_NAMES[curr_track_idx]
                            track = get_track(curr_track_name, reverse=curr_reverse)
                            car = Car(track)
                            renderer.set_track(track)
                            print(f"🏁 트랙 변경: {track.name} ({curr_track_name})")
                            manual_switched = True
                            ep_end_reason = "수동 전환 (T)"
                            done = True
                        elif match_key(event, pygame.K_v, pygame.KSCAN_V):
                            curr_reverse = not curr_reverse
                            track = get_track(curr_track_name, reverse=curr_reverse)
                            car = Car(track)
                            renderer.set_track(track)
                            print(f"🔄 방향 전환: {track.name}")
                            manual_switched = True
                            ep_end_reason = "방향 전환 (V)"
                            done = True
                        elif match_key(event, pygame.K_n, pygame.KSCAN_N):
                            curr_track_name = "random"
                            track = get_track("random", reverse=random.random() < 0.5)
                            car = Car(track)
                            renderer.set_track(track)
                            print(f"🎲 신규 랜덤 서킷 생성: {track.name}")
                            manual_switched = True
                            ep_end_reason = "랜덤 생성 (N)"
                            done = True
                        elif match_key(event, pygame.K_c, pygame.KSCAN_C):
                            renderer.toggle_recording()
                        elif match_key(event, pygame.K_r, pygame.KSCAN_R):
                            manual_switched = True
                            ep_end_reason = "수동 리셋 (R)"
                            done = True

                if not running:
                    break

                banner = (
                    f"Showcase {showcase_idx + 1}/{len(showcase_queue)} | {model_short}"
                    if showcase
                    else model_short
                )

                if is_paused:
                    renderer.draw_frame(
                        car=car,
                        agent=agent,
                        epoch=ep,
                        reward=ep_reward,
                        best_reward=best_reward,
                        lap_count=car.lap_count,
                        speed_mult=speed_multiplier,
                        is_human=human_mode,
                        is_paused=True,
                        status_banner=banner,
                        last_end_reason=last_end_reason,
                    )
                    time.sleep(0.05)
                    continue

                # Control
                if human_mode:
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
                    action = agent.select_action(state, explore=False)

                next_state, reward, done, step_info = car.step(action)
                ep_reward += reward
                ep_steps += 1
                state = next_state

                if showcase and car.lap_count >= laps_per_track:
                    done = True
                    ep_end_reason = f"목표 {laps_per_track}랩 완주"
                elif done and not ep_end_reason:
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

                if done or (ep_steps % max(1, speed_multiplier) == 0):
                    renderer.draw_frame(
                        car=car,
                        agent=agent,
                        epoch=ep,
                        reward=ep_reward,
                        best_reward=best_reward,
                        lap_count=car.lap_count,
                        speed_mult=speed_multiplier,
                        is_human=human_mode,
                        is_paused=False,
                        status_banner=banner,
                        last_end_reason=last_end_reason,
                    )

            best_reward = max(best_reward, ep_reward)
            if ep_end_reason:
                last_end_reason = ep_end_reason
            if not is_paused and running:
                print(
                    f"에포크 {ep:3d} 완료 | 트랙: {track.name:26s} | 사유: {last_end_reason:16s} | "
                    f"완주 랩: {car.lap_count}랩 | 누적 보상: {ep_reward:+6.1f}"
                )
                ep += 1

                if showcase and not manual_switched:
                    showcase_idx += 1
                    if showcase_idx >= len(showcase_queue):
                        print("\n🏆 전 코스 쇼케이스 시연을 모두 완료했습니다!")
                        break
                    next_name, next_rev, next_seed = showcase_queue[showcase_idx]
                    curr_track_name = next_name
                    curr_reverse = next_rev
                    track = get_track(next_name, reverse=next_rev, seed=next_seed)
                    if random_start:
                        cand = rotate_track_start(track)
                        if not Car(cand).check_collision():
                            track = cand
                    car = Car(track)
                    renderer.set_track(track)
                    time.sleep(0.4)
                else:
                    time.sleep(0.2)

    finally:
        renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoRacer-DQN Playback & Multi-Track Showcase")
    parser.add_argument("--model", type=str, default="models/best_car_dqn.pth", help="Path to .pth model checkpoint")
    parser.add_argument(
        "--track",
        type=str,
        default="grand_prix",
        choices=["grand_prix", "oval", "monaco", "mountain", "dragon", "hairpin", "chicane", "narrow90", "random"],
        help="Select track preset",
    )
    parser.add_argument("--reverse", action="store_true", help="Drive the track in reverse (counter-clockwise)")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed for random procedural track")
    parser.add_argument("--showcase", action="store_true", help="Auto-cycle through all tracks & reverse for video recording")
    parser.add_argument("--tracks", type=str, default=None, help="Tracks for showcase (e.g. 'core', 'all', or comma-separated)")
    parser.add_argument("--laps-per-track", type=int, default=1, help="Laps per track before advancing in showcase mode")
    parser.add_argument("--random-count", type=int, default=2, help="Number of procedural random tracks appended in showcase mode")
    parser.add_argument("--speed", type=int, default=1, choices=[1, 5, 20], help="Initial playback speed multiplier")
    parser.add_argument("--record", action="store_true", help="Automatically start MP4 video recording on launch")
    parser.add_argument("--random-start", action="store_true", help="Randomize starting gate when switching tracks")
    parser.add_argument("--human", action="store_true", help="Launch manual keyboard joypad mode")

    args = parser.parse_args()
    run_playback(
        model_path=args.model,
        track_name=args.track,
        human_mode=args.human,
        reverse=args.reverse,
        seed=args.seed,
        showcase=args.showcase,
        tracks=args.tracks,
        laps_per_track=args.laps_per_track,
        random_count=args.random_count,
        speed_mult_init=args.speed,
        auto_record=args.record,
        random_start=args.random_start,
    )
