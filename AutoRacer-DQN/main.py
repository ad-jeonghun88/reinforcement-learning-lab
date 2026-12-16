"""
Unified CLI & GUI Launcher for PyTorch + Pygame Deep RL Autonomous Car.
"""

import argparse
import os
import sys
import subprocess


def print_banner():
    banner = """
==============================================================================
       🏎️  PyTorch + Pygame 딥 강화학습(DQN) 자율주행 레이싱 시뮬레이터
    (7채널 라이다 + 멀티트랙/역주행/랜덤 서킷 파인튜닝 + 실시간 신경망 HUD)
==============================================================================
"""
    print(banner)


def choose_track_menu() -> str:
    print("\n🏁 주행할 트랙을 선택하세요:")
    print("  1) 🏎️ Grand Prix Circuit (F1 밸런스 정통 서킷 - 기본)")
    print("  2) ⚡ Oval Super Speedway (초고속 타원형 스피드웨이)")
    print("  3) 🏙️ Monaco City Chicane (모나코 도심 시케인 & 직각 코너)")
    print("  4) 🐉 Dragon Mountain Winding (드래곤 산악 S자 와인딩 코스)")
    print("  5) 🪝 Hairpin Technical (180° 헤어핀 고난도 테크니컬 서킷)")
    print("  6) 〰️ S-Chicane Gauntlet (연속 S자 시케인 고난도 코스)")
    print("  7) 📐 Narrow 90° Grid (좁은 폭 64px 직각 90도 도심 코너)")
    print("  8) 🎲 Procedural Random Circuit (랜덤 생성 서킷)")
    t_choice = input("👉 트랙 번호 입력 (1-8, 기본 1): ").strip()
    mapping = {
        "1": "grand_prix",
        "2": "oval",
        "3": "monaco",
        "4": "mountain",
        "5": "hairpin",
        "6": "chicane",
        "7": "narrow90",
        "8": "random",
    }
    return mapping.get(t_choice, "grand_prix")


def interactive_menu():
    while True:
        os.system("clear" if os.name != "nt" else "cls")
        print_banner()
        print("실행할 모드를 선택하세요:")
        print("  1) 🏎️ 실시간 그래픽 훈련 (Pygame GUI + PyTorch DQN 훈련 실시간 관람)")
        print("  2) ⚡ 초고속 백그라운드 훈련 (화면 없이 300 에포크 초스피드 학습 후 저장)")
        print("  3) 🔥 멀티트랙 + 역주행 + 랜덤 파인튜닝 (기존 모델 기반 일반화 파인튜닝)")
        print("  4) 🤖 학습된 AI 자율주행 시연 (저장된 .pth 모델 로드하여 60FPS 주행)")
        print("  5) 🎬 전 코스 자동 쇼케이스 시연 (영상 녹화용: 6개 코스 정/역주행 + 랜덤)")
        print("  6) 🎮 인간 운전 모드 (방향키 ↑, ←, →, ↓ 로 직접 운전)")
        print("  7) 🧪 시스템 단위 테스트 실행")
        print("  0) 🚪 종료 (Exit)")
        print()

        choice = input("선택 (0-7): ").strip()
        python_bin = sys.executable

        if choice == "1":
            t_name = choose_track_menu()
            print(f"\n▶ 60FPS Pygame GUI 훈련 창을 실행합니다... (트랙: {t_name})")
            print("[단축키] 1/2/3: 배속 | T: 트랙변경 | V: 역주행 | N: 랜덤 | SPACE: 일시정지 | H: 수동 | S: 저장\n")
            from train import run_training
            run_training(track_name=t_name, episodes=400, headless=False)
            input("\n계속하려면 엔터를 누르세요...")
        elif choice == "2":
            t_name = choose_track_menu()
            print(f"\n▶ 초고속 백그라운드 훈련을 시작합니다 (300 에포크, 트랙: {t_name})...")
            from train import run_training
            run_training(track_name=t_name, episodes=300, headless=True)
            input("\n계속하려면 엔터를 누르세요...")
        elif choice == "3":
            gui_ans = input("GUI 화면을 보면서 파인튜닝(녹화용)할까요? [y/N]: ").strip().lower()
            use_headless = gui_ans != "y"
            from train import run_training
            run_training(
                tracks=["all"],
                include_reverse=True,
                random_track_prob=0.25,
                episodes=400,
                checkpoint_load_path="models/best_car_dqn.pth",
                model_save_path="models/best_car_dqn.pth",
                snapshot_every=50,
                headless=use_headless,
            )
            input("\n계속하려면 엔터를 누르세요...")
        elif choice == "4":
            t_name = choose_track_menu()
            print(f"\n▶ 저장된 AI 모델(models/best_car_dqn.pth)로 자율주행을 시작합니다... (트랙: {t_name})")
            print("💡 주행 중 [T]: 트랙 변경 | [V]: 역주행 전환 | [N]: 랜덤 트랙!\n")
            from play import run_playback
            run_playback(model_path="models/best_car_dqn.pth", track_name=t_name, human_mode=False)
            input("\n계속하려면 엔터를 누르세요...")
        elif choice == "5":
            print("\n▶ 전 코스 자동 쇼케이스 시연을 시작합니다...")
            from play import run_playback
            run_playback(
                model_path="models/best_car_dqn.pth",
                showcase=True,
                tracks="all",
                reverse=True,
                laps_per_track=1,
                random_count=2,
            )
            input("\n계속하려면 엔터를 누르세요...")
        elif choice == "6":
            t_name = choose_track_menu()
            print(f"\n▶ 직접 운전 모드를 실행합니다 (방향키/WASD로 조작, 트랙: {t_name})...")
            from play import run_playback
            run_playback(model_path="models/best_car_dqn.pth", track_name=t_name, human_mode=True)
            input("\n계속하려면 엔터를 누르세요...")
        elif choice == "7":
            print("\n▶ 단위 테스트 실행 중...")
            subprocess.run([python_bin, "-m", "unittest", "discover", "tests"])
            input("\n계속하려면 엔터를 누르세요...")
        elif choice == "0":
            print("\n시뮬레이터를 종료합니다. 감사합니다!\n")
            break


def main():
    parser = argparse.ArgumentParser(description="PyTorch + Pygame Deep RL Racing Simulator")
    parser.add_argument("--train", action="store_true", help="Start training with Pygame GUI")
    parser.add_argument("--fast", action="store_true", help="Start fast headless training")
    parser.add_argument("--finetune", action="store_true", help="Run multi-track + reverse + random fine-tuning")
    parser.add_argument("--play", action="store_true", help="Play with trained model")
    parser.add_argument("--showcase", action="store_true", help="Run full multi-track showcase playback")
    parser.add_argument("--human", action="store_true", help="Drive manually")
    parser.add_argument(
        "--track",
        type=str,
        default="grand_prix",
        choices=["grand_prix", "oval", "monaco", "mountain", "dragon", "hairpin", "chicane", "narrow90", "random", "core", "all"],
        help="Select track preset or group",
    )
    parser.add_argument("--tracks", type=str, default=None, help="Comma-separated tracks or 'core'/'all'")
    parser.add_argument("--reverse", action="store_true", help="Include or enable reverse (counter-clockwise) tracks")
    parser.add_argument("--random-tracks", action="store_true", help="Mix procedural random circuits during training")
    parser.add_argument("--model", type=str, default="models/best_car_dqn.pth", help="Model path for playback/fine-tuning")
    parser.add_argument("--save", type=str, default="models/best_car_dqn.pth", help="Save path for training")
    parser.add_argument("--snapshot-every", type=int, default=0, help="Save milestone snapshot every N epochs")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--headless", action="store_true", help="Run without GUI (used with --finetune)")

    args = parser.parse_args()
    tracks_list = [args.tracks] if args.tracks else None

    if args.finetune:
        from train import run_training
        run_training(
            track_name=args.track,
            tracks=tracks_list or ["all"],
            include_reverse=True,
            random_track_prob=0.25,
            episodes=args.epochs,
            checkpoint_load_path=args.model,
            model_save_path=args.save,
            snapshot_every=args.snapshot_every,
            headless=args.headless,
        )
    elif args.train:
        from train import run_training
        run_training(
            track_name=args.track,
            tracks=tracks_list,
            include_reverse=args.reverse,
            random_track_prob=0.25 if args.random_tracks else 0.0,
            episodes=args.epochs,
            model_save_path=args.save,
            snapshot_every=args.snapshot_every,
            headless=False,
        )
    elif args.fast:
        from train import run_training
        run_training(
            track_name=args.track,
            tracks=tracks_list,
            include_reverse=args.reverse,
            random_track_prob=0.25 if args.random_tracks else 0.0,
            episodes=args.epochs,
            model_save_path=args.save,
            snapshot_every=args.snapshot_every,
            headless=True,
        )
    elif args.showcase:
        from play import run_playback
        run_playback(
            model_path=args.model,
            showcase=True,
            tracks=args.tracks or "all",
            reverse=True,
            laps_per_track=1,
            random_count=2,
        )
    elif args.play:
        from play import run_playback
        run_playback(model_path=args.model, track_name=args.track, reverse=args.reverse, human_mode=False)
    elif args.human:
        from play import run_playback
        run_playback(model_path=args.model, track_name=args.track, reverse=args.reverse, human_mode=True)
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
