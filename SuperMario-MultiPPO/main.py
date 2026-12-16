"""
SuperMario-MultiPPO: Unified Interactive Menu Launcher & CLI Entry Point.
"""

import sys
import argparse
from train import run_multi_mario_training
from play import run_single_playback, run_multi_playback


def interactive_menu():
    print("\n" + "=" * 75)
    print("🍄  SuperMario-MultiPPO: 8개 병렬 분할 화면 & 벡터화 PPO 강화학습")
    print("=" * 75)
    print(" [1] 🏃  60 FPS 단일 챔피언 마리오 자율 플레이 시연 (기본 권장)")
    print(" [2] 📺  60 FPS 8분할 화면 동시 플레이 시연 (play.py --multi)")
    print(" [3] 🧠  실시간 GUI 8분할 화면 PPO 병렬 훈련 (train.py)")
    print(" [4] ⚡  초고속 백그라운드 8-병렬 무화면 훈련 (train.py --headless)")
    print(" [5] 🚇  기존 챔피언 뇌로 1-2 지하 동굴 8-병렬 전이 훈련 (--stage 1-2)")
    print(" [6] 🏰  기존 챔피언 뇌로 1-4 쿠파성 8-병렬 전이 훈련 (--stage 1-4)")
    print(" [7] 🎮  수동 키보드 조이패드 플레이 모드 (직접 조작)")
    print(" [0] ❌  종료")
    print("=" * 75)

    choice = input("👉 실행할 모드 번호를 입력하세요 (기본: 1): ").strip()
    if choice == "2":
        run_multi_playback(num_envs=8, stage="1-1")
    elif choice == "3":
        run_multi_mario_training(num_envs=8, stage="1-1", total_updates=300, headless=False)
    elif choice == "4":
        up_str = input("👉 수행할 PPO 업데이트 횟수를 입력하세요 (기본: 200): ").strip()
        updates = int(up_str) if up_str.isdigit() else 200
        run_multi_mario_training(num_envs=8, stage="1-1", total_updates=updates, headless=True)
    elif choice == "5":
        run_multi_mario_training(num_envs=8, stage="1-2", total_updates=200, headless=False)
    elif choice == "6":
        run_multi_mario_training(num_envs=8, stage="1-4", total_updates=200, headless=False)
    elif choice == "7":
        st = input("👉 플레이할 스테이지를 입력하세요 (1-1 / 1-2 / 1-4, 기본 1-1): ").strip()
        st = st if st in ["1-1", "1-2", "1-4"] else "1-1"
        run_single_playback(stage=st, human_mode=True)
    elif choice == "0":
        print("종료합니다.")
        sys.exit(0)
    else:
        run_single_playback(stage="1-1")


def main():
    parser = argparse.ArgumentParser(description="SuperMario-MultiPPO Launcher")
    parser.add_argument("--stage", type=str, default="1-1", choices=["1-1", "1-2", "1-4", "all"], help="World stage")
    parser.add_argument("--num_envs", type=int, default=8, help="Number of parallel environments")
    parser.add_argument("--train", action="store_true", help="Launch real-time GUI 8-parallel training")
    parser.add_argument("--fast", action="store_true", help="Launch fast headless 8-parallel training")
    parser.add_argument("--play", action="store_true", help="Launch 60 FPS single champion playback")
    parser.add_argument("--multi", action="store_true", help="Launch 60 FPS 8-screen split-grid playback")
    parser.add_argument("--human", action="store_true", help="Launch manual joypad mode")
    parser.add_argument("--updates", type=int, default=300, help="Total PPO update iterations")
    parser.add_argument("--lr", type=float, default=0.00025, help="Learning rate")
    parser.add_argument("--load", type=str, default=None, help="Checkpoint load path")
    parser.add_argument("--save", type=str, default="models/best_multi_mario.pth", help="Checkpoint save path")

    args = parser.parse_args()

    if args.train:
        run_multi_mario_training(
            num_envs=args.num_envs,
            stage=args.stage,
            total_updates=args.updates,
            lr=args.lr,
            model_save_path=args.save,
            checkpoint_load_path=args.load,
            headless=False,
        )
    elif args.fast:
        run_multi_mario_training(
            num_envs=args.num_envs,
            stage=args.stage,
            total_updates=args.updates,
            lr=args.lr,
            model_save_path=args.save,
            checkpoint_load_path=args.load,
            headless=True,
        )
    elif args.multi:
        run_multi_playback(num_envs=args.num_envs, stage=args.stage, model_path=args.save)
    elif args.play:
        run_single_playback(stage=args.stage, model_path=args.save, human_mode=False)
    elif args.human:
        run_single_playback(stage=args.stage, human_mode=True)
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
