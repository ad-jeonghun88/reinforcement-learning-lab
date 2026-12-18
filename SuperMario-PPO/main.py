"""
SuperMario-PPO: Unified Interactive Multi-Stage Launcher & CLI Entry Point.
"""

import sys
import argparse
from train import run_mario_training
from play import run_playback


def interactive_menu():
    print("\n" + "=" * 68)
    print("🍄  SuperMario-PPO: 1985 NES 슈퍼마리오 멀티 스테이지 전이 강화학습")
    print("=" * 68)
    print(" [1] 🏃  60 FPS 1-1 초원 스테이지 자율 플레이 시연 (play.py)")
    print(" [2] 🚇  60 FPS 1-2 지하 동굴 스테이지 자율 플레이 (play.py --stage 1-2)")
    print(" [3] 🏰  60 FPS 1-4 용암 쿠파성 스테이지 자율 플레이 (play.py --stage 1-4)")
    print(" [4] 🧠  실시간 GUI 1-1 스테이지 CNN PPO 훈련 (train.py)")
    print(" [5] 🎓  기존 챔피언 뇌로 1-2 지하 동굴 전이 훈련 (train.py --stage 1-2)")
    print(" [6] 👑  기존 챔피언 뇌로 1-4 쿠파성 전이 훈련 (train.py --stage 1-4)")
    print(" [7] ⚡  초고속 백그라운드 무화면 훈련 (train.py --headless)")
    print(" [8] 🎮  수동 키보드 조이패드 플레이 모드 (직접 조작)")
    print(" [0] ❌  종료")
    print("=" * 68)

    choice = input("👉 실행할 모드 번호를 입력하세요 (기본: 1): ").strip()
    if choice == "2":
        run_playback(stage="1-2")
    elif choice == "3":
        run_playback(stage="1-4")
    elif choice == "4":
        run_mario_training(stage="1-1", episodes=300, headless=False)
    elif choice == "5":
        run_mario_training(stage="1-2", episodes=300, headless=False)
    elif choice == "6":
        run_mario_training(stage="1-4", episodes=300, headless=False)
    elif choice == "7":
        ep_str = input("👉 학습시킬 에포크 수를 입력하세요 (기본: 300): ").strip()
        epochs = int(ep_str) if ep_str.isdigit() else 300
        run_mario_training(stage="1-1", episodes=epochs, headless=True)
    elif choice == "8":
        st = input("👉 플레이할 스테이지를 입력하세요 (1-1 / 1-2 / 1-4, 기본 1-1): ").strip()
        st = st if st in ["1-1", "1-2", "1-4"] else "1-1"
        run_playback(stage=st, human_mode=True)
    elif choice == "0":
        print("종료합니다.")
        sys.exit(0)
    else:
        run_playback(stage="1-1")


def main():
    parser = argparse.ArgumentParser(description="SuperMario-PPO Launcher")
    parser.add_argument("--stage", type=str, default="1-1", choices=["1-1", "1-2", "1-3", "1-4", "all"], help="World stage")
    parser.add_argument("--train", action="store_true", help="Launch real-time GUI training")
    parser.add_argument("--fast", action="store_true", help="Launch fast headless training")
    parser.add_argument("--play", action="store_true", help="Launch 60 FPS autonomous playback")
    parser.add_argument("--human", action="store_true", help="Launch manual joypad mode")
    parser.add_argument("--epochs", type=int, default=300, help="Total training epochs")
    parser.add_argument("--lr", type=float, default=0.00025, help="Learning rate (e.g. 0.00005 for fine-tuning)")
    parser.add_argument("--load", type=str, default=None, help="Base model checkpoint path to fine-tune from")
    parser.add_argument("--save", type=str, default="models/best_mario.pth", help="Model checkpoint save path")

    args = parser.parse_args()

    if args.train:
        run_mario_training(
            stage=args.stage,
            episodes=args.epochs,
            lr=args.lr,
            model_save_path=args.save,
            checkpoint_load_path=args.load,
            headless=False,
        )
    elif args.fast:
        run_mario_training(
            stage=args.stage,
            episodes=args.epochs,
            lr=args.lr,
            model_save_path=args.save,
            checkpoint_load_path=args.load,
            headless=True,
        )
    elif args.play:
        run_playback(stage=args.stage, model_path=args.save, human_mode=False)
    elif args.human:
        run_playback(stage=args.stage, human_mode=True)
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
