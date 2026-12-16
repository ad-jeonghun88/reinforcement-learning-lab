"""
Survivor-PPO: Unified Interactive Menu Launcher & CLI Entry Point.
"""

import sys
import argparse
from train import run_survivor_training
from play import run_playback


def interactive_menu():
    print("\n" + "=" * 68)
    print("🧛  Survivor-PPO: 360° 탄막 뱀파이어 서바이벌 딥 강화학습")
    print("=" * 68)
    print(" [1] 🏃  60 FPS 챔피언 서바이버 AI 자율 생존 시연 (play.py)")
    print(" [2] 🧠  실시간 GUI PPO 훈련 (train.py)")
    print(" [3] ⚡  초고속 백그라운드 무화면 훈련 (train.py --headless)")
    print(" [4] 🎓  기존 챔피언 모델 기반 추가 파인튜닝 (Fine-Tuning)")
    print(" [5] 🎮  수동 키보드(WASD / 방향키) 플레이 모드")
    print(" [0] ❌  종료")
    print("=" * 68)

    choice = input("👉 실행할 모드 번호를 입력하세요 (기본: 1): ").strip()
    if choice == "2":
        ep_str = input("👉 학습시킬 에포크(훈련 횟수)를 입력하세요 (기본: 300): ").strip()
        epochs = int(ep_str) if ep_str.isdigit() else 300
        run_survivor_training(episodes=epochs, headless=False)
    elif choice == "3":
        ep_str = input("👉 학습시킬 에포크(훈련 횟수)를 입력하세요 (기본: 300): ").strip()
        epochs = int(ep_str) if ep_str.isdigit() else 300
        run_survivor_training(episodes=epochs, headless=True)
    elif choice == "4":
        ep_str = input("👉 파인튜닝 에포크 수를 입력하세요 (기본: 150): ").strip()
        epochs = int(ep_str) if ep_str.isdigit() else 150
        run_survivor_training(episodes=epochs, lr=0.00008, checkpoint_load_path="models/champion_survivor.pth", headless=False)
    elif choice == "5":
        run_playback(human_mode=True)
    elif choice == "0":
        print("종료합니다.")
        sys.exit(0)
    else:
        run_playback()


def main():
    parser = argparse.ArgumentParser(description="Survivor-PPO 360° Launcher")
    parser.add_argument("--train", action="store_true", help="Launch real-time GUI training")
    parser.add_argument("--fast", action="store_true", help="Launch fast headless training")
    parser.add_argument("--play", action="store_true", help="Launch 60 FPS autonomous playback")
    parser.add_argument("--human", action="store_true", help="Launch manual joypad mode")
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
    parser.add_argument("--load", type=str, default=None, help="Base model checkpoint path")
    parser.add_argument("--save", type=str, default="models/best_survivor.pth", help="Checkpoint save path")

    args = parser.parse_args()

    if args.train:
        run_survivor_training(episodes=args.epochs, lr=args.lr, model_save_path=args.save, checkpoint_load_path=args.load, headless=False)
    elif args.fast:
        run_survivor_training(episodes=args.epochs, lr=args.lr, model_save_path=args.save, checkpoint_load_path=args.load, headless=True)
    elif args.play:
        run_playback(model_path=args.save, human_mode=False)
    elif args.human:
        run_playback(human_mode=True)
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
