"""
Imitation learning vs DQN: mean score against the number of games each method needed.

    python plot_compare.py      # reads logs/dqn_curve.json, writes logs/il_vs_rl.png

The imitation models are evaluated on the same boards as the DQN curve. Their x position is the
number of human games they learned from.
"""

import json
import pathlib
from typing import Final

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from models.policy_net import SnakePolicy  # noqa: E402
from train_bc import DEMO_DIR, play_games  # noqa: E402
from train_dqn import DEFAULT_CURVE, EVAL_GAMES  # noqa: E402

HERE: Final = pathlib.Path(__file__).resolve().parent
OUTPUT: Final = HERE / 'logs' / 'il_vs_rl.png'
KOREAN_FONTS: Final = ['AppleGothic', 'Malgun Gothic', 'NanumGothic']


def imitation_points() -> list[tuple[str, int, float]]:
    """(label, human games learned from, mean score) for every imitation model found."""
    points = []
    for path in sorted((HERE / 'models').glob('bc_snake*.pth')):
        policy, meta = SnakePolicy.load(path)
        score = float(np.mean(play_games(policy, games=EVAL_GAMES)))
        points.append((path.name, int(meta.get('games', 0)), score))
    return sorted(points, key=lambda p: p[1])


def main():
    plt.rcParams['font.family'] = KOREAN_FONTS + ['sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    curve = json.loads(pathlib.Path(DEFAULT_CURVE).read_text())
    human_scores = [int(np.load(p)['score']) for p in sorted(DEMO_DIR.glob('demo_*.npz'))]

    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=120)
    ax.plot([c['games'] for c in curve], [c['eval_mean'] for c in curve], color='#2a7de1',
            linewidth=2.2, label='강화학습 DQN (보상만 보고 스스로)')
    points = imitation_points()
    for label, games, score in points:
        ax.scatter([games], [score], s=110, color='#e8590c', zorder=5)
        ax.annotate(f'모방학습\n사람 {games}판 → {score:.1f}점', (games, score),
                    textcoords='offset points', xytext=(10, -28), fontsize=10, color='#c2410c')
    if human_scores:
        ax.axhline(np.mean(human_scores), color='#6b7280', linestyle='--', linewidth=1.2,
                   label=f'사람 평균 점수 ({len(human_scores)}판 기록)')
    ax.set_xlabel('학습에 쓴 게임 판 수')
    ax.set_ylabel(f'평균 점수 (같은 {EVAL_GAMES}판, 가장 높은 행동만)')
    ax.set_title('같은 게임 · 같은 입력 · 같은 신경망: 모방학습 vs 강화학습')
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend(loc='lower right')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT)
    for label, games, score in points:
        print(f'모방학습 {label}: 사람 {games}판 → 평균 {score:.1f}')
    reached = {c['games']: c['eval_mean'] for c in curve}
    print('DQN: ' + ', '.join(f'{g}판 {s:.1f}' for g, s in list(reached.items())[::5]))
    print(f'그래프: {OUTPUT}')


if __name__ == '__main__':
    main()
