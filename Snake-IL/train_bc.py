"""
Behavior cloning: learn to pick the same action a human picked in the same situation.
This is plain supervised learning on (state, action) pairs from demos/ - no reward is used.

    python train_bc.py                  # all demos -> models/bc_snake.pth
    python train_bc.py --epochs 300
"""

import argparse
import pathlib
from typing import Final

import numpy as np
import torch
from torch import nn

from env.snake_env import ACTION_NAMES, STATE_SIZE, SnakeEnvironment
from models.policy_net import SnakePolicy

HERE: Final = pathlib.Path(__file__).resolve().parent
DEMO_DIR: Final = HERE / 'demos'
DEFAULT_MODEL: Final = HERE / 'models' / 'bc_snake.pth'
VALIDATION_SHARE: Final = 0.2
EVAL_GAMES: Final = 20


def load_demos(folder: pathlib.Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """(states, actions) per recorded game, oldest first."""
    games = []
    for path in sorted(folder.glob('demo_*.npz')):
        data = np.load(path)
        games.append((data['states'], data['actions']))
    return games


def split_games(games, validation_share: float = VALIDATION_SHARE):
    """Hold out whole games (not random steps) so validation measures unseen play."""
    held_out = max(1, int(round(len(games) * validation_share))) if len(games) >= 2 else 0
    train, validation = games[:len(games) - held_out], games[len(games) - held_out:]

    def stack(part):
        if not part:
            return np.zeros((0, STATE_SIZE), np.float32), np.zeros(0, np.int64)
        return np.concatenate([s for s, _ in part]), np.concatenate([a for _, a in part])
    return stack(train), stack(validation)


def accuracy(policy: SnakePolicy, states: np.ndarray, actions: np.ndarray) -> float:
    if len(actions) == 0:
        return float('nan')
    with torch.no_grad():
        predicted = policy(torch.as_tensor(states)).argmax(dim=1).numpy()
    return float((predicted == actions).mean())


def play_games(policy: SnakePolicy, games: int = EVAL_GAMES, seed: int = 0) -> list[int]:
    """Scores of `games` games played by always taking the most likely action."""
    env = SnakeEnvironment(seed=seed)
    scores = []
    for _ in range(games):
        state, done, info = env.reset(), False, {}
        while not done:
            state, _, done, info = env.step(int(policy.probabilities(state).argmax()))
        scores.append(info['score'])
    return scores


def train(
    games, epochs: int, lr: float, batch_size: int, seed: int = 0,
) -> tuple[SnakePolicy, dict]:
    torch.manual_seed(seed)
    (train_x, train_y), (val_x, val_y) = split_games(games)
    if len(train_y) == 0:
        raise SystemExit('no demos: record some games with record_demos.py first')
    policy = SnakePolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    # Most moves go straight; weight the rarer turns up so the model does not just learn "straight".
    counts = np.bincount(train_y, minlength=len(ACTION_NAMES)).astype(np.float32)
    weights = torch.as_tensor(counts.sum() / np.maximum(counts, 1.0) / len(counts))
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    x, y = torch.as_tensor(train_x), torch.as_tensor(train_y)
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(y))
        policy.train()
        for start in range(0, len(y), batch_size):
            batch = order[start:start + batch_size]
            loss = loss_fn(policy(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            policy.eval()
            print(f'에포크 {epoch:4d}/{epochs} | 손실 {loss.item():.4f} | '
                  f'학습 정확도 {accuracy(policy, train_x, train_y):5.1%} | '
                  f'검증 정확도 {accuracy(policy, val_x, val_y):5.1%}', flush=True)
    policy.eval()
    meta = {
        'games': len(games),
        'train_steps': int(len(train_y)),
        'validation_steps': int(len(val_y)),
        'validation_accuracy': accuracy(policy, val_x, val_y),
        'action_counts': counts.astype(int).tolist(),
    }
    return policy, meta


def main():
    parser = argparse.ArgumentParser(description='Behavior cloning from recorded Snake games')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--save', type=str, default=str(DEFAULT_MODEL))
    args = parser.parse_args()

    games = load_demos(DEMO_DIR)
    human_scores = [int(np.load(p)['score']) for p in sorted(DEMO_DIR.glob('demo_*.npz'))]
    print(f'기록 {len(games)}판, {sum(len(a) for _, a in games):,}스텝 '
          f'(사람 평균 점수 {np.mean(human_scores) if human_scores else 0:.1f})', flush=True)
    policy, meta = train(games, args.epochs, args.lr, args.batch_size)
    counts = ', '.join(f'{name} {n}' for name, n in zip(ACTION_NAMES, meta['action_counts']))
    print(f'행동 분포: {counts}', flush=True)

    scores = play_games(policy)
    meta['ai_scores'] = scores
    meta['human_mean_score'] = float(np.mean(human_scores)) if human_scores else 0.0
    policy.save(args.save, meta)
    print(f'AI {len(scores)}판: 평균 점수 {np.mean(scores):.1f} (최고 {max(scores)}) | '
          f'사람 평균 {meta["human_mean_score"]:.1f} -> 저장: {args.save}', flush=True)


if __name__ == '__main__':
    main()
