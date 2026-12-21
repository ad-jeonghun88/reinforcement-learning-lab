"""
Loads SuperMario-PPO settings from config.yaml (training, PPO and real-NES reward values).
"""

import pathlib
from typing import Any, Final

import yaml

DEFAULT_CONFIG_PATH: Final = pathlib.Path(__file__).resolve().parent / 'config.yaml'

REQUIRED_KEYS: Final = {
    'train': (
        'stage', 'epochs', 'frame_skip', 'nes', 'headless', 'save', 'min_rollout_steps',
        'snapshot_every', 'snapshot_dir', 'nes_auto_release_jump',
    ),
    'ppo': (
        'lr', 'gamma', 'gae_lambda', 'clip_epsilon', 'epochs_per_update', 'batch_size',
        'reward_scale', 'value_coef', 'entropy_coef', 'max_grad_norm',
    ),
    'nes_reward': (
        'progress_per_px', 'velocity_per_px', 'min_forward_px', 'not_moving_cost',
        'no_progress_cost', 'new_max_x_margin_px', 'ground_run', 'mushroom', 'super_hit',
        'death', 'stuck', 'stuck_limit_frames', 'clear', 'clear_super',
    ),
}


def load_config(path: str | pathlib.Path | None = None) -> dict[str, dict[str, Any]]:
    """Read and check a config file.

    Args:
        path: YAML file. None reads config.yaml next to this module.

    Returns:
        Sections 'train', 'ppo' and 'nes_reward' as dicts.

    Raises:
        ValueError: if a section or key is missing.
    """
    config_path = pathlib.Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open(encoding='utf-8') as config_file:
        config = yaml.safe_load(config_file) or {}
    missing = [
        f'{section}.{key}'
        for section, keys in REQUIRED_KEYS.items()
        for key in keys
        if key not in (config.get(section) or {})
    ]
    if missing:
        raise ValueError(f'{config_path}: missing settings {", ".join(missing)}')
    return config


def snapshot_path(train_cfg: dict[str, Any], episode: int) -> pathlib.Path | None:
    """Where to save the model after `episode` training games, or None if not a snapshot point.

    Episode 0 (before any training) is always a snapshot point when snapshots are on.
    """
    every = int(train_cfg['snapshot_every'])
    if every <= 0 or episode % every != 0:
        return None
    folder = train_cfg['snapshot_dir'] or (
        pathlib.Path('models') / 'snapshots' / pathlib.Path(train_cfg['save']).stem)
    return pathlib.Path(folder) / f'ep_{episode:05d}.pth'


def override(section: dict[str, Any], **values: Any) -> dict[str, Any]:
    """Return a copy of a config section with every non-None value replaced (CLI wins)."""
    merged = dict(section)
    merged.update({key: value for key, value in values.items() if value is not None})
    return merged
