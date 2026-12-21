"""
Records one MP4 per training snapshot (models saved every `snapshot_every` games), so a talk can
show Mario getting better as training goes on.

    python record_videos.py --snapshot-dir models/snapshots/best_mario_nes_11 --nes --concat

Needs ffmpeg on PATH. Uses the game, stage and frame skip from config.yaml unless given.
"""

import argparse
import pathlib
import re
import subprocess
from typing import Final

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from config import load_config, override
from env.actions import ACTIONS_NAMES
from env.mario_env import MarioEnvironment
from models.ppo_agent import MarioPPOAgent

NES_FPS: Final = 60
VIDEO_SCALE: Final = 3            # 256x240 game screen -> 768x720 video
END_HOLD_SEC: Final = 1.0         # keep the last frame (with the result) on screen this long
LABEL_FONT_SIZE: Final = 22
LABEL_HEIGHT_PX: Final = 34
# ep_00500.pth: single trainer, after 500 games. upd_0500.pth: multi trainer, after 500 PPO updates.
SNAPSHOT_PATTERN: Final = re.compile(r'^(ep|upd)_(\d+)\.pth$')
SNAPSHOT_UNITS: Final = {'ep': 'training games', 'upd': 'updates'}


def snapshot_files(folder: pathlib.Path) -> list[tuple[int, pathlib.Path]]:
    """Snapshots in a folder as (training games or updates, path), oldest first."""
    found = []
    for path in folder.glob('*.pth'):
        match = SNAPSHOT_PATTERN.match(path.name)
        if match:
            found.append((int(match.group(2)), path))
    return sorted(found)


def snapshot_unit(path: pathlib.Path) -> str:
    """'training games' for single-trainer snapshots, 'updates' for multi-trainer ones."""
    match = SNAPSHOT_PATTERN.match(path.name)
    return SNAPSHOT_UNITS[match.group(1)] if match else SNAPSHOT_UNITS['ep']


def _label_font() -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=LABEL_FONT_SIZE)
    except TypeError:  # Pillow < 10.1 has no sized default font
        return ImageFont.load_default()


def _frame_with_label(rgb: np.ndarray, text: str, font: ImageFont.ImageFont) -> bytes:
    height, width = rgb.shape[:2]
    image = Image.fromarray(rgb).resize((width * VIDEO_SCALE, height * VIDEO_SCALE), Image.NEAREST)
    canvas = Image.new('RGB', (image.width, image.height + LABEL_HEIGHT_PX), (0, 0, 0))
    canvas.paste(image, (0, LABEL_HEIGHT_PX))
    ImageDraw.Draw(canvas).text((10, 5), text, fill=(255, 255, 255), font=font)
    return canvas.tobytes()


def _result_text(info: dict) -> str:
    if info.get('flag'):
        return 'CLEAR'
    if info.get('dead'):
        return 'DEAD'
    if info.get('stuck'):
        return 'STUCK'
    return 'TIME UP'


def record_snapshot(
    model_path: pathlib.Path, games: int, env, out_path: pathlib.Path, episodes: int,
    deterministic: bool, seed: int, fps: int,
) -> list[str]:
    """Play `episodes` games with one snapshot and write them to one MP4.

    Returns:
        The result of each game ('CLEAR', 'DEAD', 'STUCK' or 'TIME UP').

    Raises:
        SystemExit: if the model cannot be loaded or ffmpeg fails.
    """
    agent = MarioPPOAgent(in_channels=8, num_actions=len(ACTIONS_NAMES), device='cpu')
    if not agent.load(str(model_path)):
        raise SystemExit(f'cannot load {model_path}')
    torch.manual_seed(seed)  # same sampling noise for every snapshot, so videos compare fairly
    font = _label_font()
    unit = snapshot_unit(model_path)

    height, width = env.current_rgb_frame.shape[:2]
    size = f'{width * VIDEO_SCALE}x{height * VIDEO_SCALE + LABEL_HEIGHT_PX}'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = subprocess.Popen(
        ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', size,
         '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(out_path)],
        stdin=subprocess.PIPE)
    results = []
    for game in range(1, episodes + 1):
        state = env.reset()
        info: dict = {'x_pos': 0.0}
        done = False
        while not done:
            label = f'after {games} {unit} | try {game}/{episodes} | x {info["x_pos"]:.0f}'
            ffmpeg.stdin.write(_frame_with_label(env.current_rgb_frame, label, font))
            action, _, _ = agent.select_action(state, deterministic=deterministic)
            state, _, done, info = env.step(int(action))
        results.append(_result_text(info))
        last = _frame_with_label(
            env.current_rgb_frame,
            f'after {games} {unit} | try {game}/{episodes} | {results[-1]} at x {info["x_pos"]:.0f}',
            font)
        for _ in range(int(END_HOLD_SEC * fps)):
            ffmpeg.stdin.write(last)
    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        raise SystemExit(f'ffmpeg failed writing {out_path}')
    return results


def concat_videos(videos: list[pathlib.Path], out_path: pathlib.Path):
    """Join MP4s with the same size and codec into one file."""
    list_file = out_path.with_suffix('.txt')
    list_file.write_text(''.join(f"file '{video.resolve()}'\n" for video in videos))
    subprocess.run(
        ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(list_file),
         '-c', 'copy', str(out_path)], check=True)
    list_file.unlink()


def main():
    parser = argparse.ArgumentParser(description='Record one MP4 per training snapshot')
    parser.add_argument('--snapshot-dir', required=True, help='Folder with ep_XXXXX.pth (single) or upd_XXXX.pth (multi) files')
    parser.add_argument('--out-dir', default=None, help='Default: recordings/<snapshot folder name>')
    parser.add_argument('--episodes', type=int, default=1, help='Games to record per snapshot')
    parser.add_argument('--deterministic', action='store_true',
                        help='Always take the most likely action (default: sample, as in training)')
    parser.add_argument('--seed', type=int, default=0, help='Sampling seed, same for every snapshot')
    parser.add_argument('--concat', action='store_true', help='Also join all videos into all.mp4')
    parser.add_argument('--config', default=None, help='Settings file (default: config.yaml)')
    parser.add_argument('--stage', default=None, choices=['1-1', '1-2', '1-3', '1-4'])
    parser.add_argument('--frame-skip', type=int, default=None)
    parser.add_argument('--nes', action='store_true', default=None, help='Real NES game')
    args = parser.parse_args()

    config = load_config(args.config)
    train_cfg = override(config['train'], stage=args.stage, frame_skip=args.frame_skip, nes=args.nes)
    snapshot_dir = pathlib.Path(args.snapshot_dir)
    snapshots = snapshot_files(snapshot_dir)
    if not snapshots:
        raise SystemExit(f'no ep_XXXXX.pth / upd_XXXX.pth files in {snapshot_dir}')
    out_dir = pathlib.Path(args.out_dir or pathlib.Path('recordings') / snapshot_dir.name)

    if train_cfg['nes']:
        from env.nes_mario_env import NesMarioEnvironment
        env = NesMarioEnvironment(
            stage=train_cfg['stage'], frame_skip=train_cfg['frame_skip'],
            auto_release_jump=train_cfg['nes_auto_release_jump'])
    else:
        env = MarioEnvironment(stage=train_cfg['stage'], frame_skip=train_cfg['frame_skip'])
    fps = max(1, NES_FPS // train_cfg['frame_skip'])  # one video frame per action = real speed

    videos = []
    for games, path in snapshots:
        out_path = out_dir / f'{path.stem}.mp4'
        results = record_snapshot(
            path, games, env, out_path, args.episodes, args.deterministic, args.seed, fps)
        videos.append(out_path)
        print(f'🎬 {games:5d} {snapshot_unit(path)}: {", ".join(results)} -> {out_path}', flush=True)
    if args.concat:
        concat_videos(videos, out_dir / 'all.mp4')
        print(f'🎬 all snapshots -> {out_dir / "all.mp4"}', flush=True)


if __name__ == '__main__':
    main()
