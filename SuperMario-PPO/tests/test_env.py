"""
Unit tests for Mario Environment, Image Resizing, and 4-Frame Stacker.
"""

import pathlib
import unittest
import numpy as np

from env.wrappers import rgb2gray_resize84, FrameStackWrapper
from env.mario_env import RetroMario11Engine, MarioEnvironment


class TestMarioEnv(unittest.TestCase):

    def test_image_resizing_and_stacking(self):
        dummy_rgb = np.random.randint(0, 255, (240, 256, 3), dtype=np.uint8)
        gray84 = rgb2gray_resize84(dummy_rgb)

        self.assertEqual(gray84.shape, (84, 84))
        self.assertGreaterEqual(gray84.min(), 0.0)
        self.assertLessEqual(gray84.max(), 1.0)

        stacker = FrameStackWrapper(num_stack=8)
        stacked = stacker.reset(dummy_rgb)
        self.assertEqual(stacked.shape, (8, 84, 84))

        stacked_next = stacker.step(dummy_rgb)
        self.assertEqual(stacked_next.shape, (8, 84, 84))

    def test_retro_mario_engine(self):
        engine = RetroMario11Engine()
        engine.reset()

        # Step right
        r, done, info = engine.step(1)
        self.assertGreater(info["x_pos"], 40.0)
        self.assertFalse(done)

        screen = engine.render_rgb_screen()
        self.assertEqual(screen.shape, (240, 256, 3))

    def test_mario_env_step(self):
        env = MarioEnvironment()
        state = env.reset()
        self.assertEqual(state.shape, (8, 84, 84))

        next_state, reward, done, info = env.step(4)  # Dash Jump
        self.assertEqual(next_state.shape, (8, 84, 84))
        self.assertIn("x_pos", info)
        self.assertIn("progress", info)


class TestSharedWithMultiMario(unittest.TestCase):
    """The single and multi Mario projects must train on the same game, rewards and actions."""

    def test_env_files_match_multi_mario(self):
        here = pathlib.Path(__file__).resolve().parents[1] / 'env'
        multi = pathlib.Path(__file__).resolve().parents[2] / 'SuperMario-MultiPPO' / 'env'
        if not multi.is_dir():
            self.skipTest('SuperMario-MultiPPO is not next to this project')
        for name in ('mario_env.py', 'actions.py', 'wrappers.py', 'nes_mario_env.py', 'nes_reward.yaml'):
            with self.subTest(file=name):
                self.assertEqual(
                    (here / name).read_text(), (multi / name).read_text(),
                    f'env/{name} differs from SuperMario-MultiPPO: copy the changed file to both',
                )


class TestRewardScale(unittest.TestCase):
    """#15: the single agent scales rewards like the multi agent, or its policy collapses."""

    def test_default_reward_scale_matches_multi(self):
        import inspect
        from models.ppo_agent import MarioPPOAgent
        default = inspect.signature(MarioPPOAgent.__init__).parameters['reward_scale'].default
        self.assertEqual(default, 0.1)
        agent = MarioPPOAgent(in_channels=8, num_actions=8, device='cpu')
        self.assertEqual(agent.reward_scale, 0.1)


class TestNesMarioEnv(unittest.TestCase):
    """#25: the real NES game behind the same interface as the custom engine."""

    @classmethod
    def setUpClass(cls):
        try:
            import gym_super_mario_bros  # noqa: F401
        except ImportError:
            raise unittest.SkipTest('gym-super-mario-bros is not installed')
        from env.nes_mario_env import NesMarioEnvironment
        cls.env = NesMarioEnvironment(stage='1-1', frame_skip=4)

    def test_state_and_info_match_custom_engine(self):
        state = self.env.reset()
        self.assertEqual(state.shape, (8, 84, 84))
        _, _, _, info = self.env.step(1)
        for key in ('x_pos', 'flag', 'dead', 'stuck', 'score', 'time', 'progress'):
            self.assertIn(key, info)

    def test_standing_still_ends_stuck(self):
        from env.mario_env import STUCK_PENALTY
        stuck_limit_frames = self.env.reward['stuck_limit_frames']
        self.env.reset()
        for _ in range(stuck_limit_frames // self.env.frame_skip + 10):
            _, reward, done, info = self.env.step(0)  # NOOP
            if done:
                break
        self.assertTrue(info['stuck'])
        self.assertLess(reward, -STUCK_PENALTY + 1.0)

    def test_walking_into_first_goomba_dies(self):
        self.env.reset()
        for _ in range(200):
            _, _, done, info = self.env.step(1)  # walk right
            if done:
                break
        self.assertTrue(info['dead'])
        self.assertFalse(info['flag'])

    def _hold_dash_jump(self, env) -> float:
        """Keep pressing right+A+B; return the farthest x before the episode ends."""
        env.reset()
        max_x = 0.0
        for _ in range(400):
            _, _, done, info = env.step(4)  # right + A + B every step
            max_x = max(max_x, info['x_pos'])
            if done:
                break
        return max_x

    def test_auto_release_jump_clears_tall_pipes(self):
        # #32: 3rd pipe of 1-1 stands near x 736 px. Holding A through landings never jumps again.
        self.assertGreater(self._hold_dash_jump(self.env), 900.0)

    def test_without_auto_release_held_a_does_not_get_past_pipes(self):
        from env.nes_mario_env import NesMarioEnvironment
        env = NesMarioEnvironment(stage='1-1', frame_skip=4, auto_release_jump=False)
        self.assertLess(self._hold_dash_jump(env), 736.0)

    def test_a_released_action_keeps_other_buttons(self):
        from env.actions import NES_ACTIONS
        from env.nes_mario_env import A_RELEASED_ACTION
        for index, buttons in enumerate(NES_ACTIONS):
            released = NES_ACTIONS[A_RELEASED_ACTION[index]]
            self.assertNotIn('A', released)
            self.assertEqual(set(buttons) - {'A', 'NOOP'}, set(released) - {'NOOP'})

    def test_score_gain_adds_reward(self):
        # #45: stomping a goomba raises the game score by 100.
        self.env.reset()
        frame = {'x_pos': self.env.prev_x, 'y_pos': self.env.prev_y, 'status': 'small',
                 'score': self.env.prev_score}
        without_gain, _ = self.env._frame_reward(dict(frame))
        with_gain, _ = self.env._frame_reward(dict(frame, score=frame['score'] + 100))
        self.assertAlmostEqual(
            with_gain - without_gain, 100 * self.env.reward['score_per_point'], places=6)

    def test_all_stages_rejected(self):
        from env.nes_mario_env import NesMarioEnvironment
        with self.assertRaises(ValueError):
            NesMarioEnvironment(stage='all')


class TestConfig(unittest.TestCase):
    """#27: settings come from config.yaml; command-line values override them."""

    def test_default_config_loads(self):
        from config import load_config
        config = load_config()
        self.assertEqual(config['ppo']['reward_scale'], 0.1)
        self.assertEqual(config['train']['frame_skip'], 4)

    def test_missing_key_is_reported(self):
        import tempfile
        from config import load_config
        with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as broken:
            broken.write('train: {}\nppo: {}\n')
        with self.assertRaises(ValueError) as caught:
            load_config(broken.name)
        self.assertIn('ppo.lr', str(caught.exception))

    def test_override_ignores_unset_values(self):
        from config import override
        merged = override({'stage': '1-1', 'epochs': 300}, stage='1-3', epochs=None)
        self.assertEqual(merged, {'stage': '1-3', 'epochs': 300})


class TestSnapshotsAndVideos(unittest.TestCase):
    """#29: a model every N training games, and one video per saved model."""

    def test_snapshot_points(self):
        from config import snapshot_path
        cfg = {'snapshot_every': 500, 'snapshot_dir': '', 'save': 'models/best_mario_nes_11.pth'}
        self.assertEqual(
            snapshot_path(cfg, 0), pathlib.Path('models/snapshots/best_mario_nes_11/ep_00000.pth'))
        self.assertEqual(snapshot_path(cfg, 1000).name, 'ep_01000.pth')
        self.assertIsNone(snapshot_path(cfg, 499))
        self.assertIsNone(snapshot_path({**cfg, 'snapshot_every': 0}, 500))

    def test_record_one_video(self):
        import shutil
        import tempfile
        if shutil.which('ffmpeg') is None:
            self.skipTest('ffmpeg is not installed')
        from env.mario_env import MarioEnvironment
        from models.ppo_agent import MarioPPOAgent
        from record_videos import record_snapshot, snapshot_files
        with tempfile.TemporaryDirectory() as folder:
            folder = pathlib.Path(folder)
            MarioPPOAgent(in_channels=8, num_actions=8, device='cpu').save(str(folder / 'ep_00000.pth'))
            snapshots = snapshot_files(folder)
            self.assertEqual([games for games, _ in snapshots], [0])
            env = MarioEnvironment(stage='1-1', frame_skip=4)
            out_path = folder / 'ep_00000.mp4'
            results = record_snapshot(
                snapshots[0][1], 0, env, out_path, episodes=1, deterministic=False, seed=0, fps=15)
            self.assertEqual(len(results), 1)
            self.assertGreater(out_path.stat().st_size, 0)

    def test_multi_snapshots_are_listed_in_updates(self):
        # #47: the multi trainer saves upd_XXXX.pth (PPO updates, not games).
        import tempfile
        from record_videos import snapshot_files, snapshot_unit
        with tempfile.TemporaryDirectory() as folder:
            folder = pathlib.Path(folder)
            for name in ('upd_0050.pth', 'upd_0000.pth', 'notes.pth'):
                (folder / name).write_bytes(b'')
            snapshots = snapshot_files(folder)
            self.assertEqual([count for count, _ in snapshots], [0, 50])
            self.assertEqual(snapshot_unit(snapshots[1][1]), 'updates')
            self.assertEqual(snapshot_unit(folder / 'ep_00500.pth'), 'training games')


if __name__ == "__main__":
    unittest.main()


class TestKoreanInputKeys(unittest.TestCase):
    """#37: hotkeys must work while the macOS Korean input source is active."""

    @classmethod
    def setUpClass(cls):
        import os
        os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
        import pygame
        pygame.init()
        cls.pygame = pygame

    def test_hangul_keycode_matches_by_scancode(self):
        from gui.keys import match_key
        pg = self.pygame
        # Korean 2-Set: the H key arrives as 'ㅗ' with the H scancode.
        event = pg.event.Event(pg.KEYDOWN, key=ord('ㅗ'), scancode=pg.KSCAN_H)
        self.assertTrue(match_key(event, pg.K_h, pg.KSCAN_H))
        self.assertFalse(match_key(event, pg.K_r, pg.KSCAN_R))

    def test_latin_keycode_still_matches(self):
        from gui.keys import match_key
        pg = self.pygame
        event = pg.event.Event(pg.KEYDOWN, key=pg.K_s, scancode=pg.KSCAN_S)
        self.assertTrue(match_key(event, pg.K_s, pg.KSCAN_S))
