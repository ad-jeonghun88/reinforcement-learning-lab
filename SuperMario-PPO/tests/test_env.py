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
        for name in ('mario_env.py', 'actions.py', 'wrappers.py'):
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
        self.env.reset()
        for _ in range(100):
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
            broken.write('train: {}\nppo: {}\nnes_reward: {}\n')
        with self.assertRaises(ValueError) as caught:
            load_config(broken.name)
        self.assertIn('ppo.lr', str(caught.exception))

    def test_override_ignores_unset_values(self):
        from config import override
        merged = override({'stage': '1-1', 'epochs': 300}, stage='1-3', epochs=None)
        self.assertEqual(merged, {'stage': '1-3', 'epochs': 300})


if __name__ == "__main__":
    unittest.main()
