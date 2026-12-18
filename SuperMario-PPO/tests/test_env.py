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


if __name__ == "__main__":
    unittest.main()
