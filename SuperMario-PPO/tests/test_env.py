"""
Unit tests for Mario Environment, Image Resizing, and 4-Frame Stacker.
"""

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
        self.assertEqual(state.shape, (4, 84, 84))

        next_state, reward, done, info = env.step(4)  # Dash Jump
        self.assertEqual(next_state.shape, (4, 84, 84))
        self.assertIn("x_pos", info)
        self.assertIn("progress", info)


if __name__ == "__main__":
    unittest.main()
