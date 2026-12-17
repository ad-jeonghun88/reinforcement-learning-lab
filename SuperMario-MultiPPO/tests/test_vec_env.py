"""
Unit tests for SuperMario-MultiPPO Vectorized Environment & Batched Agent.
"""

import sys
import os
import unittest
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from env.vec_mario_env import VectorizedMarioEnv
from models.cnn_network import MarioNatureCNN
from models.ppo_agent import MultiMarioPPOAgent


class TestVectorizedMarioPPO(unittest.TestCase):
    def setUp(self):
        self.num_envs = 4
        self.vec_env = VectorizedMarioEnv(num_envs=self.num_envs, stage="1-1")

    def test_vec_env_reset_shape(self):
        states = self.vec_env.reset()
        self.assertEqual(states.shape, (self.num_envs, 8, 84, 84), f"Expected (4, 8, 84, 84), got {states.shape}")
        self.assertTrue(np.all(np.isfinite(states)))

    def test_vec_env_step_shape(self):
        self.vec_env.reset()
        actions = [1, 2, 3, 4]
        next_states, rewards, dones, infos = self.vec_env.step(actions)

        self.assertEqual(next_states.shape, (self.num_envs, 8, 84, 84))
        self.assertEqual(rewards.shape, (self.num_envs,))
        self.assertEqual(dones.shape, (self.num_envs,))
        self.assertEqual(len(infos), self.num_envs)

    def test_batched_cnn_forward(self):
        net = MarioNatureCNN(in_channels=8, num_actions=8)
        dummy_batch = torch.randn(self.num_envs, 8, 84, 84)
        dist, value = net(dummy_batch)

        self.assertEqual(dist.logits.shape, (self.num_envs, 8))
        self.assertEqual(value.shape, (self.num_envs, 1))

    def test_multi_agent_action_selection(self):
        agent = MultiMarioPPOAgent(in_channels=8, num_actions=8, num_envs=self.num_envs)
        states = self.vec_env.reset()
        actions, log_probs, values = agent.select_actions(states)

        self.assertEqual(len(actions), self.num_envs)
        self.assertEqual(len(log_probs), self.num_envs)
        self.assertEqual(len(values), self.num_envs)

    def test_rgb_frames_for_viewer(self):
        frames = self.vec_env.get_rgb_frames()
        self.assertEqual(len(frames), self.num_envs)
        self.assertEqual(frames[0].shape, (240, 256, 3))



class TestRewardBalance(unittest.TestCase):
    def test_stuck_penalty_not_weaker_than_any_death(self):
        # Otherwise waiting for the stuck timeout beats risking a jump (stalling exploit).
        from env.mario_env import DEATH_PENALTY, PIT_DEATH_PENALTY, STUCK_PENALTY
        self.assertGreaterEqual(STUCK_PENALTY, max(DEATH_PENALTY, PIT_DEATH_PENALTY))

class TestAirMomentum(unittest.TestCase):
    """v16: releasing the d-pad or dash mid-air must not slow a dash jump down."""

    def _dash_jump_then(self, air_action):
        from env.mario_env import RetroMario11Engine
        engine = RetroMario11Engine(stage='1-1')
        engine.goombas = []
        for _ in range(20):
            engine.step(3)  # dash on the ground up to top speed
        engine.step(4)      # dash jump
        for _ in range(6):
            engine.step(air_action)
        self.assertFalse(engine.is_grounded)
        return engine.vx

    def test_no_input_in_air_keeps_speed(self):
        self.assertAlmostEqual(self._dash_jump_then(0), 2.4, places=5)

    def test_releasing_dash_in_air_keeps_speed(self):
        self.assertAlmostEqual(self._dash_jump_then(1), 2.4, places=5)

    def test_pressing_back_in_air_still_slows_down(self):
        self.assertLess(self._dash_jump_then(6), 2.4)


class TestPitClearReward(unittest.TestCase):
    """v17: landing past a gap pays PIT_CLEAR_REWARD once; falling in pays nothing."""

    def _engine_before_first_13_gap(self):
        from env.mario_env import RetroMario11Engine
        engine = RetroMario11Engine(stage='1-3')
        engine.goombas = []
        engine.x = engine.max_x_reached = 300.0  # past the first pipe, 80 px before gap 1
        return engine

    def test_landing_past_gap_pays_once(self):
        engine = self._engine_before_first_13_gap()
        while engine.x < 320.0:
            engine.step(3)          # dash
        engine.step(4)              # dash jump over gap 1 (380-455 px)
        for _ in range(120):
            engine.step(3)
        self.assertIn(0, engine.cleared_pits)
        self.assertEqual(len(engine.cleared_pits), 1)

    def test_falling_in_gap_pays_nothing(self):
        engine = self._engine_before_first_13_gap()
        for _ in range(200):
            _, done, _ = engine.step(1)  # walk straight into gap 1
            if done:
                break
        self.assertTrue(engine.is_dead)
        self.assertEqual(len(engine.cleared_pits), 0)


if __name__ == "__main__":
    unittest.main()
