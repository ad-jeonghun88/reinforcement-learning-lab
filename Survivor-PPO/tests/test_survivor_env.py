"""
Unit tests for Survivor-PPO Environment, Weapons, and Neural Network.
"""

import sys
import os
import unittest
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from env.survivor_env import SurvivorEnvironment
from env.weapons import MagicWand, GarlicAura, SpinningOrbs
from models.survivor_net import SurvivorActorCritic
from models.ppo_agent import SurvivorPPOAgent


class TestSurvivorPPO(unittest.TestCase):
    def setUp(self):
        self.env = SurvivorEnvironment()

    def test_env_observation_shape(self):
        obs = self.env.reset()
        self.assertIsInstance(obs, np.ndarray)
        self.assertEqual(obs.shape, (64,), f"Expected observation shape (64,), got {obs.shape}")
        self.assertTrue(np.all(np.isfinite(obs)), "Observation contains NaN or Inf")

    def test_env_step_all_actions(self):
        self.env.reset()
        for act in range(9):
            obs, reward, done, info = self.env.step(act)
            self.assertEqual(obs.shape, (64,))
            self.assertIsInstance(reward, float)
            self.assertIsInstance(done, bool)
            self.assertIn("time_alive", info)
            self.assertIn("kill_count", info)
            self.assertIn("hp", info)

    def test_weapons_system(self):
        wand = MagicWand()
        self.assertEqual(wand.level, 1)
        garlic = GarlicAura()
        self.assertEqual(garlic.level, 1)
        orbs = SpinningOrbs()
        self.assertEqual(len(orbs.get_orb_positions(400, 300)), 2)

    def test_neural_network_forward(self):
        net = SurvivorActorCritic(in_features=64, num_actions=9)
        dummy_batch = torch.randn(4, 64)
        logits, value = net(dummy_batch)

        self.assertEqual(logits.shape, (4, 9), f"Expected logits shape (4, 9), got {logits.shape}")
        self.assertEqual(value.shape, (4, 1), f"Expected value shape (4, 1), got {value.shape}")
        self.assertTrue(torch.all(logits >= -5.0) and torch.all(logits <= 5.0), "Logits exceed clamping range")

    def test_ppo_agent_action_and_train(self):
        agent = SurvivorPPOAgent(in_features=64, num_actions=9)
        obs = self.env.reset()
        action, log_prob, val = agent.select_action(obs)

        self.assertIn(action, list(range(9)))
        self.assertIsInstance(log_prob, float)
        self.assertIsInstance(val, float)

        # Push fake memory transitions
        for _ in range(40):
            agent.memory.push(obs, action, log_prob, 1.0, False, val)

        loss = agent.train()
        self.assertIsInstance(loss, float)


class TestSurvivalFirstRewards(unittest.TestCase):
    """#53: dying must cost more than any gem is worth."""

    def test_death_costs_more_than_the_best_gem(self):
        from env import survivor_env as se
        red_gem_value = 10
        best_gem = se.GEM_REWARD_PER_VALUE * red_gem_value + se.GEM_REWARD_BASE + se.LEVEL_UP_REWARD
        self.assertGreater(se.DEATH_PENALTY, best_gem)

    def test_a_minute_alive_beats_a_blue_gem(self):
        from env import survivor_env as se
        steps_per_minute = 30 * 60
        blue_gem = se.GEM_REWARD_PER_VALUE * 1 + se.GEM_REWARD_BASE
        self.assertGreater(se.SURVIVAL_REWARD_PER_STEP * steps_per_minute, blue_gem)


if __name__ == "__main__":
    unittest.main()
