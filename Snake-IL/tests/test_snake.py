"""
Tests for the Snake game rules, the arrow-key -> relative action mapping and behavior cloning.
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from env.snake_env import Action, SnakeEnvironment, relative_action, turn  # noqa: E402


class TestSnakeRules(unittest.TestCase):
    def setUp(self):
        self.env = SnakeEnvironment(grid_size=10, seed=0)

    def test_eating_food_grows_by_one(self):
        head_x, head_y = self.env.body[0]
        self.env.food = (head_x + 1, head_y)  # right in front (heading right)
        _, reward, done, info = self.env.step(Action.STRAIGHT)
        self.assertFalse(done)
        self.assertGreater(reward, 0)
        self.assertEqual(info['length'], 4)
        self.assertEqual(info['score'], 1)

    def test_wall_ends_the_game(self):
        done, info = False, {}
        for _ in range(20):
            _, _, done, info = self.env.step(Action.STRAIGHT)
            if done:
                break
        self.assertTrue(done)
        self.assertEqual(info['cause'], 'wall')

    def test_turning_into_own_body_ends_the_game(self):
        self.env.body = [(5, 5), (4, 5), (4, 6), (5, 6), (6, 6), (6, 5)]
        self.env.heading = 1  # right; turning right (down) hits (5, 6)
        self.env.food = (0, 0)
        _, _, done, info = self.env.step(Action.RIGHT)
        self.assertTrue(done)
        self.assertEqual(info['cause'], 'body')

    def test_state_marks_danger_ahead_at_the_wall(self):
        self.env.body = [(9, 5), (8, 5), (7, 5)]
        self.env.heading = 1  # right, wall ahead
        self.assertEqual(self.env.state()[0], 1.0)

    def test_circling_without_eating_ends_as_loop(self):
        self.env.food = (0, 0)
        done, info, steps = False, {}, 0
        while not done:
            _, _, done, info = self.env.step(Action.RIGHT)  # spin in a 2x2 square
            steps += 1
        self.assertEqual(info['cause'], 'loop')
        self.assertLessEqual(steps, 8)


class TestArrowKeys(unittest.TestCase):
    def test_arrow_to_relative_action(self):
        right = 1
        self.assertEqual(relative_action(right, 2), Action.RIGHT)     # down arrow
        self.assertEqual(relative_action(right, 0), Action.LEFT)      # up arrow
        self.assertEqual(relative_action(right, 1), Action.STRAIGHT)  # same direction
        self.assertEqual(relative_action(right, 3), Action.STRAIGHT)  # cannot reverse

    def test_turn_back_and_forth(self):
        self.assertEqual(turn(turn(0, Action.RIGHT), Action.LEFT), 0)


class TestBehaviorCloning(unittest.TestCase):
    def test_learns_a_simple_teacher(self):
        # Teacher: avoid danger ahead by turning to the safe side, otherwise go straight.
        from train_bc import accuracy, train
        env = SnakeEnvironment(seed=1)
        games = []
        for _ in range(30):
            states, actions = [], []
            state, done = env.reset(), False
            while not done and len(actions) < 200:
                if state[0] and not state[1]:
                    action = Action.RIGHT
                elif state[0]:
                    action = Action.LEFT
                else:
                    action = Action.STRAIGHT
                states.append(state)
                actions.append(int(action))
                state, _, done, _ = env.step(action)
            games.append((np.array(states, np.float32), np.array(actions, np.int64)))
        policy, meta = train(games, epochs=30, lr=1e-3, batch_size=128)
        states = np.concatenate([s for s, _ in games])
        actions = np.concatenate([a for _, a in games])
        self.assertGreater(accuracy(policy, states, actions), 0.95)
        self.assertEqual(meta['games'], 30)


class TestNetworkTrace(unittest.TestCase):
    def test_trace_matches_the_policy(self):
        import torch
        from models.policy_net import SnakePolicy
        torch.manual_seed(0)
        policy = SnakePolicy().eval()
        state = SnakeEnvironment(seed=0).state()
        trace = policy.trace(state)
        self.assertEqual([len(v) for v in trace.layers], [11, 128, 128, 3])
        self.assertEqual([w.shape for w in trace.weights], [(128, 11), (128, 128), (3, 128)])
        np.testing.assert_allclose(trace.probabilities, policy.probabilities(state).numpy(), rtol=1e-5)



class TestDqn(unittest.TestCase):
    def test_short_run_returns_a_curve(self):
        from train_dqn import epsilon_for, train_dqn
        steps = []
        _, curve = train_dqn(games=4, eval_every=2, on_step=lambda env, a, st: steps.append(a) or True)
        self.assertEqual([c['games'] for c in curve], [0, 2, 4])
        self.assertEqual(curve[-1]['steps'], len(steps))
        self.assertEqual(epsilon_for(0), 1.0)
        self.assertAlmostEqual(epsilon_for(10_000), 0.01)

    def test_stop_from_callback(self):
        from train_dqn import train_dqn
        _, curve = train_dqn(games=50, eval_every=10, on_step=lambda env, a, st: False)
        self.assertEqual(len(curve), 1)

if __name__ == '__main__':
    unittest.main()
