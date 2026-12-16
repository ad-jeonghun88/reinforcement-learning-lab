"""
Unit tests for PyTorch DQN Model, Replay Buffer, and Model Saving/Loading.
"""

import os
import unittest
import torch

from models.dqn import DQNAgent, DQNNetwork, ReplayBuffer


class TestPyTorchDQN(unittest.TestCase):

    def test_network_forward(self):
        net = DQNNetwork(state_dim=10, action_dim=5, hidden_dim=32)
        dummy_input = torch.randn(2, 10)
        output = net(dummy_input)

        self.assertEqual(output.shape, (2, 5))
        self.assertIsNotNone(net.last_input)
        self.assertIsNotNone(net.last_h1)
        self.assertIsNotNone(net.last_q_values)

    def test_replay_buffer(self):
        buf = ReplayBuffer(capacity=100)
        for i in range(10):
            buf.push([0.1] * 10, 2, 1.0, [0.2] * 10, False)

        self.assertEqual(len(buf), 10)
        s, a, r, ns, d = buf.sample(4)
        self.assertEqual(s.shape, (4, 10))
        self.assertEqual(a.shape, (4, 1))

    def test_agent_training_and_save_load(self):
        agent = DQNAgent(state_dim=10, action_dim=5, hidden_dim=32, batch_size=4)
        for i in range(10):
            agent.memory.push([0.1] * 10, 2, 1.0, [0.2] * 10, False)

        loss = agent.train_step()
        self.assertGreater(loss, 0.0)

        # Save and Load
        tmp_path = "models/test_checkpoint.pth"
        agent.save(tmp_path)
        self.assertTrue(os.path.exists(tmp_path))

        new_agent = DQNAgent(state_dim=10, action_dim=5, hidden_dim=32)
        success = new_agent.load(tmp_path)
        self.assertTrue(success)

        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    def test_mirror_transition_and_finetune_overrides(self):
        state = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.25, -0.5]
        next_state = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, -0.1, 0.3]
        ms, ma, mr, mns, md = DQNAgent.mirror_transition(state, 0, 5.0, next_state, False)
        self.assertEqual(ms[:7], [0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
        self.assertEqual(ms[7], 0.8)
        self.assertEqual(ms[8], -0.25)
        self.assertEqual(ms[9], 0.5)
        self.assertEqual(ma, 1)  # Left -> Right
        self.assertEqual(mr, 5.0)
        self.assertFalse(md)

        agent = DQNAgent(state_dim=10, action_dim=5, hidden_dim=32, lr=0.0004, epsilon_start=0.3, epsilon_end=0.05)
        agent.update_epsilon_linear(epoch=0, total_epochs=100)
        self.assertAlmostEqual(agent.epsilon, 0.3)
        agent.update_epsilon_linear(epoch=80, total_epochs=100)
        self.assertAlmostEqual(agent.epsilon, 0.05)

        tmp_path = "models/test_finetune_ckpt.pth"
        agent.save(tmp_path)
        ft_agent = DQNAgent(state_dim=10, action_dim=5, hidden_dim=32, lr=0.0001)
        ft_agent.load(tmp_path, load_optimizer=False, lr=0.0001, load_epsilon=False)
        self.assertAlmostEqual(ft_agent.optimizer.param_groups[0]["lr"], 0.0001)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    unittest.main()
