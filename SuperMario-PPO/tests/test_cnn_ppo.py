"""
Unit tests for Nature CNN Forward Pass, PPO Agent, and Checkpoints.
"""

import os
import unittest
import torch
import numpy as np

from models.cnn_network import MarioNatureCNN
from models.ppo_agent import MarioPPOAgent


class TestMarioCNNPPO(unittest.TestCase):

    def test_cnn_forward(self):
        net = MarioNatureCNN(in_channels=8, num_actions=8)
        dummy_state = torch.randn(2, 8, 84, 84)
        dist, value = net(dummy_state)

        action = dist.sample()
        self.assertEqual(action.shape, (2,))
        self.assertEqual(value.shape, (2, 1))

    def test_ppo_agent_train_and_save(self):
        agent = MarioPPOAgent(in_channels=8, num_actions=8, batch_size=4)
        for i in range(12):
            s = np.zeros((8, 84, 84), dtype=np.float32)
            agent.memory.push(s, 2, -1.0, 1.5, False, 0.5)

        loss = agent.train()
        self.assertGreater(loss, 0.0)

        tmp_path = "models/test_mario_ckpt.pth"
        agent.save(tmp_path)
        self.assertTrue(os.path.exists(tmp_path))

        new_agent = MarioPPOAgent(in_channels=8, num_actions=8)
        success = new_agent.load(tmp_path)
        self.assertTrue(success)

        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    unittest.main()
