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


class TestBowserPatrol(unittest.TestCase):
    """#7: 1-4 Bowser stays on the bridge, so the last lava pool can always be crossed."""

    def _engine_with_only_bowser(self):
        from env.mario_env import RetroMario11Engine
        engine = RetroMario11Engine(stage='1-4')
        engine.goombas = [g for g in engine.goombas if g.get('boss', False)]
        return engine, engine.goombas[0]

    def test_bowser_never_leaves_bridge(self):
        from env.mario_env import BOWSER_PATROL_MAX_X, BOWSER_PATROL_MIN_X
        engine, bowser = self._engine_with_only_bowser()
        engine.x = engine.max_x_reached = 100.0  # far away, never touches Bowser
        for _ in range(3000):
            engine.stuck_steps = 0  # keep the episode alive while Bowser walks
            engine.step(0)
            self.assertGreaterEqual(bowser['x'], BOWSER_PATROL_MIN_X)
            self.assertLessEqual(bowser['x'], BOWSER_PATROL_MAX_X)

    def test_jump_over_bowser_reaches_axe(self):
        engine, bowser = self._engine_with_only_bowser()
        engine.x = engine.max_x_reached = 2100.0  # just past the last lava pool
        for _ in range(600):
            ahead_px = bowser['x'] - engine.x
            engine.step(4 if (not engine.is_grounded or 0 < ahead_px < 60.0) else 3)
            if engine.is_dead or engine.has_won:
                break
        self.assertTrue(engine.has_won)


class TestGoombaPitEdge(unittest.TestCase):
    """#9: goombas turn back at pit edges instead of floating across pits."""

    def test_goombas_never_over_pit(self):
        from env.mario_env import GOOMBA_WIDTH_PX, RetroMario11Engine
        for stage in ('1-1', '1-2', '1-3', '1-4'):
            engine = RetroMario11Engine(stage=stage)
            engine.x = engine.max_x_reached = 10.0
            goombas = [g for g in engine.goombas if not g.get('boss', False)]
            engine.goombas = goombas  # Mario never moves, so only walking is tested
            for _ in range(3000):
                engine.stuck_steps = 0
                engine.invincible_timer = 10  # touching Mario at x=10 must not end the test
                engine.step(0)
                for g in goombas:
                    self.assertFalse(engine.is_in_pit(g['x']), (stage, g['x']))
                    self.assertFalse(
                        engine.is_in_pit(g['x'] + GOOMBA_WIDTH_PX - 1.0), (stage, g['x']))


class TestSceneryRender(unittest.TestCase):
    """#13: background scenery must not look like obstacles in the grayscale model input."""

    @staticmethod
    def _gray(rgb):
        return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]

    def test_hill_grey_differs_from_pipe(self):
        from env.mario_env import NES_HILL_GREEN, NES_PIPE_GREEN
        self.assertGreater(abs(self._gray(NES_HILL_GREEN) - self._gray(NES_PIPE_GREEN)), 20.0)

    def test_no_full_width_cloud_bar(self):
        from env.mario_env import NES_CLOUD_WHITE, RetroMario11Engine
        for stage in ('1-1', '1-3'):
            engine = RetroMario11Engine(stage=stage)
            for x in range(40, 2600, 7):
                engine.x = float(x)
                screen = engine.render_rgb_screen()
                white = np.all(screen[50:66] == NES_CLOUD_WHITE, axis=-1).any(axis=0)
                self.assertLess(white.sum(), engine.width // 2, (stage, x))

    def test_pit_columns_have_no_ground_pixels(self):
        from env.mario_env import NES_SKY, RetroMario11Engine
        engine = RetroMario11Engine(stage='1-1')
        engine.goombas = []
        engine.x = 1003.0  # camera 903: pit 980-1040 starts mid 16 px ground tile
        screen = engine.render_rgb_screen()
        cam_x = engine.x - 100.0
        for world_x in range(981, 1040):
            column = screen[212:240, int(world_x - cam_x)]
            self.assertTrue(np.all(column == NES_SKY), world_x)


class TestNesParallel(unittest.TestCase):
    """#41: real NES game in the multi trainer, one emulator process per env."""

    @classmethod
    def setUpClass(cls):
        try:
            import gym_super_mario_bros  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("gym-super-mario-bros is not installed")

    def test_worker_matches_in_process_env(self):
        # The emulator is deterministic, so a worker must give the same results as running
        # NesMarioEnvironment directly with the same actions.
        from env.nes_mario_env import NesMarioEnvironment
        actions = [1, 2, 2, 4, 4, 1, 3, 5, 0, 2] * 6
        local = NesMarioEnvironment(stage="1-1", frame_skip=4)
        vec = VectorizedMarioEnv(num_envs=2, stage="1-1", nes=True)
        try:
            local.reset()
            vec.reset()
            for action in actions:
                _, local_reward, local_done, local_info = local.step(action)
                _, rewards, dones, infos = vec.step([action, action])
                self.assertAlmostEqual(float(rewards[0]), local_reward, places=4)
                self.assertEqual(infos[1]["x_pos"], local_info["x_pos"])
                if local_done:
                    break
            frames = vec.get_rgb_frames()
            self.assertEqual(frames[0].shape, (240, 256, 3))
            self.assertNotIn("rgb_screen", infos[0])
        finally:
            vec.close()
            local.gym_env.close()

    def test_nes_eval_runs(self):
        from train import evaluate_mario_stages
        agent = MultiMarioPPOAgent(in_channels=8, num_actions=8, num_envs=1)
        result = evaluate_mario_stages(agent, ["1-1"], episodes=1, nes=True)
        self.assertEqual(result["total"], 1)
        self.assertGreater(result["results"][0]["x_pos"], 0.0)


class TestFineTuneOptions(unittest.TestCase):
    """#49: entropy schedule from the command line, starting model saved as the best model."""

    def test_entropy_schedule_starts_and_ends_where_asked(self):
        agent = MultiMarioPPOAgent(in_channels=8, num_actions=8, num_envs=1, c_ent=0.02)
        self.assertAlmostEqual(agent.update_entropy_linear(0, 100, ent_end=0.005), 0.02)
        self.assertAlmostEqual(agent.update_entropy_linear(85, 100, ent_end=0.005), 0.005)

    def test_loaded_model_is_saved_as_best(self):
        import tempfile
        from train import run_multi_mario_training
        with tempfile.TemporaryDirectory() as folder:
            start = os.path.join(folder, "start.pth")
            best = os.path.join(folder, "best.pth")
            MultiMarioPPOAgent(in_channels=8, num_actions=8, num_envs=1).save(start)
            # The trainer also writes models/champion_multi_mario.pth relative to the cwd.
            self.addCleanup(os.chdir, os.getcwd())
            os.chdir(folder)
            run_multi_mario_training(
                num_envs=2, stage="1-1", total_updates=1, rollout_steps=4, model_save_path=best,
                checkpoint_load_path=start, headless=True, eval_every=0, eval_episodes=1,
                ent_start=0.02, ent_end=0.005)
            self.assertTrue(os.path.exists(best))


if __name__ == "__main__":
    unittest.main()
