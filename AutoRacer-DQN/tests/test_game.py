"""
Unit tests for Game Track, Raycasting, and Car Physics.
"""

import unittest
from game.track import (
    TRACK_NAMES,
    get_track,
    make_grand_prix_track,
    make_oval_speedway,
    make_random_track,
    make_reversed_track,
    line_intersection,
    validate_track_geometry,
)
from game.car import Car, ACTION_GAS, ACTION_STEER_LEFT


class TestTrackAndCar(unittest.TestCase):

    def test_line_intersection(self):
        # Two crossing segments (0,0)->(10,10) and (0,10)->(10,0) -> cross at (5,5)
        res = line_intersection((0.0, 0.0), (10.0, 10.0), (0.0, 10.0), (10.0, 0.0))
        self.assertIsNotNone(res)
        dist, pt = res
        self.assertAlmostEqual(pt[0], 5.0)
        self.assertAlmostEqual(pt[1], 5.0)

    def test_track_creation(self):
        track = make_grand_prix_track()
        self.assertGreater(len(track.checkpoints), 5)
        self.assertGreater(len(track.wall_segments), 10)

    def test_car_sensors_and_movement(self):
        track = make_grand_prix_track()
        car = Car(track)
        state = car.reset()

        # State vector dimension must be 10
        self.assertEqual(len(state), 10)

        # 7 Lidar readings must be within [0, 1]
        for val in state[:7]:
            self.assertGreaterEqual(val, 0.0)
            self.assertLessEqual(val, 1.0)

        # Step forward
        next_s, r, done, info = car.step(ACTION_GAS)
        self.assertEqual(len(next_s), 10)
        self.assertFalse(done)

    def test_nn_visualizer_render(self):
        import pygame
        from gui.nn_visualizer import NNVisualizer
        from models.dqn import DQNAgent

        pygame.init()
        pygame.font.init()
        surface = pygame.Surface((1100, 720))
        agent = DQNAgent(state_dim=10, action_dim=5, hidden_dim=32)
        vis = NNVisualizer()

        # Test draw before forward pass
        vis.draw(surface, agent, epoch=1, reward=0.0, best_reward=0.0, lap_count=0, fps=60.0, speed_mult=1)

        # Test draw after forward pass
        agent.select_action([0.5] * 10)
        vis.draw(surface, agent, epoch=2, reward=10.0, best_reward=10.0, lap_count=1, fps=60.0, speed_mult=1)

    def test_all_presets_reverse_and_random_tracks(self):
        for name in TRACK_NAMES:
            for rev in (False, True):
                t = get_track(name, reverse=rev)
                self.assertTrue(validate_track_geometry(t.outer_points, t.inner_points), f"Invalid: {name} rev={rev}")
                car = Car(t)
                state = car.reset()
                self.assertEqual(len(state), 10)
                self.assertFalse(car.check_collision(), f"Spawn collision: {name} rev={rev}")

        rev_gp = make_reversed_track(make_grand_prix_track())
        self.assertTrue(rev_gp.is_reversed)
        self.assertIn("[REV]", rev_gp.name)

        for seed in (1, 7, 42):
            rt = make_random_track(seed=seed, reverse=(seed == 7))
            self.assertTrue(validate_track_geometry(rt.outer_points, rt.inner_points))
            car = Car(rt)
            car.reset()
            self.assertFalse(car.check_collision())


if __name__ == "__main__":
    unittest.main()
