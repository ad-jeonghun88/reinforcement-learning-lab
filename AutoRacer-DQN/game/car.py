"""
Self-Driving Car Physics and 7-Channel Lidar Sensor Raycasting.
"""

import math
from typing import Any, Dict, List, Optional, Tuple
from game.track import Point, Segment, Track, line_intersection

# Action constants
ACTION_STEER_LEFT = 0
ACTION_STEER_RIGHT = 1
ACTION_GAS = 2
ACTION_BRAKE = 3
ACTION_COAST = 4
NUM_ACTIONS = 5

ACTION_NAMES = ["좌회전+가속 (Left)", "우회전+가속 (Right)", "직진 가속 (Gas)", "감속 (Brake)", "타성 (Coast)"]

# Lidar Sensor relative angles (degrees) - wider coverage for corner exits
LIDAR_ANGLES_DEG = [-80, -50, -25, 0, 25, 50, 80]
LIDAR_MAX_RANGE = 200.0


class Car:
    """
    Simulates a race car with 2D dynamics, lidar sensors, and checkpoint tracking.
    """

    def __init__(self, track: Track):
        self.track = track
        self.length = 22.0
        self.width = 12.0
        self.max_speed = 6.5
        self.acceleration = 0.24
        self.turn_speed = 0.105  # Agile responsive steering for sharp corners
        self.friction = 0.96

        self.x = 0.0
        self.y = 0.0
        self.angle = 0.0  # Radians
        self.speed = 0.0
        self.is_crashed = False

        # Sensor readings: list of (distance, hit_point)
        self.lidar_readings: List[Tuple[float, Point]] = []

        # Progression
        self.current_checkpoint_idx = 1
        self.lap_count = 0
        self.steps_alive = 0
        self.total_checkpoints_passed = 0
        self.time_since_last_cp = 0

        self.reset()

    def reset(self, start_cp_idx: Optional[int] = None) -> List[float]:
        """
        Resets car to starting position and orientation.
        If start_cp_idx is provided (Exploring Starts for training), spawns safely at that checkpoint
        facing the next checkpoint gate; falls back to default start_pos if collision detected.
        """
        self.x, self.y = self.track.start_pos
        self.angle = self.track.start_angle
        self.speed = 2.0  # Initial rolling speed
        self.is_crashed = False
        self.steps_alive = 0
        self.current_checkpoint_idx = 1  # Next checkpoint in front of car
        self.lap_count = 0
        self.total_checkpoints_passed = 0
        self.time_since_last_cp = 0

        if start_cp_idx is not None and len(self.track.checkpoints) >= 3:
            num_cp = len(self.track.checkpoints)
            idx = start_cp_idx % num_cp
            cp_cur = self.track.checkpoints[idx]
            cp_nxt = self.track.checkpoints[(idx + 1) % num_cp]
            cand_x = cp_cur.center[0] + (cp_nxt.center[0] - cp_cur.center[0]) * 0.15
            cand_y = cp_cur.center[1] + (cp_nxt.center[1] - cp_cur.center[1]) * 0.15
            cand_ang = math.atan2(cp_nxt.center[1] - cp_cur.center[1], cp_nxt.center[0] - cp_cur.center[0])
            self.x, self.y, self.angle = cand_x, cand_y, cand_ang
            if self.check_collision():
                self.x, self.y = self.track.start_pos
                self.angle = self.track.start_angle
                self.current_checkpoint_idx = 1
            else:
                self.current_checkpoint_idx = (idx + 1) % num_cp

        self.update_sensors()
        return self.get_state_vector()

    def get_corners(self) -> List[Point]:
        """Computes coordinates of the car's 4 rectangle corners."""
        cos_a = math.cos(self.angle)
        sin_a = math.sin(self.angle)
        hl = self.length / 2.0
        hw = self.width / 2.0

        # Front-Right, Front-Left, Rear-Left, Rear-Right
        offsets = [
            (hl, hw),
            (hl, -hw),
            (-hl, -hw),
            (-hl, hw),
        ]
        corners = []
        for dx, dy in offsets:
            cx = self.x + dx * cos_a - dy * sin_a
            cy = self.y + dx * sin_a + dy * cos_a
            corners.append((cx, cy))
        return corners

    def check_collision(self) -> bool:
        """Returns True if the car boundary intersects any track wall."""
        corners = self.get_corners()
        car_edges: List[Segment] = [
            (corners[0], corners[1]),
            (corners[1], corners[2]),
            (corners[2], corners[3]),
            (corners[3], corners[0]),
        ]

        for edge in car_edges:
            for wall in self.track.wall_segments:
                if line_intersection(edge[0], edge[1], wall[0], wall[1]) is not None:
                    return True
        return False

    def update_sensors(self):
        """Casts 7 Lidar rays from front center of the car."""
        cos_a = math.cos(self.angle)
        sin_a = math.sin(self.angle)
        # Front nose position
        front_x = self.x + (self.length / 2.0) * cos_a
        front_y = self.y + (self.length / 2.0) * sin_a
        front_pos = (front_x, front_y)

        self.lidar_readings.clear()
        for deg in LIDAR_ANGLES_DEG:
            ray_angle = self.angle + math.radians(deg)
            dist, hit_pt = self.track.raycast(front_pos, ray_angle, max_range=LIDAR_MAX_RANGE)
            self.lidar_readings.append((dist, hit_pt))

    def get_state_vector(self) -> List[float]:
        """
        Constructs normalized 10-dimensional state vector for the neural network:
        [lidar_0..lidar_6, speed_norm, angle_to_target_cp, angle_to_upcoming_curve_cp]
        """
        norm_lidar = [dist / LIDAR_MAX_RANGE for dist, _ in self.lidar_readings]
        norm_speed = self.speed / self.max_speed

        num_cp = len(self.track.checkpoints)
        # 1. Immediate Target Checkpoint angle
        target_cp = self.track.checkpoints[self.current_checkpoint_idx % num_cp]
        dx = target_cp.center[0] - self.x
        dy = target_cp.center[1] - self.y
        desired_angle = math.atan2(dy, dx)
        angle_diff = (desired_angle - self.angle + math.pi) % (2.0 * math.pi) - math.pi
        norm_angle_diff = angle_diff / math.pi  # Range [-1.0, 1.0]

        # 2. Lookahead Upcoming Curve Checkpoint angle (Foresight for sharp corners!)
        next_cp2 = self.track.checkpoints[(self.current_checkpoint_idx + 1) % num_cp]
        dx2 = next_cp2.center[0] - self.x
        dy2 = next_cp2.center[1] - self.y
        desired_angle2 = math.atan2(dy2, dx2)
        angle_diff2 = (desired_angle2 - self.angle + math.pi) % (2.0 * math.pi) - math.pi
        norm_angle_diff2 = angle_diff2 / math.pi

        state = norm_lidar + [norm_speed, norm_angle_diff, norm_angle_diff2]
        return state

    def step(self, action: int) -> Tuple[List[float], float, bool, Dict[str, Any]]:
        """
        Executes an action, updates physics, sensors, reward and returns (next_state, reward, done, info).
        """
        self.steps_alive += 1
        self.time_since_last_cp += 1
        old_pos = (self.x, self.y)

        # Target checkpoint before moving
        num_cp = len(self.track.checkpoints)
        target_cp = self.track.checkpoints[self.current_checkpoint_idx % num_cp]
        old_dist_to_cp = math.hypot(target_cp.center[0] - old_pos[0], target_cp.center[1] - old_pos[1])

        # Apply controls
        if action == ACTION_STEER_LEFT:
            self.angle -= self.turn_speed * (self.speed / self.max_speed + 0.3)
            self.speed = min(self.max_speed, self.speed + self.acceleration * 0.7)
        elif action == ACTION_STEER_RIGHT:
            self.angle += self.turn_speed * (self.speed / self.max_speed + 0.3)
            self.speed = min(self.max_speed, self.speed + self.acceleration * 0.7)
        elif action == ACTION_GAS:
            self.speed = min(self.max_speed, self.speed + self.acceleration)
        elif action == ACTION_BRAKE:
            self.speed = max(0.0, self.speed - self.acceleration * 1.5)
        elif action == ACTION_COAST:
            pass  # Coasting

        # Friction
        self.speed *= self.friction

        # Move car forward along current heading
        self.x += math.cos(self.angle) * self.speed
        self.y += math.sin(self.angle) * self.speed
        new_pos = (self.x, self.y)

        # Update sensors
        self.update_sensors()

        # Check collision
        reward = 0.0
        done = False
        info = {"event": "normal"}

        if self.check_collision():
            self.is_crashed = True
            done = True
            reward = -30.0
            info["event"] = "crash"
            return self.get_state_vector(), reward, done, info

        # 1. Progress reward towards target checkpoint
        new_dist_to_cp = math.hypot(target_cp.center[0] - new_pos[0], target_cp.center[1] - new_pos[1])
        dist_progress = old_dist_to_cp - new_dist_to_cp
        reward += dist_progress * 0.40

        # 2. Adaptive speed & corner-entry braking incentive
        front_dist = self.lidar_readings[3][0] if len(self.lidar_readings) >= 7 else LIDAR_MAX_RANGE
        if front_dist > 95.0:
            # Open straight: encourage high speed
            reward += (self.speed / self.max_speed) * 0.28
        else:
            # Approaching wall / tight 90-degree corner: reward safe cornering speed & timely braking
            safe_speed = 2.2 + 2.3 * max(0.0, (front_dist - 25.0) / 70.0)
            if self.speed > safe_speed:
                overspeed = (self.speed - safe_speed) / self.max_speed
                reward -= overspeed * 0.75
                if action == ACTION_BRAKE:
                    reward += 0.35
            elif self.speed >= 1.4:
                reward += 0.20

        # 3. Track-center alignment stability (encourage riding the clean racing line)
        if len(self.lidar_readings) >= 7:
            left_d = self.lidar_readings[0][0]
            right_d = self.lidar_readings[6][0]
            balance = 1.0 - (abs(left_d - right_d) / max(1.0, left_d + right_d))
            reward += balance * 0.20

        # 4. Proximity danger penalty (warn before hitting walls; allows clean 64px narrow corridors)
        min_lidar_dist = min(dist for dist, _ in self.lidar_readings) if self.lidar_readings else LIDAR_MAX_RANGE
        if min_lidar_dist < 22.0:
            reward -= (1.0 - min_lidar_dist / 22.0) * 1.0

        # 4. Checkpoint gate passage
        if target_cp.check_passed(old_pos, new_pos):
            self.current_checkpoint_idx += 1
            self.total_checkpoints_passed += 1
            self.time_since_last_cp = 0
            reward += 25.0
            info["event"] = "checkpoint"

            # Check full lap (must pass all num_cp gates from starting position)
            if self.total_checkpoints_passed > 0 and (self.total_checkpoints_passed % num_cp) == 0:
                self.lap_count += 1
                reward += 100.0
                info["event"] = "lap"

        # Stagnation / low-speed timeout
        if self.speed < 0.2:
            done = True
            reward -= 15.0
            info["event"] = "timeout"
            info["reason"] = "low_speed"
        elif self.time_since_last_cp > 180:
            done = True
            reward -= 15.0
            info["event"] = "timeout"
            info["reason"] = "stagnation"

        return self.get_state_vector(), reward, done, info
