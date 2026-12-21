"""
2D Bullet Hell Vampire Survival Environment for Reinforcement Learning.
Features:
- Swarming Monster Hordes (Bats, Zombies, Skeletons, Giant Bosses)
- Auto-firing weapons (Magic Wand, Garlic Aura, Spinning Orbs)
- EXP Gems & Level-up Upgrades
- 64-dimensional 360-degree Radar State Space
- 9-direction Movement Action Space
"""

import math
import random
from typing import List, Tuple, Dict, Any
import numpy as np

from env.weapons import MagicWand, GarlicAura, SpinningOrbs, Projectile

# Rewards (#53). Survival comes first: dying must cost more than any gem is worth, or the agent
# learns to dive into the crowd where gems drop (the old values -25 death vs +75..+525 per gem
# made a trained model die after ~3 min while an untrained one survived ~9.5 min).
SURVIVAL_REWARD_PER_STEP = 0.1        # 30 steps per second -> +3 per second alive
DEATH_PENALTY = 500.0
DAMAGE_PENALTY_PER_HP = 2.0           # losing all 100 HP costs 200 on top of DEATH_PENALTY
GEM_REWARD_PER_VALUE = 5.0            # blue 7.5, green 17.5, red 52.5 with GEM_REWARD_BASE
GEM_REWARD_BASE = 2.5
LEVEL_UP_REWARD = 10.0
GEM_APPROACH_REWARD_PER_PX = 0.05     # shaping only, ~+0.2 per step while running to a gem
IDLE_WITH_GEMS_PENALTY = 0.1


class ExpGem:
    def __init__(self, x: float, y: float, gem_type: str = "blue"):
        self.x = x
        self.y = y
        self.type = gem_type
        self.gem_type = gem_type
        if gem_type == "red":
            self.value = 10
            self.color = (255, 60, 80)
            self.radius = 6.0
        elif gem_type == "green":
            self.value = 3
            self.color = (40, 240, 120)
            self.radius = 4.5
        else:
            self.value = 1
            self.color = (0, 200, 255)
            self.radius = 3.5

    def attract_to(self, target_x: float, target_y: float, speed: float = 6.0):
        dx = target_x - self.x
        dy = target_y - self.y
        dist = math.hypot(dx, dy)
        if dist > 0:
            self.x += (dx / dist) * min(speed, dist)
            self.y += (dy / dist) * min(speed, dist)


class Enemy:
    def __init__(self, x: float, y: float, enemy_type: str = "zombie", time_alive: float = 0.0):
        self.x = x
        self.y = y
        self.type = enemy_type
        self.is_dead = False

        # Time-based Monster Scaling (HP, Speed, and Damage grow moderately as time passes)
        hp_mult = 1.0 + (time_alive / 30.0) * 0.30      # +30% HP every 30s
        spd_mult = min(1.50, 1.0 + (time_alive / 60.0) * 0.12)  # +12% Speed every 60s
        dmg_mult = 1.0 + (time_alive / 30.0) * 0.20    # +20% Damage every 30s

        # Base Enemy Stats (Reduced base HP by -10% for crisp 1-shot clearing)
        if enemy_type == "bat":
            self.hp = 12.5 * hp_mult
            self.max_hp = self.hp
            self.speed = 2.2 * spd_mult
            self.radius = 7.0
            self.damage = 7.0 * dmg_mult
            self.color = (180, 80, 240)
            self.gem_type = "blue"
        elif enemy_type == "skeleton":
            self.hp = 34.0 * hp_mult
            self.max_hp = self.hp
            self.speed = 1.65 * spd_mult
            self.radius = 9.0
            self.damage = 12.0 * dmg_mult
            self.color = (220, 220, 240)
            self.gem_type = "green"
        elif enemy_type == "boss":
            self.hp = 180.0 * hp_mult
            self.max_hp = self.hp
            self.speed = 1.0 * spd_mult
            self.radius = 18.0
            self.damage = 20.0 * dmg_mult
            self.color = (255, 50, 50)
            self.gem_type = "red"
        else:  # zombie
            self.hp = 21.5 * hp_mult
            self.max_hp = self.hp
            self.speed = 1.3 * spd_mult
            self.radius = 8.0
            self.damage = 8.5 * dmg_mult
            self.color = (80, 220, 100)
            self.gem_type = "blue"

    def take_damage(self, amount: float):
        self.hp -= amount
        if self.hp <= 0:
            self.is_dead = True

    def move_towards(self, target_x: float, target_y: float, all_enemies: List['Enemy'] = None):
        dx = target_x - self.x
        dy = target_y - self.y
        dist = math.hypot(dx, dy)
        if dist > 0:
            vx = (dx / dist) * self.speed
            vy = (dy / dist) * self.speed

            # Flocking separation
            if all_enemies and len(all_enemies) > 1:
                sep_x, sep_y = 0.0, 0.0
                for other in all_enemies[:10]:
                    if other is not self:
                        odx = self.x - other.x
                        ody = self.y - other.y
                        odist = math.hypot(odx, ody)
                        if 0 < odist < (self.radius + other.radius + 4):
                            sep_x += (odx / odist) * 0.5
                            sep_y += (ody / odist) * 0.5
                vx += sep_x
                vy += sep_y

            self.x += vx
            self.y += vy


class SurvivorEnvironment:
    """
    Gymnasium-style 2D Bullet Hell Vampire Survival RL Environment.
    Observation Space: Box(64,) normalized [-1.0, 1.0] or [0.0, 1.0]
    Action Space: Discrete(9) [0: Stay, 1: Up, 2: Up-Right, 3: Right, 4: Down-Right, 5: Down, 6: Down-Left, 7: Left, 8: Up-Left]
    """

    WIDTH = 800
    HEIGHT = 600

    # 9 Action Vectors (dx, dy)
    ACTIONS = [
        (0.0, 0.0),                               # 0: Stay
        (0.0, -1.0),                              # 1: Up
        (1.0 / math.sqrt(2), -1.0 / math.sqrt(2)), # 2: Up-Right
        (1.0, 0.0),                               # 3: Right
        (1.0 / math.sqrt(2), 1.0 / math.sqrt(2)),  # 4: Down-Right
        (0.0, 1.0),                               # 5: Down
        (-1.0 / math.sqrt(2), 1.0 / math.sqrt(2)), # 6: Down-Left
        (-1.0, 0.0),                              # 7: Left
        (-1.0 / math.sqrt(2), -1.0 / math.sqrt(2)),# 8: Up-Left
    ]

    def __init__(self, max_steps: int = None):
        self.max_steps = max_steps
        self.step_count = 0
        self.time_alive = 0.0
        self.kill_count = 0

        # Player stats
        self.player_x = 400.0
        self.player_y = 300.0
        self.player_speed = 3.6
        self.player_radius = 10.0
        self.hp = 100.0
        self.max_hp = 100.0
        self.level = 1
        self.exp = 0
        self.exp_to_next = 10
        self.magnet_radius = 75.0

        # Weapons
        self.wand = MagicWand()
        self.garlic = GarlicAura()
        self.orbs = SpinningOrbs()
        self.projectiles: List[Projectile] = []

        # Entities
        self.enemies: List[Enemy] = []
        self.gems: List[ExpGem] = []
        self.damage_particles: List[Dict[str, Any]] = []

        # Damage Multiplier (Grows +5% with each EXP Gem collected)
        self.damage_multiplier = 1.0

        # Wave Spawn Parameters
        self.spawn_timer = 0
        self.spawn_interval = 25  # frames
        self.boss_spawn_timer = 0
        self.visited_sectors = set()

    def reset(self) -> np.ndarray:
        self.step_count = 0
        self.time_alive = 0.0
        self.kill_count = 0
        self.damage_multiplier = 1.0

        self.player_x = float(self.WIDTH // 2)
        self.player_y = float(self.HEIGHT // 2)
        self.hp = self.max_hp
        self.level = 1
        self.exp = 0
        self.exp_to_next = 10
        self.visited_sectors = set()
        self.visited_sectors.add((int(self.player_x // 100), int(self.player_y // 100)))

        self.wand = MagicWand()
        self.garlic = GarlicAura()
        self.orbs = SpinningOrbs()
        self.projectiles.clear()
        self.enemies.clear()
        self.gems.clear()
        self.damage_particles.clear()

        self.spawn_timer = 0
        self.spawn_interval = 25
        self.boss_spawn_timer = 0

        # Initial wave of 10 enemies
        for _ in range(10):
            self._spawn_enemy()

        return self._get_observation()

    def _spawn_enemy(self, force_boss: bool = False):
        # Spawn around the perimeter outside player view
        angle = random.uniform(0, 2 * math.pi)
        spawn_dist = random.uniform(350, 450)
        ex = self.player_x + math.cos(angle) * spawn_dist
        ey = self.player_y + math.sin(angle) * spawn_dist

        # Clamp within arena
        ex = max(20, min(self.WIDTH - 20, ex))
        ey = max(20, min(self.HEIGHT - 20, ey))

        if force_boss:
            e_type = "boss"
        else:
            # Type progression based on survival time/level
            r = random.random()
            if self.time_alive > 45.0 and r < 0.25:
                e_type = "skeleton"
            elif self.time_alive > 20.0 and r < 0.50:
                e_type = "bat"
            else:
                e_type = "zombie"

        self.enemies.append(Enemy(ex, ey, enemy_type=e_type, time_alive=self.time_alive))

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        self.step_count += 1
        self.time_alive += 1.0 / 30.0  # 30 FPS physics step
        reward = SURVIVAL_REWARD_PER_STEP

        # Record distance to closest gem before movement (for potential-based gradient)
        dist_to_gem_before = min((math.hypot(g.x - self.player_x, g.y - self.player_y) for g in self.gems), default=None)

        # 1. Player Movement & Active Exploration Incentives
        act_idx = action if (0 <= action < len(self.ACTIONS)) else 0
        dx, dy = self.ACTIONS[act_idx]
        self.player_x += dx * self.player_speed
        self.player_y += dy * self.player_speed

        # Active mobility reward & Heavy Anti-camping penalty
        if act_idx == 0:
            reward -= IDLE_WITH_GEMS_PENALTY if self.gems else -0.05
        else:
            reward += 0.03  # Reward active movement and kiting

        # Potential-based Gem Approach Reward (Supercharged gravitational pull towards closest gem)
        if self.gems and dist_to_gem_before is not None:
            dist_to_gem_after = min(math.hypot(g.x - self.player_x, g.y - self.player_y) for g in self.gems)
            approach_delta = dist_to_gem_before - dist_to_gem_after
            reward += approach_delta * GEM_APPROACH_REWARD_PER_PX

        # Arena sector exploration reward (8x6 grid = 48 sectors)
        curr_sector = (int(self.player_x // 100), int(self.player_y // 100))
        if curr_sector not in self.visited_sectors:
            self.visited_sectors.add(curr_sector)
            reward += 0.50  # Exploration bonus for covering new ground!

        # Arena wall collision & Physical boundary impact penalty (Electric Fence Scaling)
        min_x = self.player_radius + 5
        max_x = self.WIDTH - self.player_radius - 5
        min_y = self.player_radius + 5
        max_y = self.HEIGHT - self.player_radius - 5

        hit_wall = (self.player_x <= min_x or self.player_x >= max_x or self.player_y <= min_y or self.player_y >= max_y)

        # Physical boundary clamp
        self.player_x = max(min_x, min(max_x, self.player_x))
        self.player_y = max(min_y, min(max_y, self.player_y))

        if hit_wall:
            reward -= 10.0  # 💥 Wall collision bump penalty (-10.0 pts per impact)
            # Elastic Repulsive Push: slightly bounce player towards arena center (+4.0px)
            center_x, center_y = self.WIDTH / 2.0, self.HEIGHT / 2.0
            p_dx = center_x - self.player_x
            p_dy = center_y - self.player_y
            p_dist = math.hypot(p_dx, p_dy)
            if p_dist > 0:
                self.player_x += (p_dx / p_dist) * 4.0
                self.player_y += (p_dy / p_dist) * 4.0

        is_near_left = self.player_x < 90
        is_near_right = self.player_x > (self.WIDTH - 90)
        is_near_top = self.player_y < 90
        is_near_bottom = self.player_y > (self.HEIGHT - 90)

        if (is_near_left or is_near_right) and (is_near_top or is_near_bottom):
            reward -= 1.00  # ☠️ 4-Corner deadzone trap penalty (-1.0 pt per frame)
        elif self.player_x < 60 or self.player_x > (self.WIDTH - 60) or self.player_y < 60 or self.player_y > (self.HEIGHT - 60):
            reward -= 0.50  # ⚠️ Wall proximity warning penalty (-0.5 pt per frame)

        # 2. Update Weapons (Empowered by Gem Damage Multiplier)
        self.wand.update(self.player_x, self.player_y, self.enemies, self.projectiles, damage_mult=self.damage_multiplier)
        dmg_garlic = self.garlic.update(self.player_x, self.player_y, self.enemies, damage_mult=self.damage_multiplier)
        dmg_orbs = self.orbs.update(self.player_x, self.player_y, self.enemies, damage_mult=self.damage_multiplier)

        # 3. Update Projectiles
        for proj in self.projectiles[:]:
            alive = proj.update()
            if not alive:
                self.projectiles.remove(proj)
                continue

            for e in self.enemies:
                if id(e) in proj.hit_enemies:
                    continue
                dist = math.hypot(e.x - proj.x, e.y - proj.y)
                if dist <= (proj.radius + e.radius):
                    e.take_damage(proj.damage)
                    proj.hit_enemies.add(id(e))
                    proj.pierce -= 1
                    if proj.pierce <= 0:
                        if proj in self.projectiles:
                            self.projectiles.remove(proj)
                        break

        # 4. Update Enemies & Enemy-Player Collisions
        damage_taken = 0.0
        enemies_alive: List[Enemy] = []

        for e in self.enemies:
            if e.is_dead:
                # Enemy killed! Higher Gem Drops!
                self.kill_count += 1
                reward += 1.5 if e.type != "boss" else 15.0

                self.gems.append(ExpGem(e.x, e.y, gem_type=e.gem_type))
                if e.type == "boss":
                    self.gems.append(ExpGem(e.x + random.uniform(-15, 15), e.y + random.uniform(-15, 15), gem_type="red"))
                    for _ in range(4):
                        self.gems.append(ExpGem(e.x + random.uniform(-25, 25), e.y + random.uniform(-25, 25), gem_type="green"))
                elif e.type == "skeleton":
                    self.gems.append(ExpGem(e.x + random.uniform(-12, 12), e.y + random.uniform(-12, 12), gem_type="blue"))
                elif random.random() < 0.60:
                    self.gems.append(ExpGem(e.x + random.uniform(-8, 8), e.y + random.uniform(-8, 8), gem_type="blue"))
            else:
                e.move_towards(self.player_x, self.player_y, self.enemies)
                # Player collision check
                dist = math.hypot(e.x - self.player_x, e.y - self.player_y)
                if dist <= (self.player_radius + e.radius):
                    # Contact damage tick
                    damage_taken += e.damage * 0.05
                enemies_alive.append(e)

        self.enemies = enemies_alive

        # Apply damage to player
        if damage_taken > 0:
            self.hp -= damage_taken
            reward -= damage_taken * DAMAGE_PENALTY_PER_HP

        # 5. EXP Gems Magnet & Collection (Supercharged Dopamine Reward + 5% Damage Buff!)
        gems_remaining: List[ExpGem] = []
        for gem in self.gems:
            dist = math.hypot(gem.x - self.player_x, gem.y - self.player_y)
            if dist <= self.magnet_radius:
                gem.attract_to(self.player_x, self.player_y, speed=8.5)

            if dist <= (self.player_radius + gem.radius + 3):
                # Collected gem: Boost damage by 5%!
                self.exp += gem.value
                self.damage_multiplier += 0.05  # +5% Permanent Damage Buff per Gem!
                reward += GEM_REWARD_PER_VALUE * gem.value + GEM_REWARD_BASE

                # Check Level Up
                if self.exp >= self.exp_to_next:
                    self.level += 1
                    self.exp -= self.exp_to_next
                    self.exp_to_next = int(self.exp_to_next * 1.4) + 5
                    self.hp = min(self.max_hp, self.hp + 15.0)  # Balanced heal on level up
                    reward += LEVEL_UP_REWARD
                    # Auto upgrade weapons in cycle
                    if self.level % 3 == 1:
                        self.wand.level += 1
                    elif self.level % 3 == 2:
                        self.garlic.level += 1
                    else:
                        self.orbs.level += 1
            else:
                gems_remaining.append(gem)

        self.gems = gems_remaining

        # Ambient Gem Cluster Spawner (every 8s / 240 frames across arena)
        if self.step_count % 240 == 0:
            gx = random.uniform(80, self.WIDTH - 80)
            gy = random.uniform(80, self.HEIGHT - 80)
            for _ in range(random.randint(2, 4)):
                self.gems.append(ExpGem(gx + random.uniform(-18, 18), gy + random.uniform(-18, 18), gem_type="green"))

        # 6. Monster Spawner (Scales with Level & Survival Time)
        self.spawn_timer += 1
        spawn_rate = max(6, self.spawn_interval - (self.level * 2))
        max_enemies = min(120, 15 + self.level * 6 + int(self.time_alive / 8.0))

        if self.spawn_timer >= spawn_rate and len(self.enemies) < max_enemies:
            self.spawn_timer = 0
            self._spawn_enemy()

        # Boss Spawner every 30s
        self.boss_spawn_timer += 1
        if self.boss_spawn_timer >= (30 * 30):  # 30 seconds
            self.boss_spawn_timer = 0
            self._spawn_enemy(force_boss=True)

        # 7. Safe Kiting Reward: reward keeping a safe 40~120px gap from the closest enemy
        if self.enemies:
            min_enemy_dist = min(math.hypot(e.x - self.player_x, e.y - self.player_y) for e in self.enemies)
            if 40.0 <= min_enemy_dist <= 120.0:
                reward += 0.08  # Good spacing/kiting
            elif min_enemy_dist < 25.0:
                reward -= 0.12  # In high danger zone

        # Termination check: ONLY ends when character dies (Endless Mode)
        done = False
        if self.hp <= 0:
            done = True
            reward -= DEATH_PENALTY
        elif self.max_steps is not None and self.step_count >= self.max_steps:
            done = True
            reward += 30.0

        obs = self._get_observation()
        info = {
            "time_alive": self.time_alive,
            "kill_count": self.kill_count,
            "level": self.level,
            "hp": max(0.0, self.hp),
            "damage_multiplier": self.damage_multiplier,
            "exp": self.exp,
            "exp_to_next": self.exp_to_next,
            "enemy_count": len(self.enemies),
            "gem_count": len(self.gems),
        }

        return obs, reward, done, info

    def _get_observation(self) -> np.ndarray:
        """
        Constructs a 64-dimensional feature vector:
        - 36 sectors (10° each): Inverse distance to closest enemy [0, 1]
        - 16 sectors (22.5° each): Full-arena EXP Gem Radar [0, 1]
        - 4 values: Distance to 4 walls [Left, Right, Top, Bottom]
        - 8 values: Player state & Direct GPS Pointer to Nearest Gem (g_dx, g_dy, g_dist)
        """
        # 1. 36-ray Monster Danger Radar
        num_monster_rays = 36
        monster_radar = np.zeros(num_monster_rays, dtype=np.float32)
        ray_angle_step = (2 * math.pi) / num_monster_rays

        for e in self.enemies:
            dx = e.x - self.player_x
            dy = e.y - self.player_y
            dist = math.hypot(dx, dy)
            if dist > 300.0:
                continue
            angle = (math.atan2(dy, dx) + 2 * math.pi) % (2 * math.pi)
            sector = int(angle / ray_angle_step) % num_monster_rays
            # Danger metric: 1.0 (on top of player) to 0.0 (300px away)
            danger = max(0.0, 1.0 - (dist / 300.0))
            if danger > monster_radar[sector]:
                monster_radar[sector] = danger

        # 2. 16-ray Full-Arena EXP Gem Cluster Density Attraction Radar (Range: 600px)
        num_gem_rays = 16
        gem_radar = np.zeros(num_gem_rays, dtype=np.float32)
        gem_angle_step = (2 * math.pi) / num_gem_rays

        for gem in self.gems:
            dx = gem.x - self.player_x
            dy = gem.y - self.player_y
            dist = math.hypot(dx, dy)
            if dist > 600.0:
                continue
            angle = (math.atan2(dy, dx) + 2 * math.pi) % (2 * math.pi)
            sector = int(angle / gem_angle_step) % num_gem_rays
            # Cluster Density Accumulation: closer and more gems create a massive hotspot beacon!
            proximity = max(0.0, 1.0 - (dist / 600.0))
            gem_radar[sector] += (proximity * gem.value * 0.35)

        gem_radar = np.clip(gem_radar, 0.0, 1.0)

        # 3. 4-Wall Distances
        d_left = self.player_x / self.WIDTH
        d_right = (self.WIDTH - self.player_x) / self.WIDTH
        d_top = self.player_y / self.HEIGHT
        d_bottom = (self.HEIGHT - self.player_y) / self.HEIGHT
        walls = np.array([d_left, d_right, d_top, d_bottom], dtype=np.float32)

        # 4. Direct GPS Target Pointer to Closest Gem
        if self.gems:
            closest_gem = min(self.gems, key=lambda g: math.hypot(g.x - self.player_x, g.y - self.player_y))
            g_dx = max(-1.0, min(1.0, (closest_gem.x - self.player_x) / 400.0))
            g_dy = max(-1.0, min(1.0, (closest_gem.y - self.player_y) / 300.0))
            g_dist = min(1.0, math.hypot(closest_gem.x - self.player_x, closest_gem.y - self.player_y) / 600.0)
        else:
            g_dx, g_dy, g_dist = 0.0, 0.0, 1.0

        # Internal State (Exact 8 features)
        internal = np.array([
            self.hp / self.max_hp,
            min(1.0, self.level / 20.0),
            g_dx,                                         # GPS pointer X to nearest gem
            g_dy,                                         # GPS pointer Y to nearest gem
            g_dist,                                       # Distance to nearest gem
            min(3.0, self.damage_multiplier) / 3.0,       # Current Damage Multiplier
            min(1.0, len(self.enemies) / 60.0),
            min(1.0, self.time_alive / 180.0),
        ], dtype=np.float32)

        obs = np.concatenate([monster_radar, gem_radar, walls, internal])
        return obs
