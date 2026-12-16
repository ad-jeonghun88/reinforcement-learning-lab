"""
Weapons System for Bullet Hell Vampire Survivor Environment.
Implements Magic Wand (targeted projectile), Garlic Aura (AOE damage), and Spinning Orbs (orbital blades).
"""

import math
from typing import List, Dict, Any, Tuple


class Projectile:
    def __init__(self, x: float, y: float, vx: float, vy: float, damage: float, pierce: int = 1, lifetime: int = 60, color: Tuple[int, int, int] = (0, 220, 255)):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.damage = damage
        self.pierce = pierce
        self.lifetime = lifetime
        self.max_lifetime = lifetime
        self.color = color
        self.radius = 4.0
        self.hit_enemies = set()

    def update(self) -> bool:
        self.x += self.vx
        self.y += self.vy
        self.lifetime -= 1
        return self.lifetime > 0 and self.pierce > 0


class MagicWand:
    """Fires targeted energy bolts at the nearest enemy (One-shot kill on initial wave + Gem Buff Scaling)."""
    def __init__(self):
        self.name = "Magic Wand"
        self.level = 1
        self.cooldown = 18  # frames (~0.60s at 30fps)
        self.timer = 0
        self.base_damage = 28.0  # Guarantees 1-shot kill on initial wave zombies & bats!
        self.speed = 8.5

    def update(self, player_x: float, player_y: float, enemies: List[Any], projectiles: List[Projectile], damage_mult: float = 1.0):
        self.timer += 1
        if self.timer >= self.cooldown:
            self.timer = 0
            if not enemies:
                return

            # Find nearest enemy
            nearest_dist = float('inf')
            target_enemy = None
            for e in enemies:
                d = math.hypot(e.x - player_x, e.y - player_y)
                if d < nearest_dist:
                    nearest_dist = d
                    target_enemy = e

            if target_enemy:
                dx = target_enemy.x - player_x
                dy = target_enemy.y - player_y
                dist = max(1e-5, math.hypot(dx, dy))
                vx = (dx / dist) * self.speed
                vy = (dy / dist) * self.speed
                dmg = (self.base_damage + (self.level - 1) * 6.0) * damage_mult
                pierce = 1 + (self.level // 3)
                proj = Projectile(player_x, player_y, vx, vy, dmg, pierce=pierce, lifetime=60, color=(0, 220, 255))
                projectiles.append(proj)


class GarlicAura:
    """Emits a continuous pulsing aura that damages all enemies inside its radius."""
    def __init__(self):
        self.name = "Garlic Aura"
        self.level = 1
        self.cooldown = 15  # ticks every 0.5s
        self.timer = 0
        self.base_damage = 12.0
        self.base_radius = 45.0

    @property
    def radius(self) -> float:
        return self.base_radius + (self.level - 1) * 10.0

    def update(self, player_x: float, player_y: float, enemies: List[Any], damage_mult: float = 1.0) -> float:
        self.timer += 1
        damage_dealt = 0.0
        if self.timer >= self.cooldown:
            self.timer = 0
            dmg = (self.base_damage + (self.level - 1) * 3.5) * damage_mult
            r_sq = self.radius * self.radius
            for e in enemies:
                dx = e.x - player_x
                dy = e.y - player_y
                if dx * dx + dy * dy <= r_sq:
                    e.take_damage(dmg)
                    damage_dealt += dmg
        return damage_dealt


class SpinningOrbs:
    """Orbital energy blades rotating around the player dealing continuous contact damage."""
    def __init__(self):
        self.name = "Spinning Orbs"
        self.level = 1
        self.angle = 0.0
        self.angular_speed = 0.08  # rad per frame
        self.distance = 60.0
        self.base_damage = 18.0
        self.hit_cooldowns: Dict[int, int] = {}

    @property
    def num_orbs(self) -> int:
        return 2 + (self.level - 1)

    def get_orb_positions(self, player_x: float, player_y: float) -> List[Tuple[float, float]]:
        positions = []
        n = self.num_orbs
        for i in range(n):
            a = self.angle + (2 * math.pi * i / n)
            ox = player_x + math.cos(a) * self.distance
            oy = player_y + math.sin(a) * self.distance
            positions.append((ox, oy))
        return positions

    def update(self, player_x: float, player_y: float, enemies: List[Any], damage_mult: float = 1.0) -> float:
        self.angle = (self.angle + self.angular_speed) % (2 * math.pi)
        positions = self.get_orb_positions(player_x, player_y)
        damage_dealt = 0.0
        dmg = (self.base_damage + (self.level - 1) * 3.0) * damage_mult
        orb_radius = 8.0

        # Decrement hit cooldowns
        for eid in list(self.hit_cooldowns.keys()):
            self.hit_cooldowns[eid] -= 1
            if self.hit_cooldowns[eid] <= 0:
                del self.hit_cooldowns[eid]

        for ox, oy in positions:
            for e in enemies:
                eid = id(e)
                if eid in self.hit_cooldowns:
                    continue
                dx = e.x - ox
                dy = e.y - oy
                if dx * dx + dy * dy <= (orb_radius + e.radius) ** 2:
                    e.take_damage(dmg)
                    damage_dealt += dmg
                    self.hit_cooldowns[eid] = 15  # invincibility frames against orbs
        return damage_dealt
