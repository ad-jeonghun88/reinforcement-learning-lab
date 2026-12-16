"""
Pixel-Art Sprite Generator and Animation Cache for Survivor-PPO.
Procedurally renders high-detail 2D retro sprites with smooth animation frames.
"""

import math
import pygame
from typing import Dict, Tuple


class SpriteFactory:
    """Generates and caches crisp 2D pixel-art character & enemy sprites with animation."""

    def __init__(self):
        self._cache: Dict[str, pygame.Surface] = {}

    def get_player_sprite(self, frame_tick: int, heading: Tuple[float, float]) -> pygame.Surface:
        """Wizard Player sprite with pointed hat, glowing robes, and facing direction."""
        hx, hy = heading
        facing_right = hx >= 0
        anim_frame = (frame_tick // 8) % 2
        cache_key = f"player_{facing_right}_{anim_frame}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        size = 32
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        cx, cy = 16, 17 + anim_frame  # Slight bobbing

        # Shadow
        pygame.draw.ellipse(surf, (0, 0, 0, 90), (6, 26, 20, 5))

        # Blue Robe Body
        pygame.draw.polygon(surf, (30, 70, 190), [(cx - 7, cy + 9), (cx + 7, cy + 9), (cx + 4, cy - 2), (cx - 4, cy - 2)])
        pygame.draw.polygon(surf, (50, 110, 240), [(cx - 5, cy + 8), (cx + 5, cy + 8), (cx + 2, cy - 1), (cx - 2, cy - 1)])

        # Face
        pygame.draw.circle(surf, (255, 215, 180), (cx, cy - 4), 5)

        # Wizard Hat (Pointed Cyan/Indigo)
        pygame.draw.polygon(surf, (20, 40, 130), [(cx - 9, cy - 5), (cx + 9, cy - 5), (cx - 1, cy - 15)])
        pygame.draw.polygon(surf, (0, 180, 255), [(cx - 7, cy - 5), (cx + 7, cy - 5), (cx - 1, cy - 14)])
        # Gold Star on Hat
        pygame.draw.circle(surf, (255, 220, 50), (cx - 1, cy - 9), 2)

        # Glowing Eyes
        eye_off = 2 if facing_right else -2
        pygame.draw.circle(surf, (0, 255, 255), (cx + eye_off - 1, cy - 4), 1)
        pygame.draw.circle(surf, (0, 255, 255), (cx + eye_off + 2, cy - 4), 1)

        # Magic Staff in Hand
        staff_x = cx + 8 if facing_right else cx - 8
        pygame.draw.line(surf, (140, 90, 40), (staff_x, cy - 10), (staff_x, cy + 9), 2)
        # Glowing Crystal on Staff
        pygame.draw.circle(surf, (0, 240, 255), (staff_x, cy - 11), 3)
        pygame.draw.circle(surf, (255, 255, 255), (staff_x, cy - 11), 1)

        self._cache[cache_key] = surf
        return surf

    def get_bat_sprite(self, frame_tick: int) -> pygame.Surface:
        """Animated Bat sprite with flapping wings and glowing crimson eyes."""
        anim_frame = (frame_tick // 6) % 2
        cache_key = f"bat_{anim_frame}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        size = 28
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        cx, cy = 14, 14

        # Shadow
        pygame.draw.ellipse(surf, (0, 0, 0, 70), (6, 22, 16, 4))

        wing_y = cy - 4 if anim_frame == 0 else cy + 4
        # Purple/Black Wings
        pygame.draw.polygon(surf, (80, 20, 110), [(cx, cy), (cx - 12, wing_y), (cx - 6, cy + 2)])
        pygame.draw.polygon(surf, (140, 50, 190), [(cx, cy), (cx - 10, wing_y + 1), (cx - 5, cy + 1)])
        pygame.draw.polygon(surf, (80, 20, 110), [(cx, cy), (cx + 12, wing_y), (cx + 6, cy + 2)])
        pygame.draw.polygon(surf, (140, 50, 190), [(cx, cy), (cx + 10, wing_y + 1), (cx + 5, cy + 1)])

        # Bat Body & Ears
        pygame.draw.circle(surf, (50, 15, 75), (cx, cy), 5)
        pygame.draw.polygon(surf, (90, 30, 130), [(cx - 4, cy - 3), (cx - 2, cy - 8), (cx, cy - 3)])
        pygame.draw.polygon(surf, (90, 30, 130), [(cx + 4, cy - 3), (cx + 2, cy - 8), (cx, cy - 3)])

        # Glowing Red Eyes & White Fangs
        pygame.draw.circle(surf, (255, 30, 60), (cx - 2, cy - 1), 1)
        pygame.draw.circle(surf, (255, 30, 60), (cx + 2, cy - 1), 1)
        pygame.draw.line(surf, (255, 255, 255), (cx - 1, cy + 3), (cx - 1, cy + 4), 1)
        pygame.draw.line(surf, (255, 255, 255), (cx + 1, cy + 3), (cx + 1, cy + 4), 1)

        self._cache[cache_key] = surf
        return surf

    def get_zombie_sprite(self, frame_tick: int, dx: float) -> pygame.Surface:
        """Rotting green Zombie with tattered purple shirt and outstretched arms."""
        anim_frame = (frame_tick // 10) % 2
        facing_right = dx >= 0
        cache_key = f"zombie_{facing_right}_{anim_frame}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        size = 30
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        cx, cy = 15, 15 + (1 if anim_frame == 1 else 0)

        # Shadow
        pygame.draw.ellipse(surf, (0, 0, 0, 80), (6, 25, 18, 4))

        # Tattered Pants & Legs
        pygame.draw.rect(surf, (40, 50, 70), (cx - 4, cy + 5, 3, 5))
        pygame.draw.rect(surf, (40, 50, 70), (cx + 1, cy + 5, 3, 5))

        # Tattered Purple Shirt Body
        pygame.draw.rect(surf, (90, 35, 110), (cx - 5, cy - 2, 10, 8))
        pygame.draw.rect(surf, (60, 180, 90), (cx - 3, cy + 1, 3, 3))  # Torn patch showing green skin

        # Green Head
        pygame.draw.circle(surf, (70, 180, 85), (cx, cy - 6), 5)
        # Yellow Murky Eyes
        eye_off = 2 if facing_right else -2
        pygame.draw.circle(surf, (240, 230, 40), (cx + eye_off - 1, cy - 6), 1)
        pygame.draw.circle(surf, (240, 230, 40), (cx + eye_off + 2, cy - 6), 1)

        # Outstretched Zombie Arms
        arm_dir = 7 if facing_right else -7
        pygame.draw.rect(surf, (70, 180, 85), (cx + (0 if facing_right else -7), cy - 2, 7, 3))
        pygame.draw.circle(surf, (80, 200, 95), (cx + arm_dir, cy), 2)

        self._cache[cache_key] = surf
        return surf

    def get_skeleton_sprite(self, frame_tick: int, dx: float) -> pygame.Surface:
        """Bone Skeleton with detailed skull, hollow glowing eyes, and bone blade."""
        anim_frame = (frame_tick // 8) % 2
        facing_right = dx >= 0
        cache_key = f"skeleton_{facing_right}_{anim_frame}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        size = 32
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        cx, cy = 16, 16

        # Shadow
        pygame.draw.ellipse(surf, (0, 0, 0, 80), (6, 26, 20, 4))

        # Bone Legs
        pygame.draw.line(surf, (210, 210, 215), (cx - 3, cy + 5), (cx - 4, cy + 10), 2)
        pygame.draw.line(surf, (210, 210, 215), (cx + 3, cy + 5), (cx + 4, cy + 10), 2)

        # Ribcage & Spine
        pygame.draw.line(surf, (230, 230, 235), (cx, cy - 2), (cx, cy + 5), 2)
        pygame.draw.line(surf, (200, 200, 210), (cx - 4, cy - 1), (cx + 4, cy - 1), 1)
        pygame.draw.line(surf, (200, 200, 210), (cx - 3, cy + 1), (cx + 3, cy + 1), 1)
        pygame.draw.line(surf, (200, 200, 210), (cx - 2, cy + 3), (cx + 2, cy + 3), 1)

        # Skull Head
        pygame.draw.circle(surf, (240, 240, 245), (cx, cy - 6), 5)
        pygame.draw.rect(surf, (220, 220, 225), (cx - 3, cy - 3, 6, 3))  # Jaw

        # Glowing Blue Hollow Eyes
        eye_off = 2 if facing_right else -2
        pygame.draw.circle(surf, (0, 180, 255), (cx + eye_off - 1, cy - 6), 1)
        pygame.draw.circle(surf, (0, 180, 255), (cx + eye_off + 2, cy - 6), 1)

        # Bone Sword / Scythe
        sword_x = cx + 8 if facing_right else cx - 8
        pygame.draw.line(surf, (245, 245, 250), (sword_x, cy - 8), (sword_x, cy + 7), 2)
        pygame.draw.line(surf, (150, 150, 160), (sword_x - 3, cy - 1), (sword_x + 3, cy - 1), 1)

        self._cache[cache_key] = surf
        return surf

    def get_boss_sprite(self, frame_tick: int) -> pygame.Surface:
        """Colossal Demon Lord Boss with massive obsidian horns, flaming eyes, and wings."""
        anim_frame = (frame_tick // 12) % 2
        cache_key = f"boss_{anim_frame}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        size = 54
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        cx, cy = 27, 27

        # Dark Demonic Aura
        pygame.draw.circle(surf, (160, 20, 20, 60), (cx, cy), 24)

        # Shadow
        pygame.draw.ellipse(surf, (0, 0, 0, 120), (10, 44, 34, 7))

        # Massive Demonic Wings
        wing_span = 20 if anim_frame == 0 else 18
        pygame.draw.polygon(surf, (100, 10, 20), [(cx, cy), (cx - wing_span, cy - 14), (cx - 8, cy + 8)])
        pygame.draw.polygon(surf, (100, 10, 20), [(cx, cy), (cx + wing_span, cy - 14), (cx + 8, cy + 8)])

        # Muscular Red Demon Body
        pygame.draw.circle(surf, (190, 25, 30), (cx, cy + 3), 13)
        pygame.draw.circle(surf, (225, 45, 45), (cx, cy + 3), 10)

        # Magma Veins on Chest
        pygame.draw.line(surf, (255, 180, 30), (cx, cy - 2), (cx, cy + 8), 2)
        pygame.draw.line(surf, (255, 140, 20), (cx - 5, cy + 2), (cx + 5, cy + 2), 2)

        # Demon Head
        pygame.draw.circle(surf, (170, 20, 25), (cx, cy - 8), 8)
        pygame.draw.circle(surf, (210, 35, 40), (cx, cy - 8), 6)

        # Huge Obsidian Horns
        pygame.draw.polygon(surf, (30, 30, 35), [(cx - 6, cy - 12), (cx - 13, cy - 22), (cx - 2, cy - 14)])
        pygame.draw.polygon(surf, (30, 30, 35), [(cx + 6, cy - 12), (cx + 13, cy - 22), (cx + 2, cy - 14)])

        # Blazing Fiery Crown
        crown = [(cx - 8, cy - 14), (cx - 4, cy - 20), (cx, cy - 16), (cx + 4, cy - 20), (cx + 8, cy - 14)]
        pygame.draw.polygon(surf, (255, 215, 0), crown)

        # Blazing Crimson Eyes & Fangs
        pygame.draw.circle(surf, (255, 255, 60), (cx - 3, cy - 8), 2)
        pygame.draw.circle(surf, (255, 255, 60), (cx + 3, cy - 8), 2)
        pygame.draw.line(surf, (255, 255, 255), (cx - 2, cy - 3), (cx - 2, cy - 1), 1)
        pygame.draw.line(surf, (255, 255, 255), (cx + 2, cy - 3), (cx + 2, cy - 1), 1)

        self._cache[cache_key] = surf
        return surf

    def get_gem_sprite(self, gem_type: str, frame_tick: int) -> pygame.Surface:
        """Facet-cut sparkling Gemstone sprite with dynamic glint."""
        glint = (frame_tick // 10) % 2
        cache_key = f"gem_{gem_type}_{glint}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        size = 18
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        cx, cy = 9, 9
        r = 6

        if gem_type == "red":
            c_main, c_light, c_dark = (240, 40, 70), (255, 140, 160), (160, 15, 35)
        elif gem_type == "green":
            c_main, c_light, c_dark = (40, 230, 110), (150, 255, 180), (15, 140, 55)
        else:  # blue
            c_main, c_light, c_dark = (40, 180, 255), (160, 230, 255), (20, 90, 180)

        # Faceted Diamond Polygon
        pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
        pygame.draw.polygon(surf, c_main, pts)

        # Upper Facet Light
        pts_top = [(cx, cy - r), (cx + r, cy), (cx, cy)]
        pygame.draw.polygon(surf, c_light, pts_top)

        # Lower Facet Dark
        pts_bot = [(cx - r, cy), (cx, cy + r), (cx, cy)]
        pygame.draw.polygon(surf, c_dark, pts_bot)

        # White Border & Specular Sparkle
        pygame.draw.polygon(surf, (255, 255, 255), pts, 1)
        if glint == 1:
            pygame.draw.circle(surf, (255, 255, 255), (cx - 2, cy - 2), 2)

        self._cache[cache_key] = surf
        return surf


# Global singleton instance
SPRITE_FACTORY = SpriteFactory()
