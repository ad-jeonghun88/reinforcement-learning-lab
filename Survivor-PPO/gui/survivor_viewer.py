import os
import math
import pygame
from typing import List, Dict, Any, Tuple
import numpy as np

from gui.sprites import SPRITE_FACTORY


def get_korean_font(size: int, bold: bool = False) -> pygame.font.Font:
    paths = [
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "/System/Library/Fonts/CoreAddition/AppleSDGothicNeo.ttc",
        "C:\\Windows\\Fonts\\malgun.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    ]
    for p in paths:
        if os.path.exists(p):
            try:
                f = pygame.font.Font(p, size)
                f.set_bold(bold)
                return f
            except Exception:
                pass
    return pygame.font.Font(None, size)


class SurvivorViewer:
    WINDOW_WIDTH = 1120
    WINDOW_HEIGHT = 640
    ARENA_WIDTH = 800
    ARENA_HEIGHT = 600

    # Color Palette
    C_BG = (12, 14, 22)
    C_ARENA_BG = (16, 20, 32)
    C_GRID = (28, 36, 54)
    C_BORDER = (45, 60, 90)
    C_SIDEBAR = (20, 26, 40)
    C_CYAN = (0, 220, 255)
    C_GOLD = (255, 205, 50)
    C_GREEN = (40, 240, 110)
    C_RED = (255, 60, 80)
    C_PURPLE = (180, 80, 240)
    C_WHITE = (240, 245, 255)
    C_DIM = (130, 150, 180)

    ACTION_NAMES = [
        "정지 (Stay)",
        "↑ 상 (Up)",
        "↗ 우상 (Up-Right)",
        "→ 우 (Right)",
        "↘ 우하 (Down-Right)",
        "↓ 하 (Down)",
        "↙ 좌하 (Down-Left)",
        "← 좌 (Left)",
        "↖ 좌상 (Up-Left)",
    ]

    def __init__(self):
        pygame.init()
        pygame.display.set_caption("🧛 Survivor-PPO: 360° Bullet Hell Vampire Survival AI")
        self.screen = pygame.display.set_mode((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()

        # Fonts (Korean-compatible)
        self.font_title = get_korean_font(16, bold=True)
        self.font_main = get_korean_font(13, bold=True)
        self.font_small = get_korean_font(11)
        self.font_micro = get_korean_font(10)

        # Pulse animation timer
        self.anim_tick = 0

    def draw_frame(
        self,
        env: Any,
        agent: Any,
        selected_action: int,
        epoch: int = 1,
        ep_reward: float = 0.0,
        best_reward: float = 0.0,
        speed_mult: int = 1,
        is_human: bool = False,
        is_paused: bool = False,
    ):
        self.anim_tick += 1
        self.screen.fill(self.C_BG)

        # 1. Draw Arena Canvas
        arena_rect = pygame.Rect(20, 20, self.ARENA_WIDTH, self.ARENA_HEIGHT)
        pygame.draw.rect(self.screen, self.C_ARENA_BG, arena_rect)
        pygame.draw.rect(self.screen, self.C_BORDER, arena_rect, 2)

        # Arena Grid lines
        for x in range(20, 20 + self.ARENA_WIDTH, 40):
            pygame.draw.line(self.screen, self.C_GRID, (x, 20), (x, 20 + self.ARENA_HEIGHT), 1)
        for y in range(20, 20 + self.ARENA_HEIGHT, 40):
            pygame.draw.line(self.screen, self.C_GRID, (20, y), (20 + self.ARENA_WIDTH, y), 1)

        ox, oy = 20, 20  # Arena Offset

        # Draw EXP Gems (Pixel-Art Faceted Crystals with Shimmer)
        for gem in env.gems:
            gx, gy = int(ox + gem.x), int(oy + gem.y)
            g_type = getattr(gem, "gem_type", getattr(gem, "type", "blue"))
            gem_surf = SPRITE_FACTORY.get_gem_sprite(g_type, self.anim_tick)
            self.screen.blit(gem_surf, (gx - gem_surf.get_width() // 2, gy - gem_surf.get_height() // 2))

        # Draw Garlic Aura
        garlic_radius = int(env.garlic.radius)
        aura_surface = pygame.Surface((garlic_radius * 2, garlic_radius * 2), pygame.SRCALPHA)
        pulse = 14 + int(5 * math.sin(self.anim_tick * 0.15))
        pygame.draw.circle(aura_surface, (40, 240, 110, pulse), (garlic_radius, garlic_radius), garlic_radius)
        pygame.draw.circle(aura_surface, (100, 255, 160, pulse + 20), (garlic_radius, garlic_radius), garlic_radius, 2)
        self.screen.blit(aura_surface, (int(ox + env.player_x - garlic_radius), int(oy + env.player_y - garlic_radius)))

        # Draw Enemies (Pixel-Art Animated Sprites: Bat 🦇, Zombie 🧟, Skeleton 💀, Boss 👹)
        for e in env.enemies:
            ex, ey = int(ox + e.x), int(oy + e.y)
            dx_to_p = env.player_x - e.x

            if e.type == "bat":
                e_surf = SPRITE_FACTORY.get_bat_sprite(self.anim_tick)
            elif e.type == "zombie":
                e_surf = SPRITE_FACTORY.get_zombie_sprite(self.anim_tick, dx_to_p)
            elif e.type == "skeleton":
                e_surf = SPRITE_FACTORY.get_skeleton_sprite(self.anim_tick, dx_to_p)
            elif e.type == "boss":
                e_surf = SPRITE_FACTORY.get_boss_sprite(self.anim_tick)
            else:
                e_surf = SPRITE_FACTORY.get_zombie_sprite(self.anim_tick, dx_to_p)

            self.screen.blit(e_surf, (ex - e_surf.get_width() // 2, ey - e_surf.get_height() // 2))

            # Mini HP bar for damaged enemies or Boss
            if (e.type in ["boss", "skeleton"] or e.hp < e.max_hp) and e.max_hp > 0:
                hp_w = max(16, int(e.radius * 2))
                cur_hp_w = max(0, int(hp_w * (e.hp / e.max_hp)))
                pygame.draw.rect(self.screen, (50, 15, 15), (ex - hp_w // 2, ey - int(e.radius) - 8, hp_w, 3))
                pygame.draw.rect(self.screen, self.C_GREEN if e.hp > (e.max_hp * 0.3) else self.C_RED, (ex - hp_w // 2, ey - int(e.radius) - 8, cur_hp_w, 3))

        # Draw Projectiles (Magic Wand Magic Energy Bolts)
        for proj in env.projectiles:
            px, py = int(ox + proj.x), int(oy + proj.y)
            pygame.draw.circle(self.screen, proj.color, (px, py), int(proj.radius) + 1)
            pygame.draw.circle(self.screen, self.C_WHITE, (px, py), int(proj.radius) - 1)
            # Trailing Light Particle Beam
            tail_x = int(px - proj.vx * 2.2)
            tail_y = int(py - proj.vy * 2.2)
            pygame.draw.line(self.screen, (100, 230, 255), (px, py), (tail_x, tail_y), 3)

        # Draw Spinning Orbs (Orbital Mystic Blades)
        for ox_pos, oy_pos in env.orbs.get_orb_positions(env.player_x, env.player_y):
            opx, opy = int(ox + ox_pos), int(oy + oy_pos)
            pygame.draw.circle(self.screen, (0, 150, 255), (opx, opy), 9)
            pygame.draw.circle(self.screen, self.C_CYAN, (opx, opy), 7)
            pygame.draw.circle(self.screen, self.C_WHITE, (opx, opy), 3)

        # Draw Wizard Player (Pixel-Art Sprite with Pointed Hat, Crystal Staff, and HP Bar)
        plx, ply = int(ox + env.player_x), int(oy + env.player_y)
        dx, dy = env.ACTIONS[selected_action]
        p_surf = SPRITE_FACTORY.get_player_sprite(self.anim_tick, (dx, dy))
        self.screen.blit(p_surf, (plx - p_surf.get_width() // 2, ply - p_surf.get_height() // 2))

        # Player Mini HP Bar above head
        hp_bar_w = 34
        cur_hp_bar_w = int(hp_bar_w * max(0.0, env.hp / env.max_hp))
        pygame.draw.rect(self.screen, (50, 15, 15), (plx - 17, ply - 24, hp_bar_w, 4))
        pygame.draw.rect(self.screen, self.C_GREEN if env.hp > 30 else self.C_RED, (plx - 17, ply - 24, cur_hp_bar_w, 4))
        pygame.draw.rect(self.screen, (100, 120, 150), (plx - 17, ply - 24, hp_bar_w, 4), 1)

        # 2. Draw Right Sidebar (Telemetry & Radar)
        sb_x = 840
        sb_y = 20
        sb_w = 260
        sb_h = self.ARENA_HEIGHT

        pygame.draw.rect(self.screen, self.C_SIDEBAR, (sb_x, sb_y, sb_w, sb_h))
        pygame.draw.rect(self.screen, self.C_BORDER, (sb_x, sb_y, sb_w, sb_h), 2)

        # Sidebar Title
        title_surf = self.font_title.render("⚡ SURVIVOR AI (PPO)", True, self.C_CYAN)
        self.screen.blit(title_surf, (sb_x + 15, sb_y + 12))

        mode_str = "[HUMAN JOYPAD]" if is_human else "[AI PPO PILOT]"
        mode_col = self.C_GOLD if is_human else self.C_GREEN
        mode_surf = self.font_small.render(mode_str, True, mode_col)
        self.screen.blit(mode_surf, (sb_x + sb_w - mode_surf.get_width() - 15, sb_y + 14))

        # 360° Circular Threat Radar
        radar_cx = sb_x + 130
        radar_cy = sb_y + 105
        radar_r = 45

        pygame.draw.circle(self.screen, (10, 14, 24), (radar_cx, radar_cy), radar_r)
        pygame.draw.circle(self.screen, self.C_BORDER, (radar_cx, radar_cy), radar_r, 1)
        pygame.draw.circle(self.screen, self.C_GRID, (radar_cx, radar_cy), radar_r // 2, 1)

        # Draw radar sectors
        num_rays = 36
        ray_step = (2 * math.pi) / num_rays
        obs = env._get_observation()
        monster_radar = obs[:36]

        for i in range(num_rays):
            danger = monster_radar[i]
            if danger > 0.05:
                ang = i * ray_step
                col = self.C_RED if danger > 0.6 else (self.C_GOLD if danger > 0.3 else self.C_GREEN)
                end_x = radar_cx + int(math.cos(ang) * radar_r * danger)
                end_y = radar_cy + int(math.sin(ang) * radar_r * danger)
                pygame.draw.line(self.screen, col, (radar_cx, radar_cy), (end_x, end_y), 2)

        # Radar center dot
        pygame.draw.circle(self.screen, self.C_CYAN, (radar_cx, radar_cy), 3)

        radar_lbl = self.font_micro.render("360° THREAT RADAR", True, self.C_DIM)
        self.screen.blit(radar_lbl, (radar_cx - radar_lbl.get_width() // 2, radar_cy + radar_r + 6))

        # Action Probabilities
        act_y = sb_y + 175
        act_lbl = self.font_small.render("🎮 MOVEMENT ACTION LOGITS", True, self.C_CYAN)
        self.screen.blit(act_lbl, (sb_x + 15, act_y))

        # Get policy probs from agent if available
        probs = np.zeros(9)
        if agent is not None:
            import torch
            with torch.no_grad():
                st_t = torch.FloatTensor(obs).to(agent.device)
                logits, _ = agent.network(st_t)
                probs = torch.softmax(logits, dim=-1).cpu().numpy().flatten()
        else:
            probs[selected_action] = 1.0

        for idx, (name, prob) in enumerate(zip(self.ACTION_NAMES, probs)):
            row_y = act_y + 20 + idx * 16
            is_chosen = (idx == selected_action)

            lbl_col = self.C_GOLD if is_chosen else (self.C_WHITE if prob > 0.1 else self.C_DIM)
            txt = self.font_micro.render(name, True, lbl_col)
            self.screen.blit(txt, (sb_x + 15, row_y))

            # Prob bar
            bar_w = 90
            bar_fill = int(bar_w * prob)
            pygame.draw.rect(self.screen, (30, 40, 60), (sb_x + 150, row_y + 3, bar_w, 7))
            bar_col = self.C_GOLD if is_chosen else (self.C_CYAN if prob > 0.15 else self.C_DIM)
            pygame.draw.rect(self.screen, bar_col, (sb_x + 150, row_y + 3, bar_fill, 7))

        # Telemetry & Stats
        stats_y = sb_y + 355
        pygame.draw.line(self.screen, self.C_BORDER, (sb_x + 15, stats_y), (sb_x + sb_w - 15, stats_y), 1)

        mins = int(env.time_alive // 60)
        secs = env.time_alive % 60
        time_str = f"{mins:02d}:{secs:04.1f}"
        dmg_mult = getattr(env, "damage_multiplier", 1.0)
        dmg_pct = int((dmg_mult - 1.0) * 100)

        stats = [
            (f"⏱️ 생존 시간 (Endless):", time_str, self.C_GOLD),
            (f"⚔️ 공격력 증폭 (보석):", f"+{dmg_pct}% ({dmg_mult:.2f}x)", self.C_GOLD),
            (f"💀 처치 수 (Kills):", f"{env.kill_count:3d} 마리", self.C_WHITE),
            (f"⭐ 레벨 (Level):", f"Lv.{env.level} ({env.exp}/{env.exp_to_next})", self.C_CYAN),
            (f"❤️ 플레이어 HP:", f"{max(0.0, env.hp):4.1f} / {env.max_hp:.0f}", self.C_GREEN if env.hp > 30 else self.C_RED),
            (f"👾 활성 몬스터:", f"{len(env.enemies)} 마리", self.C_WHITE),
            (f"💎 보석 수:", f"{len(env.gems)} 개", self.C_CYAN),
            (f"🏆 에포크 / 최고보상:", f"Ep.{epoch} / {best_reward:+5.1f}", self.C_DIM),
        ]

        for i, (k, v, v_col) in enumerate(stats):
            sy = stats_y + 10 + i * 18
            k_surf = self.font_micro.render(k, True, self.C_DIM)
            v_surf = self.font_micro.render(v, True, v_col)
            self.screen.blit(k_surf, (sb_x + 15, sy))
            self.screen.blit(v_surf, (sb_x + sb_w - v_surf.get_width() - 15, sy))

        # Hotkeys footer
        hk_y = sb_y + sb_h - 45
        pygame.draw.line(self.screen, self.C_BORDER, (sb_x + 15, hk_y - 5), (sb_x + sb_w - 15, hk_y - 5), 1)
        hk_1 = self.font_micro.render("[SPACE] 일시정지  [1/2/3] 1x/5x/20x", True, self.C_DIM)
        hk_2 = self.font_micro.render("[H] 인간/AI 전환  [S] 저장  [R] 리셋", True, self.C_DIM)
        self.screen.blit(hk_1, (sb_x + 15, hk_y))
        self.screen.blit(hk_2, (sb_x + 15, hk_y + 15))

        pygame.display.flip()
        self.clock.tick(60 if speed_mult == 1 else 0)

    def close(self):
        pygame.quit()
