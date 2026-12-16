"""
60 FPS Retro Screen Viewer & CRT Scanline HUD for Super Mario Bros.
"""

from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import pygame

from models.ppo_agent import MarioPPOAgent
from gui.vision_hud import MarioVisionHUD


class MarioScreenViewer:
    """
    Renders 60 FPS upscaled authentic NES Mario screen and Vision HUD.
    """
    def __init__(self, width: int = 1100, height: int = 720):
        pygame.init()
        pygame.font.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("🍄 SuperMario-PPO: 1985 NES Super Mario Bros CNN Vision AI")
        self.clock = pygame.time.Clock()

        self.hud = MarioVisionHUD(x=760, y=0, width=340, height=height)
        self.game_viewport_w = 760
        self.game_viewport_h = 720

    def close(self):
        pygame.quit()

    def draw_frame(
        self,
        rgb_screen: np.ndarray,
        stacked_state: np.ndarray,
        agent: MarioPPOAgent,
        selected_action: int,
        x_pos: float,
        progress: float,
        score: int,
        time_left: int,
        epoch: int,
        ep_reward: float,
        best_reward: float,
        speed_mult: int = 1,
        is_human: bool = False,
        is_paused: bool = False,
    ):
        self.screen.fill((0, 0, 0))

        # 1. Render Upscaled NES Screen (240x256 -> 760x720)
        if rgb_screen is not None:
            # Transpose (H, W, C) -> (W, H, C) for Pygame
            surf_raw = pygame.surfarray.make_surface(np.transpose(rgb_screen, (1, 0, 2)))
            surf_scaled = pygame.transform.scale(surf_raw, (self.game_viewport_w, self.game_viewport_h))
            self.screen.blit(surf_scaled, (0, 0))

            # Subtle Retro Scanlines
            for sy in range(0, self.game_viewport_h, 4):
                pygame.draw.line(self.screen, (0, 0, 0), (0, sy), (self.game_viewport_w, sy), 1)

        # 2. Render Vision & Telemetry HUD
        fps = self.clock.get_fps()
        self.hud.draw(
            surface=self.screen,
            agent=agent,
            stacked_state=stacked_state,
            selected_action=selected_action,
            x_pos=x_pos,
            progress=progress,
            score=score,
            time_left=time_left,
            epoch=epoch,
            ep_reward=ep_reward,
            best_reward=best_reward,
            fps=fps,
            speed_mult=speed_mult,
            is_human=is_human,
            is_paused=is_paused,
        )

        pygame.display.flip()
        if speed_mult == 1:
            self.clock.tick(60)  # Rock-solid 60 FPS standard display rate
        elif speed_mult == 5:
            self.clock.tick(300)
        else:
            self.clock.tick(0)
