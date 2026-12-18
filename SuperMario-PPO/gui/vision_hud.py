"""
Live Mario Vision & 4-Frame Stack + Joypad Action Probability HUD.
"""

import os
from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import pygame
import torch

from models.ppo_agent import MarioPPOAgent
from env.actions import ACTIONS_NAMES

COLOR_BG = (14, 18, 26)
COLOR_PANEL = (20, 26, 38)
COLOR_BORDER = (40, 52, 75)
COLOR_TEXT = (220, 230, 245)
COLOR_TEXT_DIM = (125, 140, 165)
COLOR_ACCENT = (0, 220, 255)
COLOR_GOLD = (255, 205, 50)
COLOR_GREEN = (50, 230, 110)
COLOR_RED = (255, 75, 90)


def get_korean_font(size: int) -> pygame.font.Font:
    korean_font_paths = [
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "/System/Library/Fonts/CoreAddition/AppleSDGothicNeo.ttc",
        "C:\\Windows\\Fonts\\malgun.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    ]
    for path in korean_font_paths:
        if os.path.exists(path):
            try:
                return pygame.font.Font(path, size)
            except Exception:
                pass
    return pygame.font.Font(None, size)


class MarioVisionHUD:
    """
    Renders 4-Frame Vision Stack, Nature CNN feature activations, and Joypad Action Probabilities.
    """
    def __init__(self, x: int = 760, y: int = 0, width: int = 340, height: int = 720):
        self.rect = pygame.Rect(x, y, width, height)
        self.font_title = get_korean_font(20)
        self.font_main = get_korean_font(15)
        self.font_small = get_korean_font(12)

    def draw(
        self,
        surface: pygame.Surface,
        agent: MarioPPOAgent,
        stacked_state: np.ndarray,
        selected_action: int,
        x_pos: float,
        progress: float,
        score: int,
        time_left: int,
        epoch: int,
        ep_reward: float,
        best_reward: float,
        fps: float,
        speed_mult: int,
        is_human: bool = False,
        is_paused: bool = False,
    ):
        # 1. Panel Background
        pygame.draw.rect(surface, COLOR_PANEL, self.rect)
        pygame.draw.line(surface, COLOR_BORDER, (self.rect.left, 0), (self.rect.left, self.rect.height), 2)

        # 2. Header
        title_s = self.font_title.render("[Mario Vision CNN (PPO)]", True, COLOR_ACCENT)
        surface.blit(title_s, (self.rect.x + 15, 14))

        # 3. Draw 4-Frame Stack (Mario's 4 Eyes)
        self._draw_frame_stack(surface, stacked_state)

        # 4. Draw Joypad Action Probability Bars
        self._draw_action_probs(surface, agent, selected_action)

        # 5. Game Telemetry
        self._draw_telemetry(
            surface,
            x_pos=x_pos,
            progress=progress,
            score=score,
            time_left=time_left,
            epoch=epoch,
            ep_reward=ep_reward,
            best_reward=best_reward,
            loss=agent.last_loss,
            fps=fps,
            speed_mult=speed_mult,
            is_human=is_human,
            is_paused=is_paused,
        )

    def _draw_frame_stack(self, surface: pygame.Surface, stacked_state: np.ndarray):
        box_y = 42
        box_h = 150
        box_rect = pygame.Rect(self.rect.x + 10, box_y, self.rect.width - 20, box_h)
        pygame.draw.rect(surface, COLOR_BG, box_rect, border_radius=6)
        pygame.draw.rect(surface, COLOR_BORDER, box_rect, 1, border_radius=6)

        hdr = self.font_main.render("👀 마리오 시각 입력 (8-Frame Stack)", True, COLOR_ACCENT)
        surface.blit(hdr, (box_rect.x + 8, box_y + 4))

        # Render 8 mini frames in 2 rows of 4 (t-7..t-4, t-3..t)
        f_size = 46
        labels = ["t-7", "t-6", "t-5", "t-4", "t-3", "t-2", "t-1", "t(현재)"]
        for i in range(8):
            row = i // 4
            col = i % 4
            fx = box_rect.x + 8 + col * 76
            fy = box_y + 24 + row * 60

            if stacked_state is not None and i < stacked_state.shape[0]:
                frame_gray = (stacked_state[i] * 255.0).astype(np.uint8)
                surf_mini = pygame.surfarray.make_surface(np.repeat(frame_gray.T[:, :, None], 3, axis=2))  # surfarray is (x, y)
                # Average when shrinking 84 -> 46 px; nearest sampling dropped 1 px wide objects
                # (flagpole) in 38 of 84 column positions, so they blinked between tiles.
                surf_mini = pygame.transform.smoothscale(surf_mini, (f_size, f_size))
                surface.blit(surf_mini, (fx, fy))
            else:
                pygame.draw.rect(surface, (30, 40, 55), (fx, fy, f_size, f_size))

            border_col = COLOR_GOLD if i == 7 else COLOR_BORDER
            pygame.draw.rect(surface, border_col, (fx, fy, f_size, f_size), 1)

            lbl = self.font_small.render(labels[i], True, COLOR_GOLD if i == 7 else COLOR_TEXT_DIM)
            surface.blit(lbl, (fx + 4, fy + f_size + 1))

    def _draw_action_probs(self, surface: pygame.Surface, agent: MarioPPOAgent, selected_action: int):
        box_y = 196
        box_h = 175
        box_rect = pygame.Rect(self.rect.x + 10, box_y, self.rect.width - 20, box_h)
        pygame.draw.rect(surface, COLOR_BG, box_rect, border_radius=6)
        pygame.draw.rect(surface, COLOR_BORDER, box_rect, 1, border_radius=6)

        hdr = self.font_main.render(f"🎮 조이패드 행동 확률 ({len(ACTIONS_NAMES)} Actions)", True, COLOR_ACCENT)
        surface.blit(hdr, (box_rect.x + 8, box_y + 4))

        # Softmax probabilities from last logits
        probs = [1.0 / len(ACTIONS_NAMES)] * len(ACTIONS_NAMES)
        if agent.network.last_logits is not None:
            logits = agent.network.last_logits[0].detach().cpu()
            p_t = torch.softmax(logits, dim=-1).tolist()
            probs = p_t

        bar_w = 105
        bar_h = 8
        for i, (name, prob) in enumerate(zip(ACTIONS_NAMES, probs)):
            y = box_y + 24 + i * 18
            is_chosen = (i == selected_action)

            lbl = self.font_small.render(name, True, COLOR_GOLD if is_chosen else COLOR_TEXT_DIM)
            surface.blit(lbl, (box_rect.x + 8, y - 2))

            bx = box_rect.right - bar_w - 48
            pygame.draw.rect(surface, (35, 45, 60), (bx, y + 2, bar_w, bar_h), border_radius=2)

            fill_len = int(prob * bar_w)
            bar_col = COLOR_GOLD if is_chosen else (0, 200, 255)
            if fill_len > 0:
                pygame.draw.rect(surface, bar_col, (bx, y + 2, fill_len, bar_h), border_radius=2)

            pct_s = self.font_small.render(f"{prob * 100:4.1f}%", True, COLOR_GOLD if is_chosen else COLOR_TEXT)
            surface.blit(pct_s, (box_rect.right - 42, y - 2))

    def _draw_telemetry(
        self,
        surface: pygame.Surface,
        x_pos: float,
        progress: float,
        score: int,
        time_left: int,
        epoch: int,
        ep_reward: float,
        best_reward: float,
        loss: float,
        fps: float,
        speed_mult: int,
        is_human: bool,
        is_paused: bool,
    ):
        box_y = 375
        box_h = 335
        box_rect = pygame.Rect(self.rect.x + 10, box_y, self.rect.width - 20, box_h)
        pygame.draw.rect(surface, COLOR_BG, box_rect, border_radius=8)
        pygame.draw.rect(surface, COLOR_BORDER, box_rect, 1, border_radius=8)

        y_off = box_y + 8
        line_h = 21

        def draw_row(label: str, value: str, val_col: Tuple[int, int, int] = COLOR_TEXT):
            nonlocal y_off
            lbl_s = self.font_main.render(label, True, COLOR_TEXT_DIM)
            val_s = self.font_main.render(value, True, val_col)
            surface.blit(lbl_s, (box_rect.x + 10, y_off))
            surface.blit(val_s, (box_rect.right - val_s.get_width() - 10, y_off))
            y_off += line_h

        mode_str = "[USER] 키보드 조이패드" if is_human else "[AI] Vision CNN (PPO)"
        draw_row("플레이 모드:", mode_str, COLOR_GOLD if is_human else COLOR_GREEN)

        draw_row("학습 에포크 (Epoch):", f"{epoch}", COLOR_ACCENT)
        draw_row("마리오 X 위치:", f"🚩 {x_pos:5.0f} px", COLOR_GREEN if x_pos > 1000 else COLOR_TEXT)
        draw_row("1-1 스테이지 진행도:", f"{progress:5.1f} %", COLOR_GOLD if progress > 50 else COLOR_TEXT)
        draw_row("인게임 점수:", f"{score} 점", COLOR_GOLD)
        draw_row("남은 시간:", f"{time_left} 초", COLOR_TEXT)

        draw_row("현재 에피소드 보상:", f"{ep_reward:+6.1f}", COLOR_GREEN if ep_reward >= 0 else COLOR_RED)
        draw_row("최고 보상 기록:", f"{best_reward:+6.1f}", COLOR_GOLD)
        draw_row("타겟 저장 모델:", "champion_mario.pth", COLOR_ACCENT)
        draw_row("CNN PPO 손실:", f"{loss:.4f}", COLOR_TEXT)
        draw_row("시뮬레이션 배속:", f"{speed_mult}x (FPS: {fps:3.0f})", COLOR_TEXT)

        # Controls
        y_off += 6
        pygame.draw.line(surface, COLOR_BORDER, (box_rect.x + 8, y_off), (box_rect.right - 8, y_off), 1)
        y_off += 6

        ctrl_title = self.font_main.render("[조작 안내] (Hotkeys)", True, COLOR_ACCENT)
        surface.blit(ctrl_title, (box_rect.x + 10, y_off))
        y_off += 18

        controls = [
            ("[SPACE]", "일시정지 / 계속"),
            ("[1 / 2 / 3]", "1x / 5x / 20x 배속 조절"),
            ("[H]", "수동 조이패드 ↔ AI 전환"),
            ("[방향키 / Z / X]", "수동 이동 / 점프(A) / 대시(B)"),
            ("[S]", "챔피언 마리오 모델 즉시 저장"),
            ("[R]", "스테이지 즉시 리셋"),
        ]
        for key, desc in controls:
            k_s = self.font_small.render(key, True, COLOR_GOLD)
            d_s = self.font_small.render(desc, True, COLOR_TEXT_DIM)
            surface.blit(k_s, (box_rect.x + 10, y_off))
            surface.blit(d_s, (box_rect.x + 115, y_off))
            y_off += 15
