"""
Pygame window: the board on the left, optionally the network's signal flow in the middle, and a
side panel with what the AI sees (the 11 inputs) and which action it picks (with probabilities for
the AI, the pressed key for a human).
"""

import os
from typing import Final, Sequence

import numpy as np
import pygame

from env.snake_env import ACTION_NAMES, STATE_NAMES, SnakeEnvironment
from gui.network_view import NETWORK_W, NetworkView
from models.policy_net import NetworkTrace

CELL_PX: Final = 36
PANEL_W: Final = 330
MARGIN_PX: Final = 12

COLOR_BG: Final = (16, 20, 28)
COLOR_GRID: Final = (28, 34, 46)
COLOR_PANEL: Final = (22, 28, 40)
COLOR_BORDER: Final = (48, 60, 84)
COLOR_TEXT: Final = (220, 228, 240)
COLOR_DIM: Final = (120, 134, 160)
COLOR_ACCENT: Final = (0, 210, 255)
COLOR_GOLD: Final = (255, 205, 60)
COLOR_FOOD: Final = (235, 60, 60)
COLOR_HEAD: Final = (90, 235, 120)
COLOR_BODY: Final = (40, 170, 80)
COLOR_ON: Final = (255, 205, 60)
COLOR_OFF: Final = (52, 60, 78)

KOREAN_FONT_PATHS: Final = (
    '/System/Library/Fonts/AppleSDGothicNeo.ttc',
    '/System/Library/Fonts/Supplemental/AppleGothic.ttf',
    'C:\\Windows\\Fonts\\malgun.ttf',
    '/usr/share/fonts/truetype/nanum/NanumGothic.ttf',
)


def korean_font(size: int) -> pygame.font.Font:
    for path in KOREAN_FONT_PATHS:
        if os.path.exists(path):
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)


def match_key(event: pygame.event.Event, key: int, scancode: int) -> bool:
    """KEYDOWN match by key or physical scancode (letter keys arrive as Hangul in Korean IME)."""
    return event.key == key or getattr(event, 'scancode', None) == scancode


class SnakeViewer:
    def __init__(self, grid_size: int, title: str, show_network: bool = False):
        pygame.init()
        self.grid_size = grid_size
        self.board_px = grid_size * CELL_PX
        self.network_w = NETWORK_W if show_network else 0
        self.screen = pygame.display.set_mode(
            (self.board_px + 2 * MARGIN_PX + self.network_w + PANEL_W, self.board_px + 2 * MARGIN_PX))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.font_title = korean_font(20)
        self.font = korean_font(15)
        self.font_small = korean_font(13)
        self.network_view = NetworkView(self.font, self.font_small) if show_network else None

    def close(self):
        pygame.quit()

    def draw(
        self,
        env: SnakeEnvironment,
        mode_text: str,
        lines: Sequence[tuple[str, str]],
        chosen_action: int | None,
        action_probs: np.ndarray | None = None,
        footer: Sequence[str] = (),
        network_trace: NetworkTrace | None = None,
    ):
        self.screen.fill(COLOR_BG)
        self._draw_board(env)
        if self.network_view is not None:
            rect = pygame.Rect(self.board_px + 2 * MARGIN_PX, 0, self.network_w, self.screen.get_height())
            self.network_view.draw(self.screen, rect, network_trace)
        self._draw_panel(env, mode_text, lines, chosen_action, action_probs, footer)
        pygame.display.flip()

    def _cell_rect(self, x: int, y: int, inset: int = 0) -> pygame.Rect:
        return pygame.Rect(
            MARGIN_PX + x * CELL_PX + inset, MARGIN_PX + y * CELL_PX + inset,
            CELL_PX - 2 * inset, CELL_PX - 2 * inset)

    def _draw_board(self, env: SnakeEnvironment):
        board = pygame.Rect(MARGIN_PX, MARGIN_PX, self.board_px, self.board_px)
        pygame.draw.rect(self.screen, (10, 12, 18), board)
        for i in range(self.grid_size + 1):
            offset = i * CELL_PX
            pygame.draw.line(self.screen, COLOR_GRID, (MARGIN_PX + offset, MARGIN_PX),
                             (MARGIN_PX + offset, MARGIN_PX + self.board_px))
            pygame.draw.line(self.screen, COLOR_GRID, (MARGIN_PX, MARGIN_PX + offset),
                             (MARGIN_PX + self.board_px, MARGIN_PX + offset))
        pygame.draw.rect(self.screen, COLOR_FOOD, self._cell_rect(*env.food, inset=4), border_radius=6)
        for index, (x, y) in enumerate(reversed(env.body)):
            color = COLOR_HEAD if index == len(env.body) - 1 else COLOR_BODY
            pygame.draw.rect(self.screen, color, self._cell_rect(x, y, inset=2), border_radius=5)
        pygame.draw.rect(self.screen, COLOR_BORDER, board, 2)

    def _text(self, text: str, pos: tuple[int, int], font: pygame.font.Font, color=COLOR_TEXT):
        self.screen.blit(font.render(text, True, color), pos)

    def _draw_panel(self, env, mode_text, lines, chosen_action, action_probs, footer):
        x0 = self.board_px + 2 * MARGIN_PX + self.network_w
        pygame.draw.rect(self.screen, COLOR_PANEL, pygame.Rect(x0, 0, PANEL_W, self.screen.get_height()))
        x = x0 + 14
        y = 14
        self._text(mode_text, (x, y), self.font_title, COLOR_ACCENT)
        y += 34
        for label, value in lines:
            self._text(label, (x, y), self.font, COLOR_DIM)
            value_surface = self.font.render(value, True, COLOR_TEXT)
            self.screen.blit(value_surface, (x0 + PANEL_W - 16 - value_surface.get_width(), y))
            y += 22

        if self.network_view is None:  # otherwise the inputs are labelled in the network view
            y += 8
            self._text('AI가 보는 입력 (11개)', (x, y), self.font, COLOR_ACCENT)
            y += 24
            for name, value in zip(STATE_NAMES, env.state()):
                is_on = value > 0.5
                pygame.draw.circle(self.screen, COLOR_ON if is_on else COLOR_OFF, (x + 7, y + 9), 6)
                self._text(name, (x + 22, y), self.font_small, COLOR_TEXT if is_on else COLOR_DIM)
                y += 19

        y += 10
        self._text('행동', (x, y), self.font, COLOR_ACCENT)
        y += 24
        bar_w = PANEL_W - 190
        for action, name in enumerate(ACTION_NAMES):
            is_chosen = action == chosen_action
            self._text(name, (x, y), self.font_small, COLOR_GOLD if is_chosen else COLOR_DIM)
            share = float(action_probs[action]) if action_probs is not None else float(is_chosen)
            bar = pygame.Rect(x + 120, y + 4, bar_w, 10)
            pygame.draw.rect(self.screen, COLOR_OFF, bar, border_radius=4)
            pygame.draw.rect(self.screen, COLOR_GOLD if is_chosen else COLOR_ACCENT,
                             pygame.Rect(bar.x, bar.y, int(bar_w * share), 10), border_radius=4)
            if action_probs is not None:
                self._text(f'{share * 100:3.0f}%', (bar.right + 6, y), self.font_small, COLOR_TEXT)
            y += 22

        y = self.screen.get_height() - 18 * len(footer) - 12
        for line in footer:
            self._text(line, (x, y), self.font_small, COLOR_DIM)
            y += 18
