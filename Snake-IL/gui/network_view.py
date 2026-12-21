"""
Draws the policy network's signal flow for the current move.

All 18,000-odd connections would be an unreadable blur, so each hidden layer shows only its
most active nodes, and only connections that carry a strong signal (weight x the sending
node's value) are drawn: thicker = stronger, blue = pushes the next node up, red = pushes it down.
"""

from typing import Final

import numpy as np
import pygame

from env.snake_env import ACTION_NAMES, STATE_NAMES
from models.policy_net import NetworkTrace

NETWORK_W: Final = 520
SHOWN_HIDDEN_NODES: Final = 10
# Connections weaker than this share of the strongest one in the same layer gap are not drawn.
MIN_SIGNAL_SHARE: Final = 0.12
MAX_LINE_PX: Final = 5

COLOR_BG: Final = (18, 23, 34)
COLOR_TEXT: Final = (220, 228, 240)
COLOR_DIM: Final = (120, 134, 160)
COLOR_ACCENT: Final = (0, 210, 255)
COLOR_GOLD: Final = (255, 205, 60)
COLOR_OFF: Final = (52, 60, 78)
COLOR_PLUS: Final = (70, 160, 255)
COLOR_MINUS: Final = (255, 80, 90)

# Horizontal node positions from the view's left edge: input, hidden 1, hidden 2, output.
COLUMN_X: Final = (120, 215, 310, 395)
TOP_PX: Final = 78
BOTTOM_MARGIN_PX: Final = 46


def _blend(color: tuple[int, int, int], share: float) -> tuple[int, int, int]:
    """`color` faded towards the background; share 1 = full color."""
    return tuple(int(bg + (c - bg) * share) for c, bg in zip(color, COLOR_BG))


def _column_y(count: int, top: int, bottom: int) -> list[int]:
    step = (bottom - top) / count
    return [int(top + step * (index + 0.5)) for index in range(count)]


def _shown_nodes(trace: NetworkTrace) -> list[np.ndarray]:
    """Node indices drawn per layer: all inputs and outputs, the most active hidden nodes."""
    shown = [np.arange(len(trace.layers[0]))]
    for values in trace.layers[1:-1]:
        top = np.argsort(values)[::-1][:SHOWN_HIDDEN_NODES]
        shown.append(np.sort(top))
    shown.append(np.arange(len(trace.layers[-1])))
    return shown


class NetworkView:
    def __init__(self, font: pygame.font.Font, font_small: pygame.font.Font):
        self.font = font
        self.font_small = font_small

    def _text(self, surface, text, pos, font, color, align='left'):
        image = font.render(text, True, color)
        x, y = pos
        if align == 'right':
            x -= image.get_width()
        elif align == 'center':
            x -= image.get_width() // 2
        surface.blit(image, (x, y - image.get_height() // 2))

    def draw(self, surface: pygame.Surface, rect: pygame.Rect, trace: NetworkTrace | None):
        pygame.draw.rect(surface, COLOR_BG, rect)
        self._text(surface, '신경망 속 신호 흐름', (rect.x + 16, rect.y + 24), self.font, COLOR_ACCENT)
        self._text(surface, '선: 파랑 = 키우는 신호, 빨강 = 줄이는 신호, 굵을수록 셈',
                   (rect.x + 16, rect.y + 48), self.font_small, COLOR_DIM)
        if trace is None:
            return

        shown = _shown_nodes(trace)
        bottom = rect.bottom - BOTTOM_MARGIN_PX
        positions = [
            {int(node): (rect.x + COLUMN_X[k], y)
             for node, y in zip(nodes, _column_y(len(nodes), rect.y + TOP_PX, bottom))}
            for k, nodes in enumerate(shown)
        ]
        self._draw_connections(surface, trace, shown, positions)
        self._draw_nodes(surface, trace, positions)

        captions = ('입력 11', '은닉층 1', '은닉층 2', '행동 3')
        for x, caption in zip(COLUMN_X, captions):
            self._text(surface, caption, (rect.x + x, bottom + 14), self.font_small, COLOR_ACCENT, 'center')
        self._text(surface, f'은닉층은 128개 중 지금 가장 센 {SHOWN_HIDDEN_NODES}개만',
                   (rect.x + 16, bottom + 34), self.font_small, COLOR_DIM)

    def _draw_connections(self, surface, trace, shown, positions):
        for k, weights in enumerate(trace.weights):
            senders, receivers = shown[k], shown[k + 1]
            # signal[j, i] = what sender i adds to receiver j right now.
            signal = weights[np.ix_(receivers, senders)] * trace.layers[k][senders]
            strongest = float(np.abs(signal).max())
            if strongest <= 0.0:
                continue
            # Draw weak lines first so strong ones end up on top.
            for flat in np.argsort(np.abs(signal), axis=None):
                j, i = np.unravel_index(flat, signal.shape)
                share = abs(float(signal[j, i])) / strongest
                if share < MIN_SIGNAL_SHARE:
                    continue
                color = _blend(COLOR_PLUS if signal[j, i] > 0 else COLOR_MINUS, 0.25 + 0.75 * share)
                width = max(1, round(MAX_LINE_PX * share))
                pygame.draw.line(surface, color, positions[k][int(senders[i])],
                                 positions[k + 1][int(receivers[j])], width)

    def _draw_nodes(self, surface, trace, positions):
        for (node, (x, y)), value in zip(positions[0].items(), trace.layers[0]):
            is_on = value > 0.5
            pygame.draw.circle(surface, COLOR_GOLD if is_on else COLOR_OFF, (x, y), 7)
            self._text(surface, STATE_NAMES[node], (x - 13, y), self.font_small,
                       COLOR_TEXT if is_on else COLOR_DIM, 'right')

        for k in (1, 2):
            values = trace.layers[k]
            strongest = max(float(values.max()), 1e-6)
            for node, (x, y) in positions[k].items():
                share = max(0.0, float(values[node])) / strongest
                pygame.draw.circle(surface, _blend(COLOR_ACCENT, 0.2 + 0.8 * share), (x, y), 8)
                pygame.draw.circle(surface, COLOR_DIM, (x, y), 8, 1)

        best = int(np.argmax(trace.probabilities))
        for node, (x, y) in positions[-1].items():
            is_best = node == best
            share = float(trace.probabilities[node])
            pygame.draw.circle(surface, COLOR_GOLD if is_best else COLOR_OFF, (x, y), 8 + int(6 * share))
            color = COLOR_GOLD if is_best else COLOR_TEXT
            self._text(surface, ACTION_NAMES[node], (x + 20, y - 9), self.font_small, color)
            self._text(surface, f'{share * 100:.0f}%', (x + 20, y + 9), self.font_small, color)
