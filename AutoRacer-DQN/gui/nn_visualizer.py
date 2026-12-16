"""
Live PyTorch Neural Network HUD Visualizer.
Renders node activations, weight signals, and RL telemetry in real-time.
"""

import math
from typing import Dict, List, Optional, Tuple
import pygame
import torch

from models.dqn import DQNAgent

# Color definitions
COLOR_BG = (15, 18, 28)
COLOR_PANEL = (22, 27, 40)
COLOR_BORDER = (45, 55, 80)
COLOR_TEXT = (220, 230, 245)
COLOR_TEXT_DIM = (120, 135, 160)
COLOR_ACCENT = (0, 210, 255)
COLOR_GOLD = (255, 205, 50)
COLOR_GREEN = (50, 230, 110)
COLOR_RED = (255, 75, 90)


import os

def get_korean_font(size: int) -> pygame.font.Font:
    """Loads a font supporting Korean Hangul glyphs across macOS, Windows, and Linux."""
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


class NNVisualizer:
    """
    Renders the live neural network graph and telemetry on the side HUD.
    """

    def __init__(self, x: int = 760, y: int = 0, width: int = 340, height: int = 720):
        self.rect = pygame.Rect(x, y, width, height)
        # Load Korean-compatible fonts
        self.font_title = get_korean_font(20)
        self.font_main = get_korean_font(15)
        self.font_small = get_korean_font(13)

        # Node coordinates layout for NN (leaves ~105px on right for action label + Q-value)
        self.layer_x = [x + 56, x + 112, x + 166, x + 214]
        self.num_sample_hidden = 6

    def draw(
        self,
        surface: pygame.Surface,
        agent: DQNAgent,
        epoch: int,
        reward: float,
        best_reward: float,
        lap_count: int,
        fps: float,
        speed_mult: int,
        is_human: bool = False,
        is_paused: bool = False,
        track_name: str = "",
        last_end_reason: str = "",
    ):
        # 1. Panel Background & Border
        pygame.draw.rect(surface, COLOR_PANEL, self.rect)
        pygame.draw.line(surface, COLOR_BORDER, (self.rect.left, 0), (self.rect.left, self.rect.height), 2)

        # 2. Header Title
        title_s = self.font_title.render("[AI Neural Brain (DQN)]", True, COLOR_ACCENT)
        surface.blit(title_s, (self.rect.x + 20, 16))

        # 3. Live Neural Network Architecture
        self._draw_neural_network(surface, agent)

        # 4. Telemetry & Metrics Box
        self._draw_telemetry(
            surface,
            epoch=epoch,
            reward=reward,
            best_reward=best_reward,
            lap_count=lap_count,
            epsilon=agent.epsilon,
            loss=agent.last_loss,
            fps=fps,
            speed_mult=speed_mult,
            is_human=is_human,
            is_paused=is_paused,
            track_name=track_name,
            last_end_reason=last_end_reason,
        )

    def _draw_neural_network(self, surface: pygame.Surface, agent: DQNAgent):
        nn_top = 50
        nn_height = 270

        # Retrieve cached activations from PyTorch model
        net = agent.policy_net
        in_act = net.last_input[0].detach().cpu().tolist() if net.last_input is not None else [0.0] * 10
        h1_act = net.last_h1[0].detach().cpu().tolist() if net.last_h1 is not None else [0.0] * 64
        h2_act = net.last_h2[0].detach().cpu().tolist() if net.last_h2 is not None else [0.0] * 64
        q_act = net.last_q_values[0].detach().cpu().tolist() if net.last_q_values is not None else [0.0] * 5

        # Compute vertical positions
        # Layer 0: Input (10 nodes)
        in_y = [nn_top + 10 + i * 25 for i in range(10)]
        # Layer 1: Hidden 1 (sample 6 nodes)
        h1_y = [nn_top + 30 + i * 36 for i in range(self.num_sample_hidden)]
        # Layer 2: Hidden 2 (sample 6 nodes)
        h2_y = [nn_top + 30 + i * 36 for i in range(self.num_sample_hidden)]
        # Layer 3: Output (5 nodes)
        out_y = [nn_top + 25 + i * 42 for i in range(5)]

        # 1. Draw Synapse Connections with glowing weights
        for y1 in in_y:
            for y2 in h1_y:
                pygame.draw.line(surface, (35, 45, 65), (self.layer_x[0], y1), (self.layer_x[1], y2), 1)

        for y1 in h1_y:
            for y2 in h2_y:
                pygame.draw.line(surface, (35, 45, 65), (self.layer_x[1], y1), (self.layer_x[2], y2), 1)

        for y1 in h2_y:
            for y2 in out_y:
                pygame.draw.line(surface, (35, 45, 65), (self.layer_x[2], y1), (self.layer_x[3], y2), 1)

        # 2. Draw Input Nodes
        in_labels = ["L-80°", "L-50°", "L-25°", "L-0°", "L+25°", "L+50°", "L+80°", "Speed", "Curv1", "Curv2"]
        for idx, (y, val) in enumerate(zip(in_y, in_act)):
            glow = max(0, min(255, int(val * 255)))
            col = (30, glow, 220) if idx < 7 else (220, glow, 30)
            pygame.draw.circle(surface, col, (self.layer_x[0], y), 7)
            # Label (right-aligned just left of the input node)
            lbl = self.font_small.render(in_labels[idx], True, COLOR_TEXT_DIM)
            surface.blit(lbl, (self.layer_x[0] - 11 - lbl.get_width(), y - lbl.get_height() // 2))

        # 3. Draw Hidden Layer 1 Nodes
        for idx, y in enumerate(h1_y):
            val = h1_act[idx * (len(h1_act) // self.num_sample_hidden)]
            glow = max(20, min(255, int(val * 120)))
            pygame.draw.circle(surface, (0, glow, 255), (self.layer_x[1], y), 6)

        # 4. Draw Hidden Layer 2 Nodes
        for idx, y in enumerate(h2_y):
            val = h2_act[idx * (len(h2_act) // self.num_sample_hidden)]
            glow = max(20, min(255, int(val * 120)))
            pygame.draw.circle(surface, (glow, 0, 255), (self.layer_x[2], y), 6)

        # 5. Draw Output Nodes & Actions
        action_names = ["좌회전", "우회전", "직진", "감속", "타성"]
        best_a = max(range(len(q_act)), key=lambda a: q_act[a]) if len(q_act) > 0 else 0

        for idx, (y, val) in enumerate(zip(out_y, q_act)):
            is_best = (idx == best_a)
            col = COLOR_GOLD if is_best else (80, 95, 120)
            rad = 9 if is_best else 7
            pygame.draw.circle(surface, col, (self.layer_x[3], y), rad)

            # Action label (left) + Q-value (right-aligned inside HUD panel)
            text_col = COLOR_GOLD if is_best else COLOR_TEXT
            name_lbl = self.font_small.render(action_names[idx], True, text_col)
            q_lbl = self.font_small.render(f"{val:+6.1f}", True, text_col)
            surface.blit(name_lbl, (self.layer_x[3] + 13, y - name_lbl.get_height() // 2))
            surface.blit(q_lbl, (self.rect.right - 12 - q_lbl.get_width(), y - q_lbl.get_height() // 2))

        # Sub-captions
        c_in = self.font_small.render("Input(10)", True, COLOR_ACCENT)
        c_out = self.font_small.render("Q-Outputs(5)", True, COLOR_GOLD)
        surface.blit(c_in, (self.layer_x[0] - c_in.get_width() // 2, nn_top + nn_height - 12))
        surface.blit(c_out, (self.rect.right - 12 - c_out.get_width(), nn_top + nn_height - 12))

    def _draw_telemetry(
        self,
        surface: pygame.Surface,
        epoch: int,
        reward: float,
        best_reward: float,
        lap_count: int,
        epsilon: float,
        loss: float,
        fps: float,
        speed_mult: int,
        is_human: bool,
        is_paused: bool,
        track_name: str = "",
        last_end_reason: str = "",
    ):
        box_y = 344
        box_h = 362
        box_rect = pygame.Rect(self.rect.x + 12, box_y, self.rect.width - 24, box_h)
        pygame.draw.rect(surface, COLOR_BG, box_rect, border_radius=8)
        pygame.draw.rect(surface, COLOR_BORDER, box_rect, 1, border_radius=8)

        y_off = box_y + 10
        line_h = 22

        def draw_row(label: str, value: str, val_col: Tuple[int, int, int] = COLOR_TEXT):
            nonlocal y_off
            lbl_s = self.font_main.render(label, True, COLOR_TEXT_DIM)
            val_s = self.font_main.render(value, True, val_col)
            surface.blit(lbl_s, (box_rect.x + 14, y_off))
            surface.blit(val_s, (box_rect.right - val_s.get_width() - 14, y_off))
            y_off += line_h

        # Mode tag
        mode_text = "[USER] 인간 운전 모드" if is_human else "[AI] 딥러닝 주행/훈련"
        mode_col = COLOR_GOLD if is_human else COLOR_GREEN
        draw_row("운전 주체:", mode_text, mode_col)
        if track_name:
            short_track = track_name[:22]
            t_col = COLOR_RED if "[REV]" in track_name else COLOR_ACCENT
            draw_row("현재 코스:", short_track, t_col)

        if last_end_reason:
            if "완주" in last_end_reason:
                r_col = COLOR_GREEN
            elif "충돌" in last_end_reason:
                r_col = COLOR_RED
            elif "정지" in last_end_reason or "정체" in last_end_reason:
                r_col = (255, 165, 60)
            elif "스텝" in last_end_reason:
                r_col = COLOR_GOLD
            else:
                r_col = COLOR_ACCENT
            draw_row("직전 전환 사유:", last_end_reason[:22], r_col)
        else:
            draw_row("직전 전환 사유:", "-", COLOR_TEXT_DIM)

        draw_row("에포크 (Epoch):", f"{epoch}", COLOR_ACCENT)
        draw_row("현재 에피소드 보상:", f"{reward:+6.1f}", COLOR_GREEN if reward >= 0 else COLOR_RED)
        draw_row("최고 보상 기록:", f"{best_reward:+6.1f}", COLOR_GOLD)
        draw_row("트랙 완주 (Laps):", f"{lap_count} 바퀴", COLOR_GREEN)
        draw_row("탐색률 (Epsilon ε):", f"{epsilon:.3f}", COLOR_ACCENT)
        draw_row("신경망 손실 (Loss):", f"{loss:.4f}", COLOR_TEXT)
        sim_rate = int(round(fps * speed_mult))
        draw_row("배속 / 시뮬 속도:", f"{speed_mult}x ({sim_rate} step/s)", COLOR_TEXT)

        # Controls Hint
        y_off += 4
        pygame.draw.line(surface, COLOR_BORDER, (box_rect.x + 10, y_off), (box_rect.right - 10, y_off), 1)
        y_off += 5

        ctrl_title = self.font_main.render("[조작 안내] (Hotkeys)", True, COLOR_ACCENT)
        surface.blit(ctrl_title, (box_rect.x + 14, y_off))
        y_off += 18

        controls = [
            ("[C]", "MP4 녹화 시작 / 저장 (REC)"),
            ("[T / V / N]", "트랙변경 / 역주행 / 랜덤"),
            ("[1 / 2 / 3]", "1x / 5x / 20x 배속 조절"),
            ("[SPC/H/R/S]", "정지 / 수동 / 리셋 / 저장"),
        ]
        for key, desc in controls:
            k_s = self.font_small.render(key, True, COLOR_GOLD)
            d_s = self.font_small.render(desc, True, COLOR_TEXT_DIM)
            surface.blit(k_s, (box_rect.x + 14, y_off))
            surface.blit(d_s, (box_rect.x + 102, y_off))
            y_off += 17
