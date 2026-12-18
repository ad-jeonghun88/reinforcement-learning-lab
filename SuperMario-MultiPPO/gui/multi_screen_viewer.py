"""
60 FPS 8-Screen Split Grid Viewer & Master Telemetry Dashboard for SuperMario-MultiPPO.
Renders a 2x4 grid of 8 live independent Mario games in real-time with built-in MP4 recorder
and Korean IME-safe scancode hotkey matching.
"""

import datetime
import os
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pygame


def get_korean_font(size: int) -> pygame.font.Font:
    korean_font_paths = [
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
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


def match_key(event: pygame.event.Event, key: int, scancode: Optional[int] = None) -> bool:
    """Matches a pygame KEYDOWN event by key OR physical scancode (works in Korean IME on macOS)."""
    if event.key == key:
        return True
    if scancode is not None and getattr(event, "scancode", None) == scancode:
        return True
    return False


class MultiMarioViewer:
    """
    Renders an 8-Screen simultaneous split-grid viewport with Master Telemetry Dashboard
    and built-in clickable MP4 video recording.
    """
    WINDOW_WIDTH = 1380
    WINDOW_HEIGHT = 760
    GRID_COLS = 4
    GRID_ROWS = 2
    NUM_ENVS = 8
    CELL_W = 240
    CELL_H = 220
    GRID_OX = 20
    GRID_OY = 54

    # Palette
    C_BG = (12, 14, 22)
    C_SIDEBAR = (20, 26, 40)
    C_BORDER = (45, 60, 90)
    C_GRID = (30, 38, 55)
    C_CYAN = (0, 220, 255)
    C_GOLD = (255, 205, 50)
    C_GREEN = (40, 240, 110)
    C_RED = (255, 60, 80)
    C_BLUE = (60, 140, 255)

    # Cell border flash after a death: blue = enemy collision, red = pit fall.
    # 15 agent steps = 60 NES frames (~1 s of game time) at frame skip 4.
    END_FLASH_STEPS = 15
    END_FLASH_COLORS = {"enemy": C_BLUE, "pit": C_RED}
    END_FLASH_LABELS = {"enemy": "적 충돌", "pit": "낙사"}
    C_WHITE = (240, 245, 255)
    C_DIM = (130, 150, 180)

    ACTION_NAMES = ["정지", "우측", "우점프", "우대시", "대시점프", "점프", "좌측", "좌점프"]

    def __init__(self):
        pygame.init()
        pygame.display.set_caption("🍄 SuperMario-MultiPPO: 8-Screen Parallel Multi-Stage RL")
        self.screen = pygame.display.set_mode((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()

        # Crisp Korean Fonts
        self.font_title = get_korean_font(18)
        self.font_main = get_korean_font(14)
        self.font_small = get_korean_font(12)
        self.font_micro = get_korean_font(11)

        # Built-in MP4 recorder
        self.is_recording = False
        self._ffmpeg_proc: Optional[subprocess.Popen] = None
        self.recording_path: Optional[str] = None
        self._recorded_frames = 0
        self._rec_btn_rect = pygame.Rect(1210, 12, 150, 30)

    def handle_mouse_click(self, pos: Tuple[int, int], output_dir: str = "recordings") -> bool:
        if self._rec_btn_rect.collidepoint(pos):
            self.toggle_recording(output_dir=output_dir)
            return True
        return False

    def start_recording(self, output_dir: str = "recordings", fps: int = 60) -> Optional[str]:
        if self.is_recording:
            return self.recording_path
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            for cand in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"):
                if os.path.exists(cand):
                    ffmpeg_bin = cand
                    break
        if not ffmpeg_bin:
            print("⚠️ ffmpeg를 찾을 수 없어 내장 녹화를 시작할 수 없습니다.", flush=True)
            return None

        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(output_dir, f"mario_multi_{ts}.mp4")
        cmd = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{self.WINDOW_WIDTH}x{self.WINDOW_HEIGHT}",
            "-pix_fmt", "rgb24", "-r", str(fps),
            "-i", "-", "-an",
            "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-crf", "20",
            out_path,
        ]
        try:
            self._ffmpeg_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            self.is_recording = True
            self.recording_path = out_path
            self._recorded_frames = 0
            print(f"🔴 마리오 녹화 시작! -> {out_path} ([C] 또는 REC 클릭으로 종료)", flush=True)
            return out_path
        except Exception as exc:
            print(f"⚠️ 녹화 시작 실패: {exc}", flush=True)
            self._ffmpeg_proc = None
            return None

    def stop_recording(self) -> Optional[str]:
        if not self.is_recording:
            return None
        saved = self.recording_path
        frames = self._recorded_frames
        self.is_recording = False
        if self._ffmpeg_proc is not None:
            try:
                if self._ffmpeg_proc.stdin:
                    self._ffmpeg_proc.stdin.close()
                self._ffmpeg_proc.wait(timeout=10)
            except Exception:
                self._ffmpeg_proc.kill()
            self._ffmpeg_proc = None
        print(f"⏹️ 마리오 녹화 저장 완료: {saved} ({frames} frames, 약 {frames / 60.0:.1f}초)", flush=True)
        return saved

    def toggle_recording(self, output_dir: str = "recordings") -> bool:
        if self.is_recording:
            self.stop_recording()
        else:
            self.start_recording(output_dir=output_dir)
        return self.is_recording

    def _draw_rec_button(self):
        if self.is_recording:
            sec = self._recorded_frames / 60.0
            lbl = self.font_main.render(f"REC  {sec:04.1f}s", True, (255, 240, 240))
            bg_col = (150, 22, 32)
            border_col = (255, 80, 90)
            dot_col = (255, 65, 65)
            show_dot = (self._recorded_frames // 20) % 2 == 0
        else:
            lbl = self.font_main.render("REC (C)", True, (215, 225, 240))
            bg_col = (22, 28, 42)
            border_col = (90, 105, 130)
            dot_col = (230, 60, 70)
            show_dot = True

        bw = lbl.get_width() + 34
        bh = lbl.get_height() + 10
        rx = self.WINDOW_WIDTH - bw - 20
        ry = 12
        self._rec_btn_rect = pygame.Rect(rx, ry, bw, bh)
        pygame.draw.rect(self.screen, bg_col, self._rec_btn_rect, border_radius=6)
        pygame.draw.rect(self.screen, border_col, self._rec_btn_rect, 1, border_radius=6)
        if show_dot:
            pygame.draw.circle(self.screen, dot_col, (rx + 14, ry + bh // 2), 5)
        self.screen.blit(lbl, (rx + 26, ry + 5))

    def draw_frame(
        self,
        rgb_frames: List[np.ndarray],
        actions: List[int],
        infos: List[Dict[str, Any]],
        ep_rewards: np.ndarray,
        global_episodes: int = 0,
        best_distance: float = 0.0,
        mean_reward: float = 0.0,
        last_loss: float = 0.0,
        device_name: str = "cpu",
        speed_mult: int = 1,
        is_paused: bool = False,
        update_text: str = "",
        stage_clear_text: str = "",
    ):
        self.screen.fill(self.C_BG)

        # Top Header
        top_title = self.font_title.render("🍄 SUPERMARIO-MULTIPPO: 8-PARALLEL MULTI-STAGE RL", True, self.C_CYAN)
        self.screen.blit(top_title, (20, 15))

        status_tag = "[PAUSED]" if is_paused else f"[SPEED: {speed_mult}x]"
        if update_text:
            status_tag = f"{status_tag}  |  {update_text}"
        status_surf = self.font_main.render(status_tag, True, self.C_GOLD if is_paused else self.C_GREEN)
        self.screen.blit(status_surf, (620, 18))

        self._draw_rec_button()

        # 1. Draw 2x4 Grid of 8 Live Mario Screens
        for idx in range(min(self.NUM_ENVS, len(rgb_frames))):
            row = idx // self.GRID_COLS
            col = idx % self.GRID_COLS

            cx = self.GRID_OX + col * (self.CELL_W + 15)
            cy = self.GRID_OY + row * (self.CELL_H + 30)

            frame = rgb_frames[idx]  # (240, 256, 3)
            info = infos[idx] if idx < len(infos) else {}
            act = actions[idx] if idx < len(actions) else 0
            ep_r = ep_rewards[idx] if idx < len(ep_rewards) else 0.0

            x_pos = info.get("x_pos", 40.0)
            progress = info.get("progress", 0.0)
            is_flag = info.get("flag", False)
            st_tag = info.get("stage", "1-1")

            surf = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
            scaled_surf = pygame.transform.scale(surf, (self.CELL_W, self.CELL_H - 30))

            end_cause = info.get("last_end")
            is_flashing = (
                end_cause in self.END_FLASH_COLORS
                and info.get("steps_since_end", self.END_FLASH_STEPS) < self.END_FLASH_STEPS
            )
            if is_flashing:
                border_color, border_w = self.END_FLASH_COLORS[end_cause], 4
            else:
                border_color = self.C_GOLD if is_flag else (self.C_GREEN if progress > 50.0 else self.C_BORDER)
                border_w = 2
            pygame.draw.rect(
                self.screen, border_color,
                (cx - border_w, cy - border_w, self.CELL_W + 2 * border_w, self.CELL_H + 2 * border_w),
                border_w,
            )
            self.screen.blit(scaled_surf, (cx, cy))

            # Cell Header Badge (Mario ID + Stage + Progress)
            badge_rect = pygame.Rect(cx, cy, self.CELL_W, 17)
            pygame.draw.rect(self.screen, (10, 14, 24), badge_rect)
            m_tag = f"#{idx + 1} [{st_tag}] | X:{x_pos:4.0f} ({progress:3.0f}%)"
            tag_color = self.C_GOLD if is_flag else self.C_WHITE
            if is_flashing:
                m_tag = f"#{idx + 1} [{st_tag}] | {self.END_FLASH_LABELS[end_cause]}"
                tag_color = border_color
            m_surf = self.font_micro.render(m_tag, True, tag_color)
            self.screen.blit(m_surf, (cx + 4, cy + 2))

            # Cell Footer Bar (Action + Reward)
            act_name = self.ACTION_NAMES[act] if 0 <= act < len(self.ACTION_NAMES) else "정지"
            foot_rect = pygame.Rect(cx, cy + self.CELL_H - 30, self.CELL_W, 28)
            pygame.draw.rect(self.screen, self.C_SIDEBAR, foot_rect)
            pygame.draw.rect(self.screen, self.C_BORDER, foot_rect, 1)

            act_surf = self.font_micro.render(f"액션: {act_name}", True, self.C_CYAN)
            rew_surf = self.font_micro.render(f"보상: {ep_r:+5.1f}", True, self.C_GREEN if ep_r > 0 else self.C_DIM)
            self.screen.blit(act_surf, (cx + 6, cy + self.CELL_H - 24))
            self.screen.blit(rew_surf, (cx + self.CELL_W - rew_surf.get_width() - 6, cy + self.CELL_H - 24))

        # 2. Draw Right Master Telemetry Dashboard (expanded to 315px for crisp readability)
        sb_x = 1045
        sb_y = 54
        sb_w = 315
        sb_h = 684

        pygame.draw.rect(self.screen, self.C_SIDEBAR, (sb_x, sb_y, sb_w, sb_h), border_radius=8)
        pygame.draw.rect(self.screen, self.C_BORDER, (sb_x, sb_y, sb_w, sb_h), 2, border_radius=8)

        dash_t = self.font_title.render("📊 MASTER HUD", True, self.C_CYAN)
        self.screen.blit(dash_t, (sb_x + 16, sb_y + 14))

        fps = self.clock.get_fps()
        sim_rate = int(round(fps * speed_mult))
        stats = [
            ("⚡ 병렬 환경:", f"{self.NUM_ENVS}개 동시 (4-Stage)", self.C_GOLD),
            ("🚩 스테이지 클리어:", stage_clear_text or "평가 대기 중", self.C_GREEN),
            ("🏆 통합 에피소드:", f"{global_episodes:,}회 완료", self.C_WHITE),
            ("📍 최고 도달 거리:", f"{best_distance:5.0f} px ({min(100.0, best_distance/2800*100):4.1f}%)", self.C_GREEN),
            ("🎁 8개 평균 보상:", f"{mean_reward:+7.1f} 점", self.C_CYAN),
            ("📉 PPO Loss:", f"{last_loss:.4f}", self.C_WHITE),
            ("💻 디바이스:", f"{device_name.upper()}", self.C_GOLD),
            ("⏱️ 배속 / 시뮬 속도:", f"{speed_mult}x ({sim_rate} step/s)", self.C_DIM),
        ]

        for i, (k, v, v_col) in enumerate(stats):
            row_y = sb_y + 52 + i * 56
            k_surf = self.font_small.render(k, True, self.C_DIM)
            v_surf = self.font_main.render(v, True, v_col)
            self.screen.blit(k_surf, (sb_x + 16, row_y))
            self.screen.blit(v_surf, (sb_x + 16, row_y + 20))
            pygame.draw.line(self.screen, self.C_GRID, (sb_x + 16, row_y + 46), (sb_x + sb_w - 16, row_y + 46), 1)

        # Hotkeys Footer
        hk_y = sb_y + sb_h - 140
        pygame.draw.rect(self.screen, (14, 18, 28), (sb_x + 12, hk_y, sb_w - 24, 126), border_radius=6)
        pygame.draw.rect(self.screen, self.C_BORDER, (sb_x + 12, hk_y, sb_w - 24, 126), 1, border_radius=6)

        hk_lbl = self.font_small.render("⌨️ 단축키 안내 (한/영 무관)", True, self.C_GOLD)
        self.screen.blit(hk_lbl, (sb_x + 22, hk_y + 8))

        hks = [
            "[C / REC클릭] MP4 녹화 시작·저장",
            "[1 / 2 / 3]   1x / 5x / 20x 실배속",
            "[SPACE]       일시정지 / 재개",
            "[S]           챔피언 모델 수동 저장",
            "[R]           8개 환경 전체 리셋",
        ]
        for i, h in enumerate(hks):
            h_surf = self.font_micro.render(h, True, self.C_WHITE)
            self.screen.blit(h_surf, (sb_x + 22, hk_y + 30 + i * 18))

        # Stream to ffmpeg if recording
        if self.is_recording and self._ffmpeg_proc is not None and self._ffmpeg_proc.stdin is not None:
            try:
                self._ffmpeg_proc.stdin.write(pygame.image.tobytes(self.screen, "RGB"))
                self._recorded_frames += 1
            except BrokenPipeError:
                self.stop_recording()

        pygame.display.flip()
        self.clock.tick(60)

    def close(self):
        self.stop_recording()
        pygame.quit()
