"""
60 FPS Retro Screen Viewer & CRT Scanline HUD for Super Mario Bros
with built-in clickable MP4 recorder (ffmpeg).
"""

import datetime
import os
import shutil
import subprocess
from typing import Optional, Tuple
import numpy as np
import pygame

from models.ppo_agent import MarioPPOAgent
from gui.vision_hud import MarioVisionHUD


class MarioScreenViewer:
    """
    Renders 60 FPS upscaled authentic NES Mario screen and 8-Frame Stack Vision HUD.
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

        # Built-in MP4 recorder
        self.is_recording = False
        self._ffmpeg_proc: Optional[subprocess.Popen] = None
        self.recording_path: Optional[str] = None
        self._recorded_frames = 0
        self._rec_btn_rect = pygame.Rect(620, 12, 126, 28)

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
        out_path = os.path.join(output_dir, f"mario_single_{ts}.mp4")
        cmd = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{self.width}x{self.height}",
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
            print(f"🔴 싱글 마리오 녹화 시작! -> {out_path} ([C] 또는 REC 클릭으로 종료)", flush=True)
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
        print(f"⏹️ 싱글 마리오 녹화 저장 완료: {saved} ({frames} frames, 약 {frames / 60.0:.1f}초)", flush=True)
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
            lbl = self.hud.font_main.render(f"REC {sec:04.1f}s", True, (255, 240, 240))
            bg_col, border_col, dot_col = (150, 22, 32), (255, 80, 90), (255, 65, 65)
            show_dot = (self._recorded_frames // 20) % 2 == 0
        else:
            lbl = self.hud.font_main.render("REC (C)", True, (215, 225, 240))
            bg_col, border_col, dot_col = (20, 26, 38), (90, 105, 130), (230, 60, 70)
            show_dot = True

        bw = lbl.get_width() + 34
        bh = lbl.get_height() + 10
        rx = self.game_viewport_w - bw - 14
        ry = 12
        self._rec_btn_rect = pygame.Rect(rx, ry, bw, bh)
        pygame.draw.rect(self.screen, bg_col, self._rec_btn_rect, border_radius=6)
        pygame.draw.rect(self.screen, border_col, self._rec_btn_rect, 1, border_radius=6)
        if show_dot:
            pygame.draw.circle(self.screen, dot_col, (rx + 14, ry + bh // 2), 5)
        self.screen.blit(lbl, (rx + 26, ry + 5))

    def close(self):
        self.stop_recording()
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
            surf_raw = pygame.surfarray.make_surface(np.transpose(rgb_screen, (1, 0, 2)))
            surf_scaled = pygame.transform.scale(surf_raw, (self.game_viewport_w, self.game_viewport_h))
            self.screen.blit(surf_scaled, (0, 0))

            # Subtle Retro Scanlines
            for sy in range(0, self.game_viewport_h, 4):
                pygame.draw.line(self.screen, (0, 0, 0), (0, sy), (self.game_viewport_w, sy), 1)

        self._draw_rec_button()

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

        if self.is_recording and self._ffmpeg_proc is not None and self._ffmpeg_proc.stdin is not None:
            try:
                self._ffmpeg_proc.stdin.write(pygame.image.tobytes(self.screen, "RGB"))
                self._recorded_frames += 1
            except BrokenPipeError:
                self.stop_recording()

        pygame.display.flip()
        self.clock.tick(60)
