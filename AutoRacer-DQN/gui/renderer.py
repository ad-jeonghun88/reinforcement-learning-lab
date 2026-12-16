"""
Pygame 2D Racing Game Graphic Renderer.
Draws neon race circuits, car physics sprite, lidar lasers, and collision effects.
"""

import datetime
import math
import os
import shutil
import subprocess
from typing import List, Optional, Tuple
import pygame

from game.car import Car, LIDAR_MAX_RANGE
from game.track import Track
from gui.nn_visualizer import NNVisualizer
from models.dqn import DQNAgent

# Track visual colors
COLOR_GRASS = (10, 14, 22)
COLOR_ASPHALT = (20, 24, 36)
COLOR_WALL_OUTER = (0, 220, 255)    # Neon Cyan
COLOR_WALL_INNER = (255, 40, 160)   # Neon Magenta
COLOR_CHECKPOINT = (0, 255, 120, 70)
COLOR_START_LINE = (255, 255, 255)
COLOR_CAR_BODY = (255, 210, 0)      # High-vis Yellow
COLOR_CAR_ACCENT = (255, 70, 0)


def match_key(event: pygame.event.Event, key: int, scancode: Optional[int] = None) -> bool:
    """Matches a pygame KEYDOWN event by key OR physical scancode (works in Korean IME on macOS)."""
    if event.key == key:
        return True
    if scancode is not None and getattr(event, "scancode", None) == scancode:
        return True
    return False


class GameRenderer:
    """
    Main Pygame Screen Renderer for Autonomous Self-Driving Car.
    """

    def __init__(self, track: Track, screen_width: int = 1100, screen_height: int = 720):
        self.track = track
        self.width = screen_width
        self.height = screen_height

        pygame.init()
        pygame.font.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("🏎️ PyTorch + Pygame Deep RL Autonomous Racing")

        self.clock = pygame.time.Clock()
        self.hud = NNVisualizer(x=760, y=0, width=340, height=self.height)
        self.skid_marks: List[Tuple[float, float, float]] = []  # (x, y, alpha)

        # Built-in MP4 video recorder (streams raw RGB frames to ffmpeg)
        self.is_recording = False
        self._ffmpeg_proc: Optional[subprocess.Popen] = None
        self.recording_path: Optional[str] = None
        self._recorded_frames = 0
        self._rec_btn_rect = pygame.Rect(630, 12, 116, 28)

    def handle_mouse_click(self, pos: Tuple[int, int], output_dir: str = "recordings") -> bool:
        """Handles mouse click on the on-screen REC button."""
        if self._rec_btn_rect.collidepoint(pos):
            self.toggle_recording(output_dir=output_dir)
            return True
        return False

    def start_recording(self, output_dir: str = "recordings", fps: int = 60) -> Optional[str]:
        """Starts streaming Pygame frames to an H.264 MP4 file via ffmpeg."""
        if self.is_recording:
            return self.recording_path
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"):
                if os.path.exists(candidate):
                    ffmpeg_bin = candidate
                    break
        if not ffmpeg_bin:
            print("⚠️ ffmpeg를 찾을 수 없어 내장 녹화를 시작할 수 없습니다. (macOS: Cmd+Shift+5 사용)", flush=True)
            return None

        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(output_dir, f"autoracer_{ts}.mp4")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{self.width}x{self.height}",
            "-pix_fmt", "rgb24",
            "-r", str(fps),
            "-i", "-",
            "-an",
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "ultrafast",
            "-crf", "20",
            out_path,
        ]
        try:
            self._ffmpeg_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            self.is_recording = True
            self.recording_path = out_path
            self._recorded_frames = 0
            print(f"🔴 녹화 시작! -> {out_path} ([C] 키를 다시 누르면 녹화 종료)", flush=True)
            return out_path
        except Exception as exc:
            print(f"⚠️ 녹화 시작 실패: {exc}", flush=True)
            self._ffmpeg_proc = None
            return None

    def stop_recording(self) -> Optional[str]:
        """Finalizes and closes the active MP4 recording."""
        if not self.is_recording:
            return None
        saved_path = self.recording_path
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
        print(f"⏹️ 녹화 저장 완료: {saved_path} ({frames} frames, 약 {frames / 60.0:.1f}초)", flush=True)
        return saved_path

    def toggle_recording(self, output_dir: str = "recordings") -> bool:
        """Toggles MP4 video recording on/off."""
        if self.is_recording:
            self.stop_recording()
        else:
            self.start_recording(output_dir=output_dir)
        return self.is_recording

    def set_track(self, track: Track):
        """Switches active track and clears previous skid marks."""
        self.track = track
        self.skid_marks.clear()

    def draw_frame(
        self,
        car: Car,
        agent: DQNAgent,
        epoch: int,
        reward: float,
        best_reward: float,
        lap_count: int,
        speed_mult: int,
        is_human: bool = False,
        is_paused: bool = False,
        status_banner: str = "",
        last_end_reason: str = "",
    ) -> float:
        """Renders one full 60 FPS frame and returns current FPS."""
        # 1. Background Grass / Void
        self.screen.fill(COLOR_GRASS)

        # 2. Draw Track Asphalt Polygon & Neon Borders
        self._draw_track()

        # 3. Draw Skid Marks
        self._draw_skid_marks(car)

        # 4. Draw Checkpoint Gates & Start Line
        self._draw_checkpoints(car)

        # 5. Draw Car & 7 Lidar Lasers
        self._draw_car(car)

        # 5.5. Draw Track Name & Direction Badge + Clickable REC button
        self._draw_track_badge(status_banner)
        self._draw_rec_button()

        # 6. Draw HUD & Neural Network Visualizer
        fps = self.clock.get_fps()
        self.hud.draw(
            surface=self.screen,
            agent=agent,
            epoch=epoch,
            reward=reward,
            best_reward=best_reward,
            lap_count=lap_count,
            fps=fps,
            speed_mult=speed_mult,
            is_human=is_human,
            is_paused=is_paused,
            track_name=self.track.name,
            last_end_reason=last_end_reason,
        )

        # Stream rendered frame to ffmpeg if recording
        if self.is_recording and self._ffmpeg_proc is not None and self._ffmpeg_proc.stdin is not None:
            try:
                frame_bytes = pygame.image.tobytes(self.screen, "RGB")
                self._ffmpeg_proc.stdin.write(frame_bytes)
                self._recorded_frames += 1
            except BrokenPipeError:
                self.stop_recording()

        pygame.display.flip()
        # Keep display refresh locked at smooth 60 FPS; speed_mult accelerates physics via frame-skipping
        self.clock.tick(60)

        return fps

    def _draw_track(self):
        # Draw outer asphalt filled polygon
        if len(self.track.outer_points) >= 3:
            pygame.draw.polygon(self.screen, COLOR_ASPHALT, self.track.outer_points)

        # Cut out inner hole with grass
        if len(self.track.inner_points) >= 3:
            pygame.draw.polygon(self.screen, COLOR_GRASS, self.track.inner_points)

        # Draw Glowing Neon Walls
        pygame.draw.polygon(self.screen, COLOR_WALL_OUTER, self.track.outer_points, 4)
        pygame.draw.polygon(self.screen, COLOR_WALL_INNER, self.track.inner_points, 4)

    def _draw_checkpoints(self, car: Car):
        # Next Target Checkpoint (Glowing Cyan)
        num_cp = len(self.track.checkpoints)
        target_idx = car.current_checkpoint_idx % num_cp

        for cp in self.track.checkpoints:
            is_target = (cp.idx == target_idx)
            color = (0, 255, 200) if is_target else (60, 80, 110)
            width = 3 if is_target else 1
            pygame.draw.line(self.screen, color, cp.p1, cp.p2, width)

        # Checkered Start/Finish line (Checkpoint 0)
        start_cp = self.track.checkpoints[0]
        pygame.draw.line(self.screen, COLOR_START_LINE, start_cp.p1, start_cp.p2, 4)

    def _draw_skid_marks(self, car: Car):
        # Add new skid mark if turning or braking at speed
        if car.speed > 3.0 and abs(car.angle) > 0.01:
            self.skid_marks.append((car.x, car.y, 255.0))

        # Decay and draw skid marks
        remaining = []
        for x, y, alpha in self.skid_marks:
            if alpha > 10.0:
                col = (35, 40, 55)
                pygame.draw.circle(self.screen, col, (int(x), int(y)), 2)
                remaining.append((x, y, alpha - 3.0))
        self.skid_marks = remaining

    def _draw_car(self, car: Car):
        # 1. Draw 7-Channel Lidar Rays
        front_x = car.x + (car.length / 2.0) * math.cos(car.angle)
        front_y = car.y + (car.length / 2.0) * math.sin(car.angle)
        front_pt = (front_x, front_y)

        for dist, hit_pt in car.lidar_readings:
            # Color gradient: Green (>100) -> Yellow (50-100) -> Red (<50)
            ratio = dist / LIDAR_MAX_RANGE
            if ratio > 0.5:
                laser_col = (40, 240, 100)
            elif ratio > 0.25:
                laser_col = (255, 200, 30)
            else:
                laser_col = (255, 50, 60)

            # Draw laser ray
            pygame.draw.line(self.screen, laser_col, front_pt, hit_pt, 1)
            # Draw laser hit dot
            pygame.draw.circle(self.screen, laser_col, (int(hit_pt[0]), int(hit_pt[1])), 3)

        # 2. Draw Car Body Polygon
        corners = car.get_corners()
        int_corners = [(int(cx), int(cy)) for cx, cy in corners]

        if car.is_crashed:
            # Explosion debris
            pygame.draw.polygon(self.screen, (255, 60, 60), int_corners)
            pygame.draw.circle(self.screen, (255, 200, 50), (int(car.x), int(car.y)), 16)
        else:
            # Car body
            pygame.draw.polygon(self.screen, COLOR_CAR_BODY, int_corners)
            pygame.draw.polygon(self.screen, (30, 35, 50), int_corners, 1)

            # Headlights
            hl_x = car.x + (car.length / 2.2) * math.cos(car.angle)
            hl_y = car.y + (car.length / 2.2) * math.sin(car.angle)
            pygame.draw.circle(self.screen, (255, 255, 200), (int(hl_x), int(hl_y)), 3)
            # Rear lights
            rl_x = car.x - (car.length / 2.2) * math.cos(car.angle)
            rl_y = car.y - (car.length / 2.2) * math.sin(car.angle)
            pygame.draw.circle(self.screen, (255, 30, 30), (int(rl_x), int(rl_y)), 2)

    def _draw_track_badge(self, status_banner: str = ""):
        """Draws a crisp neon track & direction badge in the top-left corner."""
        dir_label = "CCW (역주행)" if getattr(self.track, "is_reversed", False) else "CW (정주행)"
        dir_col = (255, 95, 110) if getattr(self.track, "is_reversed", False) else (0, 220, 255)
        text = f"{self.track.name}  |  {dir_label}"
        if status_banner:
            text = f"{text}  |  {status_banner}"

        lbl = self.hud.font_main.render(text, True, dir_col)
        pad_x, pad_y = 12, 6
        badge_rect = pygame.Rect(16, 12, lbl.get_width() + pad_x * 2, lbl.get_height() + pad_y * 2)
        pygame.draw.rect(self.screen, (16, 22, 34), badge_rect, border_radius=6)
        pygame.draw.rect(self.screen, dir_col, badge_rect, 1, border_radius=6)
        self.screen.blit(lbl, (badge_rect.x + pad_x, badge_rect.y + pad_y))

    def _draw_rec_button(self):
        """Draws a clickable REC button (idle or active blinking recording) in top-right of track area."""
        if self.is_recording:
            sec = self._recorded_frames / 60.0
            lbl = self.hud.font_main.render(f"REC  {sec:04.1f}s", True, (255, 240, 240))
            bg_col = (150, 22, 32)
            border_col = (255, 80, 90)
            dot_col = (255, 65, 65)
            show_dot = (self._recorded_frames // 20) % 2 == 0
        else:
            lbl = self.hud.font_main.render("REC (C)", True, (210, 220, 235))
            bg_col = (22, 28, 42)
            border_col = (90, 105, 130)
            dot_col = (230, 60, 70)
            show_dot = True

        badge_w = lbl.get_width() + 34
        badge_h = lbl.get_height() + 10
        rx = 760 - badge_w - 14
        ry = 12
        self._rec_btn_rect = pygame.Rect(rx, ry, badge_w, badge_h)
        pygame.draw.rect(self.screen, bg_col, self._rec_btn_rect, border_radius=6)
        pygame.draw.rect(self.screen, border_col, self._rec_btn_rect, 1, border_radius=6)
        if show_dot:
            pygame.draw.circle(self.screen, dot_col, (rx + 14, ry + badge_h // 2), 5)
        self.screen.blit(lbl, (rx + 26, ry + 5))

    def close(self):
        self.stop_recording()
        pygame.quit()
