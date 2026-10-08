"""Single-window video playback with the calibrated audio timing preserved."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

import cv2
import pygame


class VideoPlayer:
    """Play a clip in the camera window and exit cleanly when it completes."""

    # This was calibrated and confirmed by the user with the existing clips.
    AUDIO_LEAD_SECONDS = 0.12

    def __init__(self, window_name: str) -> None:
        self.window_name = window_name
        self._mixer_ready = False
        self._temporary_audio: Optional[Path] = None
        try:
            pygame.mixer.init(
                frequency=44100,
                size=-16,
                channels=2,
                buffer=512,
            )
            self._mixer_ready = True
        except pygame.error as error:
            print(f"Audio output is unavailable: {error}")

    @staticmethod
    def resize_to_screen(frame, width: int, height: int):
        """Center-crop a frame to fill the existing camera window."""

        frame_height, frame_width = frame.shape[:2]
        scale = max(width / frame_width, height / frame_height)
        new_width = max(width, round(frame_width * scale))
        new_height = max(height, round(frame_height * scale))
        resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        x = (new_width - width) // 2
        y = (new_height - height) // 2
        return resized[y : y + height, x : x + width]

    def fade_to_black(self, frame, width: int, height: int, frames: int = 30) -> bool:
        """Fade the live camera frame out in the already-open OpenCV window."""

        source = self.resize_to_screen(frame, width, height)
        for index in range(frames):
            alpha = 1.0 - (index / frames)
            transition = cv2.convertScaleAbs(source, alpha=alpha, beta=0)
            cv2.imshow(self.window_name, transition)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return False
        return True

    @staticmethod
    def _extract_audio(video_path: Path, audio_path: Path) -> bool:
        """Extract PCM audio because pygame does not reliably read every MP4."""

        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-c:a",
            "pcm_s16le",
            str(audio_path),
        ]
        try:
            result = subprocess.run(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except FileNotFoundError:
            print("ffmpeg was not found; the clip will play without audio.")
            return False
        return result.returncode == 0

    def _prepare_audio(self, video_path: Path) -> bool:
        if not self._mixer_ready:
            return False

        self._cleanup_temporary_audio()
        audio_path = Path(tempfile.gettempdir()) / "domain_expansion_audio.wav"
        if not self._extract_audio(video_path, audio_path):
            print("Could not prepare clip audio; continuing with video only.")
            if audio_path.exists():
                try:
                    os.remove(audio_path)
                except PermissionError:
                    pass
            return False

        self._temporary_audio = audio_path
        try:
            pygame.mixer.music.load(str(audio_path))
        except pygame.error as error:
            print(f"Could not load clip audio: {error}")
            self._cleanup_temporary_audio()
            return False

        return True

    def play(self, video_path: Path, width: int, height: int) -> bool:
        """Play one selected clip.  ``False`` means the user pressed Q."""

        video_path = Path(video_path)
        video = cv2.VideoCapture(str(video_path))
        if not video.isOpened():
            print(f"Could not open video: {video_path}")
            return True

        fps = video.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and fps > 0 else 30.0
        audio_ready = self._prepare_audio(video_path)
        first_frame = True
        video_start_time = 0.0
        frame_number = 0

        try:
            while True:
                read_ok, frame = video.read()
                if not read_ok:
                    break

                frame = self.resize_to_screen(frame, width, height)
                if first_frame:
                    black = frame.copy()
                    black[:] = 0
                    for index in range(30):
                        alpha = index / 30
                        transition = cv2.addWeighted(black, 1 - alpha, frame, alpha, 0)
                        cv2.imshow(self.window_name, transition)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            return False

                    if audio_ready:
                        pygame.mixer.music.play()
                        # Preserve the empirically calibrated audio head start.
                        video_start_time = time.perf_counter() + self.AUDIO_LEAD_SECONDS
                    else:
                        video_start_time = time.perf_counter()
                    first_frame = False

                target_time = frame_number / fps
                remaining = target_time - (time.perf_counter() - video_start_time)
                if remaining > 0:
                    time.sleep(remaining)

                cv2.imshow(self.window_name, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    return False
                frame_number += 1

            # Let a final few milliseconds of audio finish, without returning
            # to the camera or opening a second window.
            while audio_ready and pygame.mixer.music.get_busy():
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    return False
                time.sleep(0.01)
            return True
        finally:
            video.release()
            if self._mixer_ready:
                pygame.mixer.music.stop()
            self._cleanup_temporary_audio()

    def _cleanup_temporary_audio(self) -> None:
        if self._temporary_audio and self._temporary_audio.exists():
            try:
                os.remove(self._temporary_audio)
            except PermissionError:
                # The OS can keep an audio handle briefly after mixer.stop().
                pass
        self._temporary_audio = None

    def close(self) -> None:
        if self._mixer_ready:
            pygame.mixer.music.stop()
            pygame.mixer.quit()
        self._cleanup_temporary_audio()