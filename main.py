"""Domain Expansion: camera gesture selection followed by one video playback."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp

from gesture_recognition import (
    CHIMERA_SHADOW_GARDEN,
    GestureMatch,
    MALEVOLENT_SHRINE,
    UNLIMITED_VOID,
    WOMB_PROFUSION,
    GestureStabilizer,
    classify_gesture,
    get_gesture_display_name,
    meets_confidence_threshold,
)
from playback.video_player import VideoPlayer


PROJECT_DIR = Path(__file__).resolve().parent
WINDOW_NAME = "Domain Expansion"

# A rule match below this score is displayed to the user but is not allowed to
# advance the temporal hold or activate a video.
MIN_ACTIVATION_CONFIDENCE = 0.80

# Put the four rendered clips in videos/ with these names.  Keeping this
# mapping together makes adding or replacing a domain clip a one-line change.
GESTURE_TO_CLIP = {
    UNLIMITED_VOID: PROJECT_DIR / "clips" / "gojo.mp4",
    MALEVOLENT_SHRINE: PROJECT_DIR / "clips" / "sukuna.mp4",
    CHIMERA_SHADOW_GARDEN: PROJECT_DIR / "clips" / "megumi.mp4",
    WOMB_PROFUSION: PROJECT_DIR / "clips" / "mahito.mp4",
}
# During migration, the supplied reference model remains usable without a
# duplicate 7.8 MB copy.  A root-level model takes precedence if added later.
MODEL_CANDIDATES = (
    PROJECT_DIR / "hand_landmarker.task",
    PROJECT_DIR / "sources" / "hand_landmarker.task",
)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def _find_model_path() -> Path:
    for candidate in MODEL_CANDIDATES:
        if candidate.is_file():
            return candidate
    names = " or ".join(str(path) for path in MODEL_CANDIDATES)
    raise FileNotFoundError(f"Hand landmarker model was not found at {names}")


def _draw_hand_landmarks(frame, hands) -> None:
    height, width = frame.shape[:2]
    for hand in hands:
        if len(hand) < 21:
            continue
        points = [(int(point.x * width), int(point.y * height)) for point in hand]
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], (80, 220, 80), 2)
        for point in points:
            cv2.circle(frame, point, 4, (0, 255, 0), -1)


def _recognition_status(
    detected_gesture: Optional[str],
    candidate: Optional[str],
    confidence: float,
    progress: float,
) -> tuple[str, tuple[int, int, int]]:
    """Return an operator-readable state for the live HUD."""

    confidence_percent = round(max(0.0, min(1.0, confidence)) * 100)
    progress_percent = round(max(0.0, min(1.0, progress)) * 100)
    if detected_gesture is None:
        if candidate is not None:
            return "Hold paused - keep hands visible", (0, 180, 255)
        return "Searching for a gesture", (190, 190, 190)
    if confidence < MIN_ACTIVATION_CONFIDENCE:
        return (
            f"Low confidence {confidence_percent}% - need 80%",
            (0, 130, 255),
        )
    if progress_percent >= 100:
        return "Activation confirmed - 100%", (80, 235, 120)
    if progress_percent >= 99:
        return "Final confirmation - 99%", (0, 255, 255)
    if progress_percent >= 90:
        return "Activation locked - 90%+", (0, 255, 255)
    return f"Confirming gesture - {progress_percent}%", (0, 255, 255)


def _draw_hud(
    frame,
    detected_gesture: Optional[str],
    hand_count: int,
    fps: float,
    confidence: float,
    progress: float,
    status_text: str,
    status_colour: tuple[int, int, int],
) -> None:
    """Draw one compact, non-duplicated real-time CV HUD."""

    _, width = frame.shape[:2]
    panel_width = min(300, max(220, width - 40))
    panel_height = 150
    left = max(20, width - panel_width - 20)
    top = 20

    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (left, top),
        (left + panel_width, top + panel_height),
        (12, 12, 28),
        -1,
    )
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    cv2.putText(
        frame,
        "DOMAIN EXPANSION",
        (left + 14, top + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
    )
    tracking_colour = (80, 235, 120) if hand_count else (180, 180, 180)
    tracking_text = f"FPS {fps:4.1f}  |  HANDS {hand_count}/2"
    cv2.putText(
        frame,
        tracking_text,
        (left + 14, top + 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        tracking_colour,
        1,
    )

    confidence_percent = round(max(0.0, min(1.0, confidence)) * 100)
    progress_percent = round(max(0.0, min(1.0, progress)) * 100)
    cv2.putText(
        frame,
        f"STATUS: {status_text}",
        (left + 14, top + 67),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        status_colour,
        1,
    )
    current_text = (
        f"GESTURE: {get_gesture_display_name(detected_gesture)}"
        if detected_gesture
        else "GESTURE: --"
    )
    cv2.putText(
        frame,
        current_text,
        (left + 14, top + 89),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 255, 255) if detected_gesture else (180, 180, 180),
        1,
    )
    cv2.putText(
        frame,
        f"CONF {confidence_percent:3d}%   HOLD {progress_percent:3d}%",
        (left + 14, top + 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (0, 255, 255) if detected_gesture else (180, 180, 180),
        1,
    )
    bar_left = left + 14
    bar_top = top + 124
    bar_width = panel_width - 28
    cv2.rectangle(frame, (bar_left, bar_top), (bar_left + bar_width, bar_top + 10), (75, 75, 75), 1)
    cv2.rectangle(
        frame,
        (bar_left, bar_top),
        (bar_left + round(bar_width * progress_percent / 100), bar_top + 10),
        (0, 255, 255),
        -1,
    )


def run() -> None:
    model_path = _find_model_path()
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Camera not found. Check its connection and permissions.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    player = VideoPlayer(WINDOW_NAME)
    result_lock = threading.Lock()
    latest_result = None
    latest_timestamp_ms = -1

    def on_result(result, _output_image, timestamp_ms: int) -> None:
        nonlocal latest_result, latest_timestamp_ms
        with result_lock:
            # LIVE_STREAM callbacks should arrive in order; keeping this guard
            # prevents an older result from undoing a newer stable gesture.
            if timestamp_ms >= latest_timestamp_ms:
                latest_result = result
                latest_timestamp_ms = timestamp_ms

    base_options = mp.tasks.BaseOptions
    hand_landmarker = mp.tasks.vision.HandLandmarker
    hand_options = mp.tasks.vision.HandLandmarkerOptions
    running_mode = mp.tasks.vision.RunningMode
    options = hand_options(
        base_options=base_options(model_asset_path=str(model_path)),
        running_mode=running_mode.LIVE_STREAM,
        num_hands=2,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.60,
        min_tracking_confidence=0.60,
        result_callback=on_result,
    )

    stabilizer = GestureStabilizer(hold_seconds=0.65, minimum_samples=10)
    selected_gesture: Optional[str] = None
    last_frame = None
    last_processed_timestamp = -1
    next_timestamp_ms = 0
    started_at = time.perf_counter()
    detected_hand_count = 0
    display_detected_gesture: Optional[str] = None
    display_candidate: Optional[str] = None
    display_confidence = 0.0
    display_progress = 0.0
    smoothed_fps = 0.0
    previous_frame_time = time.perf_counter()

    try:
        with hand_landmarker.create_from_options(options) as landmarker:
            while selected_gesture is None:
                read_ok, frame = camera.read()
                if not read_ok:
                    raise RuntimeError("Could not read a frame from the camera.")

                current_frame_time = time.perf_counter()
                frame_interval = current_frame_time - previous_frame_time
                previous_frame_time = current_frame_time
                if frame_interval > 0:
                    instantaneous_fps = 1.0 / frame_interval
                    smoothed_fps = (
                        instantaneous_fps
                        if smoothed_fps == 0.0
                        else 0.90 * smoothed_fps + 0.10 * instantaneous_fps
                    )

                frame = cv2.flip(frame, 1)
                last_frame = frame.copy()
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                next_timestamp_ms = max(
                    next_timestamp_ms + 1,
                    int((time.perf_counter() - started_at) * 1000),
                )
                landmarker.detect_async(image, next_timestamp_ms)

                with result_lock:
                    result = latest_result
                    result_timestamp = latest_timestamp_ms

                if result is not None and result_timestamp != last_processed_timestamp:
                    hands = result.hand_landmarks
                    detected_hand_count = len(hands)
                    _draw_hand_landmarks(frame, hands)
                    raw_match = classify_gesture(hands)
                    display_detected_gesture = raw_match.gesture
                    display_confidence = raw_match.confidence
                    if raw_match.gesture and not meets_confidence_threshold(
                        raw_match, MIN_ACTIVATION_CONFIDENCE
                    ):
                        # A visible but weak match must restart the hold, not
                        # silently inherit progress from an earlier strong one.
                        stabilizer.reset()
                        stable_match = GestureMatch(None)
                    else:
                        stable_match = raw_match
                    status = stabilizer.update(stable_match, result_timestamp)
                    last_processed_timestamp = result_timestamp
                    display_candidate = status.candidate
                    display_progress = status.progress
                else:
                    # Do not count camera frames as recognition samples.  If
                    # callbacks stop completely, however, cancel a stale hold.
                    if result_timestamp >= 0 and next_timestamp_ms - result_timestamp > 750:
                        stabilizer.reset()
                        detected_hand_count = 0
                        display_detected_gesture = None
                        display_candidate = None
                        display_confidence = 0.0
                        display_progress = 0.0
                    status = None

                status_text, status_colour = _recognition_status(
                    display_detected_gesture,
                    display_candidate,
                    display_confidence,
                    display_progress,
                )
                activation_confirmed = status is not None and status.triggered is not None
                if activation_confirmed:
                    selected_gesture = status.triggered

                _draw_hud(
                    frame,
                    display_detected_gesture,
                    detected_hand_count,
                    smoothed_fps,
                    display_confidence,
                    display_progress,
                    status_text,
                    status_colour,
                )

                cv2.putText(
                    frame,
                    "Press Q to quit",
                    (30, frame.shape[0] - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (180, 180, 180),
                    1,
                )
                cv2.imshow(WINDOW_NAME, frame)
                # Keep the 100% confirmation visible long enough to be seen;
                # it happens before the unmodified fade/video/audio sequence.
                key_delay = 180 if activation_confirmed else 1
                if cv2.waitKey(key_delay) & 0xFF == ord("q"):
                    return

        # The camera is deliberately released before the transition.  Playback
        # uses the same window and this function ends after one selected clip.
        if selected_gesture is not None and last_frame is not None:
            clip_path = GESTURE_TO_CLIP[selected_gesture]
            if not clip_path.is_file():
                print(f"Clip for {selected_gesture} is missing: {clip_path}")
                return
            height, width = last_frame.shape[:2]
            camera.release()
            if player.fade_to_black(last_frame, width, height):
                player.play(clip_path, width, height)
    finally:
        camera.release()
        player.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        run()
    except (FileNotFoundError, RuntimeError) as error:
        print(f"Domain Expansion could not start: {error}")