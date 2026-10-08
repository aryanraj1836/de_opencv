"""Gesture classification and temporal stabilization for Domain Expansion.

This module deliberately has no OpenCV or MediaPipe dependency.  It accepts
MediaPipe hand landmark objects (anything exposing ``x`` and ``y``), which
makes the recognition rules easy to test and tune independently of a camera.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, degrees, hypot
from typing import Optional, Sequence


UNLIMITED_VOID = "UNLIMITED_VOID"
MALEVOLENT_SHRINE = "MALEVOLENT_SHRINE"
CHIMERA_SHADOW_GARDEN = "CHIMERA_SHADOW_GARDEN"
WOMB_PROFUSION = "WOMB_PROFUSION"

GESTURES = (
    UNLIMITED_VOID,
    MALEVOLENT_SHRINE,
    CHIMERA_SHADOW_GARDEN,
    WOMB_PROFUSION,
)

DISPLAY_NAMES = {
    UNLIMITED_VOID: "Unlimited Void - Gojo",
    MALEVOLENT_SHRINE: "Malevolent Shrine - Sukuna",
    CHIMERA_SHADOW_GARDEN: "Chimera Shadow Garden - Megumi",
    WOMB_PROFUSION: "Womb Profusion - Mahito",
}

# Landmark indexes in the MediaPipe hand-landmark model.
_FINGER_MCP = (5, 9, 13, 17)
_FINGER_PIP = (6, 10, 14, 18)
_FINGER_TIP = (8, 12, 16, 20)

# Two hands forming one sign should be comparable in apparent palm size. These
# limits are deliberately conservative and remain easy to tune in Phase 6.
_MAX_TWO_HAND_SCALE_RATIO = 1.9
_MAX_SHRINE_WRIST_GAP = 2.0  # Measured in average palm widths.


@dataclass(frozen=True)
class GestureMatch:
    """A raw match from one detector result.

    Confidence is only used to choose between otherwise-valid gesture rules;
    the temporal stabilizer is what prevents one-frame accidental triggers.
    """

    gesture: Optional[str]
    confidence: float = 0.0


@dataclass(frozen=True)
class GestureStatus:
    """State exposed to the camera UI after temporal stabilization."""

    candidate: Optional[str]
    raw_gesture: Optional[str]
    progress: float
    triggered: Optional[str]


def get_gesture_display_name(gesture: Optional[str]) -> str:
    return DISPLAY_NAMES.get(gesture, "")


def meets_confidence_threshold(match: GestureMatch, minimum: float) -> bool:
    """Return whether a raw match is safe to count toward activation."""

    return match.gesture is not None and match.confidence >= minimum


def _distance(first: object, second: object) -> float:
    return hypot(first.x - second.x, first.y - second.y)


def _joint_angle(first: object, joint: object, third: object) -> float:
    """Return the angle at ``joint`` in degrees, safely handling bad input."""

    ax, ay = first.x - joint.x, first.y - joint.y
    bx, by = third.x - joint.x, third.y - joint.y
    first_length = hypot(ax, ay)
    second_length = hypot(bx, by)
    if first_length == 0 or second_length == 0:
        return 0.0
    cosine = (ax * bx + ay * by) / (first_length * second_length)
    return degrees(acos(max(-1.0, min(1.0, cosine))))


def _unit_vector(first: object, second: object) -> tuple[float, float]:
    """Return the direction from ``first`` to ``second`` or a safe fallback."""

    x, y = second.x - first.x, second.y - first.y
    length = hypot(x, y)
    if length == 0:
        return (0.0, -1.0)
    return (x / length, y / length)


def _project(first: object, second: object, axis: tuple[float, float]) -> float:
    """Project the vector from ``first`` to ``second`` onto a unit axis."""

    return (second.x - first.x) * axis[0] + (second.y - first.y) * axis[1]


@dataclass(frozen=True)
class _HandFeatures:
    landmarks: Sequence[object]
    scale: float
    forward_axis: tuple[float, float]
    side_axis: tuple[float, float]
    extended: tuple[bool, bool, bool, bool]
    folded: tuple[bool, bool, bool, bool]

    @property
    def all_extended(self) -> bool:
        return all(self.extended)

    @property
    def all_folded(self) -> bool:
        return all(self.folded)


def _hand_features(landmarks: Sequence[object]) -> Optional[_HandFeatures]:
    """Extract finger state in a palm-local, scale-aware coordinate system.

    The wrist-to-middle-knuckle vector defines "forward" for each individual
    hand.  Finger extension is then measured along that axis rather than the
    image's Y axis, so a user can rotate a hand without changing its class.
    """

    if len(landmarks) < 21:
        return None

    palm_width = _distance(landmarks[5], landmarks[17])
    palm_height = _distance(landmarks[0], landmarks[9])
    scale = max(palm_width, palm_height, 0.001)
    forward_axis = _unit_vector(landmarks[0], landmarks[9])
    side_axis = (-forward_axis[1], forward_axis[0])

    extended: list[bool] = []
    folded: list[bool] = []
    for mcp_index, pip_index, tip_index in zip(
        _FINGER_MCP, _FINGER_PIP, _FINGER_TIP
    ):
        mcp = landmarks[mcp_index]
        pip = landmarks[pip_index]
        tip = landmarks[tip_index]
        angle = _joint_angle(mcp, pip, tip)
        forward_extension = _project(pip, tip, forward_axis)

        # A straight finger must visibly extend away from the wrist. A bent
        # joint or tip that no longer advances along the palm axis is folded.
        # The gap between thresholds is intentional hysteresis against jitter.
        extended.append(angle >= 145.0 and forward_extension >= 0.10 * scale)
        folded.append(angle <= 135.0 or forward_extension <= 0.02 * scale)

    return _HandFeatures(
        landmarks=landmarks,
        scale=scale,
        forward_axis=forward_axis,
        side_axis=side_axis,
        extended=tuple(extended),
        folded=tuple(folded),
    )


def _index_and_middle_are_crossed(hand: _HandFeatures) -> bool:
    """Estimate crossed index/middle fingers without depending on handedness."""

    landmarks = hand.landmarks
    root_order = _project(landmarks[9], landmarks[5], hand.side_axis)
    tip_order = _project(landmarks[12], landmarks[8], hand.side_axis)
    changed_order = root_order * tip_order < 0
    tips_are_close = _distance(landmarks[8], landmarks[12]) < 0.55 * hand.scale
    return changed_order or tips_are_close


def _relative_wrist_gap(first: _HandFeatures, second: _HandFeatures) -> float:
    """Return wrist separation in palm widths rather than screen pixels."""

    average_scale = max((first.scale + second.scale) / 2, 0.001)
    return _distance(first.landmarks[0], second.landmarks[0]) / average_scale


def _two_hands_are_comparable(first: _HandFeatures, second: _HandFeatures) -> bool:
    """Reject an implausible pair before assigning a two-hand gesture."""

    smaller = max(min(first.scale, second.scale), 0.001)
    return max(first.scale, second.scale) / smaller <= _MAX_TWO_HAND_SCALE_RATIO


def classify_gesture(hand_landmarks_list: Sequence[Sequence[object]]) -> GestureMatch:
    """Classify a single MediaPipe detector result.

    Gesture priority intentionally favors the more specific two-hand signs.
    Thumb state is ignored: it varies greatly with handedness and is not part
    of the four project poses.
    """

    hands = [
        feature
        for landmarks in hand_landmarks_list
        if (feature := _hand_features(landmarks)) is not None
    ]

    if len(hands) == 1:
        hand = hands[0]
        index_open, middle_open, ring_open, pinky_open = hand.extended
        ring_closed, pinky_closed = hand.folded[2:]
        if (
            index_open
            and middle_open
            and not ring_open
            and not pinky_open
            and ring_closed
            and pinky_closed
        ):
            # A crossed pair is rewarded, but not made mandatory.  Requiring
            # exact fingertip overlap made the original Gojo sign unreliable
            # for different hand sizes and slight camera angles.
            confidence = 0.95 if _index_and_middle_are_crossed(hand) else 0.80
            return GestureMatch(UNLIMITED_VOID, confidence)
        return GestureMatch(None)

    if len(hands) != 2:
        return GestureMatch(None)

    first, second = hands
    if not _two_hands_are_comparable(first, second):
        return GestureMatch(None)

    wrist_gap = _relative_wrist_gap(first, second)

    if (
        first.all_extended
        and second.all_extended
        and wrist_gap <= _MAX_SHRINE_WRIST_GAP
    ):
        # The pose remains valid at any practical spacing. The score uses the
        # scale-normalized gap so moving closer to the camera changes neither
        # its class nor its confidence unexpectedly.
        closeness = max(0.0, 1.0 - wrist_gap / 3.0)
        return GestureMatch(MALEVOLENT_SHRINE, 0.85 + 0.10 * closeness)

    if first.all_folded and second.all_folded:
        # The only difference between Mahito and Megumi is wrist spacing.
        # A neutral zone between 0.75 and 1.25 palm widths prevents flicker.
        if wrist_gap <= 0.75:
            return GestureMatch(WOMB_PROFUSION, 0.95)
        if wrist_gap >= 1.25:
            return GestureMatch(CHIMERA_SHADOW_GARDEN, 0.95)

    return GestureMatch(None)


class GestureStabilizer:
    """Require a deliberate, steady gesture before emitting one trigger.

    Detector results rather than camera frames drive the counters, so the
    behavior stays consistent when MediaPipe drops frames on a slower machine.
    Brief lost detections are tolerated, but a different pose restarts the
    hold immediately.
    """

    def __init__(
        self,
        hold_seconds: float = 0.65,
        minimum_samples: int = 10,
        tolerated_dropouts: int = 2,
    ) -> None:
        self.hold_seconds = hold_seconds
        self.minimum_samples = minimum_samples
        self.tolerated_dropouts = tolerated_dropouts
        self.reset()

    def reset(self) -> None:
        self._candidate: Optional[str] = None
        self._started_at_ms: Optional[int] = None
        self._samples = 0
        self._dropouts = 0
        self._triggered = False

    def update(self, match: GestureMatch, timestamp_ms: int) -> GestureStatus:
        """Add a newly received detector result and report the current state."""

        raw_gesture = match.gesture
        if raw_gesture is None:
            if self._candidate is not None:
                self._dropouts += 1
                if self._dropouts > self.tolerated_dropouts:
                    self.reset()
        elif raw_gesture != self._candidate:
            self._candidate = raw_gesture
            self._started_at_ms = timestamp_ms
            self._samples = 1
            self._dropouts = 0
            self._triggered = False
        else:
            self._samples += 1
            self._dropouts = 0

        if self._candidate is None or self._started_at_ms is None:
            return GestureStatus(None, raw_gesture, 0.0, None)

        elapsed_seconds = max(0.0, (timestamp_ms - self._started_at_ms) / 1000)
        time_progress = elapsed_seconds / self.hold_seconds
        sample_progress = self._samples / self.minimum_samples
        progress = min(1.0, time_progress, sample_progress)

        triggered: Optional[str] = None
        # Never fire solely because time passed while MediaPipe had stopped
        # seeing the hand.  Brief dropouts preserve visual progress, but an
        # actual current detection is required to launch a clip.
        if (
            not self._triggered
            and raw_gesture == self._candidate
            and progress >= 1.0
        ):
            self._triggered = True
            triggered = self._candidate

        return GestureStatus(self._candidate, raw_gesture, progress, triggered)