"""Dependency-free checks for the geometry and anti-flicker rules."""

from dataclasses import dataclass
import unittest

from gesture_recognition import (
    CHIMERA_SHADOW_GARDEN,
    MALEVOLENT_SHRINE,
    UNLIMITED_VOID,
    WOMB_PROFUSION,
    GestureMatch,
    GestureStabilizer,
    classify_gesture,
    meets_confidence_threshold,
)


@dataclass
class Point:
    x: float
    y: float


def make_hand(wrist_x: float, states: tuple[bool, bool, bool, bool]):
    """Make an upright synthetic MediaPipe-like hand without a camera."""

    points = [Point(wrist_x, 0.80) for _ in range(21)]
    points[0] = Point(wrist_x, 0.80)
    for mcp, pip, tip, x_offset, open_finger in zip(
        (5, 9, 13, 17),
        (6, 10, 14, 18),
        (8, 12, 16, 20),
        (-0.15, -0.05, 0.05, 0.15),
        states,
    ):
        x = wrist_x + x_offset
        points[mcp] = Point(x, 0.62)
        points[pip] = Point(x, 0.45)
        points[tip] = Point(x, 0.20 if open_finger else 0.57)
    return points


class GestureRecognitionTests(unittest.TestCase):
    def test_four_gestures_are_distinct(self):
        self.assertEqual(
            classify_gesture([make_hand(0.50, (True, True, False, False))]).gesture,
            UNLIMITED_VOID,
        )
        self.assertEqual(
            classify_gesture([
                make_hand(0.33, (True, True, True, True)),
                make_hand(0.67, (True, True, True, True)),
            ]).gesture,
            MALEVOLENT_SHRINE,
        )
        self.assertEqual(
            classify_gesture([
                make_hand(0.46, (False, False, False, False)),
                make_hand(0.54, (False, False, False, False)),
            ]).gesture,
            WOMB_PROFUSION,
        )
        self.assertEqual(
            classify_gesture([
                make_hand(0.25, (False, False, False, False)),
                make_hand(0.75, (False, False, False, False)),
            ]).gesture,
            CHIMERA_SHADOW_GARDEN,
        )

    def test_stabilizer_needs_time_and_consistent_samples(self):
        stabilizer = GestureStabilizer(hold_seconds=0.65, minimum_samples=4)
        match = GestureMatch(UNLIMITED_VOID, 0.9)
        self.assertIsNone(stabilizer.update(match, 0).triggered)
        self.assertIsNone(stabilizer.update(match, 200).triggered)
        self.assertIsNone(stabilizer.update(match, 400).triggered)
        self.assertEqual(stabilizer.update(match, 700).triggered, UNLIMITED_VOID)

    def test_different_gesture_restarts_hold(self):
        stabilizer = GestureStabilizer(hold_seconds=0.5, minimum_samples=3)
        stabilizer.update(GestureMatch(UNLIMITED_VOID), 0)
        stabilizer.update(GestureMatch(UNLIMITED_VOID), 300)
        status = stabilizer.update(GestureMatch(MALEVOLENT_SHRINE), 600)
        self.assertIsNone(status.triggered)
        self.assertEqual(status.candidate, MALEVOLENT_SHRINE)

    def test_dropout_cannot_finish_a_hold(self):
        stabilizer = GestureStabilizer(hold_seconds=0.5, minimum_samples=2)
        stabilizer.update(GestureMatch(UNLIMITED_VOID), 0)
        stabilizer.update(GestureMatch(UNLIMITED_VOID), 200)
        status = stabilizer.update(GestureMatch(None), 700)
        self.assertIsNone(status.triggered)

    def test_confidence_threshold_blocks_weak_match(self):
        weak = GestureMatch(UNLIMITED_VOID, 0.79)
        strong = GestureMatch(UNLIMITED_VOID, 0.80)
        self.assertFalse(meets_confidence_threshold(weak, 0.80))
        self.assertTrue(meets_confidence_threshold(strong, 0.80))