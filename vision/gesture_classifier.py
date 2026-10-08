def get_finger_states(landmarks):
    states = []

    states.append(landmarks[4].x < landmarks[3].x)

    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    for tip, pip in zip(finger_tips, finger_pips):
        states.append(
            landmarks[tip].y < landmarks[pip].y
        )

    return states


def classify_gesture(hand_landmarks_list):

    if not hand_landmarks_list:
        return None

    hand_states = [
        get_finger_states(hand)
        for hand in hand_landmarks_list
    ]

    wrists = [
        hand[0].x
        for hand in hand_landmarks_list
    ]

    if len(hand_states) >= 1:

        for states in hand_states:

            _, index, middle, ring, pinky = states

            if (
                index
                and middle
                and not ring
                and not pinky
            ):
                return "UNLIMITED_VOID"

    if len(hand_states) == 2:

        both_all_up = (
            all(hand_states[0][1:])
            and all(hand_states[1][1:])
        )

        if both_all_up:
            return "MALEVOLENT_SHRINE"

    if len(hand_states) == 2:

        both_all_down = (
            not any(hand_states[0][1:])
            and not any(hand_states[1][1:])
        )

        wrists_crossed = (
            abs(wrists[0] - wrists[1]) < 0.15
        )

        if both_all_down and wrists_crossed:
            return "WOMB_PROFUSION"

    if len(hand_states) == 2:

        both_all_down = (
            not any(hand_states[0][1:])
            and not any(hand_states[1][1:])
        )

        wrists_apart = (
            abs(wrists[0] - wrists[1]) > 0.15
        )

        if both_all_down and wrists_apart:
            return "CHIMERA_SHADOW_GARDEN"

    return None


def get_gesture_display_name(gesture):

    names = {
        "UNLIMITED_VOID": "Unlimited Void — Gojo",
        "MALEVOLENT_SHRINE": "Malevolent Shrine — Sukuna",
        "CHIMERA_SHADOW_GARDEN": "Chimera Shadow Garden — Megumi",
        "WOMB_PROFUSION": "Womb Profusion — Mahito"
    }

    return names.get(gesture, "")