import math
import time
import cv2
import numpy as np

# colours are blue, green, red
BLUE = (255, 200, 60)
GOLD = (60, 190, 255)

# which points to join with lines
bones = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # side of the palm
]


def draw_hud(frame, hand, mode):
    height = frame.shape[0]
    width = frame.shape[1]

    # turn all 21 points into pixels
    points = []
    for point in hand:
        points.append((int(point.x * width), int(point.y * height)))

    # a black layer to draw on
    layer = np.zeros_like(frame)

    # lines along the fingers, rings on the fingertips
    for a, b in bones:
        cv2.line(layer, points[a], points[b], BLUE, 2, cv2.LINE_AA)
    for number in [4, 8, 12, 16, 20]:
        cv2.circle(layer, points[number], 12, GOLD, 2, cv2.LINE_AA)

    # middle of the palm, and how big the hand looks
    center_x = (points[0][0] + points[9][0]) // 2
    center_y = (points[0][1] + points[9][1]) // 2
    center = (center_x, center_y)
    size = int(math.dist(points[0], points[9]))

    # spinning rings
    angle = time.monotonic() * 90 % 360
    for start in [0, 120, 240]:
        cv2.ellipse(layer, center, (size, size), angle, start, start + 80, BLUE, 4, cv2.LINE_AA)
    for start in [0, 90, 180, 270]:
        cv2.ellipse(layer, center, (size // 2, size // 2), -angle * 2, start, start + 50, GOLD, 3, cv2.LINE_AA)
    cv2.circle(layer, center, size // 6, BLUE, -1, cv2.LINE_AA)

    # the name of the current power (min keeps it on the screen)
    text_x = min(center_x + size + 20, width - 260)
    cv2.putText(layer, mode, (text_x, center_y), cv2.FONT_HERSHEY_DUPLEX, 1, GOLD, 2, cv2.LINE_AA)

    # glow: shrink, blur, grow back
    small = cv2.resize(layer, (width // 4, height // 4))
    small = cv2.GaussianBlur(small, (0, 0), 5)
    glow = cv2.resize(small, (width, height))

    # darken the video, then add the drawing and the glow on top
    frame = cv2.convertScaleAbs(frame, alpha=0.6)
    frame = cv2.add(frame, layer)
    frame = cv2.addWeighted(frame, 1, glow, 1.5, 0)
    return frame


def draw_music_guide(frame, tip):
    height = frame.shape[0]
    width = frame.shape[1]

    # which zone is the finger in?
    if tip.x > 0.8:
        active = "SKIP"
    elif tip.x < 0.2:
        active = "GO BACK"
    elif tip.y < 0.4:
        active = "VOLUME UP"
    elif tip.y > 0.6:
        active = "VOLUME DOWN"
    else:
        active = ""

    # each label and where its middle goes
    labels = [
        ("VOLUME UP", width // 2, 50),
        ("VOLUME DOWN", width // 2, height - 30),
        ("GO BACK", width // 10, height // 2),
        ("SKIP", width - width // 10, height // 2),
    ]

    for text, x, y in labels:
        if text == active:
            colour = GOLD
            thickness = 3
        else:
            colour = BLUE
            thickness = 1

        # measure the text so it can be centred
        text_width = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1, thickness)[0][0]
        cv2.putText(frame, text, (x - text_width // 2, y), cv2.FONT_HERSHEY_DUPLEX, 1, colour, thickness, cv2.LINE_AA)

    return frame
