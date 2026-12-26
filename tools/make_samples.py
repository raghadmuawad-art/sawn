"""Create short synthetic camera clips, so the demo needs no footage of real people.

    python tools/make_samples.py
"""
import math
from pathlib import Path

import cv2
import numpy as np

W, H, FPS, SECONDS = 640, 360, 15, 9
OUT = Path(__file__).resolve().parent.parent / "samples"


def room(floor, wall, seed):
    """An empty room: wall, floor and a few pieces of furniture."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), wall, np.uint8)
    cv2.rectangle(img, (0, 150), (W, H), floor, -1)
    cv2.line(img, (0, 150), (W, 150), tuple(int(c * 0.6) for c in floor), 3)
    for _ in range(4):
        x, w, h = int(rng.integers(0, W - 90)), int(rng.integers(40, 90)), int(rng.integers(30, 70))
        cv2.rectangle(img, (x, 150 - h), (x + w, 150), tuple(int(c * 0.75) for c in wall), -1)
    return img


def person(img, x, y, colour, angle=0.0, swing=0.0, size=1.0):
    """A simple figure standing on (x, y). angle 0 is upright, 90 is lying down."""
    a = math.radians(angle)
    up = np.array([math.sin(a), -math.cos(a)])
    side = np.array([math.cos(a), math.sin(a)])
    base = np.array([x, y], float)

    def at(height, across=0.0):
        point = base + up * height * size + side * across * size
        return tuple(int(v) for v in point)

    thick = max(2, int(15 * size))
    cv2.line(img, at(55), at(0, 14 + swing), colour, thick, cv2.LINE_AA)
    cv2.line(img, at(55), at(0, -14 - swing), colour, thick, cv2.LINE_AA)
    cv2.line(img, at(55), at(105), colour, int(34 * size), cv2.LINE_AA)
    cv2.line(img, at(105), at(62, 24 + swing), colour, thick, cv2.LINE_AA)
    cv2.line(img, at(105), at(62, -24 - swing), colour, thick, cv2.LINE_AA)
    cv2.circle(img, at(138), int(16 * size), (150, 175, 205), -1, cv2.LINE_AA)


def walk(img, t):
    if t > 1.5:
        person(img, -40 + (t - 1.5) * 95, 320, (70, 60, 50), swing=8 * math.sin(t * 7))


def empty(img, t):
    pass


def reader(img, t):
    """Comes in slowly, then stands still."""
    if t > 1.5:
        x = min(-40 + (t - 1.5) * 90, 330)
        person(img, x, 315, (90, 70, 60), swing=6 * math.sin(t * 6) if x < 330 else 0)


def fall(img, t):
    if t > 1.5:
        x = min(-40 + (t - 1.5) * 120, 300)
        angle = min(max((t - 4.6) * 180, 0), 88)
        person(img, x, 310, (60, 60, 95), angle, 8 * math.sin(t * 7) if angle == 0 else 0)


def struggle(img, t):
    if t <= 1.5:
        return
    if t < 4:
        gap, shake = 260 - (t - 1.5) * 72, 0
    else:
        gap, shake = 80, 1
    for i, colour in ((-1, (60, 60, 95)), (1, (95, 75, 55))):
        phase = t * 19 + i
        person(
            img,
            320 + i * gap / 2 + shake * 26 * math.sin(phase),
            318 + shake * 6 * math.cos(phase * 1.3),
            colour,
            angle=shake * 20 * math.sin(phase * 1.2),
            swing=shake * 30 * math.sin(phase * 1.7) + (1 - shake) * 7 * math.sin(t * 7),
        )


SCENES = {
    "second-hallway": (walk, (150, 155, 160), (205, 210, 212)),
    "classroom-4": (empty, (140, 150, 165), (190, 205, 215)),
    "library": (reader, (110, 130, 155), (180, 195, 205)),
    "back-stairs": (fall, (150, 145, 145), (200, 195, 195)),
    "classroom-6": (struggle, (145, 155, 160), (200, 210, 215)),
}


def main():
    OUT.mkdir(exist_ok=True)
    for seed, (name, (action, floor, wall)) in enumerate(SCENES.items()):
        rng = np.random.default_rng(seed)
        background = room(floor, wall, seed)
        writer = cv2.VideoWriter(str(OUT / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for n in range(FPS * SECONDS):
            frame = background.copy()
            action(frame, n / FPS)
            noise = rng.normal(0, 4, frame.shape)
            writer.write(np.clip(frame + noise, 0, 255).astype(np.uint8))
        writer.release()
        print("wrote", OUT / f"{name}.mp4")


if __name__ == "__main__":
    main()
