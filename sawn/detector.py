"""Rule-based incident detection on a fixed camera.

Two signals are computed for every frame:

* posture   - is the main moving shape upright (tall) or lying down (wide)?
* agitation - do the moving pixels go in many directions at once?
              A person walking moves as one block, a struggle does not.

A signal must last for a while before an alert is raised, so one noisy frame
is never enough.
"""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

SIZE = (320, 180)  # every frame is analysed at this size

STABLE = "Stable"
UNSTABLE = "Unstable - human risk"


@dataclass
class Settings:
    warmup_seconds: float = 1.0       # time used to learn the empty scene
    min_area: float = 0.006           # smallest shape that counts, share of the frame
    lying_ratio: float = 1.25         # width / height above this means lying down
    upright_ratio: float = 0.8        # width / height below this means upright
    lying_seconds: float = 1.5        # how long someone must stay down
    agitation_level: float = 1.6      # pixels per frame, measured at 160 x 90
    agitation_seconds: float = 1.0    # how long the struggle must last
    cooldown_seconds: float = 20.0    # do not repeat the same alert


@dataclass
class Alert:
    kind: str       # "fall" or "agitation"
    time: float     # seconds from the start of the video
    detail: str


class IncidentDetector:
    def __init__(self, fps: float, settings: Settings | None = None):
        self.fps = max(fps, 1.0)
        self.s = settings or Settings()
        self.background = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=30, detectShadows=True
        )
        self.frame_number = 0
        self.previous_small = None
        self.agitation = 0.0
        self.box = None
        self.last_upright = None
        self.lying_since = None
        self.recent = deque(maxlen=max(2, int(self.fps * self.s.agitation_seconds)))
        self.last_alert: dict[str, float] = {}

    @property
    def status(self) -> str:
        return UNSTABLE if self.last_alert else STABLE

    def process(self, frame: np.ndarray) -> list[Alert]:
        """Analyse one frame and return any new alerts."""
        now = self.frame_number / self.fps
        self.frame_number += 1

        frame = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
        grey = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        warming_up = now < self.s.warmup_seconds
        # Learn quickly at first, then very slowly so a person lying still
        # does not become part of the background.
        mask = self.background.apply(grey, learningRate=0.1 if warming_up else 0.0005)
        mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]  # drops shadows
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

        small = cv2.resize(grey, (160, 90), interpolation=cv2.INTER_AREA)
        previous, self.previous_small = self.previous_small, small
        self.box = None
        if warming_up or previous is None:
            return []

        alerts = []
        self.box = self._largest_shape(mask)
        if self._fall(now):
            alerts += self._raise("fall", now, "A person went down and is not getting up")
        self.agitation = self._measure_agitation(previous, small, mask)
        self.recent.append(self.agitation)
        if len(self.recent) == self.recent.maxlen and np.mean(self.recent) > self.s.agitation_level:
            alerts += self._raise("agitation", now, "Sudden, disordered movement between people")
        return alerts

    def _largest_shape(self, mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        biggest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(biggest) < self.s.min_area * SIZE[0] * SIZE[1]:
            return None
        return cv2.boundingRect(biggest)

    def _fall(self, now: float) -> bool:
        if self.box is None:
            self.lying_since = None
            return False
        x, y, w, h = self.box
        touches_edge = x <= 1 or y <= 1 or x + w >= SIZE[0] - 1
        if touches_edge:  # half a person at the border has no reliable shape
            self.lying_since = None
            return False
        ratio = w / h
        if ratio < self.s.upright_ratio:
            self.last_upright = now
        if ratio < self.s.lying_ratio:
            self.lying_since = None
            return False
        # Only count it if the same scene had someone upright just before.
        if self.lying_since is None:
            if self.last_upright is None or now - self.last_upright > 2.0:
                return False
            self.lying_since = now
        return now - self.lying_since >= self.s.lying_seconds

    def _measure_agitation(self, previous, small, mask) -> float:
        moving = cv2.resize(mask, (160, 90), interpolation=cv2.INTER_NEAREST) > 0
        if moving.mean() < self.s.min_area:
            return 0.0
        flow = cv2.calcOpticalFlowFarneback(previous, small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        vectors = flow[moving]
        return float(np.linalg.norm(vectors - vectors.mean(axis=0), axis=1).mean())

    def _raise(self, kind: str, now: float, detail: str) -> list[Alert]:
        last = self.last_alert.get(kind)
        if last is not None and now - last < self.s.cooldown_seconds:
            return []
        self.last_alert[kind] = now
        return [Alert(kind, round(now, 2), detail)]


def analyse(path: str, settings: Settings | None = None):
    """Run the detector on a video file. Yields (frame, detector, alerts)."""
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    detector = IncidentDetector(video.get(cv2.CAP_PROP_FPS) or 15, settings)
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            yield frame, detector, detector.process(frame)
    finally:
        video.release()
