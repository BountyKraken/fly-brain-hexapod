"""Camera -> percepts.

Two detectors, deliberately cheap: the brain is the expensive part of this
program and the camera thread must not fight it for CPU.

* :class:`PersonDetector` -- "is something big moving toward me": a moving blob
  of person-like shape, plus the rate at which its bounding box is growing,
  which is the looming cue that drives the giant-fibre escape reflex in a real
  fly (Card & Dickinson 2008; von Reyn et al. 2014).
* :class:`FoodDetector` -- a green blob in HSV, with its horizontal offset, which
  stands in for a sugar source.

OpenCV 5 removed ``HOGDescriptor`` and ``CascadeClassifier``, so the default
backend is background subtraction, which exists in every version and needs no
model file. The HOG and YuNet backends are used when available.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import FoodDetectorConfig, PersonDetectorConfig

try:  # pragma: no cover - import guard
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

__all__ = ["Detection", "FoodDetector", "PersonDetector", "require_cv2"]


def require_cv2():
    if cv2 is None:  # pragma: no cover - depends on the environment
        raise ImportError(
            "OpenCV is needed for the camera path. Install it with "
            "`pip install opencv-python`, or run with vision.enabled = false "
            "/ `flybrain demo` to use scripted percepts."
        )
    return cv2


@dataclass
class Detection:
    """One detected thing in normalised image coordinates (0..1)."""

    x: float
    y: float
    w: float
    h: float
    score: float = 1.0
    label: str = ""

    @property
    def area(self) -> float:
        return max(self.w, 0.0) * max(self.h, 0.0)

    @property
    def centre_x(self) -> float:
        return self.x + self.w / 2.0

    @property
    def offset(self) -> float:
        """Horizontal offset from the image centre, -1 (left) .. +1 (right)."""
        return float(np.clip((self.centre_x - 0.5) * 2.0, -1.0, 1.0))

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        return (
            round(self.x * width),
            round(self.y * height),
            round(self.w * width),
            round(self.h * height),
        )


class PersonDetector:
    """Detects a person-shaped moving blob and how fast it is growing."""

    def __init__(self, cfg: PersonDetectorConfig | None = None) -> None:
        self.cfg = cfg or PersonDetectorConfig()
        self.backend = self.cfg.backend
        self._subtractor = None
        self._hog = None
        self._yunet = None
        self._last_area = 0.0
        self._last_ts = 0.0
        self._kernel: np.ndarray | None = None
        self._init_backend()

    # -- setup ---------------------------------------------------------------------

    def _init_backend(self) -> None:
        cv = require_cv2()
        want = self.cfg.backend
        if want == "hog":
            if hasattr(cv, "HOGDescriptor"):
                hog = cv.HOGDescriptor()
                hog.setSVMDetector(cv.HOGDescriptor_getDefaultPeopleDetector())
                self._hog = hog
                return
            want = "motion"  # OpenCV 5 dropped HOG; fall back quietly.
            self.backend = "motion"
        if want == "yunet":
            if not self.cfg.model_path:
                raise ValueError(
                    "person.backend = 'yunet' needs person.model_path "
                    "(see docs/hardware.md for the download)"
                )
            self._yunet = cv.FaceDetectorYN.create(
                self.cfg.model_path, "", (320, 320), self.cfg.score_threshold
            )
            return
        self.backend = "motion"
        self._subtractor = cv.createBackgroundSubtractorMOG2(
            history=self.cfg.history, varThreshold=self.cfg.var_threshold, detectShadows=False
        )
        self._kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))

    # -- detection ------------------------------------------------------------------

    def detect(self, frame: np.ndarray, ts: float) -> tuple[Detection | None, float]:
        """Return the best detection and a looming score in 0..1."""
        if self.backend == "hog":
            det = self._detect_hog(frame)
        elif self.backend == "yunet":
            det = self._detect_yunet(frame)
        else:
            det = self._detect_motion(frame)
        loom = self._loom(det, ts)
        return det, loom

    def _detect_motion(self, frame: np.ndarray) -> Detection | None:
        cv = require_cv2()
        assert self._subtractor is not None
        mask = self._subtractor.apply(frame)
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, self._kernel)
        mask = cv.dilate(mask, self._kernel, iterations=2)
        n_labels, _, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
        h, w = mask.shape[:2]
        frame_area = float(h * w)
        best: Detection | None = None
        for i in range(1, n_labels):
            x, y, bw, bh, area = stats[i]
            frac = area / frame_area
            if frac < self.cfg.min_area_frac:
                continue
            aspect = bh / max(bw, 1)
            score = float(min(1.0, frac * 6.0)) * (1.0 if aspect >= self.cfg.min_aspect else 0.55)
            if best is None or score > best.score:
                best = Detection(x=x / w, y=y / h, w=bw / w, h=bh / h, score=score, label="motion")
        return best

    # pragma: no cover - OpenCV 4 only
    def _detect_hog(self, frame: np.ndarray) -> Detection | None:
        cv = require_cv2()
        assert self._hog is not None
        grey = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        rects, weights = self._hog.detectMultiScale(grey, winStride=(8, 8), scale=1.06)
        if len(rects) == 0:
            return None
        h, w = grey.shape[:2]
        order = int(np.argmax(weights)) if len(weights) else 0
        x, y, bw, bh = rects[order]
        score = float(np.clip(weights[order] / 2.0, 0.0, 1.0)) if len(weights) else 0.8
        return Detection(x=x / w, y=y / h, w=bw / w, h=bh / h, score=score, label="person")

    # pragma: no cover - needs a downloaded model
    def _detect_yunet(self, frame: np.ndarray) -> Detection | None:
        assert self._yunet is not None
        h, w = frame.shape[:2]
        self._yunet.setInputSize((w, h))
        _, faces = self._yunet.detect(frame)
        if faces is None or len(faces) == 0:
            return None
        face = max(faces, key=lambda f: f[2] * f[3])
        x, y, bw, bh = face[:4]
        return Detection(
            x=float(x) / w,
            y=float(y) / h,
            w=float(bw) / w,
            h=float(bh) / h,
            score=float(face[-1]),
            label="face",
        )

    def _loom(self, det: Detection | None, ts: float) -> float:
        """Fractional growth rate of the bounding box, normalised to 0..1."""
        area = det.area if det is not None else 0.0
        dt = max(ts - self._last_ts, 1e-3) if self._last_ts else 0.0
        loom = 0.0
        if dt and self._last_area > 1e-4 and area > 1e-4:
            growth = (area - self._last_area) / (self._last_area * dt)
            loom = float(np.clip(growth / max(self.cfg.loom_rate_full, 1e-3), 0.0, 1.0))
        self._last_area = area
        self._last_ts = ts
        return loom


class FoodDetector:
    """Finds the largest sufficiently green blob."""

    def __init__(self, cfg: FoodDetectorConfig | None = None) -> None:
        self.cfg = cfg or FoodDetectorConfig()
        cv = require_cv2()
        k = max(1, int(self.cfg.open_kernel) | 1)
        self._kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))

    def detect(self, frame: np.ndarray) -> Detection | None:
        cv = require_cv2()
        cfg = self.cfg
        blur = max(1, int(cfg.blur) | 1)
        work = cv.GaussianBlur(frame, (blur, blur), 0) if blur > 1 else frame
        hsv = cv.cvtColor(work, cv.COLOR_BGR2HSV)
        mask = cv.inRange(
            hsv,
            np.array([cfg.hue_low, cfg.sat_min, cfg.val_min], dtype=np.uint8),
            np.array([cfg.hue_high, 255, 255], dtype=np.uint8),
        )
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, self._kernel)
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        h, w = mask.shape[:2]
        frame_area = float(h * w)
        best = max(contours, key=cv.contourArea)
        area = float(cv.contourArea(best))
        if area / frame_area < cfg.min_area_frac:
            return None
        x, y, bw, bh = cv.boundingRect(best)
        score = float(np.clip((area / frame_area) / max(cfg.full_area_frac, 1e-4), 0.0, 1.0))
        return Detection(x=x / w, y=y / h, w=bw / w, h=bh / h, score=score, label="food")


@dataclass
class DetectorBundle:
    """Both detectors, built from one vision config."""

    person: PersonDetector
    food: FoodDetector
    scratch: dict = field(default_factory=dict)
