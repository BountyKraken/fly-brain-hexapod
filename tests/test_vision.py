"""Detectors, the scripted percept source and the camera worker's plumbing."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2", reason="OpenCV is an optional extra")

from flybrain.config import (  # noqa: E402
    FoodDetectorConfig,
    LightDetectorConfig,
    PersonDetectorConfig,
    VisionConfig,
)
from flybrain.vision import (  # noqa: E402
    FoodDetector,
    LightDetector,
    PersonDetector,
    ScriptedVision,
    VisionWorker,
)


def _frame(colour=(20, 20, 20), size=(240, 320)) -> np.ndarray:
    frame = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    frame[:] = colour
    return frame


def _with_box(frame, x, y, w, h, colour) -> np.ndarray:
    out = frame.copy()
    out[y : y + h, x : x + w] = colour
    return out


# -- food --------------------------------------------------------------------------


def test_green_blob_is_detected_with_its_offset():
    det = FoodDetector(FoodDetectorConfig())
    assert det.detect(_frame()) is None

    # A pure green square on the right-hand side.
    frame = _with_box(_frame(), x=200, y=80, w=80, h=80, colour=(40, 220, 40))
    hit = det.detect(frame)
    assert hit is not None
    assert hit.offset > 0.2
    assert hit.score > 0.0

    left = det.detect(_with_box(_frame(), x=20, y=80, w=80, h=80, colour=(40, 220, 40)))
    assert left is not None and left.offset < -0.2


def test_food_score_saturates_with_area():
    det = FoodDetector(FoodDetectorConfig(full_area_frac=0.05))
    small = det.detect(_with_box(_frame(), 140, 100, 30, 30, (40, 220, 40)))
    big = det.detect(_with_box(_frame(), 40, 20, 240, 200, (40, 220, 40)))
    assert small is not None and big is not None
    assert small.score < big.score == pytest.approx(1.0)


def test_red_blob_is_not_food():
    det = FoodDetector(FoodDetectorConfig())
    assert det.detect(_with_box(_frame(), 100, 80, 80, 80, (40, 40, 220))) is None


# -- light --------------------------------------------------------------------------


def test_bright_patch_is_detected_with_its_offset():
    det = LightDetector(LightDetectorConfig())
    assert det.detect(_frame()) is None

    right = det.detect(_with_box(_frame(), x=210, y=60, w=70, h=70, colour=(255, 255, 255)))
    assert right is not None
    assert right.offset > 0.2
    assert right.score > 0.0

    left = det.detect(_with_box(_frame(), x=20, y=60, w=70, h=70, colour=(255, 255, 255)))
    assert left is not None and left.offset < -0.2


def test_a_merely_well_lit_room_is_not_a_light_source():
    """The brightest thing in frame is always something. A light has to be both
    near-white and far brighter than the rest of the picture."""
    det = LightDetector(LightDetectorConfig())
    # An evenly lit wall: bright, but nothing stands out against it.
    assert det.detect(_frame(colour=(205, 205, 205))) is None
    # A pale shirt in a dim room: brighter than its surroundings, not a lamp.
    assert det.detect(_with_box(_frame(), 100, 80, 80, 80, (170, 175, 180))) is None
    # A lamp in the same dim room.
    assert det.detect(_with_box(_frame(), 100, 80, 80, 80, (250, 252, 255))) is not None


def test_a_bright_green_object_stays_food_and_is_not_a_light():
    """Saturated colour disqualifies a patch: the food detector owns it."""
    frame = _with_box(_frame(), 100, 80, 80, 80, (60, 255, 60))
    assert LightDetector(LightDetectorConfig()).detect(frame) is None
    assert FoodDetector(FoodDetectorConfig()).detect(frame) is not None


# -- person / looming -----------------------------------------------------------------


def test_motion_detector_finds_a_moving_blob_and_scores_looming():
    det = PersonDetector(PersonDetectorConfig(backend="motion", min_area_frac=0.005))
    assert det.backend == "motion"

    background = _frame()
    for i in range(12):  # let the background model settle
        det.detect(background, ts=i * 0.03)

    # A tall blob that grows frame to frame: a person walking into the camera.
    looms = []
    for i, size in enumerate([40, 60, 90, 130]):
        frame = _with_box(
            background, x=140, y=40, w=size, h=int(size * 1.6), colour=(230, 230, 230)
        )
        hit, loom = det.detect(frame, ts=(12 + i) * 0.03)
        looms.append(loom)
    assert hit is not None
    assert max(looms) > 0.3, "a growing blob should register as looming"


def test_hog_backend_falls_back_when_opencv_dropped_it():
    """OpenCV 5 removed HOGDescriptor; asking for it must not crash."""
    det = PersonDetector(PersonDetectorConfig(backend="hog"))
    assert det.backend in {"hog", "motion"}
    if not hasattr(cv2, "HOGDescriptor"):
        assert det.backend == "motion"


def test_yunet_without_a_model_is_an_explicit_error():
    with pytest.raises(ValueError, match="model_path"):
        PersonDetector(PersonDetectorConfig(backend="yunet"))


# -- scripted source ---------------------------------------------------------------------


def test_scripted_vision_walks_its_phases():
    clock = itertools.count(0.0, 0.5).__next__
    source = ScriptedVision(clock=clock, loop=False)
    seen = [source.latest() for _ in range(28)]
    assert seen[0].threat == 0.0 and seen[0].food == 0.0
    assert any(p.food > 0.5 and p.food_offset < 0 for p in seen)
    assert any(p.food > 0.5 and p.food_offset > 0 for p in seen)
    assert any(p.threat > 0.5 for p in seen)
    assert any(p.light > 0.5 and p.food == 0.0 for p in seen)
    assert source.finished


def test_scripted_vision_loops_forever_when_asked():
    clock = itertools.count(0.0, 1.0).__next__
    source = ScriptedVision(clock=clock, loop=True)
    for _ in range(20):
        source.latest()
    assert not source.finished


# -- worker plumbing -------------------------------------------------------------------------


def test_worker_reports_a_missing_camera_clearly():
    worker = VisionWorker(VisionConfig(camera_index=9999))
    with pytest.raises(RuntimeError, match="could not open camera"):
        worker.open()


def test_worker_publishes_the_latest_percept_only():
    worker = VisionWorker(VisionConfig())
    first = worker.latest()
    assert first.frame is None  # nothing captured yet
    assert worker.description.startswith("camera auto")
