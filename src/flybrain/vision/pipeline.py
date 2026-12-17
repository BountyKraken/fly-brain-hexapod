"""The vision thread and the percept it publishes.

The camera runs on its own thread with a single-slot mailbox: the brain loop
always reads the newest percept and never blocks on a frame grab, and a slow
brain frame drops camera frames instead of building a queue of stale ones.
"""

from __future__ import annotations

import contextlib
import threading
import time
import traceback
from dataclasses import dataclass, field, replace

import numpy as np

from ..config import VisionConfig
from .cameras import CameraInfo, choose, list_cameras
from .detectors import Detection, FoodDetector, LightDetector, PersonDetector, require_cv2

__all__ = ["Percept", "PerceptSource", "ScriptedVision", "Step", "VisionWorker"]

#: Seconds of failed reads before the camera counts as stopped and its last
#: percept is dropped.
STALL_S = 0.5

#: One phase of a scripted scene: how long it lasts, then the percept channels.
Step = tuple[float, float, float, float, float, float, float, float]


@dataclass
class Percept:
    """What the eye currently believes about the world. All channels are 0..1."""

    threat: float = 0.0
    #: Rate of expansion of the threat's image: the looming cue.
    loom: float = 0.0
    #: -1 fully left, +1 fully right.
    threat_offset: float = 0.0
    food: float = 0.0
    food_offset: float = 0.0
    #: A light source in view: bright, near-white, and where it is.
    light: float = 0.0
    light_offset: float = 0.0
    frame_index: int = 0
    ts: float = 0.0
    camera_fps: float = 0.0
    person_box: tuple[float, float, float, float] | None = None
    food_box: tuple[float, float, float, float] | None = None
    light_box: tuple[float, float, float, float] | None = None
    #: BGR frame as captured (already resized / flipped). May be None.
    frame: np.ndarray | None = field(default=None, repr=False)

    def channel(self, name: str) -> float:
        """Value of a named drive channel.

        ``*_left`` / ``*_right`` split a channel by the detection's horizontal
        offset, so a centred object drives both hemispheres equally and the sum
        is conserved.
        """
        if name == "tonic":
            return 1.0
        if name in {"threat", "loom", "food", "light"}:
            return float(getattr(self, name))
        for base, offset in (
            ("threat", self.threat_offset),
            ("food", self.food_offset),
            ("light", self.light_offset),
        ):
            value = float(getattr(self, base))
            if name == f"{base}_left":
                return value * (1.0 - offset) * 0.5
            if name == f"{base}_right":
                return value * (1.0 + offset) * 0.5
        raise KeyError(
            f"unknown percept channel {name!r}; valid: tonic, threat, threat_left, "
            "threat_right, loom, food, food_left, food_right, light, light_left, "
            "light_right"
        )

    def smoothed(self, previous: Percept, alpha: float, rise: float | None = None) -> Percept:
        """Blend with the previous percept (alpha = weight of the old value).

        ``rise`` is the weight used while a channel is going *up*. Making it
        heavier than ``alpha`` means a stimulus has to last before the brain sees
        it at full strength, while the signal still falls away promptly when the
        scene goes quiet: the difference between a robot that twitches and one
        that reacts.
        """
        up = alpha if rise is None else rise
        if alpha <= 0.0 and up <= 0.0:
            return self

        def blend(old: float, new: float) -> float:
            a = min(max(up if new > old else alpha, 0.0), 0.99)
            return old * a + new * (1 - a)

        return replace(
            self,
            threat=blend(previous.threat, self.threat),
            loom=blend(previous.loom, self.loom),
            # Direction is not a level: it follows the detection at one speed.
            threat_offset=blend_offset(previous.threat_offset, self.threat_offset, alpha),
            food=blend(previous.food, self.food),
            food_offset=blend_offset(previous.food_offset, self.food_offset, alpha),
            light=blend(previous.light, self.light),
            light_offset=blend_offset(previous.light_offset, self.light_offset, alpha),
        )


def blend_offset(old: float, new: float, alpha: float) -> float:
    """Smooth a left/right offset, which has no "up" or "down"."""
    a = min(max(alpha, 0.0), 0.99)
    return old * a + new * (1 - a)


class PerceptSource:
    """Interface the runtime expects of anything that produces percepts."""

    def start(self) -> None:  # pragma: no cover - trivial
        return None

    def latest(self) -> Percept:  # pragma: no cover - abstract
        raise NotImplementedError

    def stop(self) -> None:  # pragma: no cover - trivial
        return None

    @property
    def description(self) -> str:  # pragma: no cover - trivial
        return type(self).__name__


class ScriptedVision(PerceptSource):
    """Percepts from a script instead of a camera.

    Used by ``flybrain demo`` and the tests: it exercises the whole
    percept -> brain -> gait path with no hardware, and it is deterministic, so a
    behavioural regression shows up as a test failure rather than a vibe.
    """

    #: (duration_s, threat, loom, threat_offset, food, food_offset, light, light_offset)
    DEFAULT_SCRIPT: tuple[Step, ...] = (
        (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (2.0, 0.0, 0.0, 0.0, 0.9, -0.6, 0.0, 0.0),
        (2.0, 0.0, 0.0, 0.0, 0.9, 0.6, 0.0, 0.0),
        (1.5, 1.0, 1.0, 0.1, 0.9, 0.6, 0.0, 0.0),
        (1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.5),
        (1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )

    def __init__(
        self,
        script: tuple[Step, ...] | None = None,
        *,
        clock=time.perf_counter,
        loop: bool = True,
    ) -> None:
        self.script = script or self.DEFAULT_SCRIPT
        self.clock = clock
        self.loop = loop
        self._t0: float | None = None
        self._index = 0
        self.total_s = sum(step[0] for step in self.script)

    @property
    def description(self) -> str:
        return f"scripted ({len(self.script)} phases, {self.total_s:.1f}s)"

    @property
    def finished(self) -> bool:
        if self.loop or self._t0 is None:
            return False
        return self.clock() - self._t0 >= self.total_s

    def latest(self) -> Percept:
        now = self.clock()
        if self._t0 is None:
            self._t0 = now
        elapsed = now - self._t0
        if self.loop and self.total_s > 0:
            elapsed = elapsed % self.total_s
        acc = 0.0
        step = self.script[-1]
        for candidate in self.script:
            acc += candidate[0]
            if elapsed < acc:
                step = candidate
                break
        _, threat, loom, t_off, food, f_off, light, l_off = step
        self._index += 1
        return Percept(
            threat=threat,
            loom=loom,
            threat_offset=t_off,
            food=food,
            food_offset=f_off,
            light=light,
            light_offset=l_off,
            frame_index=self._index,
            ts=now,
        )


class VisionWorker(PerceptSource):
    """Threaded camera capture and detection."""

    def __init__(self, cfg: VisionConfig | None = None) -> None:
        self.cfg = cfg or VisionConfig()
        self._lock = threading.Lock()
        self._percept = Percept()
        #: The capture thread and the stop signal that belongs to it. Each thread
        #: gets its own event and its own VideoCapture, so a thread that is slow to
        #: notice a stop (stuck in read()) can never pick up the next camera.
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        #: Whether start() has been called without a stop(): the camera should be
        #: running, even if a switch has just left it without a thread.
        self._running = False
        self.error: str | None = None
        self._frames = 0
        self._fps = 0.0
        self._capture = None
        self._api = 0
        #: Every camera found (Windows only; empty elsewhere) and the one in use.
        self.cameras: list[CameraInfo] = []
        self.camera: CameraInfo | None = None

    @property
    def description(self) -> str:
        if self.camera is not None:
            which = self.camera.label()
        elif self.cfg.camera_name:
            which = f"named like {self.cfg.camera_name!r}"
        elif self.cfg.camera_index >= 0:
            which = str(self.cfg.camera_index)
        else:
            which = "auto"
        return (
            f"camera {which} @ {self.cfg.width}x{self.cfg.height}, person={self.cfg.person.backend}"
        )

    # -- lifecycle ---------------------------------------------------------------------

    def open(self) -> None:
        """Open the configured camera, or the best one found.

        ``camera_index = -1`` and no ``camera_name`` means auto: a built-in or USB
        webcam ahead of a virtual one such as a phone over Phone Link, falling
        through to the next camera if one will not open or deliver a frame. A
        set index or name opens that camera or fails.
        """
        cv = require_cv2()
        self.cameras = list_cameras()
        auto = self.cfg.camera_index < 0 and not self.cfg.camera_name
        if self.cameras:
            ranked = choose(self.cameras, self.cfg.camera_index, self.cfg.camera_name)
            if not auto:
                ranked = ranked[:1] if _matches(ranked[:1], self.cfg) else []
            attempts = [(c, cv.CAP_MSMF) for c in ranked]
            if auto:
                # Last resort: OpenCV's own backend order (DirectShow, if Media
                # Foundation would not open anything).
                attempts += [(CameraInfo(i, f"camera {i}"), cv.CAP_ANY) for i in range(4)]
        elif self.cfg.camera_name:
            raise RuntimeError(
                f"vision.camera_name={self.cfg.camera_name!r} needs the Windows camera "
                "list, which is not available here; set vision.camera_index instead"
            )
        else:
            indices = range(4) if auto else [max(self.cfg.camera_index, 0)]
            attempts = [(CameraInfo(i, f"camera {i}"), cv.CAP_ANY) for i in indices]
        for info, api in attempts:
            if self._try_open(info, api):
                return
        if auto:
            wanted = "any camera"
        elif self.cfg.camera_name:
            wanted = f"a camera named like {self.cfg.camera_name!r}"
        else:
            wanted = f"camera {self.cfg.camera_index}"
        found = ", ".join(c.label() for c in self.cameras) or "none listed"
        raise RuntimeError(
            f"could not open {wanted} (found: {found}). Close whatever else is using "
            "it, or run `flybrain demo` for scripted percepts."
        )

    def _try_open(self, info: CameraInfo, api: int) -> bool:
        cv = require_cv2()
        cap = cv.VideoCapture(info.index, api)
        if not cap.isOpened():
            cap.release()
            return False
        cap.set(cv.CAP_PROP_FRAME_WIDTH, self.cfg.width)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, self.cfg.height)
        cap.set(cv.CAP_PROP_FPS, self.cfg.fps)
        # A 1-frame buffer keeps latency down; some backends ignore it.
        with contextlib.suppress(Exception):  # pragma: no cover - backend dependent
            cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
        # Some cameras open but never deliver (busy elsewhere, a phone that is
        # not connected): count those as closed so auto mode moves on.
        ok, _ = cap.read()
        if not ok:
            cap.release()
            return False
        self._capture = cap
        self._api = api
        self.camera = info
        return True

    def switch_camera(self) -> str:
        """Move to the next camera that opens, in ranked order, and say what
        happened: the new camera's label, that there is no other camera (the
        current one stays on), or that the camera was lost."""
        cv = require_cv2()
        listed = list_cameras()
        cameras = choose(listed)
        if len(cameras) < 2 and self._capture is not None and self.error is None:
            return "no other camera to switch to"
        if not cameras:
            # No list (not Windows, or Media Foundation failed): try indices.
            cameras = [CameraInfo(i, f"camera {i}") for i in range(4)]
        previous, previous_api = self.camera, self._api
        current = previous.index if previous is not None else -1
        start = next((i for i, c in enumerate(cameras) if c.index == current), -1)
        self._halt()
        self.camera = None
        self.cameras = cameras if listed else []
        api = cv.CAP_MSMF if listed else cv.CAP_ANY
        for step in range(1, len(cameras) + 1):
            # With one camera this is that camera again: a reopen, which is how a
            # camera that stopped delivering comes back.
            if self._try_open(cameras[(start + step) % len(cameras)], api):
                break
        if self._capture is None and previous is not None:
            # It may have been opened another way (the DirectShow last resort).
            self._try_open(previous, previous_api)
        if self._capture is None:
            # Nothing at all: drop the last percept, or a threat seen just before
            # would keep driving the brain with no camera behind it.
            self.camera = None
            self.error = "camera lost"
            self._publish(Percept())
            return "camera lost: no camera would open (press c to try again)"
        self.error = None
        if self._running:
            self._spawn()
        assert self.camera is not None
        return self.camera.label()

    def start(self) -> None:
        if self._capture is None:
            self.open()
        self._running = True
        self._spawn()

    def _spawn(self) -> None:
        stop = threading.Event()
        thread = threading.Thread(
            target=self._loop, args=(self._capture, stop), name="flybrain-vision", daemon=True
        )
        self._stop, self._thread = stop, thread
        thread.start()

    def _halt(self) -> None:
        """Stop the capture thread and let go of its camera.

        The thread releases its own camera as it exits, so a camera is never
        released under a running read. A thread stuck in read() (a phone that
        went to sleep) is not waited for past 2 s; it lets go when read() returns.
        """
        self._stop.set()
        thread, cap = self._thread, self._capture
        self._thread, self._capture = None, None
        if thread is not None:
            thread.join(timeout=2.0)
        elif cap is not None:
            cap.release()  # opened but never started

    def stop(self) -> None:
        self._running = False
        self._halt()

    def __enter__(self) -> VisionWorker:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- work ---------------------------------------------------------------------------

    def latest(self) -> Percept:
        with self._lock:
            return self._percept

    def _publish(self, percept: Percept) -> None:
        with self._lock:
            self._percept = percept

    def _loop(self, cap, stop: threading.Event) -> None:
        try:
            self._capture_frames(cap, stop)
        except Exception as exc:
            # A dead vision thread must not leave its last percept driving the
            # brain: drop it, and say why on the HUD.
            traceback.print_exc()
            self.error = f"vision stopped: {exc}"
            self._publish(Percept())
        finally:
            cap.release()

    def _capture_frames(self, cap, stop: threading.Event) -> None:
        cv = require_cv2()
        person = PersonDetector(self.cfg.person)
        food = FoodDetector(self.cfg.food)
        light = LightDetector(self.cfg.light)
        last = Percept()
        t_fps = time.perf_counter()
        frames_at_mark = 0
        failing_since: float | None = None

        while not stop.is_set():
            ok, frame = cap.read()
            if stop.is_set():
                break  # a late frame from a camera being switched away from
            if not ok:
                now = time.perf_counter()
                failing_since = failing_since if failing_since is not None else now
                if now - failing_since >= STALL_S and self.error is None:
                    # The camera has stopped delivering (unplugged, the phone
                    # dropped, another app took it). Drop the last percept, or a
                    # food or threat seen just before would keep driving the brain.
                    self.error = "camera stopped delivering (press c to reopen)"
                    last = Percept()
                    self._publish(last)
                time.sleep(0.05)
                continue
            if failing_since is not None:
                failing_since = None
                self.error = None
            if self.cfg.flip_horizontal:
                frame = cv.flip(frame, 1)
            if self.cfg.process_width and frame.shape[1] > self.cfg.process_width:
                scale = self.cfg.process_width / frame.shape[1]
                frame = cv.resize(
                    frame,
                    (self.cfg.process_width, max(1, round(frame.shape[0] * scale))),
                    interpolation=cv.INTER_AREA,
                )

            now = time.perf_counter()
            self._frames += 1
            if now - t_fps >= 0.5:
                self._fps = (self._frames - frames_at_mark) / (now - t_fps)
                frames_at_mark = self._frames
                t_fps = now

            person_det, loom = person.detect(frame, now)
            food_det = food.detect(frame)
            light_det = light.detect(frame)
            percept = _assemble(
                frame,
                person_det,
                food_det,
                light_det,
                loom,
                self._frames,
                now,
                self._fps,
                self.cfg.person.presence_weight,
            )
            smooth = percept.smoothed(last, self.cfg.smoothing, self.cfg.rise_smoothing)
            self._publish(smooth)
            # Smoothing compounds on its own output, so the next frame blends
            # against what was published, not against the raw detection.
            last = smooth


def _assemble(
    frame: np.ndarray,
    person_det: Detection | None,
    food_det: Detection | None,
    light_det: Detection | None,
    loom: float,
    frame_index: int,
    ts: float,
    fps: float,
    presence_weight: float = 0.3,
) -> Percept:
    threat = 0.0
    threat_offset = 0.0
    person_box = None
    if person_det is not None:
        # Presence alone is a weak threat; a looming image is a strong one.
        w = float(np.clip(presence_weight, 0.0, 1.0))
        threat = float(np.clip(w * person_det.score + (1.0 - w) * loom, 0.0, 1.0))
        threat_offset = person_det.offset
        person_box = (person_det.x, person_det.y, person_det.w, person_det.h)

    food = 0.0
    food_offset = 0.0
    food_box = None
    if food_det is not None:
        food = food_det.score
        food_offset = food_det.offset
        food_box = (food_det.x, food_det.y, food_det.w, food_det.h)

    light = 0.0
    light_offset = 0.0
    light_box = None
    if light_det is not None:
        light = light_det.score
        light_offset = light_det.offset
        light_box = (light_det.x, light_det.y, light_det.w, light_det.h)

    return Percept(
        threat=threat,
        loom=loom,
        threat_offset=threat_offset,
        food=food,
        food_offset=food_offset,
        light=light,
        light_offset=light_offset,
        frame_index=frame_index,
        ts=ts,
        camera_fps=fps,
        person_box=person_box,
        food_box=food_box,
        light_box=light_box,
        frame=frame,
    )


def _matches(cameras: list[CameraInfo], cfg: VisionConfig) -> bool:
    """Whether the first ranked camera is the one a set index or name asked for."""
    if not cameras:
        return False
    if cfg.camera_name:
        return cfg.camera_name.lower() in cameras[0].name.lower()
    return cameras[0].index == cfg.camera_index
