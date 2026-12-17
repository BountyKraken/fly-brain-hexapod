"""Camera choice: real webcams ahead of virtual ones (a phone over Phone Link)."""

from __future__ import annotations

import pytest

from flybrain.vision.cameras import CameraInfo, choose, list_cameras, rank
from flybrain.vision.pipeline import Percept

PHONE = CameraInfo(
    0,
    "[SERVER] (Windows Virtual Camera)",
    r"\\?\swd#vcamdevapi#8a17c2955f92b20a642e0990f25ddbb043e80920#{e5323777}\{fcebba03}",
)
OBS = CameraInfo(1, "OBS Virtual Camera", r"\\?\root#image#0000#{65e8773d}\global")
BUILT_IN = CameraInfo(
    2, "Integrated Camera", r"\\?\usb#vid_04f2&pid_b6dd&mi_00#6&1a2b#{e53}\global"
)
USB = CameraInfo(3, "Logitech BRIO", r"\\?\usb#vid_046d&pid_085e&mi_00#7&3c4d#{e5323777}\global")
MIPI = CameraInfo(4, "Surface Camera Front", r"\\?\display#int3470#4&1835d135&0&uid13424#{e53}")
NAMED_ONLY = CameraInfo(5, "DroidCam Source 3", "")


def test_virtual_cameras_are_recognised():
    assert PHONE.virtual and PHONE.kind == "virtual"
    assert OBS.virtual
    assert NAMED_ONLY.virtual  # by name when there is no device path
    assert not BUILT_IN.virtual and BUILT_IN.kind == "usb"
    assert not MIPI.virtual and MIPI.kind == "built-in"


def test_rank_puts_real_cameras_first_in_windows_order():
    order = rank([PHONE, OBS, BUILT_IN, USB, MIPI])
    assert [c.index for c in order] == [2, 3, 4, 0, 1]


def test_phone_is_used_when_it_is_the_only_camera():
    assert choose([PHONE]) == [PHONE]


def test_auto_prefers_the_laptop_camera_over_the_phone():
    assert choose([PHONE, BUILT_IN])[0] is BUILT_IN


def test_index_or_name_puts_that_camera_first():
    assert choose([PHONE, BUILT_IN, USB], index=0)[0] is PHONE
    assert choose([PHONE, BUILT_IN, USB], name="brio")[0] is USB
    # a name beats an index
    assert choose([PHONE, BUILT_IN, USB], index=0, name="integrated")[0] is BUILT_IN
    # unknown wishes leave the ranked order as the fallback list
    assert choose([PHONE, BUILT_IN], index=7) == [BUILT_IN, PHONE]


def test_label_names_the_kind():
    assert USB.label() == "3: Logitech BRIO (usb)"


def test_listing_never_raises():
    cameras = list_cameras()  # empty off Windows; whatever is plugged in on it
    assert all(isinstance(c, CameraInfo) for c in cameras)
    assert [c.index for c in cameras] == list(range(len(cameras)))


def test_a_usb_camera_is_real_whatever_its_name():
    obsbot = CameraInfo(1, "OBSBOT Tiny 2 StreamCamera", r"\\?\usb#vid_3564&pid_fef8#{e53}\global")
    assert not obsbot.virtual
    assert choose([PHONE, obsbot])[0] is obsbot
    # ...but OBS's own virtual camera is still virtual
    assert OBS.virtual


def test_a_numeric_camera_name_stays_text():
    from flybrain.config import load_config

    cfg = load_config(None, ["vision.camera_name=920"])
    assert cfg.vision.camera_name == "920"
    c920 = CameraInfo(3, "HD Pro Webcam C920", r"\\?\usb#vid_046d&pid_082d#{e53}\global")
    assert choose([BUILT_IN, c920], name=cfg.vision.camera_name)[0] is c920


# -- switching cameras, with a fake OpenCV --------------------------------------------------


class _FakeCapture:
    """A camera that opens if its index is in ``working``; read() can block."""

    working: set[int] = set()
    block_s = 0.0
    #: Every read fails (the camera stopped delivering) while this is set.
    failing = False
    alive: list[_FakeCapture] = []

    def __init__(self, index, api=0):
        self.index = index
        self.opened = index in self.working
        self.released = False
        _FakeCapture.alive.append(self)

    def isOpened(self):
        return self.opened

    def set(self, *_):
        return True

    def read(self):
        import time

        import numpy as np

        assert not self.released, "read on a released camera"
        if self.block_s:
            time.sleep(self.block_s)
        if self.failing:
            time.sleep(0.01)
            return False, None
        return self.opened, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def fake_cameras(monkeypatch):
    import types

    import flybrain.vision.pipeline as pipeline

    fake_cv2 = types.SimpleNamespace(
        VideoCapture=_FakeCapture,
        CAP_MSMF=1400,
        CAP_ANY=0,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_FPS=5,
        CAP_PROP_BUFFERSIZE=38,
        flip=lambda frame, _: frame,
        resize=lambda frame, size, interpolation=None: frame,
        INTER_AREA=3,
    )
    cameras = [PHONE, BUILT_IN, USB]
    monkeypatch.setattr(pipeline, "require_cv2", lambda: fake_cv2)
    monkeypatch.setattr(pipeline, "list_cameras", lambda: list(cameras))
    monkeypatch.setattr(pipeline, "PersonDetector", lambda cfg: _NoDetector())
    monkeypatch.setattr(pipeline, "FoodDetector", lambda cfg: _NoDetector())
    _FakeCapture.working = {0, 2, 3}
    _FakeCapture.block_s = 0.0
    _FakeCapture.failing = False
    _FakeCapture.alive = []
    return pipeline


class _NoDetector:
    def detect(self, frame, now=None):
        return (None, 0.0) if now is not None else None


def _vision_threads():
    import threading

    return [t for t in threading.enumerate() if t.name == "flybrain-vision" and t.is_alive()]


def test_auto_opens_the_laptop_camera_and_c_moves_on(fake_cameras):
    from flybrain.config import VisionConfig

    worker = fake_cameras.VisionWorker(VisionConfig())
    worker.start()
    try:
        assert worker.camera is BUILT_IN
        assert worker.switch_camera() == USB.label()
        assert worker.switch_camera() == PHONE.label()
        assert len(_vision_threads()) == 1
    finally:
        worker.stop()
    assert all(cap.released for cap in _FakeCapture.alive)


def test_a_lost_camera_clears_the_percept_and_c_brings_it_back(fake_cameras):
    import time

    from flybrain.config import VisionConfig

    worker = fake_cameras.VisionWorker(VisionConfig())
    worker.start()
    try:
        worker._publish(Percept(threat=1.0))
        _FakeCapture.working = set()  # every camera unplugged
        assert worker.switch_camera().startswith("camera lost")
        assert worker.latest().threat == 0.0
        assert _vision_threads() == []
        _FakeCapture.working = {2}
        assert worker.switch_camera() == BUILT_IN.label()
        frames = worker._frames
        time.sleep(0.2)
        assert worker._frames > frames  # capture is running again
        assert len(_vision_threads()) == 1
    finally:
        worker.stop()


def test_a_stuck_read_does_not_leave_two_readers(fake_cameras):
    import time

    from flybrain.config import VisionConfig

    worker = fake_cameras.VisionWorker(VisionConfig())
    worker.start()
    try:
        time.sleep(0.05)
        _FakeCapture.block_s = 3.0  # the camera stops delivering mid-read
        time.sleep(0.1)
        old = worker._capture
        label = worker.switch_camera()
        _FakeCapture.block_s = 0.0
        assert label == USB.label()
        time.sleep(3.5)  # the stuck read returns and its thread exits
        assert old.released
        assert len(_vision_threads()) == 1
    finally:
        worker.stop()


def test_a_camera_that_stops_delivering_drops_its_percept_and_c_reopens_it(
    fake_cameras, monkeypatch
):
    """The only camera (a phone over Phone Link) stops sending frames: the last
    percept must not keep driving the brain, and c must reopen that camera even
    though there is no other one to switch to."""
    import time

    from flybrain.config import VisionConfig

    monkeypatch.setattr(fake_cameras, "list_cameras", lambda: [PHONE])
    worker = fake_cameras.VisionWorker(VisionConfig())
    worker.start()
    try:
        assert worker.camera is PHONE
        assert worker.switch_camera() == "no other camera to switch to"  # healthy
        _FakeCapture.failing = True
        time.sleep(0.1)
        worker._publish(Percept(food=1.0, food_offset=0.5))  # the last thing seen
        time.sleep(fake_cameras.STALL_S + 0.3)
        assert worker.latest().food == 0.0
        assert "stopped" in (worker.error or "")
        _FakeCapture.failing = False
        assert worker.switch_camera() == PHONE.label()
        frames = worker._frames
        time.sleep(0.2)
        assert worker._frames > frames
        assert worker.error is None
        assert len(_vision_threads()) == 1
    finally:
        worker.stop()
