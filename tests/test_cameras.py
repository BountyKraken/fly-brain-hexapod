"""Camera choice: real webcams ahead of virtual ones (a phone over Phone Link)."""

from __future__ import annotations

from flybrain.vision.cameras import CameraInfo, choose, list_cameras, rank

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
