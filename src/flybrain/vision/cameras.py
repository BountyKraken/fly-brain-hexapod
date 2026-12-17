"""Find the cameras on this machine and pick the one to watch.

OpenCV opens cameras by number and cannot say what each number is. On Windows a
laptop with Phone Link can list the phone as camera 0, ahead of the laptop's own
webcam or a USB one, and the app would quietly show the phone. So on Windows the
cameras are listed through Media Foundation, the same list and order OpenCV's
MSMF backend opens by index, with each device's name and kind, and a real camera
(built in or USB) is preferred over a virtual one (Phone Link, OBS, DroidCam...).

Elsewhere there is no name list; cameras are found by trying indices.
"""

from __future__ import annotations

import ctypes
import re
import sys
from dataclasses import dataclass

#: Name fragments of cameras that are not a camera on this machine: a phone
#: streamed over the network, or software that re-publishes another source.
VIRTUAL_NAMES = re.compile(
    r"virtual|phone|link to windows|\bobs\b|\bndi\b|droidcam|iriun|\bcamo\b|epoccam|ivcam|"
    r"snap camera|manycam|xsplit|mmhmm|nvidia broadcast|avatarify|splitcam|e2esoft",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CameraInfo:
    """One capture device, as OpenCV's MSMF backend numbers it."""

    index: int
    name: str
    #: Windows device path: ``\\\\?\\usb#vid_...`` for USB and most built-in
    #: webcams, ``\\\\?\\swd#vcamdevapi...`` for Windows virtual cameras.
    link: str = ""

    @property
    def virtual(self) -> bool:
        link = self.link.lower()
        if link.startswith("\\\\?\\usb#"):
            return False  # a device on a USB port is a real camera, whatever its name
        return (
            "vcamdevapi" in link
            or link.startswith(("\\\\?\\swd#", "\\\\?\\root#"))
            or bool(VIRTUAL_NAMES.search(self.name))
        )

    @property
    def kind(self) -> str:
        if self.virtual:
            return "virtual"
        return "usb" if "usb#" in self.link.lower() else "built-in"

    def label(self) -> str:
        return f"{self.index}: {self.name} ({self.kind})"


def rank(cameras: list[CameraInfo]) -> list[CameraInfo]:
    """Real cameras first (USB and built-in, in Windows' order), virtual last."""
    return sorted(cameras, key=lambda c: (c.virtual, c.index))


def choose(cameras: list[CameraInfo], index: int = -1, name: str = "") -> list[CameraInfo]:
    """Cameras to try, best first.

    ``name`` (a case-insensitive fragment) or ``index`` >= 0 puts that camera
    first; the rest follow in :func:`rank` order as fallbacks.
    """
    order = rank(cameras)
    wanted: list[CameraInfo] = []
    if name:
        wanted = [c for c in order if str(name).lower() in c.name.lower()]
    elif index >= 0:
        wanted = [c for c in order if c.index == index]
    return wanted + [c for c in order if c not in wanted]


def list_cameras() -> list[CameraInfo]:
    """Capture devices in OpenCV MSMF index order. Empty off Windows or on error."""
    if sys.platform != "win32":
        return []
    try:
        return _media_foundation_cameras()
    except Exception:  # pragma: no cover - depends on the machine
        return []


# -- Media Foundation through ctypes ---------------------------------------------------------
# MFEnumDeviceSources with the video-capture source type is exactly what OpenCV's
# MSMF backend calls to turn an index into a device, so the indices line up.


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def parse(cls, text: str) -> _GUID:
        h = text.strip("{}").replace("-", "")
        g = cls()
        g.Data1 = int(h[0:8], 16)
        g.Data2 = int(h[8:12], 16)
        g.Data3 = int(h[12:16], 16)
        for i in range(8):
            g.Data4[i] = int(h[16 + 2 * i : 18 + 2 * i], 16)
        return g


_SOURCE_TYPE = _GUID.parse("c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3")
_SOURCE_TYPE_VIDCAP = _GUID.parse("8ac3587a-4ae7-42d8-99e0-0a6013eef90f")
_FRIENDLY_NAME = _GUID.parse("60d0e559-52f8-4fa2-bbce-acdb34a8ec01")
_SYMBOLIC_LINK = _GUID.parse("58f0aad8-22bf-4f8a-bb3d-d2c4978c6e2f")

# Vtable slots: IUnknown (0-2), then IMFAttributes in declaration order.
_RELEASE = 2
_GET_ALLOCATED_STRING = 13
_SET_GUID = 24

_MF_VERSION = 0x00020070  # MF_SDK_VERSION 0x0002 << 16 | MF_API_VERSION 0x0070
_MFSTARTUP_LITE = 0x1


def _method(obj: ctypes.c_void_p, slot: int, restype, *argtypes):
    # ctypes.WINFUNCTYPE / ctypes.windll only exist on Windows, and everything in
    # this block only runs there; mypy checking on Linux cannot see that.
    vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    proto = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)  # type: ignore[attr-defined]
    return proto(vtable[slot])


def _string(activate: ctypes.c_void_p, key: _GUID) -> str:
    out = ctypes.c_wchar_p()
    length = ctypes.c_uint32()
    get = _method(
        activate,
        _GET_ALLOCATED_STRING,
        ctypes.c_long,
        ctypes.POINTER(_GUID),
        ctypes.POINTER(ctypes.c_wchar_p),
        ctypes.POINTER(ctypes.c_uint32),
    )
    if get(activate, ctypes.byref(key), ctypes.byref(out), ctypes.byref(length)) != 0:
        return ""
    text = out.value or ""
    ctypes.windll.ole32.CoTaskMemFree(out)  # type: ignore[attr-defined]
    return text


def _media_foundation_cameras() -> list[CameraInfo]:  # pragma: no cover - Windows only
    ole32 = ctypes.windll.ole32  # type: ignore[attr-defined]
    mfplat = ctypes.windll.mfplat  # type: ignore[attr-defined]
    mf = ctypes.windll.mf  # type: ignore[attr-defined]

    initialised = ole32.CoInitializeEx(None, 0x2) in (0, 1)  # S_OK, S_FALSE; MTA busy is fine
    if mfplat.MFStartup(_MF_VERSION, _MFSTARTUP_LITE) != 0:
        if initialised:
            ole32.CoUninitialize()
        return []
    cameras: list[CameraInfo] = []
    attrs = ctypes.c_void_p()
    devices = ctypes.POINTER(ctypes.c_void_p)()
    count = ctypes.c_uint32()
    try:
        if mfplat.MFCreateAttributes(ctypes.byref(attrs), 1) != 0:
            return []
        set_guid = _method(
            attrs, _SET_GUID, ctypes.c_long, ctypes.POINTER(_GUID), ctypes.POINTER(_GUID)
        )
        set_guid(attrs, ctypes.byref(_SOURCE_TYPE), ctypes.byref(_SOURCE_TYPE_VIDCAP))
        if mf.MFEnumDeviceSources(attrs, ctypes.byref(devices), ctypes.byref(count)) != 0:
            return []
        for i in range(count.value):
            dev = ctypes.c_void_p(devices[i])
            name = _string(dev, _FRIENDLY_NAME) or f"camera {i}"
            link = _string(dev, _SYMBOLIC_LINK)
            cameras.append(CameraInfo(index=i, name=name, link=link))
            _method(dev, _RELEASE, ctypes.c_ulong)(dev)
        return cameras
    finally:
        if devices:
            ole32.CoTaskMemFree(devices)
        if attrs:
            _method(attrs, _RELEASE, ctypes.c_ulong)(attrs)
        mfplat.MFShutdown()
        if initialised:
            ole32.CoUninitialize()


if __name__ == "__main__":  # pragma: no cover - manual check
    for cam in rank(list_cameras()):
        print(cam.label(), "|", cam.link)
