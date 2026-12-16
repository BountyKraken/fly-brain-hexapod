"""Render tools/launcher/flybrain.ico from the brain view itself.

Drives the real connectome with a threat on one side and food on the other for a
moment, renders the anatomical view with no HUD or camera inset, crops it to the
brain and writes a multi-size .ico (PNG entries, which Windows has read since
Vista). Needs the built cache; the icon is committed, so nobody else has to.

    .venv\\Scripts\\python tools\\launcher\\make_icon.py
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import cv2
import numpy as np

from flybrain.config import load_config
from flybrain.runtime.loop import BrainRuntime
from flybrain.vision.pipeline import Percept

SIZES = (256, 64, 48, 32, 24, 16)
OUT = Path(__file__).with_name("flybrain.ico")


class _Fixed:
    description = "fixed"

    def __init__(self, percept: Percept) -> None:
        self.percept = percept

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def latest(self) -> Percept:
        return self.percept


def render_brain() -> tuple[np.ndarray, np.ndarray]:
    """The rendered frame and the (x, y) pixel of every drawn neuron."""
    cfg = load_config("configs/default.toml", ["robot.link=null", "runtime.stats_every=0"])
    cfg.vision.enabled = False
    cfg.viz.show_camera = False
    if cfg.connectome.source == "synthetic" or not Path(cfg.connectome.cache).exists():
        sys.exit("needs the real connectome cache; run flybrain build first")
    scene = Percept(threat=1.0, loom=1.0, threat_offset=-0.7, food=1.0, food_offset=0.7)
    with BrainRuntime(cfg, vision=_Fixed(scene), enable_viz=True, log=lambda *_: None) as rt:
        for _ in range(12):
            rt.step(dt=1 / 30)
        assert rt.view is not None
        rates = rt.net.snapshot_rates(rt.last_report.brain_ms)
        frame = rt.view.render(rates, percept=None, command=None, hud=None)
        return frame, np.asarray(rt.view.pixel_xy)


def square_crop(img: np.ndarray, xy: np.ndarray, pad: float = 0.03) -> np.ndarray:
    """Cut out the box the neurons sit in (leaving the label panel behind) and
    centre it on a square of backdrop."""
    x0, x1 = np.percentile(xy[:, 0], [0.5, 99.5]).astype(int)
    y0, y1 = np.percentile(xy[:, 1], [0.5, 99.5]).astype(int)
    brain = img[y0 : y1 + 1, x0 : x1 + 1]
    side = int(max(brain.shape[:2]) * (1 + 2 * pad))
    fill = np.median(img[-4:, :].reshape(-1, 3), axis=0).astype(np.uint8)
    canvas = np.empty((side, side, 3), np.uint8)
    canvas[:] = fill
    oy, ox = (side - brain.shape[0]) // 2, (side - brain.shape[1]) // 2
    canvas[oy : oy + brain.shape[0], ox : ox + brain.shape[1]] = brain
    return canvas


def rounded_alpha(size: int, radius: float = 0.18) -> np.ndarray:
    """An app-icon rounded square, antialiased by supersampling."""
    s = size * 4
    mask = np.zeros((s, s), np.uint8)
    r = int(s * radius)
    cv2.rectangle(mask, (r, 0), (s - r, s), 255, -1)
    cv2.rectangle(mask, (0, r), (s, s - r), 255, -1)
    for cx, cy in ((r, r), (s - r - 1, r), (r, s - r - 1), (s - r - 1, s - r - 1)):
        cv2.circle(mask, (cx, cy), r, 255, -1)
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)


def write_ico(square: np.ndarray, path: Path) -> None:
    images = []
    for size in SIZES:
        bgr = cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)
        bgra = np.dstack([bgr, rounded_alpha(size)])
        ok, png = cv2.imencode(".png", bgra)
        assert ok
        images.append((size, png.tobytes()))
    header = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries, blobs = b"", b""
    for size, data in images:
        dim = 0 if size >= 256 else size
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
        blobs += data
    path.write_bytes(header + entries + blobs)


def main() -> None:
    frame, xy = render_brain()
    square = square_crop(frame, xy)
    # Lift the dim dots above the backdrop (gamma 0.6) so the brain survives being
    # shrunk to 16-48 px, and keep the backdrop itself near black.
    bg = square[0, 0].astype(np.float32)
    lit = np.clip((square.astype(np.float32) - bg) / (255.0 - bg), 0.0, 1.0) ** 0.6
    square = (14.0 + lit * 241.0).astype(np.uint8)
    write_ico(square, OUT)
    cv2.imwrite(str(OUT.with_suffix(".preview.png")), cv2.resize(square, (256, 256)))
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
