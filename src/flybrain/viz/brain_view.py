"""Live view of the brain.

Design rules, deliberate and not to be "improved":

* **The camera does not rotate.** A spinning brain looks impressive and tells
  you nothing; a fixed projection lets you see the same populations light up in
  the same place every frame, which is the whole point.
* **Dots stay small.** One pixel for an ordinary neuron, three for a population
  the config actually wires up. Big soft blobs turn 139k neurons into mush.
* **Grey is rest, red is threat and escape, green is food and foraging.**

Rendering is a scatter accumulation, not 139k ``cv2.circle`` calls: positions
are projected to pixel indices once at startup, and each frame is three
``np.bincount`` passes over the visible neurons (about a millisecond for 60k).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import VizConfig
from ..connectome.schema import Connectome
from ..control.decoder import Behaviour, MotorCommand
from ..vision.pipeline import Percept

try:  # pragma: no cover - import guard
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

__all__ = ["HUD_WIDTH", "BrainView", "Palette"]


@dataclass(frozen=True)
class Palette:
    """BGR colours, because that is what OpenCV wants."""

    background: tuple[int, int, int] = (18, 18, 20)
    rest: tuple[int, int, int] = (150, 150, 150)
    threat: tuple[int, int, int] = (70, 70, 255)
    food: tuple[int, int, int] = (110, 235, 120)
    text: tuple[int, int, int] = (215, 215, 215)
    dim_text: tuple[int, int, int] = (120, 120, 125)
    panel: tuple[int, int, int] = (32, 32, 36)


_AXES = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}

#: Width reserved on the left for the HUD panel; the projection avoids it.
HUD_WIDTH = 300


class BrainView:
    """Renders brain activity into a BGR frame."""

    def __init__(
        self,
        conn: Connectome,
        cfg: VizConfig | None = None,
        *,
        threat_indices: np.ndarray | None = None,
        food_indices: np.ndarray | None = None,
        highlight_indices: np.ndarray | None = None,
        palette: Palette | None = None,
        seed: int = 0,
    ) -> None:
        self.cfg = cfg or VizConfig()
        self.palette = palette or Palette()
        self.n = conn.n_neurons
        h, w = self.cfg.height, self.cfg.width

        # -- choose which neurons to draw -------------------------------------------
        rng = np.random.default_rng(seed)
        if self.cfg.max_points and self.n > self.cfg.max_points:
            keep = rng.choice(self.n, size=self.cfg.max_points, replace=False)
            keep.sort()
        else:
            keep = np.arange(self.n)
        # Always draw the populations the config cares about, even if the
        # subsample missed them.
        forced = [a for a in (threat_indices, food_indices, highlight_indices) if a is not None]
        if forced:
            keep = np.union1d(keep, np.concatenate(forced).astype(np.int64))
        self.visible = keep.astype(np.int64)

        # -- project once: fixed orthographic camera ---------------------------------
        ax, ay = _AXES.get(self.cfg.projection, _AXES["xz"])
        pts = conn.positions[self.visible][:, [ax, ay]].astype(np.float32)
        self.pixel_index, self.pixel_xy = self._project(pts, w, h)

        # -- per-neuron colour --------------------------------------------------------
        colours = np.tile(np.array(self.palette.rest, dtype=np.float32), (self.visible.size, 1))
        local = {int(g): i for i, g in enumerate(self.visible.tolist())}
        self._threat_rows = self._rows(threat_indices, local)
        self._food_rows = self._rows(food_indices, local)
        colours[self._threat_rows] = np.array(self.palette.threat, dtype=np.float32)
        colours[self._food_rows] = np.array(self.palette.food, dtype=np.float32)
        self.colours = colours / 255.0

        highlight_rows = self._rows(highlight_indices, local)
        self.is_highlight = np.zeros(self.visible.size, dtype=bool)
        self.is_highlight[self._threat_rows] = True
        self.is_highlight[self._food_rows] = True
        self.is_highlight[highlight_rows] = True

        self._weight = np.zeros(h * w, dtype=np.float32)
        self._colour = np.zeros((h * w, 3), dtype=np.float32)
        self._previous = np.zeros((h, w, 3), dtype=np.uint8)
        self._canvas = np.zeros((h, w, 3), dtype=np.uint8)
        self._offsets = self._dot_offsets(w)

    # -- setup helpers ---------------------------------------------------------------

    @staticmethod
    def _rows(indices: np.ndarray | None, local: dict[int, int]) -> np.ndarray:
        if indices is None or len(indices) == 0:
            return np.zeros(0, dtype=np.int64)
        rows = [local[int(i)] for i in np.asarray(indices).tolist() if int(i) in local]
        return np.asarray(rows, dtype=np.int64)

    def _project(self, pts: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        margin = 24
        if pts.size == 0:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 2), dtype=np.int32)
        lo = np.percentile(pts, 0.5, axis=0)
        hi = np.percentile(pts, 99.5, axis=0)
        span = np.maximum(hi - lo, 1e-3)
        # Nudge the brain clear of the HUD panel without giving up a third of the
        # canvas to it: the panel is translucent, so a little overlap is fine.
        shift = min(HUD_WIDTH * 0.5, w * 0.25)
        usable_w = max(w - 2 * margin - shift, 64)
        # One scale for both axes so the brain is not stretched.
        scale = min(usable_w / span[0], (h - 2 * margin) / span[1])
        centred = (pts - (lo + hi) / 2.0) * scale
        xs = np.clip(centred[:, 0] + margin + shift + usable_w / 2.0, 1, w - 2).astype(np.int32)
        ys = centred[:, 1] + h / 2.0
        if self.cfg.flip_vertical:
            ys = h - ys
        ys = np.clip(ys, 1, h - 2).astype(np.int32)
        return (ys.astype(np.int64) * w + xs.astype(np.int64)), np.stack([xs, ys], axis=1)

    def _dot_offsets(self, w: int) -> np.ndarray:
        """Pixel offsets that thicken a highlighted dot."""
        size = max(1, int(self.cfg.highlight_dot_size))
        r = size // 2
        offs = [dy * w + dx for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
        return np.asarray(offs, dtype=np.int64)

    # -- rendering ----------------------------------------------------------------------

    def render(
        self,
        rates_hz: np.ndarray,
        *,
        percept: Percept | None = None,
        command: MotorCommand | None = None,
        hud: dict[str, str] | None = None,
    ) -> np.ndarray:
        """Render one frame. ``rates_hz`` is the per-neuron rate for all neurons."""
        cfg = self.cfg
        h, w = cfg.height, cfg.width

        values = np.asarray(rates_hz, dtype=np.float32)[self.visible]
        bright = np.clip(values / max(cfg.full_rate_hz, 1e-6), 0.0, 1.0)
        # Square root compresses the top end so a 200 Hz neuron does not wash out
        # everything around it.
        bright = np.sqrt(bright, out=bright)
        # Resting neurons stay faintly visible: the shape of the brain is the map.
        weight = np.maximum(bright, 0.05)

        self._weight.fill(0.0)
        self._colour.fill(0.0)
        self._splat(self.pixel_index, weight, self.colours, np.zeros(1, dtype=np.int64))
        if self.is_highlight.any():
            rows = np.flatnonzero(self.is_highlight)
            self._splat(
                self.pixel_index[rows], weight[rows] * 1.25, self.colours[rows], self._offsets
            )

        # Hue is the weighted mean of the neurons on a pixel and brightness is
        # their total, so a hot cluster gets brighter without turning white.
        hue = self._colour / np.maximum(self._weight, 1e-6)[:, None]
        level = np.minimum(self._weight, 1.0)[:, None]
        frame = np.clip(hue * level * 255.0, 0, 255).astype(np.uint8).reshape(h, w, 3)

        decayed = (self._previous * float(np.clip(cfg.trail, 0.0, 0.98))).astype(np.uint8)
        np.maximum(frame, decayed, out=frame)
        np.maximum(frame, np.array(self.palette.background, dtype=np.uint8), out=frame)
        self._previous = frame.copy()
        self._canvas = frame
        if cv2 is not None:
            self._draw_hud(frame, percept, command, hud or {})
        return frame

    def _splat(
        self,
        pixels: np.ndarray,
        weight: np.ndarray,
        colours: np.ndarray,
        offsets: np.ndarray,
    ) -> None:
        total = self._weight.shape[0]
        for off in offsets.tolist():
            idx = np.clip(pixels + off, 0, total - 1)
            self._weight += np.bincount(idx, weights=weight, minlength=total)
            for c in range(3):
                self._colour[:, c] += np.bincount(
                    idx, weights=weight * colours[:, c], minlength=total
                )

    # -- HUD -------------------------------------------------------------------------------

    def _draw_hud(
        self,
        frame: np.ndarray,
        percept: Percept | None,
        command: MotorCommand | None,
        extra: dict[str, str],
    ) -> None:
        assert cv2 is not None
        p = self.palette
        font = cv2.FONT_HERSHEY_SIMPLEX
        rows = 7 + len(extra) + (len(command.levels) if command else 0)
        self._panel(frame, 0, 0, HUD_WIDTH, min(36 + rows * 17, frame.shape[0]))
        y = 26

        mode = command.behaviour if command else Behaviour.IDLE
        mode_colour = {
            Behaviour.ESCAPE: p.threat,
            Behaviour.FORAGE: p.food,
            Behaviour.IDLE: p.text,
        }[mode]
        cv2.putText(frame, f"{mode.value}", (16, y), font, 0.8, mode_colour, 2, cv2.LINE_AA)
        y += 26

        if command is not None:
            cv2.putText(
                frame,
                f"fwd {command.forward:+.2f}   turn {command.turn:+.2f}",
                (16, y),
                font,
                0.5,
                p.text,
                1,
                cv2.LINE_AA,
            )
            y += 20
            for name, level in sorted(command.levels.items()):
                rate = command.rates_hz.get(name, 0.0)
                colour = p.threat if "escape" in name else p.food
                self._bar(frame, 16, y, 150, 8, level, colour)
                cv2.putText(
                    frame,
                    f"{name} {rate:.0f} Hz",
                    (174, y + 8),
                    font,
                    0.42,
                    p.dim_text,
                    1,
                    cv2.LINE_AA,
                )
                y += 16

        if percept is not None:
            y += 6
            for label, value, colour in (
                ("threat", percept.threat, p.threat),
                ("loom", percept.loom, p.threat),
                ("food", percept.food, p.food),
            ):
                self._bar(frame, 16, y, 150, 8, value, colour)
                cv2.putText(frame, label, (174, y + 8), font, 0.42, p.dim_text, 1, cv2.LINE_AA)
                y += 16

        y += 4
        for key, text in extra.items():
            cv2.putText(frame, f"{key}: {text}", (16, y), font, 0.42, p.dim_text, 1, cv2.LINE_AA)
            y += 15

        if self.cfg.show_camera and percept is not None and percept.frame is not None:
            self._inset(frame, percept)

    @staticmethod
    def _panel(frame, x: int, y: int, w: int, h: int, alpha: float = 0.72) -> None:
        """Darken a region so the HUD stays readable over a bright brain."""
        assert cv2 is not None
        x1 = min(x + w, frame.shape[1])
        y1 = min(y + h, frame.shape[0])
        region = frame[y:y1, x:x1]
        region[:] = (region.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)

    @staticmethod
    def _bar(frame, x: int, y: int, w: int, h: int, value: float, colour) -> None:
        assert cv2 is not None
        cv2.rectangle(frame, (x, y), (x + w, y + h), (48, 48, 52), -1)
        filled = round(w * float(np.clip(value, 0.0, 1.0)))
        if filled > 0:
            cv2.rectangle(frame, (x, y), (x + filled, y + h), colour, -1)

    def _inset(self, frame: np.ndarray, percept: Percept) -> None:
        assert cv2 is not None
        cam = percept.frame
        if cam is None or cam.size == 0:
            return
        iw = min(self.cfg.camera_inset_width, frame.shape[1] - 20)
        scale = iw / cam.shape[1]
        ih = max(1, round(cam.shape[0] * scale))
        small = cv2.resize(cam, (iw, ih), interpolation=cv2.INTER_AREA)
        for box, colour in (
            (percept.person_box, self.palette.threat),
            (percept.food_box, self.palette.food),
        ):
            if box is None:
                continue
            bx, by, bw, bh = box
            cv2.rectangle(
                small,
                (int(bx * iw), int(by * ih)),
                (int((bx + bw) * iw), int((by + bh) * ih)),
                colour,
                2,
            )
        x0 = frame.shape[1] - iw - 10
        y0 = frame.shape[0] - ih - 10
        frame[y0 : y0 + ih, x0 : x0 + iw] = small
        cv2.rectangle(frame, (x0 - 1, y0 - 1), (x0 + iw, y0 + ih), (70, 70, 74), 1)
