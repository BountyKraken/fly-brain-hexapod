"""Live view of the brain.

Design rules, deliberate and not to be "improved":

* **The camera does not rotate.** A spinning brain looks impressive and tells
  you nothing; a fixed projection lets you see the same populations light up in
  the same place every frame, which is the whole point.
* **Dots stay small.** One pixel for an ordinary neuron, three for a population
  the config actually wires up. Big soft blobs turn 139k neurons into mush.
* **Grey is rest, red is threat and escape, green is food and foraging.**

The default ``style = "anatomical"`` is a frontal view of the whole brain (optic
lobes either side, central brain in the middle) in which *every* neuron is grey
until it fires. A firing neuron lights up red if it sits on the threat pathway
(within ``pathway_hops`` synapses downstream of the looming inputs), green if it
sits on the food pathway, and brighter grey if it is on neither. A soft glow is
painted under active neurons so a working region reads as a region, not as
scattered pixels. ``style = "classic"`` keeps the original fixed-colour view.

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

__all__ = ["FOOD", "HUD_WIDTH", "NONE", "THREAT", "BrainView", "Palette", "pathway_labels"]


@dataclass(frozen=True)
class Palette:
    """BGR colours, because that is what OpenCV wants."""

    background: tuple[int, int, int] = (18, 18, 20)
    rest: tuple[int, int, int] = (150, 150, 150)
    # Saturated, full-value red and green: they have to read on a laptop
    # screen outdoors, where glare washes out anything paler.
    threat: tuple[int, int, int] = (40, 40, 255)
    food: tuple[int, int, int] = (70, 255, 60)
    text: tuple[int, int, int] = (215, 215, 215)
    dim_text: tuple[int, int, int] = (120, 120, 125)
    panel: tuple[int, int, int] = (32, 32, 36)


_AXES = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}

#: Width reserved on the left for the HUD panel; the projection avoids it.
HUD_WIDTH = 300

#: The original indoor look (glow, active_gain, glow_sensitivity), which the
#: b key switches to and back from the configured, brighter values.
INDOOR_LOOK = (0.9, 1.0, 6.0)

#: Pathway labels returned by :func:`pathway_labels`.
NONE, THREAT, FOOD = 0, 1, 2

#: Most presynaptic rows expanded per hop when labelling pathways. Bounds the
#: one-off startup cost on the full connectome (a few million edges at most).
_MAX_ROWS_PER_HOP = 40000


def _spread(conn: Connectome, sources: np.ndarray, hops: int) -> np.ndarray:
    """Synaptic mass reaching each neuron within ``hops`` steps of ``sources``.

    Follows excitatory synapses only. Walks the presynaptic-major CSR directly,
    touching only the rows that carry mass, so it costs a few edges per reached
    neuron rather than a full mat-vec.
    """
    n = conn.n_neurons
    reach = np.zeros(n, dtype=np.float64)
    if sources.size == 0:
        return reach
    mass = np.zeros(n, dtype=np.float64)
    mass[sources] = 1.0
    reach[sources] = 1.0
    indptr = conn.indptr
    for _ in range(max(0, hops)):
        rows = np.flatnonzero(mass)
        if rows.size == 0:
            break
        if rows.size > _MAX_ROWS_PER_HOP:
            rows = rows[np.argsort(mass[rows])[-_MAX_ROWS_PER_HOP:]]
        starts = indptr[rows].astype(np.int64)
        counts = (indptr[rows + 1] - indptr[rows]).astype(np.int64)
        total = int(counts.sum())
        if total == 0:
            break
        # Edge ids of every selected row, without a Python loop.
        first = np.repeat(starts - np.concatenate(([0], np.cumsum(counts)[:-1])), counts)
        edges = first + np.arange(total, dtype=np.int64)
        # Only excitatory synapses carry a pathway forward: an inhibitory gate is
        # part of the threat pathway, but the neurons it silences are not.
        w = np.maximum(conn.weights[edges].astype(np.float32), 0.0) * np.repeat(mass[rows], counts)
        step = np.bincount(conn.indices[edges], weights=w, minlength=n)
        s = step.sum()
        if s <= 0:
            break
        mass = step / s
        reach += mass
    return reach


def pathway_labels(
    conn: Connectome,
    threat_indices: np.ndarray | None,
    food_indices: np.ndarray | None,
    hops: int = 2,
    min_share: float = 1e-3,
) -> np.ndarray:
    """Label each neuron ``THREAT``, ``FOOD`` or ``NONE`` by what drives it.

    Each pathway spreads unit mass from its injected population through
    ``hops`` synapses. A neuron belongs to the pathway that delivers more of its
    mass, provided it gets at least ``min_share`` of that pathway's peak; the
    injected populations always keep their own label.
    """
    empty = np.zeros(0, dtype=np.int64)
    threat = np.asarray(threat_indices if threat_indices is not None else empty, dtype=np.int64)
    food = np.asarray(food_indices if food_indices is not None else empty, dtype=np.int64)
    t = _spread(conn, threat, hops)
    f = _spread(conn, food, hops)
    t_rel = t / t.max() if t.max() > 0 else t
    f_rel = f / f.max() if f.max() > 0 else f
    labels = np.full(conn.n_neurons, NONE, dtype=np.int8)
    labels[(t_rel >= min_share) & (t_rel >= f_rel)] = THREAT
    labels[(f_rel >= min_share) & (f_rel > t_rel)] = FOOD
    labels[threat] = THREAT
    labels[food] = FOOD
    return labels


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

        if self.cfg.style not in ("anatomical", "classic"):
            raise ValueError(f"viz.style must be 'anatomical' or 'classic', not {self.cfg.style!r}")
        self.anatomical = self.cfg.style == "anatomical"
        #: Bright (outdoor) colours on; b switches. Only the anatomical style has
        #: an indoor variant, so on "classic" this stays True and b does nothing.
        self.vivid = True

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
        #: Full-frame background colour, the floor every pixel is raised to.
        self._floor: np.ndarray | None = None
        self._offsets = self._dot_offsets(w)

        # -- anatomical style: grey until used, tint by pathway ------------------------
        if self.anatomical:
            labels = pathway_labels(conn, threat_indices, food_indices, hops=self.cfg.pathway_hops)[
                self.visible
            ]
            self.labels = labels
            tint = np.tile(np.array((235, 235, 235), dtype=np.float32), (labels.size, 1))
            tint[labels == THREAT] = self.palette.threat
            tint[labels == FOOD] = self.palette.food
            self._tint = tint / 255.0
            self._rest = np.array(self.palette.rest, dtype=np.float32) / 255.0
            # Glow is accumulated on a grid a quarter the size and blurred there:
            # roughly 1/16th of the work of blurring the full frame.
            self._gs = 4
            self._gh, self._gw = max(1, h // self._gs), max(1, w // self._gs)
            gx = np.clip(self.pixel_xy[:, 0] // self._gs, 0, self._gw - 1)
            gy = np.clip(self.pixel_xy[:, 1] // self._gs, 0, self._gh - 1)
            self._glow_index = (gy * self._gw + gx).astype(np.int64)
            rows = np.flatnonzero(self.is_highlight)
            offs = self._offsets[self._offsets != 0]
            self._halo_rows = np.repeat(rows, offs.size)
            self._halo_index = np.clip(
                (self.pixel_index[rows][:, None] + offs[None, :]).ravel(), 0, h * w - 1
            )
            self._backdrop = self._make_backdrop(h, w)
            self._glow_rows = {lab: np.flatnonzero(labels == lab) for lab in (THREAT, FOOD)}
            # A resting neuron's colour never changes, so the whole resting brain
            # (plus the backdrop) is summed once here. Each frame then copies it and
            # adds only the neurons that fired, (tint - rest) x brightness, which
            # is the same colour as rest x (1 - b) + tint x b with far less work.
            rest = self._rest * float(self.cfg.rest_level)
            self._plain_delta = (self._tint - rest).astype(np.float32)
            self._pathway = labels != NONE
            self._apply_look()
            all_idx = np.concatenate([self.pixel_index, self._halo_index])
            resting = np.zeros((h * w, 3), dtype=np.float32)
            for c in range(3):
                resting[:, c] = np.bincount(
                    all_idx, weights=np.full(all_idx.size, rest[c]), minlength=h * w
                )
            image = resting.reshape(h, w, 3)
            if self._backdrop is not None:
                image += self._backdrop
            self._resting_image = image

    # -- look -------------------------------------------------------------------------

    def toggle_vivid(self) -> bool:
        """Switch between the configured bright colours and the original indoor
        look. Returns whether the bright look is now on."""
        if self.anatomical:
            self.vivid = not self.vivid
            self._apply_look()
        return self.vivid

    def _apply_look(self) -> None:
        cfg = self.cfg
        if self.vivid:
            glow, gain, sensitivity = cfg.glow, cfg.active_gain, cfg.glow_sensitivity
        else:
            glow, gain, sensitivity = INDOOR_LOOK
        self._glow_strength = max(float(glow), 0.0)
        self._glow_sensitivity = max(float(sensitivity), 0.0)
        # Gain > 1 overshoots the tint: the colour channel clips at full and the
        # other two drop below the resting grey, so a lit neuron is pure red or
        # green rather than a pinkish or minty grey. Only the red and green
        # pathways get it; other active neurons keep their plain white so they
        # do not compete with the colours.
        scale = np.where(self._pathway, max(float(gain), 0.0), 1.0).astype(np.float32)
        self._delta = self._plain_delta * scale[:, None]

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
        if self.anatomical:
            # A frontal brain is about twice as wide as it is tall, so it goes
            # full width across the lower half: HUD top-left, camera top-right.
            top = h * 0.48
            scale = min((w - 2 * margin) / span[0], (h - top - margin) / span[1])
            centred = (pts - (lo + hi) / 2.0) * scale
            xs = np.clip(centred[:, 0] + w / 2.0, 1, w - 2).astype(np.int32)
            ys = centred[:, 1] if not self.cfg.flip_vertical else -centred[:, 1]
            ys = np.clip(ys + (top + h - margin) / 2.0, 1, h - 2).astype(np.int32)
            return (ys.astype(np.int64) * w + xs.astype(np.int64)), np.stack([xs, ys], axis=1)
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
        if self.anatomical:
            frame = self._render_anatomical(bright)
            return self._finish(frame, percept, command, hud)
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

        return self._finish(frame, percept, command, hud)

    def _finish(
        self,
        frame: np.ndarray,
        percept: Percept | None,
        command: MotorCommand | None,
        hud: dict[str, str] | None,
    ) -> np.ndarray:
        """Trails, background floor and HUD, shared by both styles."""
        trail = float(np.clip(self.cfg.trail, 0.0, 0.98))
        if cv2 is not None:
            # Saturating uint8 scale in one pass; the float64 round trip below
            # costs several milliseconds a frame at 900x700. cv2.max is the same
            # per-channel maximum as np.maximum, a few times faster on uint8.
            decayed = cv2.convertScaleAbs(self._previous, alpha=trail)
            cv2.max(frame, decayed, dst=frame)
            if self._floor is None or self._floor.shape != frame.shape:
                self._floor = np.empty_like(frame)
                self._floor[:] = np.array(self.palette.background, dtype=np.uint8)
            cv2.max(frame, self._floor, dst=frame)
        else:
            decayed = (self._previous * trail).astype(np.uint8)
            np.maximum(frame, decayed, out=frame)
            np.maximum(frame, np.array(self.palette.background, dtype=np.uint8), out=frame)
        self._previous = frame.copy()
        self._canvas = frame
        if cv2 is not None:
            self._draw_hud(frame, percept, command, hud or {})
        return frame

    def _render_anatomical(self, bright: np.ndarray) -> np.ndarray:
        """Grey brain, active neurons tinted by pathway, glow under busy regions."""
        # Each neuron's colour, summed per pixel: overlapping resting neurons build
        # up the neuropil shading (precomputed), active ones add their tint on top.
        img = self._resting_image.copy()
        rows = np.flatnonzero(bright)
        if rows.size:
            idx = self.pixel_index[rows]
            add = self._delta[rows] * bright[rows, None]
            if self._halo_rows.size:
                # Highlighted populations get the bigger dot: their extra pixels.
                halo = np.flatnonzero(bright[self._halo_rows])
                if halo.size:
                    halo_rows = self._halo_rows[halo]
                    idx = np.concatenate([idx, self._halo_index[halo]])
                    add = np.concatenate([add, self._delta[halo_rows] * bright[halo_rows, None]])
            np.add.at(img.reshape(-1, 3), idx, add)

        if self._glow_strength > 0 and cv2 is not None:
            glow = self._glow(bright)
            if glow is not None:
                # Blend toward the pathway colour rather than adding it: the grey
                # under an active region turns red or green instead of pink or
                # mint, which is what stays visible on a screen in daylight.
                keep, colour = glow
                cv2.multiply(img, keep, dst=img)
                cv2.add(img, colour, dst=img)
        if cv2 is not None:
            return cv2.convertScaleAbs(img, alpha=255.0)
        np.clip(img, 0.0, 1.0, out=img)
        return (img * 255.0).astype(np.uint8)

    def _make_backdrop(self, h: int, w: int) -> np.ndarray | None:
        """A faint, static grey silhouette of the brain, computed once.

        It is the blurred density of every drawn neuron, so the optic lobes and
        central brain read as solid tissue even where neurons are sparse (the
        synthetic brain) and the outline never changes from frame to frame.
        """
        if cv2 is None or self.pixel_index.size == 0:
            return None
        counts = np.bincount(self.pixel_index, minlength=h * w).astype(np.float32)
        density: np.ndarray = cv2.GaussianBlur(counts.reshape(h, w), (0, 0), 12.0)
        peak = float(np.percentile(density[density > 0], 99)) if (density > 0).any() else 0.0
        if peak <= 0:
            return None
        level = np.clip(density / peak, 0.0, 1.0) ** 0.6
        grey = np.array(self.palette.rest, dtype=np.float32) / 255.0
        return (level[:, :, None] * grey * 0.22).astype(np.float32)

    def _glow(self, bright: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """A soft halo per pathway, so an active region reads as a region.

        Returns full-size ``(keep, colour)``: the image becomes
        ``image * keep + colour``. ``None`` when no pathway neuron is active,
        which is most frames at rest.
        """
        assert cv2 is not None
        cfg = self.cfg
        h, w = cfg.height, cfg.width
        cells = self._gh * self._gw
        colour_sum = np.zeros((self._gh, self._gw, 3), dtype=np.float32)
        weight = np.zeros((self._gh, self._gw), dtype=np.float32)
        sigma = max(1.0, 14.0 / self._gs)
        lit = False
        for lab, colour in ((THREAT, self.palette.threat), (FOOD, self.palette.food)):
            rows = self._glow_rows[lab]
            if rows.size == 0:
                continue
            flat = np.bincount(
                self._glow_index[rows], weights=bright[rows], minlength=cells
            ).astype(np.float32)
            if not flat.any():
                continue
            heat: np.ndarray = cv2.GaussianBlur(flat.reshape(self._gh, self._gw), (0, 0), sigma)
            # Saturating curve: a handful of active neurons glows, a whole
            # active neuropil glows harder but never blows out.
            heat = 1.0 - np.exp(-heat * self._glow_sensitivity)
            colour_sum += heat[:, :, None] * (np.array(colour, dtype=np.float32) / 255.0)
            weight += heat
            lit = True
        if not lit:
            return None
        # Where both pathways overlap the colours are averaged, not summed.
        # Everything is worked out on the small grid; only the two finished maps
        # are scaled up, and the full-size blend is two OpenCV passes.
        strength = min(0.45 * self._glow_strength, 0.95)
        colour_sum *= (strength / np.maximum(weight, 1.0))[:, :, None]
        keep = 1.0 - strength * np.minimum(weight, 1.0)
        keep3 = np.repeat(keep[:, :, None], 3, axis=2)
        size = (w, h)
        return (
            cv2.resize(keep3, size, interpolation=cv2.INTER_LINEAR),
            cv2.resize(colour_sum, size, interpolation=cv2.INTER_LINEAR),
        )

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
        # Anatomical layout keeps the lower half for the brain.
        y0 = 10 if self.anatomical else frame.shape[0] - ih - 10
        frame[y0 : y0 + ih, x0 : x0 + iw] = small
        cv2.rectangle(frame, (x0 - 1, y0 - 1), (x0 + iw, y0 + ih), (70, 70, 74), 1)
