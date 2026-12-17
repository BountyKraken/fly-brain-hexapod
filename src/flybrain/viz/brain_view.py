"""Live view of the brain.

Design rules, deliberate and not to be "improved":

* **The camera does not rotate.** A spinning brain looks impressive and tells
  you nothing; a fixed projection lets you see the same populations light up in
  the same place every frame, which is the whole point.
* **Dots stay small.** One pixel for an ordinary neuron, three for a population
  the config actually wires up. Big soft blobs turn 139k neurons into mush.
* **Grey is rest, red is threat and escape, green is food and foraging, blue is
  everything else the brain is doing** (exploring, with no threat or food in
  view).

What is real and what is styling, so nobody has to guess:

* Every dot is a real neuron of the loaded connectome, drawn at its position in
  the dataset (FlyWire's coordinate for that neuron, in micrometres). A dot is
  lit only when that neuron spiked in the simulation during the last frame;
  brightness is its simulated firing rate.
* The colour of a lit dot is worked out live from two things: which sensory
  inputs are being driven *right now*, and whether the neuron sits within
  ``pathway_hops`` excitatory synapses downstream of them (a fixed property of
  the wiring). Red: firing while the looming input is on, and downstream of it.
  Green: the same for the sugar input. Yellow: the same for the bright-light
  input. Blue: firing for any other reason. So a neuron that is downstream of
  looming but fires while only food is in view is not painted red.
* Styling on top: the soft glow under active regions, the fading trail, and the
  faint grey silhouette. ``max_points`` draws a random, fixed subset of neurons
  (plus every population the config wires up) when the brain is bigger than that.
* The left lamina of the FlyWire brain bulges out below the left optic lobe while
  the right one is squashed flat against its optic lobe: same cell types, same
  counts, different shape in the dataset. ``symmetric = true`` (the default) draws
  only the parts of the brain that have a mirror partner on the other side, so the
  two halves match; those neurons are still simulated, just not drawn.

Rendering is a scatter accumulation, not 139k ``cv2.circle`` calls: positions
are projected to pixel indices once per window size, and each frame is a few
``np.bincount`` passes over the neurons that fired. The view re-lays itself out
when the window is resized, so it fills a maximised or fullscreen window instead
of sitting in a corner.
"""

from __future__ import annotations

from collections.abc import Sequence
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

__all__ = [
    "EXPLORE",
    "FOOD",
    "HUD_WIDTH",
    "LIGHT",
    "NONE",
    "THREAT",
    "BrainView",
    "Palette",
    "mirror_mask",
    "pathway_labels",
    "pathway_reach",
    "reach_maps",
    "symmetry_axis",
]


@dataclass(frozen=True)
class Palette:
    """BGR colours, because that is what OpenCV wants."""

    background: tuple[int, int, int] = (18, 18, 20)
    rest: tuple[int, int, int] = (150, 150, 150)
    # Saturated, full-value red, green and blue: they have to read on a laptop
    # screen outdoors, where glare washes out anything paler. The blue leans a
    # little toward cyan because pure blue is too dark to see in sunlight.
    threat: tuple[int, int, int] = (40, 40, 255)
    food: tuple[int, int, int] = (70, 255, 60)
    explore: tuple[int, int, int] = (255, 150, 30)
    light: tuple[int, int, int] = (40, 235, 255)
    text: tuple[int, int, int] = (215, 215, 215)
    dim_text: tuple[int, int, int] = (120, 120, 125)
    panel: tuple[int, int, int] = (32, 32, 36)


_AXES = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}

#: Width reserved on the left for the HUD panel at 1x scale.
HUD_WIDTH = 300

#: The original indoor look (glow, active_gain, glow_sensitivity), which the
#: b key switches to and back from the configured, brighter values.
INDOOR_LOOK = (0.9, 1.0, 6.0)

#: Pathway labels. NONE is "on no pathway" in the static labels; a live neuron
#: that is not explained by an active input is drawn as EXPLORE.
NONE, THREAT, FOOD, EXPLORE, LIGHT = 0, 1, 2, 3, 4

#: Pathway classes that an input drives, and the drive key that switches each
#: one on. Order breaks ties: a neuron reached equally by two live inputs takes
#: the first, so a threat is never drawn as anything else.
PATHWAYS: tuple[tuple[int, str], ...] = ((THREAT, "threat"), (FOOD, "food"), (LIGHT, "light"))

#: An input counts as on above this fraction of its maximum drive rate.
DRIVE_ON = 0.02

#: Glow strength of the blue (explore) activity relative to red and green, so a
#: threat or food response still stands out against background activity.
EXPLORE_GLOW = 0.5

#: Most presynaptic rows expanded per hop when labelling pathways. Bounds the
#: one-off startup cost on the full connectome (a few million edges at most).
_MAX_ROWS_PER_HOP = 40000

#: Smallest window the layout is computed for; anything smaller is drawn at this
#: size and scaled down by the window system.
MIN_SIZE = (320, 240)

#: Rows of text the HUD usually needs, used to keep the brain clear of it: the
#: mode, the drive line, one per readout (twelve in the shipped config), one per
#: percept bar and one per line of run stats.
_HUD_ROWS = 26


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


def reach_maps(
    conn: Connectome,
    sources: Sequence[np.ndarray | None],
    hops: int = 2,
) -> list[np.ndarray]:
    """How strongly each neuron is reached from each of several inputs.

    Each input spreads unit mass from its injected population through ``hops``
    excitatory synapses; the result is scaled so that input's peak is 1. The
    injected populations themselves are always 1.
    """
    empty = np.zeros(0, dtype=np.int64)
    out = []
    for given in sources:
        rows = np.asarray(given if given is not None else empty, dtype=np.int64)
        reach = _spread(conn, rows, hops)
        peak = reach.max() if reach.size else 0.0
        rel = (reach / peak if peak > 0 else reach).astype(np.float32)
        rel[rows] = 1.0
        out.append(rel)
    return out


def pathway_reach(
    conn: Connectome,
    threat_indices: np.ndarray | None,
    food_indices: np.ndarray | None,
    hops: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Reach of the looming and the sugar inputs. See :func:`reach_maps`."""
    threat, food = reach_maps(conn, (threat_indices, food_indices), hops)
    return threat, food


def pathway_labels(
    conn: Connectome,
    threat_indices: np.ndarray | None,
    food_indices: np.ndarray | None,
    hops: int = 2,
    min_share: float = 1e-3,
) -> np.ndarray:
    """Label each neuron ``THREAT``, ``FOOD`` or ``NONE`` by what drives it.

    A neuron belongs to the pathway that delivers more of its mass, provided it
    gets at least ``min_share`` of that pathway's peak; the injected populations
    always keep their own label.
    """
    t_rel, f_rel = pathway_reach(conn, threat_indices, food_indices, hops)
    labels = np.full(conn.n_neurons, NONE, dtype=np.int8)
    labels[(t_rel >= min_share) & (t_rel >= f_rel)] = THREAT
    labels[(f_rel >= min_share) & (f_rel > t_rel)] = FOOD
    if threat_indices is not None and len(threat_indices):
        labels[np.asarray(threat_indices, dtype=np.int64)] = THREAT
    if food_indices is not None and len(food_indices):
        labels[np.asarray(food_indices, dtype=np.int64)] = FOOD
    return labels


def symmetry_axis(x: np.ndarray, bins: int = 512) -> float:
    """The x the point cloud is most nearly symmetric about.

    Not the median: the median of a brain whose left side carries more tissue
    than its right sits off the anatomical midline, and everything mirrored
    about it inherits that error. This correlates the x histogram with its own
    reflection and takes the shift that lines them up best, which is the midline
    the two halves agree on.
    """
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi <= lo:
        return float(lo)
    counts, edges = np.histogram(x, bins=bins, range=(lo, hi))
    counts = counts.astype(np.float64)
    overlap = np.correlate(counts, counts[::-1], mode="full")
    # Lag k lines bin i against bin (bins - 1 - i + k): the axis sits half a lag
    # from the histogram's own centre.
    lag = int(np.argmax(overlap)) - (bins - 1)
    width = (hi - lo) / bins
    return float((edges[0] + edges[-1]) / 2.0 + lag * width / 2.0)


def mirror_mask(pts: np.ndarray, bins: int = 96, min_count: int = 2, bands: int = 48) -> np.ndarray:
    """True for each 2-D point that has a mirror partner across the midline.

    Two tests, both about the midline the two halves agree on
    (:func:`symmetry_axis`):

    * **Outline.** In each horizontal band, each side's outer edge is the 99th
      percentile of its points' distance from the midline. Both sides are cut to
      the narrower of the two, so neither half can stick out further than the
      other. This is what fixes FlyWire's left lamina, which hangs below and
      outside the left optic lobe where the right one lies flat against its own.
    * **Tissue.** The plane is cut into square cells symmetric about the midline;
      a cell is tissue when it holds at least ``min_count`` points, grown by one
      cell so an uneven edge does not nibble the outline. A point is kept when
      the cell mirrored across the midline is tissue too, which drops one-sided
      patches that are inside the outline.
    """
    if pts.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    dx = x - symmetry_axis(x)
    rx = float(np.max(np.abs(dx))) or 1.0
    y0, y1 = float(np.min(y)), float(np.max(y))
    yspan = max(y1 - y0, 1e-9)

    # -- outline: cut both sides to the narrower edge, band by band ------------------
    band = np.clip(((y - y0) / yspan * bands).astype(np.int64), 0, bands - 1)
    radius = np.abs(dx)
    limit = np.zeros(bands, dtype=np.float64)
    for b in range(bands):
        rows = band == b
        if not rows.any():
            continue
        left = radius[rows & (dx < 0)]
        right = radius[rows & (dx > 0)]
        if left.size < 5 or right.size < 5:
            limit[b] = 0.0
            continue
        limit[b] = min(np.percentile(left, 99.0), np.percentile(right, 99.0))
    # A band whose neighbours reach further is widened to meet them: the outline
    # follows the brain's shape rather than the noise in one band's percentile.
    padded = np.concatenate(([limit[0]], limit, [limit[-1]]))
    limit = np.maximum(limit, np.minimum(padded[:-2], padded[2:]))
    within = radius <= limit[band] * 1.02

    # -- tissue: is the mirrored cell occupied too? ------------------------------------
    ny = max(4, int(np.ceil(bins * yspan / (2.0 * rx))))
    ix = np.clip(((dx + rx) / (2.0 * rx) * bins).astype(np.int64), 0, bins - 1)
    iy = np.clip(((y - y0) / yspan * ny).astype(np.int64), 0, ny - 1)
    occupancy = np.zeros((ny, bins), dtype=np.int64)
    np.add.at(occupancy, (iy, ix), 1)
    tissue = occupancy >= max(1, int(min_count))
    grown = tissue.copy()
    grown[1:] |= tissue[:-1]
    grown[:-1] |= tissue[1:]
    grown[:, 1:] |= tissue[:, :-1]
    grown[:, :-1] |= tissue[:, 1:]
    mirrored = grown[:, ::-1]
    return np.asarray(mirrored[iy, ix], dtype=bool) & within


class BrainView:
    """Renders brain activity into a BGR frame of any size."""

    def __init__(
        self,
        conn: Connectome,
        cfg: VizConfig | None = None,
        *,
        threat_indices: np.ndarray | None = None,
        food_indices: np.ndarray | None = None,
        light_indices: np.ndarray | None = None,
        highlight_indices: np.ndarray | None = None,
        palette: Palette | None = None,
        seed: int = 0,
    ) -> None:
        self.cfg = cfg or VizConfig()
        self.palette = palette or Palette()
        self.n = conn.n_neurons

        if self.cfg.style not in ("anatomical", "classic"):
            raise ValueError(f"viz.style must be 'anatomical' or 'classic', not {self.cfg.style!r}")
        self.anatomical = self.cfg.style == "anatomical"
        #: Bright (outdoor) colours on; b switches. Only the anatomical style has
        #: an indoor variant, so on "classic" this stays True and b does nothing.
        self.vivid = True

        # -- choose which neurons to draw -------------------------------------------
        ax, ay = _AXES.get(self.cfg.projection, _AXES["xz"])
        all_pts = conn.positions[:, [ax, ay]].astype(np.float32)
        rng = np.random.default_rng(seed)
        if self.cfg.max_points and self.n > self.cfg.max_points:
            keep = rng.choice(self.n, size=self.cfg.max_points, replace=False)
            keep.sort()
        else:
            keep = np.arange(self.n)
        # Always draw the populations the config cares about, even if the
        # subsample or the trimming below would drop them.
        forced_parts = [
            a
            for a in (threat_indices, food_indices, light_indices, highlight_indices)
            if a is not None
        ]
        forced = (
            np.unique(np.concatenate(forced_parts).astype(np.int64))
            if forced_parts
            else np.zeros(0, dtype=np.int64)
        )
        is_forced = np.zeros(self.n, dtype=bool)
        is_forced[forced] = True
        # Left-right trim only makes sense when the horizontal axis is x.
        if self.cfg.symmetric and ax == 0 and self.n:
            paired = mirror_mask(all_pts)
            keep = keep[paired[keep] | is_forced[keep]]
        self.trimmed = 0
        keep = np.union1d(keep, forced)
        # Frame on the bulk of the brain, then drop the few strays outside the
        # frame rather than piling them up on its edge.
        if keep.size:
            lo = np.percentile(all_pts[keep], 0.2, axis=0)
            hi = np.percentile(all_pts[keep], 99.8, axis=0)
            pad = (hi - lo) * 0.02
            lo, hi = lo - pad, hi + pad
            inside = np.all((all_pts[keep] >= lo) & (all_pts[keep] <= hi), axis=1)
            self.trimmed = int((~inside & ~is_forced[keep]).sum())
            keep = keep[inside | is_forced[keep]]
        else:
            lo = np.zeros(2, dtype=np.float32)
            hi = np.ones(2, dtype=np.float32)
        self.visible = keep.astype(np.int64)
        self._pts = all_pts[self.visible]
        self._lo, self._hi = lo.astype(np.float32), hi.astype(np.float32)

        # -- per-neuron colour (classic style) ------------------------------------------
        colours = np.tile(np.array(self.palette.rest, dtype=np.float32), (self.visible.size, 1))
        local = {int(g): i for i, g in enumerate(self.visible.tolist())}
        #: Rows of the drawn neurons each input is injected into, by class.
        self._input_rows = {
            THREAT: self._rows(threat_indices, local),
            FOOD: self._rows(food_indices, local),
            LIGHT: self._rows(light_indices, local),
        }
        for cls, colour in (
            (THREAT, self.palette.threat),
            (FOOD, self.palette.food),
            (LIGHT, self.palette.light),
        ):
            colours[self._input_rows[cls]] = np.array(colour, dtype=np.float32)
        self.colours = colours / 255.0

        highlight_rows = self._rows(highlight_indices, local)
        self.is_highlight = np.zeros(self.visible.size, dtype=bool)
        for rows in self._input_rows.values():
            self.is_highlight[rows] = True
        self.is_highlight[highlight_rows] = True

        # -- anatomical style: how far each neuron is from each input ----------------------
        if self.anatomical:
            maps = reach_maps(
                conn,
                (threat_indices, food_indices, light_indices),
                hops=self.cfg.pathway_hops,
            )
            #: How strongly each drawn neuron is reached from each input.
            self._reach = {cls: m[self.visible] for (cls, _), m in zip(PATHWAYS, maps, strict=True)}
            share = float(self.cfg.pathway_min_share)
            labels = np.full(self.visible.size, NONE, dtype=np.int8)
            best = np.zeros(self.visible.size, dtype=np.float32)
            for cls, _ in PATHWAYS:
                reach = self._reach[cls]
                win = (reach >= share) & (reach > best)
                labels[win] = cls
                best[win] = reach[win]
            for cls, _ in PATHWAYS:
                labels[self._input_rows[cls]] = cls
            #: Static pathway label of each drawn neuron, by wiring alone.
            self.labels = labels
            self._rest = np.array(self.palette.rest, dtype=np.float32) / 255.0
            self._tints = (
                np.stack(
                    [
                        np.array((235, 235, 235), dtype=np.float32),
                        np.array(self.palette.threat, dtype=np.float32),
                        np.array(self.palette.food, dtype=np.float32),
                        np.array(self.palette.explore, dtype=np.float32),
                        np.array(self.palette.light, dtype=np.float32),
                    ]
                )
                / 255.0
            )
            self._apply_look()
        #: Live label of each drawn neuron in the last frame (anatomical style).
        self.live_labels = np.full(self.visible.size, NONE, dtype=np.int8)

        self.resize(self.cfg.width, self.cfg.height)

    # -- size ---------------------------------------------------------------------------

    @property
    def size(self) -> tuple[int, int]:
        """Current frame size, (width, height)."""
        return self.w, self.h

    def resize(self, width: int, height: int) -> bool:
        """Lay the view out for a ``width`` x ``height`` frame.

        Cheap enough to call whenever the window changes size (tens of
        milliseconds on the full brain): only the projection and the per-pixel
        buffers are rebuilt, not the pathway analysis. Returns whether anything
        changed.
        """
        w = max(int(width), MIN_SIZE[0])
        h = max(int(height), MIN_SIZE[1])
        if getattr(self, "w", None) == w and getattr(self, "h", None) == h:
            return False
        self.w, self.h = w, h
        #: Scale of the HUD and the camera inset: 1 at the default 900 x 700,
        #: growing with the window so text stays readable fullscreen.
        self.ui = float(np.clip(min(w / 900.0, h / 700.0), 1.0, 4.0) ** 0.5)

        self.pixel_index, self.pixel_xy = self._project(self._pts, w, h)
        self._weight = np.zeros(h * w, dtype=np.float32)
        self._colour = np.zeros((h * w, 3), dtype=np.float32)
        self._previous = np.zeros((h, w, 3), dtype=np.uint8)
        self._canvas = np.zeros((h, w, 3), dtype=np.uint8)
        #: Full-frame background colour, the floor every pixel is raised to.
        self._floor: np.ndarray | None = None
        self._offsets = self._dot_offsets(w)

        if self.anatomical:
            # Everything per pixel is done inside the brain's bounding box (plus
            # room for the glow), not the whole window: fullscreen, most of the
            # frame is HUD, camera and empty background.
            pad = int(np.ceil(3.0 * 14.0 * self.ui)) + 4
            if self.pixel_xy.size:
                x0 = max(0, int(self.pixel_xy[:, 0].min()) - pad)
                x1 = min(w, int(self.pixel_xy[:, 0].max()) + pad + 1)
                y0 = max(0, int(self.pixel_xy[:, 1].min()) - pad)
                y1 = min(h, int(self.pixel_xy[:, 1].max()) + pad + 1)
            else:
                x0, y0, x1, y1 = 0, 0, w, h
            self._rect = (x0, y0, x1, y1)
            rw, rh = x1 - x0, y1 - y0
            lx = (self.pixel_xy[:, 0] - x0).astype(np.int64)
            ly = (self.pixel_xy[:, 1] - y0).astype(np.int64)
            self._pix = ly * rw + lx
            # Glow is accumulated on a grid a quarter the size and blurred there:
            # roughly 1/16th of the work of blurring at full size.
            self._gs = 4
            self._gh, self._gw = max(1, rh // self._gs), max(1, rw // self._gs)
            gx = np.clip(lx // self._gs, 0, self._gw - 1)
            gy = np.clip(ly // self._gs, 0, self._gh - 1)
            self._glow_index = (gy * self._gw + gx).astype(np.int64)
            rows = np.flatnonzero(self.is_highlight)
            offs = self._dot_offsets(rw)
            offs = offs[offs != 0]
            self._halo_rows = np.repeat(rows, offs.size)
            self._halo_index = np.clip(
                (self._pix[rows][:, None] + offs[None, :]).ravel(), 0, rh * rw - 1
            )
            self._backdrop = self._make_backdrop(self._pix, rh, rw)
            # A resting neuron's colour never changes, so the whole resting brain
            # (plus the backdrop) is summed once here. Each frame then copies it and
            # adds only the neurons that fired, (tint - rest) x brightness, which
            # is the same colour as rest x (1 - b) + tint x b with far less work.
            rest = self._rest * float(self.cfg.rest_level)
            all_idx = np.concatenate([self._pix, self._halo_index])
            resting = np.zeros((rh * rw, 3), dtype=np.float32)
            for c in range(3):
                resting[:, c] = np.bincount(
                    all_idx, weights=np.full(all_idx.size, rest[c]), minlength=rh * rw
                )
            image = resting.reshape(rh, rw, 3)
            if self._backdrop is not None:
                image += self._backdrop
            #: The resting brain, as colour values (for the pixels a firing
            #: neuron touches) and as the uint8 picture each frame starts from.
            self._resting_flat = image.reshape(-1, 3)
            self._resting_u8 = np.clip(image * 255.0 + 0.5, 0, 255).astype(np.uint8)
            self._background_frame = np.empty((h, w, 3), dtype=np.uint8)
            self._background_frame[:] = np.array(self.palette.background, dtype=np.uint8)
        return True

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
        # other two drop below the resting grey, so a lit neuron is pure red,
        # green or blue rather than a pinkish, minty or icy grey.
        rest = self._rest * float(cfg.rest_level)
        scale = np.array([1.0, gain, gain, gain, gain], dtype=np.float32)[:, None]
        #: (tint - rest) per live label, NONE / THREAT / FOOD / EXPLORE / LIGHT.
        self._class_delta = ((self._tints - rest) * np.maximum(scale, 0.0)).astype(np.float32)

    # -- setup helpers ---------------------------------------------------------------

    @staticmethod
    def _rows(indices: np.ndarray | None, local: dict[int, int]) -> np.ndarray:
        if indices is None or len(indices) == 0:
            return np.zeros(0, dtype=np.int64)
        rows = [local[int(i)] for i in np.asarray(indices).tolist() if int(i) in local]
        return np.asarray(rows, dtype=np.int64)

    def _hud_box(self) -> tuple[float, float]:
        """Width and usual height of the HUD panel at the current scale."""
        return HUD_WIDTH * self.ui, (36 + _HUD_ROWS * 17) * self.ui

    def _inset_box(self) -> tuple[float, float]:
        """Width and height the camera inset takes in the top-right corner."""
        if not self.cfg.show_camera:
            return 0.0, 0.0
        iw = self.cfg.camera_inset_width * self.ui
        return iw + 10 * self.ui, iw * 0.75 + 10 * self.ui

    def brain_region(self, w: int, h: int, pts: np.ndarray) -> tuple[float, float, float, float]:
        """Where the brain goes: (x0, y0, x1, y1), the box that fits it largest.

        Candidates: full width under the HUD and the camera (what a 900 x 700
        window wants); right of the HUD, under the camera; and full width under
        the camera only, centred, which a wide window (maximised, fullscreen)
        wants. The last two are only used if almost no neuron lands under the
        HUD panel.
        """
        lo, hi = self._lo, self._hi
        span = np.maximum(hi - lo, 1e-3)
        m = 16.0 * self.ui
        gap = 10.0 * self.ui
        hud_w, hud_h = self._hud_box()
        _, inset_h = self._inset_box()
        # The brain may run a little under the bottom of the translucent HUD on a
        # small window rather than shrink to nothing.
        under = min(max(hud_h, inset_h) + gap, h * 0.48)
        safe = (m, under, w - m, h - m)
        candidates = [
            (hud_w + gap, inset_h + gap, w - m, h - m),
            (m, inset_h + gap, w - m, h - m),
        ]

        def fit(box: tuple[float, float, float, float]) -> float:
            bw, bh = box[2] - box[0], box[3] - box[1]
            if bw <= 8 or bh <= 8:
                return 0.0
            return float(min(bw / span[0], bh / span[1]))

        best, best_scale = safe, fit(safe)
        sample = pts[:: max(1, pts.shape[0] // 20000)]
        for box in candidates:
            scale = fit(box)
            if scale <= best_scale:
                continue
            xs = (sample[:, 0] - (lo[0] + hi[0]) / 2.0) * scale + (box[0] + box[2]) / 2.0
            ys = (sample[:, 1] - (lo[1] + hi[1]) / 2.0) * scale
            ys = (-ys if self.cfg.flip_vertical else ys) + (box[1] + box[3]) / 2.0
            covered = (xs < hud_w + gap) & (ys < hud_h + gap)
            if covered.mean() <= 0.002:
                best, best_scale = box, scale
        return best

    def _project(self, pts: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        if pts.size == 0:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 2), dtype=np.int32)
        lo, hi = self._lo, self._hi
        span = np.maximum(hi - lo, 1e-3)
        if self.anatomical:
            x0, y0, x1, y1 = self.brain_region(w, h, pts)
            scale = min((x1 - x0) / span[0], (y1 - y0) / span[1])
            centred = (pts - (lo + hi) / 2.0) * scale
            xs = centred[:, 0] + (x0 + x1) / 2.0
            ys = centred[:, 1] if not self.cfg.flip_vertical else -centred[:, 1]
            ys = ys + (y0 + y1) / 2.0
        else:
            margin = 24
            # Nudge the brain clear of the HUD panel without giving up a third of
            # the canvas to it: the panel is translucent, so a little overlap is fine.
            shift = min(HUD_WIDTH * self.ui * 0.5, w * 0.25)
            usable_w = max(w - 2 * margin - shift, 64)
            # One scale for both axes so the brain is not stretched.
            scale = min(usable_w / span[0], (h - 2 * margin) / span[1])
            centred = (pts - (lo + hi) / 2.0) * scale
            xs = centred[:, 0] + margin + shift + usable_w / 2.0
            ys = centred[:, 1] + h / 2.0
            if self.cfg.flip_vertical:
                ys = h - ys
        # Points are framed to fit, so the clip only guards against rounding.
        xi = np.clip(np.round(xs), 1, w - 2).astype(np.int32)
        yi = np.clip(np.round(ys), 1, h - 2).astype(np.int32)
        return (yi.astype(np.int64) * w + xi.astype(np.int64)), np.stack([xi, yi], axis=1)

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
        drive: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Render one frame. ``rates_hz`` is the per-neuron rate for all neurons.

        ``drive`` is how hard each input is being driven right now, 0..1, under
        the keys ``"threat"``, ``"food"`` and ``"light"``. It decides which colour
        a firing neuron gets. Without it every input counts as on, so colours
        follow the wiring alone.
        """
        cfg = self.cfg
        h, w = self.h, self.w

        values = np.asarray(rates_hz, dtype=np.float32)[self.visible]
        bright = np.clip(values / max(cfg.full_rate_hz, 1e-6), 0.0, 1.0)
        # Square root compresses the top end so a 200 Hz neuron does not wash out
        # everything around it.
        bright = np.sqrt(bright, out=bright)
        if self.anatomical:
            brain = self._trail(self._render_anatomical(bright, drive))
            x0, y0, x1, y1 = self._rect
            frame = self._background_frame.copy()
            frame[y0:y1, x0:x1] = brain
            self._canvas = frame
            if cv2 is not None:
                self._draw_hud(frame, percept, command, hud or {})
            return frame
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
        """Trails, background floor and HUD for the classic style."""
        frame = self._trail(frame)
        self._canvas = frame
        if cv2 is not None:
            self._draw_hud(frame, percept, command, hud or {})
        return frame

    def _trail(self, img: np.ndarray) -> np.ndarray:
        """Fade the previous frame in under this one and raise everything to the
        background colour. Works in place on ``img`` and returns it."""
        trail = float(np.clip(self.cfg.trail, 0.0, 0.98))
        if self._previous.shape != img.shape:
            self._previous = np.zeros_like(img)
        if self._floor is None or self._floor.shape != img.shape:
            self._floor = np.empty_like(img)
            self._floor[:] = np.array(self.palette.background, dtype=np.uint8)
        if cv2 is not None:
            # Saturating uint8 scale in one pass; a float round trip costs several
            # milliseconds a frame. cv2.max is the same per-channel maximum as
            # np.maximum, a few times faster on uint8.
            decayed = cv2.convertScaleAbs(self._previous, alpha=trail)
            cv2.max(img, decayed, dst=img)
            cv2.max(img, self._floor, dst=img)
        else:
            decayed = (self._previous * trail).astype(np.uint8)
            np.maximum(img, decayed, out=img)
            np.maximum(img, self._floor, out=img)
        self._previous = img.copy()
        return img

    def live_label(self, rows: np.ndarray, drive: dict[str, float] | None) -> np.ndarray:
        """Colour class of the drawn neurons ``rows`` that fired this frame.

        THREAT when the looming input is on and the neuron is downstream of it,
        FOOD likewise for sugar and LIGHT for the bright-light input (the one
        that reaches it most strongly wins when several are on), EXPLORE when no
        active input explains it.
        """
        share = float(self.cfg.pathway_min_share)
        lab = np.full(rows.size, EXPLORE, dtype=np.int8)
        if rows.size == 0:
            return lab
        best = np.zeros(rows.size, dtype=np.float32)
        for cls, key in PATHWAYS:
            level = 1.0 if drive is None else float(drive.get(key, 0.0))
            if level <= DRIVE_ON:
                continue
            reach = self._reach[cls][rows]
            score = reach * level
            win = (reach >= share) & (score > best)
            lab[win] = cls
            best[win] = score[win]
        return lab

    def _render_anatomical(self, bright: np.ndarray, drive: dict[str, float] | None) -> np.ndarray:
        """Grey brain, firing neurons coloured by what is driving them, glow under
        busy regions."""
        # Each neuron's colour, summed per pixel: overlapping resting neurons build
        # up the neuropil shading (precomputed), active ones add their tint on top.
        # Only the pixels a firing neuron touches are worked out in floating point.
        img = self._resting_u8.copy()
        rows = np.flatnonzero(bright)
        live = self.live_labels
        live.fill(NONE)
        if rows.size:
            lab = self.live_label(rows, drive)
            live[rows] = lab
            idx = self._pix[rows]
            add = self._class_delta[lab] * bright[rows, None]
            if self._halo_rows.size:
                # Highlighted populations get the bigger dot: their extra pixels.
                halo = np.flatnonzero(bright[self._halo_rows])
                if halo.size:
                    halo_rows = self._halo_rows[halo]
                    idx = np.concatenate([idx, self._halo_index[halo]])
                    add = np.concatenate(
                        [add, self._class_delta[live[halo_rows]] * bright[halo_rows, None]]
                    )
            touched, slot = np.unique(idx, return_inverse=True)
            colour = self._resting_flat[touched].copy()
            np.add.at(colour, slot, add)
            img.reshape(-1, 3)[touched] = np.clip(colour * 255.0 + 0.5, 0, 255).astype(np.uint8)

        if self._glow_strength > 0 and cv2 is not None and rows.size:
            glow = self._glow(bright, rows, live[rows])
            if glow is not None:
                # Blend toward the colour rather than adding it: the grey under an
                # active region turns red, green or blue instead of a pastel,
                # which is what stays visible on a screen in daylight.
                keep, colour_map = glow
                cv2.multiply(img, keep, dst=img, scale=1.0 / 255.0)
                cv2.add(img, colour_map, dst=img)
        return img

    def _make_backdrop(self, pix: np.ndarray, h: int, w: int) -> np.ndarray | None:
        """A faint, static grey silhouette of the brain, computed once per size.

        It is the blurred density of every drawn neuron, so the optic lobes and
        central brain read as solid tissue even where neurons are sparse (the
        synthetic brain) and the outline never changes from frame to frame.
        """
        if cv2 is None or pix.size == 0:
            return None
        counts = np.bincount(pix, minlength=h * w).astype(np.float32)
        sigma = 12.0 * float(np.sqrt(self.ui))
        density: np.ndarray = cv2.GaussianBlur(counts.reshape(h, w), (0, 0), sigma)
        peak = float(np.percentile(density[density > 0], 99)) if (density > 0).any() else 0.0
        if peak <= 0:
            return None
        level = np.clip(density / peak, 0.0, 1.0) ** 0.6
        grey = np.array(self.palette.rest, dtype=np.float32) / 255.0
        return (level[:, :, None] * grey * 0.22).astype(np.float32)

    def _glow(
        self, bright: np.ndarray, rows: np.ndarray, labels: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """A soft halo per colour, so an active region reads as a region.

        Returns ``(keep, colour)`` the size of the brain box, as uint8: the image
        becomes ``image * keep / 255 + colour``. ``None`` when nothing fired.
        """
        assert cv2 is not None
        x0, y0, x1, y1 = self._rect
        h, w = y1 - y0, x1 - x0
        cells = self._gh * self._gw
        colour_sum = np.zeros((self._gh, self._gw, 3), dtype=np.float32)
        weight = np.zeros((self._gh, self._gw), dtype=np.float32)
        sigma = max(1.0, 14.0 * self.ui / self._gs)
        lit = False
        for lab, colour, gain in (
            (THREAT, self.palette.threat, 1.0),
            (FOOD, self.palette.food, 1.0),
            (LIGHT, self.palette.light, 1.0),
            (EXPLORE, self.palette.explore, EXPLORE_GLOW),
        ):
            sel = rows[labels == lab]
            if sel.size == 0:
                continue
            flat = np.bincount(self._glow_index[sel], weights=bright[sel], minlength=cells).astype(
                np.float32
            )
            if not flat.any():
                continue
            heat: np.ndarray = cv2.GaussianBlur(flat.reshape(self._gh, self._gw), (0, 0), sigma)
            # Saturating curve: a handful of active neurons glows, a whole
            # active neuropil glows harder but never blows out.
            heat = (1.0 - np.exp(-heat * self._glow_sensitivity)) * gain
            colour_sum += heat[:, :, None] * (np.array(colour, dtype=np.float32) / 255.0)
            weight += heat
            lit = True
        if not lit:
            return None
        # Where colours overlap they are averaged, not summed. Everything is
        # worked out on the small grid; only the two finished maps are scaled up,
        # and the full-size blend is two OpenCV passes.
        strength = min(0.45 * self._glow_strength, 0.95)
        colour_sum *= (strength / np.maximum(weight, 1.0))[:, :, None]
        keep = 1.0 - strength * np.minimum(weight, 1.0)
        keep3 = np.repeat(keep[:, :, None], 3, axis=2)
        # uint8 maps: the blend is then two saturating uint8 passes, a quarter of
        # the memory traffic of float at full size.
        keep8 = np.clip(keep3 * 255.0 + 0.5, 0, 255).astype(np.uint8)
        colour8 = np.clip(colour_sum * 255.0 + 0.5, 0, 255).astype(np.uint8)
        size = (w, h)
        return (
            cv2.resize(keep8, size, interpolation=cv2.INTER_LINEAR),
            cv2.resize(colour8, size, interpolation=cv2.INTER_LINEAR),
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
        k = self.ui
        font = cv2.FONT_HERSHEY_SIMPLEX
        thin = max(1, round(k))

        def px(v: float) -> int:
            return round(v * k)

        rows = 8 + len(extra) + (len(command.levels) if command else 0)
        self._panel(frame, 0, 0, px(HUD_WIDTH), min(px(36 + rows * 17), frame.shape[0]))
        y = px(26)

        mode = command.behaviour if command else Behaviour.IDLE
        mode_colour = {
            Behaviour.ESCAPE: p.threat,
            Behaviour.FORAGE: p.food,
            Behaviour.EXPLORE: p.explore,
            Behaviour.IDLE: p.text,
        }[mode]
        label = mode.value
        if mode is Behaviour.FORAGE and command is not None and command.target == "light":
            # Same behaviour, different thing being walked toward.
            label, mode_colour = "FORAGE light", p.light
        cv2.putText(frame, label, (px(16), y), font, 0.8 * k, mode_colour, 2 * thin, cv2.LINE_AA)
        y += px(26)

        if command is not None:
            cv2.putText(
                frame,
                f"fwd {command.forward:+.2f}   turn {command.turn:+.2f}",
                (px(16), y),
                font,
                0.5 * k,
                p.text,
                thin,
                cv2.LINE_AA,
            )
            y += px(20)
            for name, level in sorted(command.levels.items()):
                rate = command.rates_hz.get(name, 0.0)
                if "escape" in name:
                    colour = p.threat
                elif "light" in name:
                    colour = p.light
                else:
                    colour = p.food
                self._bar(frame, px(16), y, px(150), px(8), level, colour)
                cv2.putText(
                    frame,
                    f"{name} {rate:.0f} Hz",
                    (px(174), y + px(8)),
                    font,
                    0.42 * k,
                    p.dim_text,
                    thin,
                    cv2.LINE_AA,
                )
                y += px(16)

        if percept is not None:
            y += px(6)
            for label, value, colour in (
                ("threat", percept.threat, p.threat),
                ("loom", percept.loom, p.threat),
                ("food", percept.food, p.food),
                ("light", percept.light, p.light),
            ):
                self._bar(frame, px(16), y, px(150), px(8), value, colour)
                cv2.putText(
                    frame,
                    label,
                    (px(174), y + px(8)),
                    font,
                    0.42 * k,
                    p.dim_text,
                    thin,
                    cv2.LINE_AA,
                )
                y += px(16)

        y += px(4)
        for key, text in extra.items():
            cv2.putText(
                frame, f"{key}: {text}", (px(16), y), font, 0.42 * k, p.dim_text, thin, cv2.LINE_AA
            )
            y += px(15)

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
        iw = min(round(self.cfg.camera_inset_width * self.ui), frame.shape[1] - 20)
        scale = iw / cam.shape[1]
        ih = max(1, min(round(cam.shape[0] * scale), frame.shape[0] - 20))
        small = cv2.resize(cam, (iw, ih), interpolation=cv2.INTER_AREA)
        thick = max(2, round(2 * self.ui))
        for box, colour in (
            (percept.person_box, self.palette.threat),
            (percept.food_box, self.palette.food),
            (percept.light_box, self.palette.light),
        ):
            if box is None:
                continue
            bx, by, bw, bh = box
            cv2.rectangle(
                small,
                (int(bx * iw), int(by * ih)),
                (int((bx + bw) * iw), int((by + bh) * ih)),
                colour,
                thick,
            )
        x0 = frame.shape[1] - iw - 10
        # Anatomical layout keeps the lower half for the brain.
        y0 = 10 if self.anatomical else frame.shape[0] - ih - 10
        frame[y0 : y0 + ih, x0 : x0 + iw] = small
        cv2.rectangle(frame, (x0 - 1, y0 - 1), (x0 + iw, y0 + ih), (70, 70, 74), 1)
