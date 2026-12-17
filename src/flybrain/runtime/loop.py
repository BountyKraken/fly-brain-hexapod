"""The real-time loop: camera -> brain -> legs, once per frame.

One frame is:

1. read the newest percept (the camera thread has its own clock);
2. convert percepts to Poisson rates on the sensory populations;
3. advance the brain by ``max_brain_ms_per_frame`` of simulated time;
4. read the descending-neuron rates and decode a behaviour;
5. step the gait and push a command to the robot;
6. draw, if the visualiser is on.

Brain time and wall time are tracked separately and the ratio is reported as the
real-time factor. Pretending a 50M-synapse network runs at 1.0x on a laptop GPU
would be a lie; measuring it is more useful.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from ..config import Config
from ..connectome import Connectome, Registry, load_connectome
from ..control.decoder import MotorDecoder
from ..control.injection import InjectionMap
from ..engine.lif import LIFNetwork, resolve_device
from ..robot.gait import GaitEngine
from ..robot.link import RobotLink, make_link
from ..vision.pipeline import Percept, PerceptSource, ScriptedVision, VisionWorker
from ..viz.brain_view import BrainView

__all__ = ["BrainRuntime", "FrameReport", "render_size"]


def render_size(width: int, height: int, max_pixels: int) -> tuple[int, int]:
    """Size to render a ``width`` x ``height`` window at.

    The window's own size, unless that is more than ``max_pixels`` (a 4K
    screen): then the same shape, scaled down, and the window stretches it the
    rest of the way. Same aspect either way, so nothing is distorted.
    """
    width, height = max(int(width), 1), max(int(height), 1)
    if max_pixels > 0 and width * height > max_pixels:
        k = (max_pixels / (width * height)) ** 0.5
        return max(1, int(width * k)), max(1, int(height * k))
    return width, height


@dataclass
class FrameReport:
    """Timing and state for one frame."""

    frame: int = 0
    wall_ms: float = 0.0
    brain_ms: float = 0.0
    spikes: int = 0
    routed_edges: int = 0
    behaviour: str = "IDLE"
    fps: float = 0.0
    realtime_factor: float = 0.0
    sim_ms: float = 0.0
    draw_ms: float = 0.0
    camera_fps: float = 0.0
    rates_hz: dict[str, float] = field(default_factory=dict)
    #: True when the idle reset put the brain back to rest at the end of this frame.
    brain_reset: bool = False


class BrainRuntime:
    """Owns every component and runs the loop."""

    def __init__(
        self,
        cfg: Config,
        *,
        connectome: Connectome | None = None,
        vision: PerceptSource | None = None,
        link: RobotLink | None = None,
        enable_viz: bool | None = None,
        log=print,
    ) -> None:
        self.cfg = cfg
        self.log = log
        self.device = resolve_device(cfg.runtime.device)

        self.connectome = connectome if connectome is not None else load_connectome(cfg, log=log)
        self.registry = Registry(self.connectome)
        self.net = LIFNetwork(self.connectome, cfg.lif, device=self.device, seed=cfg.runtime.seed)
        self.injection = InjectionMap(cfg, self.registry)
        self.injection.attach(self.net)
        self.decoder = MotorDecoder(cfg, self.registry, seed=cfg.runtime.seed)
        self.decoder.to_device(self.device)
        self.gait = GaitEngine(cfg.robot)
        self.link = link if link is not None else make_link(cfg.robot)

        self.vision: PerceptSource = vision if vision is not None else self._make_vision()
        self.view: BrainView | None = None
        if enable_viz if enable_viz is not None else cfg.viz.enabled:
            self.view = BrainView(
                self.connectome,
                cfg.viz,
                threat_indices=self._indices_for(("threat", "loom")),
                food_indices=self._indices_for(("food",)),
                light_indices=self._indices_for(("light",)),
                highlight_indices=self._readout_indices(),
                seed=cfg.runtime.seed,
            )

        self.frame = 0
        self.last_report = FrameReport()
        self.history: list[FrameReport] = []
        self._fps_ema = 0.0
        self._t_start = 0.0
        #: Brain time since any sensory group was last driven, and how many idle
        #: resets have fired (see RuntimeConfig.idle_reset_ms).
        self._undriven_ms = 0.0
        self.resets = 0
        #: Whole-brain rate with nothing but the tonic drive on: the floor the
        #: runaway check is measured against. Tracked rather than configured
        #: because it depends on the connectome and on the tonic rate.
        self._quiet_rate_hz = 0.0
        self._quiet_seen = False
        #: True from rest until the first idle window has passed with nothing but
        #: the tonic drive on; see _idle_reset.
        self._quiet_settling = True

    # -- wiring helpers ------------------------------------------------------------

    def _make_vision(self) -> PerceptSource:
        if not self.cfg.vision.enabled:
            return ScriptedVision()
        try:
            worker = VisionWorker(self.cfg.vision)
            worker.open()
            return worker
        except (ImportError, RuntimeError) as exc:
            self.log(f"camera unavailable ({exc}); falling back to scripted percepts")
            return ScriptedVision()

    def _indices_for(self, drivers: tuple[str, ...]) -> np.ndarray:
        parts = [
            b.selection.indices
            for b in self.injection.bindings
            if any(b.group.driver.startswith(d) for d in drivers) and b.selection.size
        ]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)

    def drive_levels(self) -> dict[str, float]:
        """How hard each sensory input is driven this frame, 0..1.

        The visualiser colours a firing neuron red, green or yellow only while
        the input it is downstream of is actually on.
        """
        levels = {"threat": 0.0, "food": 0.0, "light": 0.0}
        for b in self.injection.bindings:
            if not b.selection.size:
                continue
            driver = b.group.driver
            if driver.startswith(("threat", "loom")):
                key = "threat"
            elif driver.startswith("food"):
                key = "food"
            elif driver.startswith("light"):
                key = "light"
            else:
                continue
            level = b.last_rate_hz / max(b.group.max_rate_hz, 1e-6)
            levels[key] = max(levels[key], float(level))
        return levels

    def _readout_indices(self) -> np.ndarray:
        parts = [s.indices for s in self.decoder.selections.values() if s.size]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)

    # -- lifecycle -------------------------------------------------------------------

    def describe(self) -> str:
        mem = self.net.memory_report()
        lines = [
            f"device        : {self.device}",
            f"connectome    : {self.connectome.summary()}",
            f"brain memory  : {mem['total_mb']:.1f} MB "
            f"(topology {mem['topology_mb']:.1f}, state {mem['state_mb']:.1f}, "
            f"delay ring {mem['delay_ring_mb']:.1f})",
            f"timestep      : {self.cfg.lif.dt_ms} ms, "
            f"{self.cfg.substeps_per_frame} substeps/frame "
            f"= {self.cfg.runtime.max_brain_ms_per_frame:.1f} ms brain time",
            f"delay         : {self.net.delay_steps} steps, "
            f"refractory {self.net.refractory_steps} steps",
            f"vision        : {self.vision.description}",
            self._camera_list(),
            f"robot link    : {self.link.description}",
            f"injection     : {self.injection.n_driven} neurons driven",
            self.injection.report(),
            "readouts:",
            self.decoder.report(),
        ]
        return "\n".join(line for line in lines if line)

    def _camera_list(self) -> str:
        cameras = getattr(self.vision, "cameras", [])
        if len(cameras) < 2:
            return ""
        names = ", ".join(c.label() for c in cameras)
        return f"cameras       : {names}  (press c in the brain window to switch)"

    def start(self) -> None:
        self.vision.start()
        self._t_start = time.perf_counter()

    def stop(self) -> None:
        self.vision.stop()
        self.link.close()

    def __enter__(self) -> BrainRuntime:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- one frame -----------------------------------------------------------------------

    def step(self, dt: float | None = None) -> FrameReport:
        cfg = self.cfg
        t_frame = time.perf_counter()
        dt = dt if dt is not None else max(1.0 / max(cfg.runtime.target_fps, 1e-3), 1e-4)

        percept: Percept = self.vision.latest()
        self.injection.apply(self.net, percept)

        t_sim = time.perf_counter()
        self.net.reset_counters()
        stats = self.net.run(cfg.substeps_per_frame)
        sim_ms = (time.perf_counter() - t_sim) * 1000.0

        rates = self.decoder.read_rates(self.net, stats.brain_ms)
        command = self.decoder.update(rates, dt, t=time.perf_counter() - self._t_start)
        angles = self.gait.step(command, dt)
        self.link.send(command, angles)

        draw_ms = 0.0
        if self.view is not None:
            t_draw = time.perf_counter()
            self.frame_image = self.view.render(
                self.net.snapshot_rates(stats.brain_ms),
                percept=percept,
                command=command,
                hud=self._hud(stats, sim_ms),
                drive=self.drive_levels(),
            )
            draw_ms = (time.perf_counter() - t_draw) * 1000.0

        wall_ms = (time.perf_counter() - t_frame) * 1000.0
        fps = 1000.0 / wall_ms if wall_ms > 0 else 0.0
        self._fps_ema = fps if self._fps_ema == 0.0 else self._fps_ema * 0.9 + fps * 0.1
        self.frame += 1
        report = FrameReport(
            frame=self.frame,
            wall_ms=wall_ms,
            brain_ms=stats.brain_ms,
            spikes=stats.spikes,
            routed_edges=stats.routed_edges,
            behaviour=command.behaviour.value,
            fps=self._fps_ema,
            realtime_factor=stats.brain_ms / wall_ms if wall_ms > 0 else 0.0,
            sim_ms=sim_ms,
            draw_ms=draw_ms,
            camera_fps=percept.camera_fps,
            rates_hz=dict(command.rates_hz),
        )
        report.brain_reset = self._idle_reset(stats)
        self.last_report = report
        return report

    def _idle_reset(self, stats) -> bool:
        """Put the brain back to rest if it keeps firing with nothing driving it.

        Runs after the frame is decoded and drawn, so what this frame did is still
        what gets shown; the next frame starts from rest.
        """
        rt = self.cfg.runtime
        # A tonic group (ambient light) is on all the time and is not a stimulus:
        # the brain counts as undriven while only those are running.
        if any(
            b.last_rate_hz > 0.0 and b.selection.size and b.group.driver != "tonic"
            for b in self.injection.bindings
        ):
            self._undriven_ms = 0.0
            self._quiet_settling = False  # an input since rest: no longer just tonic
            return False
        self._undriven_ms += stats.brain_ms
        mean_hz = (
            stats.spikes / max(self.net.n, 1) / (stats.brain_ms / 1000.0)
            if stats.brain_ms > 0
            else 0.0
        )
        # The quiet level: what the brain does with nothing but the tonic drive.
        # Until the first idle window has passed since rest (start-up or a reset)
        # with no input at all, nothing but the tonic drive can have made any of
        # this activity, so the level just keeps the highest rate seen: the brain
        # is still waking up from rest, and seeding from that first, quiet frame
        # would make the normal tonic rate look like a runaway a moment later.
        # After that it follows the rate down quickly, and up slowly, and up only
        # once a whole idle window has passed since the last input: in the window
        # right after an input, a lock-on the input left behind is exactly what
        # is being looked for, and letting the level climb toward it would hide
        # it (30 frames at 0.05 a frame take in 78% of any step).
        if self._quiet_settling:
            self._quiet_rate_hz = max(self._quiet_rate_hz, mean_hz)
            self._quiet_seen = True
            self._quiet_settling = self._undriven_ms < rt.idle_reset_ms
        elif self._quiet_seen:
            if mean_hz < self._quiet_rate_hz:
                self._quiet_rate_hz += (mean_hz - self._quiet_rate_hz) * 0.2
            elif self._undriven_ms - stats.brain_ms >= rt.idle_reset_ms:
                self._quiet_rate_hz += (mean_hz - self._quiet_rate_hz) * 0.05
        if rt.idle_reset_ms <= 0 or self._undriven_ms < rt.idle_reset_ms or stats.brain_ms <= 0:
            return False
        # Two ways a brain with nothing driving it is not at rest: the whole brain
        # far busier than the tonic drive makes it, or the descending neurons
        # still calling for escape or approach (a loop that can be quiet overall:
        # on FlyWire 783 a light leaves the light DNs at 10-20 Hz for good).
        # With no quiet level measured yet (an input was there from the start),
        # anything above idle_reset_hz counts: a reset then only costs a return
        # to rest, after which the level is measured properly.
        floor = self._quiet_rate_hz * rt.idle_reset_ratio if self._quiet_seen else 0.0
        runaway = mean_hz > max(rt.idle_reset_hz, floor)
        acting = self.decoder.calling_for_action()
        if not (runaway or acting):
            return False
        clock = self.net.brain_time_ms
        self.net.reset_state()
        self.net.brain_time_ms = clock  # brain time keeps running across a reset
        self.resets += 1
        why = (
            f"still firing at {mean_hz:.2f} Hz/neuron (quiet level {self._quiet_rate_hz:.2f})"
            if runaway
            else f"still calling for {self.decoder.behaviour.value} on its own"
        )
        self.log(
            f"frame {self.frame}: brain {why} {self._undriven_ms:.0f} ms after the "
            f"last input; reset to rest (reset #{self.resets})"
        )
        self._quiet_rate_hz = 0.0
        self._quiet_seen = False
        self._quiet_settling = True
        # A full idle window again before the next one: the readouts are smoothed
        # and take a few frames to fall after the reset.
        self._undriven_ms = 0.0
        return True

    def _hud(self, stats, sim_ms: float) -> dict[str, str]:
        return {
            "frame": str(self.frame),
            "fps": f"{self._fps_ema:.1f}",
            "brain": f"{stats.brain_ms:.1f} ms in {sim_ms:.1f} ms "
            f"({stats.brain_ms / sim_ms if sim_ms else 0:.2f}x real time)",
            "spikes": f"{stats.spikes} ({stats.mean_rate_hz / max(self.net.n, 1):.2f} Hz/neuron)",
            "synapses": f"{stats.routed_edges:,} routed",
            "device": str(self.device),
            **({"resets": str(self.resets)} if self.resets else {}),
            # A camera that stopped or was lost: say so where it is seen.
            **({"camera": error} if (error := getattr(self.vision, "error", None)) else {}),
        }

    # -- the loop ----------------------------------------------------------------------------

    def run(self, *, max_frames: int | None = None, show: bool = False) -> list[FrameReport]:
        """Run until ``max_frames``, the window closes, or Ctrl-C."""
        cfg = self.cfg
        limit = max_frames if max_frames is not None else cfg.runtime.max_frames
        target_dt = 1.0 / max(cfg.runtime.target_fps, 1e-3)
        window = "flybrain"
        cv2 = None
        if show:
            from ..vision.detectors import require_cv2

            cv2 = require_cv2()
            self._open_window(cv2, window)

        reports: list[FrameReport] = []
        last = time.perf_counter()
        try:
            while True:
                now = time.perf_counter()
                report = self.step(dt=now - last)
                last = now
                reports.append(report)
                if cfg.runtime.stats_every and self.frame % cfg.runtime.stats_every == 0:
                    self.log(
                        f"frame {report.frame:>6} {report.behaviour:<6} "
                        f"{report.fps:5.1f} fps  sim {report.sim_ms:6.1f} ms  "
                        f"draw {report.draw_ms:5.1f} ms  "
                        f"rtf {report.realtime_factor:5.2f}x  "
                        f"spikes {report.spikes:>6}"
                    )
                if show and cv2 is not None and getattr(self, "frame_image", None) is not None:
                    cv2.imshow(window, self.frame_image)
                    key = cv2.waitKey(1) & 0xFF
                    if ord("A") <= key <= ord("Z"):
                        key += 32  # Caps Lock or Shift: Q, C, B, F work too
                    if key in (27, ord("q")):
                        break
                    if key == ord("c") and isinstance(self.vision, VisionWorker):
                        self.log(f"camera: {self.vision.switch_camera()}")
                    if key == ord("b") and self.view is not None:
                        vivid = self.view.toggle_vivid()
                        self.log("colours: " + ("bright (outdoor)" if vivid else "indoor"))
                    if key == ord("f") and cfg.viz.resizable:
                        self._toggle_fullscreen(cv2, window)
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if cfg.viz.resizable:
                        self._follow_window(cv2, window)
                if isinstance(self.vision, ScriptedVision) and self.vision.finished:
                    break
                if limit and self.frame >= limit:
                    break
                # Give the camera thread air when the brain finished early.
                slack = target_dt - (time.perf_counter() - now)
                if slack > 0:
                    time.sleep(slack)
        except KeyboardInterrupt:
            self.log("interrupted")
        finally:
            if show and cv2 is not None:
                cv2.destroyAllWindows()
        self.history = reports
        return reports

    # -- window ----------------------------------------------------------------------------------

    def _open_window(self, cv2, window: str) -> None:
        """A resizable window the view fills, or the old fixed one."""
        viz = self.cfg.viz
        self._pending_size: tuple[int, int] | None = None
        if not viz.resizable:
            cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
            return
        # WINDOW_NORMAL lets the user resize and maximise; the view then renders
        # at the window's own size (see _follow_window), so nothing is stretched
        # and there are no black bars.
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, viz.width, viz.height)
        self._fullscreen = False
        if viz.fullscreen:
            self._toggle_fullscreen(cv2, window)

    def _toggle_fullscreen(self, cv2, window: str) -> None:
        self._fullscreen = not getattr(self, "_fullscreen", False)
        mode = cv2.WINDOW_FULLSCREEN if self._fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, mode)
        self.log("fullscreen " + ("on (press f again to leave)" if self._fullscreen else "off"))

    def _follow_window(self, cv2, window: str) -> None:
        """Re-lay the view out when the window's drawing area changes size.

        A new size is taken once it has been seen on two frames running, so a
        window being dragged is not re-laid out on every intermediate size.
        """
        if self.view is None:
            return
        try:
            _, _, width, height = cv2.getWindowImageRect(window)
        except cv2.error:  # pragma: no cover - backend without the call
            return
        if width <= 0 or height <= 0:
            return
        target = render_size(width, height, self.cfg.viz.max_render_pixels)
        if target == self.view.size:
            self._pending_size = None
            return
        if self._pending_size != target:
            self._pending_size = target
            return
        self.view.resize(*target)
        self._pending_size = None

    # -- summary -------------------------------------------------------------------------------

    def summarise(self, reports: list[FrameReport]) -> str:
        if not reports:
            return "no frames"
        wall = np.array([r.wall_ms for r in reports], dtype=np.float64)
        sim = np.array([r.sim_ms for r in reports], dtype=np.float64)
        draw = np.array([r.draw_ms for r in reports], dtype=np.float64)
        rtf = np.array([r.realtime_factor for r in reports], dtype=np.float64)
        spikes = np.array([r.spikes for r in reports], dtype=np.float64)
        modes: dict[str, int] = {}
        for r in reports:
            modes[r.behaviour] = modes.get(r.behaviour, 0) + 1
        mode_text = ", ".join(
            f"{k} {v / len(reports) * 100:.0f}%" for k, v in sorted(modes.items())
        )
        peak = ""
        if self.device.type == "cuda":  # pragma: no cover - needs a GPU
            # torch's own peak, then the whole card (every process, the CUDA
            # context and the display included), which is what the 6 GB ceiling
            # on a laptop actually applies to.
            free, total = torch.cuda.mem_get_info(self.device)
            peak = (
                f"\n  peak VRAM       : {torch.cuda.max_memory_allocated() / 1e6:.0f} MB "
                f"allocated, {torch.cuda.max_memory_reserved() / 1e6:.0f} MB reserved by torch"
                f"\n  card memory     : {(total - free) / 2**30:.2f} of "
                f"{total / 2**30:.2f} GiB in use (all processes)"
            )
        return (
            f"frames            : {len(reports)}\n"
            f"  wall / frame    : {wall.mean():.1f} ms (p95 {np.percentile(wall, 95):.1f})\n"
            f"  brain sim       : {sim.mean():.1f} ms\n"
            f"  draw            : {draw.mean():.1f} ms\n"
            f"  fps             : {1000.0 / max(wall.mean(), 1e-6):.1f}\n"
            f"  real-time factor: {rtf.mean():.2f}x "
            f"({self.cfg.runtime.max_brain_ms_per_frame:.0f} ms brain per frame)\n"
            f"  spikes / frame  : {spikes.mean():.0f}\n"
            f"  behaviour       : {mode_text}\n"
            f"  idle resets     : {sum(r.brain_reset for r in reports)}{peak}"
        )
