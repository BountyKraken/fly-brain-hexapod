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

__all__ = ["BrainRuntime", "FrameReport"]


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
        self.decoder = MotorDecoder(cfg, self.registry)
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
        if any(b.last_rate_hz > 0.0 and b.selection.size for b in self.injection.bindings):
            self._undriven_ms = 0.0
            return False
        self._undriven_ms += stats.brain_ms
        if rt.idle_reset_ms <= 0 or self._undriven_ms < rt.idle_reset_ms or stats.brain_ms <= 0:
            return False
        mean_hz = stats.spikes / max(self.net.n, 1) / (stats.brain_ms / 1000.0)
        if mean_hz <= rt.idle_reset_hz:
            return False
        clock = self.net.brain_time_ms
        self.net.reset_state()
        self.net.brain_time_ms = clock  # brain time keeps running across a reset
        self.resets += 1
        self.log(
            f"frame {self.frame}: brain still firing at {mean_hz:.2f} Hz/neuron "
            f"{self._undriven_ms:.0f} ms after the last input; reset to rest "
            f"(reset #{self.resets})"
        )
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
        }

    # -- the loop ----------------------------------------------------------------------------

    def run(self, *, max_frames: int | None = None, show: bool = False) -> list[FrameReport]:
        """Run until ``max_frames``, the window closes, or Ctrl-C."""
        cfg = self.cfg
        limit = max_frames if max_frames is not None else cfg.runtime.max_frames
        target_dt = 1.0 / max(cfg.runtime.target_fps, 1e-3)
        window = "flybrain" if show else None
        cv2 = None
        if show:
            from ..vision.detectors import require_cv2

            cv2 = require_cv2()
            cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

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
                    if key in (27, ord("q")):
                        break
                    if key == ord("c") and isinstance(self.vision, VisionWorker):
                        label = self.vision.switch_camera()
                        self.log(f"camera: {label or 'no other camera to switch to'}")
                    if key == ord("b") and self.view is not None:
                        vivid = self.view.toggle_vivid()
                        self.log("colours: " + ("bright (outdoor)" if vivid else "indoor"))
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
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
