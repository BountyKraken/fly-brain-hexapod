"""Typed configuration tree, loaded from TOML.

One config object is threaded through the whole app so that every tunable lives
in one file instead of being scattered as magic numbers. Nested dataclasses are
built recursively from the parsed TOML, unknown keys raise instead of being
silently ignored (a typo in a config is a bug, not a shrug).
"""

from __future__ import annotations

import dataclasses
import sys
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):  # pragma: no cover - trivial branch
    import tomllib
else:  # pragma: no cover - trivial branch
    import tomli as tomllib

__all__ = [
    "Config",
    "ConnectomeConfig",
    "DecoderConfig",
    "InjectionConfig",
    "InjectionGroup",
    "LIFConfig",
    "LightDetectorConfig",
    "Readout",
    "RobotConfig",
    "RuntimeConfig",
    "SyntheticConfig",
    "VisionConfig",
    "VizConfig",
    "load_config",
]


# --------------------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------------------


@dataclass
class RuntimeConfig:
    """Top-level loop behaviour."""

    device: str = "auto"  # auto | cpu | cuda
    seed: int = 0
    target_fps: float = 30.0
    #: Hard cap on simulated brain time per frame. The brain runs in 0.1 ms steps;
    #: at 30 FPS a real-time brain needs 33.3 ms of simulation per frame. On a
    #: 6 GB laptop GPU that is usually not reachable for the full connectome, so we
    #: simulate a capped slice and report the honest real-time factor instead of lying.
    max_brain_ms_per_frame: float = 10.0
    #: Stop after N frames (0 = run until the window is closed / Ctrl-C).
    max_frames: int = 0
    stats_every: int = 30
    #: Put the brain back to rest once no sensory group has been driven for this
    #: much brain time and it is still firing on its own (0 = never). The full
    #: FlyWire brain can fall into self-sustaining activity (mushroom body and
    #: antennal lobe locking each other on) that silences the escape neurons;
    #: the model has no spontaneous activity, so firing with no input that
    #: outlasts this window is that state, not a response to anything. The
    #: descending neurons still calling for escape or approach after the window
    #: counts too (a light can leave the light DNs on at a near-normal rate).
    idle_reset_ms: float = 300.0
    #: Whole-brain mean rate (Hz per neuron) that counts as "still firing".
    idle_reset_hz: float = 0.01
    #: A tonic drive (the ambient-light group behind the explore state) keeps the
    #: brain firing all the time, so "still firing" is measured against that
    #: baseline too: the brain is reset only when it is also this many times
    #: busier than it is when nothing but the tonic drive is on.
    idle_reset_ratio: float = 4.0


@dataclass
class SyntheticConfig:
    """Parameters for the stand-in connectome used for tests and dry runs."""

    n_neurons: int = 4096
    #: Mean number of outgoing partners per neuron.
    out_degree: float = 24.0
    #: Synapses per connection are drawn from a log-normal and clipped here.
    syn_count_mean: float = 6.0
    syn_count_max: int = 60
    inhibitory_fraction: float = 0.25
    #: Neurons per sensory / descending population (per side).
    population_size: int = 24
    #: Strength of the hard-wired reflex arcs, in synapses per pair at the
    #: reference population size. The arcs are tuned at 3; raising it drives the
    #: descending neurons harder, lowering it below ~2 stops them firing at all.
    reflex_syn_count: float = 3.0


@dataclass
class ConnectomeConfig:
    """Where the brain comes from and how it is packed into memory."""

    #: "cache" loads the .npz built by `flybrain build`; "synthetic" generates one.
    source: str = "auto"  # auto | cache | synthetic
    cache: str = "data/cache/flywire_783.npz"
    #: fp16 halves VRAM for the weight vector and costs nothing in accuracy here:
    #: weights are (synapse count x 0.275 mV) and quantised anyway.
    weight_dtype: str = "float16"  # float16 | float32
    #: Refuse to load a connectome whose packed size exceeds this, so a bad cache
    #: cannot OOM a 6 GB card halfway through a run.
    vram_budget_mb: float = 512.0
    #: Drop connections with fewer synapses than this (FlyWire Codex default is 5).
    min_syn_count: int = 5
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)


@dataclass
class LIFConfig:
    """Leaky integrate-and-fire parameters.

    Defaults are the whole-brain model of Shiu et al. 2024 (Nature 634:210-219).
    See docs/model.md for the per-value citation.
    """

    dt_ms: float = 0.1
    v_rest_mv: float = -52.0
    v_reset_mv: float = -52.0
    v_threshold_mv: float = -45.0
    tau_m_ms: float = 20.0
    tau_syn_ms: float = 5.0
    refractory_ms: float = 2.2
    delay_ms: float = 1.8
    #: Voltage added to the conductance term per synapse of a firing partner.
    w_syn_mv: float = 0.275
    #: A Poisson drive event is worth this many synapses (250 x 0.275 = 68.75 mV).
    poisson_gain: float = 250.0
    #: Shiu et al. treat glutamatergic neurons as inhibitory; flip to test sensitivity.
    glutamate_inhibitory: bool = True
    #: "gather" touches only the synapses of neurons that actually spiked (fast when
    #: firing is sparse, which it is). "spmv" does a full sparse matrix-vector product.
    router: str = "gather"  # gather | spmv
    #: Cap on spikes routed per step; prevents a runaway from locking the GPU.
    max_active_per_step: int = 0  # 0 = unlimited
    #: On CUDA, replay each block of integration steps as one captured CUDA graph.
    #: The per-step work is ~20 tiny kernels, so without graphs a laptop GPU spends
    #: its time launching kernels rather than running them. Off = plain eager mode.
    cuda_graphs: bool = True


@dataclass
class PersonDetectorConfig:
    #: motion = MOG2 background subtraction (no model file, works everywhere)
    #: hog    = HOG+SVM people detector (OpenCV 4.x only; removed in OpenCV 5)
    #: yunet  = FaceDetectorYN, needs an ONNX model (see docs/hardware.md)
    backend: str = "motion"
    model_path: str = ""
    min_area_frac: float = 0.012
    min_aspect: float = 0.8  # height / width of a standing person
    score_threshold: float = 0.6
    #: Fractional area growth per second that counts as a full-strength loom.
    loom_rate_full: float = 1.2
    history: int = 200
    var_threshold: float = 32.0
    #: Frames in a row a blob must be seen before it counts. A flicker of
    #: background noise does not survive this; a person walking in does.
    min_frames: int = 3
    #: How far a blob's centre may jump between frames (fraction of the frame
    #: width) and still count as the same object. A jump further than this is a
    #: new object, so its size change is not read as looming.
    track_radius: float = 0.3
    #: Time constant of the smoothing applied to the blob's area before the
    #: growth rate is taken. Raw areas jitter by tens of percent a frame, which
    #: reads as a violent loom; over this window only real approach survives.
    area_tau_s: float = 0.25
    #: Share of the threat signal that is "something is there" rather than
    #: "something is coming at me". The rest is the looming cue.
    presence_weight: float = 0.3


@dataclass
class FoodDetectorConfig:
    """Green-blob detector. HSV in OpenCV units: H 0-179, S/V 0-255."""

    hue_low: int = 38
    hue_high: int = 85
    sat_min: int = 70
    val_min: int = 50
    min_area_frac: float = 0.004
    #: Area fraction that saturates the food signal.
    full_area_frac: float = 0.09
    blur: int = 5
    open_kernel: int = 5


@dataclass
class LightDetectorConfig:
    """Bright-spot detector: a lamp, a window, a torch, the sun.

    Deliberately not "the brightest thing in the picture": in a dim room that
    would be somebody's shirt. A pixel has to be near-white *and* far brighter
    than the rest of the frame before it counts.
    """

    #: Absolute brightness (0-255 on HSV V) a pixel needs to count as bright.
    val_min: int = 225
    #: How far above the frame's own median brightness a pixel must also be, in
    #: the same units. Keeps a well-lit wall from reading as a light source.
    above_median: int = 70
    #: Highest saturation a bright pixel may have. A light source is close to
    #: white; a saturated bright patch is a coloured object.
    sat_max: int = 90
    min_area_frac: float = 0.0015
    #: Area fraction that saturates the light signal.
    full_area_frac: float = 0.05
    blur: int = 5
    open_kernel: int = 3


@dataclass
class VisionConfig:
    enabled: bool = True
    #: -1 = auto: the built-in or USB webcam, ahead of virtual cameras such as a
    #: phone over Phone Link. A number opens that camera (OpenCV's MSMF order on
    #: Windows, listed when the run starts).
    camera_index: int = -1
    #: Open the camera whose name contains this (case-insensitive); overrides
    #: camera_index. Empty = not used.
    camera_name: str = ""
    width: int = 640
    height: int = 480
    fps: int = 30
    flip_horizontal: bool = True
    #: Downscale before detection; detection does not need full resolution.
    process_width: int = 320
    #: Exponential smoothing applied to a falling percept channel (0 = none,
    #: 0.9 = heavy): weight kept on the previous value.
    smoothing: float = 0.6
    #: Smoothing applied to a *rising* channel. Higher than the falling one on
    #: purpose: a threat has to last about a fifth of a second before the brain
    #: sees it at full strength, so a flicker does not throw the robot into
    #: escape, while the signal still drops promptly once the scene is quiet.
    rise_smoothing: float = 0.86
    person: PersonDetectorConfig = field(default_factory=PersonDetectorConfig)
    food: FoodDetectorConfig = field(default_factory=FoodDetectorConfig)
    light: LightDetectorConfig = field(default_factory=LightDetectorConfig)


@dataclass
class InjectionGroup:
    """A population of neurons driven by one percept channel."""

    name: str
    #: Glob patterns matched against the annotation columns below.
    cell_types: list[str] = field(default_factory=list)
    super_classes: list[str] = field(default_factory=list)
    cell_classes: list[str] = field(default_factory=list)
    #: Explicit FlyWire root IDs, for populations with no usable annotation.
    root_ids: list[int] = field(default_factory=list)
    side: str = "any"  # any | left | right | center
    #: Percept channel: threat, threat_left, threat_right, loom,
    #: food, food_left, food_right, light, light_left, light_right, tonic.
    driver: str = "tonic"
    base_rate_hz: float = 0.0
    max_rate_hz: float = 150.0
    #: Gate: the driver must exceed this before the group gets anything.
    threshold: float = 0.02


@dataclass
class InjectionConfig:
    groups: list[InjectionGroup] = field(default_factory=list)


@dataclass
class Readout:
    """A descending-neuron population whose firing rate drives one motor channel."""

    name: str
    cell_types: list[str] = field(default_factory=list)
    root_ids: list[int] = field(default_factory=list)
    side: str = "any"
    #: Rate (Hz) that counts as this readout being fully on.
    full_rate_hz: float = 60.0


@dataclass
class DecoderConfig:
    readouts: list[Readout] = field(default_factory=list)
    #: Exponential smoothing of readout rates across frames. The per-frame rate
    #: covers only a few milliseconds of brain time and is heavily quantised, so
    #: this is doing real work, not cosmetics.
    smoothing: float = 0.8
    escape_on: float = 0.45
    escape_off: float = 0.2
    forage_on: float = 0.3
    forage_off: float = 0.12
    #: Minimum time to stay in a behaviour before switching out of it.
    min_dwell_s: float = 0.2
    #: Escape overrides everything for at least this long once triggered.
    escape_hold_s: float = 1.0
    turn_gain: float = 1.4
    forward_gain: float = 1.0
    #: With no threat and no food, wander and look around (EXPLORE) instead of
    #: standing still (IDLE). A fly does not switch off between stimuli.
    explore: bool = True
    #: Walking speed while exploring, 0..1 of full.
    explore_speed: float = 0.35
    #: Largest wander turn, 0..1. The heading drifts at random (an
    #: Ornstein-Uhlenbeck process) and is nudged by the steering neurons.
    explore_turn: float = 0.55
    #: How long a wander heading lasts before it drifts somewhere else, seconds.
    explore_turn_s: float = 1.5


@dataclass
class RobotConfig:
    #: print = log to stdout, udp = JSON datagrams, null = discard
    link: str = "print"
    host: str = "192.168.4.1"
    port: int = 8888
    send_hz: float = 30.0
    #: Send 18 joint angles instead of the high-level command.
    send_joint_angles: bool = False
    #: Gait geometry (degrees).
    stride_deg: float = 22.0
    lift_deg: float = 18.0
    stance_deg: float = 12.0
    base_step_hz: float = 1.6
    escape_step_hz: float = 3.2


@dataclass
class VizConfig:
    enabled: bool = True
    #: Starting window size. 1280 x 720 leaves room for the brain beside the HUD;
    #: at 900 x 700 the HUD panel darkened the top of the left optic lobe, so a
    #: threat on the left showed dimmer than one on the right.
    width: int = 1280
    height: int = 720
    #: Projection plane of the static camera. NO rotation, ever: the camera is
    #: fixed on purpose so the brain is legible frame to frame.
    projection: str = "xy"  # xy | xz | yz
    #: FlyWire's y axis already points down (ventral), which is image-down, so
    #: the frontal "xy" view needs no flip.
    flip_vertical: bool = False
    #: "anatomical": every neuron grey at rest, lit green or red by which pathway
    #: (food or threat) it belongs to once it fires, with a soft glow over the
    #: active region. "classic": the original fixed-colour population view.
    style: str = "anatomical"
    #: Brightness of one resting neuron (0-1). Overlapping neurons add up, so
    #: dense neuropils read as lighter grey and the brain's shape shows at rest.
    rest_level: float = 0.4
    #: Strength of the regional glow under active neurons (0 turns it off).
    glow: float = 1.6
    #: How hard an active neuron's red or green is pushed (1 = its plain colour).
    #: Above 1, moderately active neurons already reach full colour and the grey
    #: under them is pulled out, so active regions stay vivid in bright light.
    active_gain: float = 2.2
    #: How quickly active neurons fill their region's glow (the original look
    #: used 6). Higher lights a region from fewer active neurons; the curve
    #: saturates, so it never blows out. Press b in the brain window to switch
    #: between these values and the original indoor look.
    glow_sensitivity: float = 16.0
    #: Synaptic hops out from the injected populations used to decide which
    #: neurons count as food or threat pathway.
    pathway_hops: int = 2
    #: Share of a pathway's peak reach a neuron needs to count as on it.
    pathway_min_share: float = 1e-3
    #: Draw only the parts of the brain that have a mirror partner on the other
    #: side. FlyWire's left lamina bulges out below the left optic lobe while the
    #: right one sits flat against it, which reads as the left side bleeding
    #: dots; this trims it so both halves match. The neurons are still simulated.
    symmetric: bool = True
    dot_size: int = 1
    #: Highlighted populations (injection groups / readouts) get a bigger dot.
    highlight_dot_size: int = 3
    #: Activity decay per frame for the glow (0.0 = instant off, 0.9 = long trails).
    trail: float = 0.78
    #: Firing rate (Hz) that maps to full brightness.
    full_rate_hz: float = 80.0
    #: Draw at most this many neurons (random, stable subsample) to keep the
    #: visualiser off the critical path on a 139k-neuron brain.
    max_points: int = 60000
    show_camera: bool = True
    camera_inset_width: int = 260
    #: Let the window be resized, maximised and made fullscreen (f key); the
    #: view re-lays itself out to fill it. False = the old fixed-size window.
    resizable: bool = True
    #: Start fullscreen.
    fullscreen: bool = False
    #: Largest frame actually rendered. A bigger window (4K) gets a frame of the
    #: same shape scaled down, stretched by the window, to keep the frame rate.
    max_render_pixels: int = 2_400_000


@dataclass
class Config:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    connectome: ConnectomeConfig = field(default_factory=ConnectomeConfig)
    lif: LIFConfig = field(default_factory=LIFConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    injection: InjectionConfig = field(default_factory=InjectionConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    viz: VizConfig = field(default_factory=VizConfig)
    #: Path the config was loaded from, for provenance in logs and benchmarks.
    source_path: str = ""

    # -- derived helpers ---------------------------------------------------------------

    @property
    def delay_steps(self) -> int:
        return max(1, round(self.lif.delay_ms / self.lif.dt_ms))

    @property
    def refractory_steps(self) -> int:
        return max(0, round(self.lif.refractory_ms / self.lif.dt_ms))

    @property
    def substeps_per_frame(self) -> int:
        return max(1, round(self.runtime.max_brain_ms_per_frame / self.lif.dt_ms))


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


class ConfigError(ValueError):
    """Raised for a malformed config file."""


def _is_dataclass_type(tp: Any) -> bool:
    return isinstance(tp, type) and dataclasses.is_dataclass(tp)


def _list_item_type(tp: Any) -> Any | None:
    if typing.get_origin(tp) is list:
        args = typing.get_args(tp)
        return args[0] if args else None
    return None


def _build(cls: type, data: Any, path: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{path or 'config'}: expected a table, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ConfigError(
            f"{path or 'config'}: unknown key(s) {unknown}; valid keys: {sorted(names)}"
        )
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        tp = hints[key]
        child = f"{path}.{key}" if path else key
        item_tp = _list_item_type(tp)
        if _is_dataclass_type(tp):
            kwargs[key] = _build(tp, value, child)
        elif item_tp is not None and _is_dataclass_type(item_tp):
            if not isinstance(value, list):
                raise ConfigError(f"{child}: expected a list of tables")
            kwargs[key] = [_build(item_tp, v, f"{child}[{i}]") for i, v in enumerate(value)]
        else:
            kwargs[key] = value
    try:
        return cls(**kwargs)
    except TypeError as exc:  # missing required field
        raise ConfigError(f"{path or 'config'}: {exc}") from exc


def _coerce(text: str) -> Any:
    low = text.lower()
    if low in {"true", "false"}:
        return low == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    """Apply ``section.key=value`` strings, as handed in on the command line."""
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"override {item!r} is not of the form section.key=value")
        dotted, raw = item.split("=", 1)
        parts = dotted.split(".")
        target: Any = cfg
        for part in parts[:-1]:
            if not hasattr(target, part):
                raise ConfigError(f"override {item!r}: no section {part!r}")
            target = getattr(target, part)
        leaf = parts[-1]
        if not hasattr(target, leaf):
            raise ConfigError(f"override {item!r}: no key {leaf!r}")
        current = getattr(target, leaf)
        value = _coerce(raw)
        if isinstance(current, bool) and not isinstance(value, bool):
            value = str(value).lower() in {"1", "yes", "on"}
        elif isinstance(current, float) and isinstance(value, int):
            value = float(value)
        elif isinstance(current, str):
            # A text field stays text: camera_name=920 means "C920", not 920.
            value = raw
        setattr(target, leaf, value)
    return cfg


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load a config file (TOML), falling back to the dataclass defaults."""
    if path is None:
        cfg = Config()
    else:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"config file not found: {p}")
        with p.open("rb") as fh:
            raw = tomllib.load(fh)
        cfg = _build(Config, raw, "")
        cfg.source_path = str(p)
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    return cfg
