"""Descending-neuron firing rates -> a motor command.

In the fly, the brain's only output to the legs is ~1,300 descending neurons
through the neck connective, so this is where the model hands over: a few named
DN populations, their smoothed firing rates, and a small state machine with
hysteresis on top.

Hysteresis matters. Raw rates cross any single threshold several times a second,
and a robot that switches gait on every crossing just vibrates. Each behaviour
has a separate on and off threshold plus a minimum dwell time, and escape, once
triggered, holds for a fixed window the way a real escape response does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import torch

from ..config import Config, DecoderConfig
from ..connectome.registry import NeuronSelection, Registry
from ..engine.lif import LIFNetwork

__all__ = ["Behaviour", "MotorCommand", "MotorDecoder"]


class Behaviour(str, Enum):
    #: Standing still. Only used when ``decoder.explore`` is off.
    IDLE = "IDLE"
    #: Nothing to run from or walk to: wander and look around.
    EXPLORE = "EXPLORE"
    FORAGE = "FORAGE"
    ESCAPE = "ESCAPE"


@dataclass
class MotorCommand:
    """What the body should do. ``forward`` and ``turn`` are -1..1."""

    behaviour: Behaviour = Behaviour.IDLE
    forward: float = 0.0
    turn: float = 0.0
    #: Strength of the winning drive, 0..1; the gait uses it as a speed scale.
    intensity: float = 0.0
    #: Smoothed readout rates in Hz, by name.
    rates_hz: dict[str, float] = field(default_factory=dict)
    #: Normalised readout levels, 0..1.
    levels: dict[str, float] = field(default_factory=dict)
    #: While approaching: what is being approached, "food" or "light". Empty
    #: otherwise. The behaviour is FORAGE either way.
    target: str = ""
    t: float = 0.0

    def as_dict(self) -> dict:
        return {
            "behaviour": self.behaviour.value,
            "forward": round(self.forward, 4),
            "turn": round(self.turn, 4),
            "intensity": round(self.intensity, 4),
            "rates_hz": {k: round(v, 2) for k, v in self.rates_hz.items()},
        }


class MotorDecoder:
    """Turns DN population rates into a stable behavioural command."""

    #: Readout names with a meaning the decoder understands. Anything else is
    #: still reported (useful on the HUD) but does not steer the body.
    ESCAPE_KEYS = ("escape",)
    #: "feed" is the sugar-driven descending drive. In the real connectome sugar
    #: on the proboscis does not reach the walking DNs at all (see docs/model.md),
    #: so without it the robot would never forage on the real brain.
    FORWARD_KEYS = ("forward", "walk", "feed", "light")
    TURN_LEFT_KEYS = ("turn_left", "steer_left", "feed_left", "light_left")
    TURN_RIGHT_KEYS = ("turn_right", "steer_right", "feed_right", "light_right")
    #: What the robot is walking toward, by the readouts that say so. Both mean
    #: "approach" and share the FORAGE state; this only decides what the HUD
    #: calls it and which colour it uses.
    APPROACH_KEYS = {
        "food": ("feed", "feed_left", "feed_right", "forward", "walk"),
        "light": ("light", "light_left", "light_right"),
    }
    #: Optional: a left/right split of the escape drive, used to pick which way
    #: to run. Without them the robot simply backs straight off.
    ESCAPE_LEFT_KEYS = ("escape_left",)
    ESCAPE_RIGHT_KEYS = ("escape_right",)

    def __init__(self, cfg: Config | DecoderConfig, registry: Registry, seed: int = 0) -> None:
        self.cfg = cfg.decoder if isinstance(cfg, Config) else cfg
        self.registry = registry
        self.selections: dict[str, NeuronSelection] = {}
        self._index: dict[str, torch.Tensor] = {}
        self._full_rate: dict[str, float] = {}
        for readout in self.cfg.readouts:
            sel = registry.for_readout(readout)
            self.selections[readout.name] = sel
            self._index[readout.name] = torch.from_numpy(sel.indices)
            self._full_rate[readout.name] = max(readout.full_rate_hz, 1e-6)

        self.smoothed: dict[str, float] = dict.fromkeys(self.selections, 0.0)
        self.behaviour = self._resting
        self._since_switch = 0.0
        self._escape_timer = 0.0
        #: Wander heading while exploring, -1..1, and its own seeded noise so a
        #: run is repeatable.
        self.wander = 0.0
        self._rng = np.random.default_rng(seed)
        self.command = MotorCommand(behaviour=self.behaviour)

    @property
    def _resting(self) -> Behaviour:
        """What the body does when nothing calls for anything else."""
        return Behaviour.EXPLORE if self.cfg.explore else Behaviour.IDLE

    # -- setup -------------------------------------------------------------------

    def to_device(self, device: torch.device | str) -> None:
        self._index = {k: v.to(device) for k, v in self._index.items()}

    @property
    def index_map(self) -> dict[str, torch.Tensor]:
        return self._index

    def report(self) -> str:
        return self.registry.report(list(self.selections.values()))

    # -- per-frame ---------------------------------------------------------------

    def read_rates(self, net: LIFNetwork, window_ms: float) -> dict[str, float]:
        return net.population_rates(self._index, window_ms)

    def update(self, rates_hz: dict[str, float], dt: float, t: float = 0.0) -> MotorCommand:
        """Advance the decoder by one frame."""
        a = float(np.clip(self.cfg.smoothing, 0.0, 0.99))
        levels: dict[str, float] = {}
        #: The same, not capped at 1. Left and right are compared on these: on the
        #: real brain a strong threat or food drives both sides past full_rate_hz
        #: (DNp01 at 130-200 Hz a side), and capped levels would then read 1.0 vs
        #: 1.0 and never turn, though one side is clearly louder.
        steer: dict[str, float] = {}
        for name in self.selections:
            raw = float(rates_hz.get(name, 0.0))
            self.smoothed[name] = self.smoothed[name] * a + raw * (1 - a)
            steer[name] = max(self.smoothed[name] / self._full_rate[name], 0.0)
            levels[name] = min(steer[name], 1.0)

        escape = self._best(levels, self.ESCAPE_KEYS)
        forward = self._best(levels, self.FORWARD_KEYS)
        left = self._best(levels, self.TURN_LEFT_KEYS)
        right = self._best(levels, self.TURN_RIGHT_KEYS)
        forage = max(forward, left, right)
        steer_left = self._best(steer, self.TURN_LEFT_KEYS)
        steer_right = self._best(steer, self.TURN_RIGHT_KEYS)

        self._since_switch += dt
        self._escape_timer = max(0.0, self._escape_timer - dt)

        target = self._next_behaviour(escape, forage)
        if target is not self.behaviour and self._since_switch >= self.cfg.min_dwell_s:
            self.behaviour = target
            self._since_switch = 0.0

        turn = float(np.clip((steer_right - steer_left) * self.cfg.turn_gain, -1.0, 1.0))
        if self.behaviour is Behaviour.ESCAPE:
            # Escape: back off at full speed, veering away from the loudest side.
            esc_left = self._best(steer, self.ESCAPE_LEFT_KEYS)
            esc_right = self._best(steer, self.ESCAPE_RIGHT_KEYS)
            away = float(np.clip((esc_left - esc_right) * self.cfg.turn_gain, -1.0, 1.0))
            cmd = MotorCommand(
                behaviour=Behaviour.ESCAPE,
                forward=-1.0,
                turn=away if (esc_left or esc_right) else -turn,
                intensity=max(escape, 0.35),
            )
        elif self.behaviour is Behaviour.FORAGE:
            cmd = MotorCommand(
                behaviour=Behaviour.FORAGE,
                forward=float(np.clip(forward * self.cfg.forward_gain, 0.0, 1.0)),
                turn=turn,
                intensity=forage,
                target=self._target(levels),
            )
        elif self.behaviour is Behaviour.EXPLORE:
            # Slow walk on a drifting heading. Whatever the steering neurons are
            # saying is added on top, so the brain can still pull the walk.
            wander = self._wander(dt) * self.cfg.explore_turn
            speed = float(np.clip(self.cfg.explore_speed, 0.0, 1.0))
            cmd = MotorCommand(
                behaviour=Behaviour.EXPLORE,
                forward=speed,
                turn=float(np.clip(wander + turn, -1.0, 1.0)),
                intensity=speed,
            )
        else:
            cmd = MotorCommand(behaviour=Behaviour.IDLE, forward=0.0, turn=0.0, intensity=0.0)

        cmd.rates_hz = dict(self.smoothed)
        cmd.levels = levels
        cmd.t = t
        self.command = cmd
        return cmd

    def calling_for_action(self) -> bool:
        """Whether the readouts, as of the last update, are by themselves loud
        enough to hold escape or approach on (above the off thresholds).

        With no input on, this is the brain locked in a loop of its own: on the
        real connectome a light or food can leave the light / feeding DNs firing
        for good, which keeps the robot "approaching" nothing and drowns out the
        giant fibre when a real threat comes. The runtime resets the brain then.
        """
        levels = self.command.levels
        escape = self._best(levels, self.ESCAPE_KEYS)
        forage = max(
            self._best(levels, self.FORWARD_KEYS),
            self._best(levels, self.TURN_LEFT_KEYS),
            self._best(levels, self.TURN_RIGHT_KEYS),
        )
        return escape > self.cfg.escape_off or forage > self.cfg.forage_off

    def _target(self, levels: dict[str, float]) -> str:
        """Which approach drive is loudest: "food", "light", or neither."""
        best, name = 0.0, ""
        for target, keys in self.APPROACH_KEYS.items():
            level = self._best(levels, keys)
            if level > best:
                best, name = level, target
        return name

    def _wander(self, dt: float) -> float:
        """Advance the wander heading: mean-reverting noise, kept within -1..1."""
        tau = max(float(self.cfg.explore_turn_s), 1e-3)
        dt = max(float(dt), 0.0)
        # Stationary spread of about 0.5, so the heading spends most of its time
        # in a gentle curve and now and then swings into a proper turn.
        noise = self._rng.normal() * 0.5 * np.sqrt(2.0 * dt / tau)
        self.wander = float(np.clip(self.wander * (1.0 - dt / tau) + noise, -1.0, 1.0))
        return self.wander

    def _next_behaviour(self, escape: float, forage: float) -> Behaviour:
        current = self.behaviour
        if escape >= self.cfg.escape_on:
            self._escape_timer = self.cfg.escape_hold_s
            return Behaviour.ESCAPE
        if current is Behaviour.ESCAPE and (
            self._escape_timer > 0.0 or escape > self.cfg.escape_off
        ):
            return Behaviour.ESCAPE
        if forage >= self.cfg.forage_on:
            return Behaviour.FORAGE
        if current is Behaviour.FORAGE and forage > self.cfg.forage_off:
            return Behaviour.FORAGE
        return self._resting

    @staticmethod
    def _best(levels: dict[str, float], keys: tuple[str, ...]) -> float:
        """The strongest of the readouts that exist for this channel.

        Several populations can drive the same channel (walking DNs and the
        feeding drive both mean "go to it"), and which one is wired up depends on
        the connectome, so the loudest wins rather than the first named.
        """
        return max((levels[k] for k in keys if k in levels), default=0.0)
