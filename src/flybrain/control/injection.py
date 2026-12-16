"""Percepts -> Poisson drive on specific neuron populations.

This is the sensory boundary of the model: everything upstream of it is OpenCV,
everything downstream is the connectome. Each injection group names a population
(by cell type, class, side or explicit root ID) and a percept channel, and gets
driven at ``base_rate + channel * (max_rate - base_rate)`` Hz.

Shiu et al. drove sensory neurons with Poisson input in exactly this way; the
only thing added here is that the channel value comes from a camera.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import Config, InjectionGroup
from ..connectome.registry import NeuronSelection, Registry
from ..engine.lif import LIFNetwork
from ..vision.pipeline import Percept

__all__ = ["GroupBinding", "InjectionMap"]


@dataclass
class GroupBinding:
    group: InjectionGroup
    selection: NeuronSelection
    #: Slice into the flat drive vector handed to the engine.
    start: int
    stop: int
    last_rate_hz: float = 0.0


class InjectionMap:
    """Binds config injection groups to neuron indices and drives them."""

    def __init__(self, cfg: Config, registry: Registry) -> None:
        self.cfg = cfg
        self.registry = registry
        self.bindings: list[GroupBinding] = []

        index_parts: list[np.ndarray] = []
        cursor = 0
        for group in cfg.injection.groups:
            selection = registry.for_group(group)
            self.bindings.append(
                GroupBinding(
                    group=group,
                    selection=selection,
                    start=cursor,
                    stop=cursor + selection.size,
                )
            )
            cursor += selection.size
            if selection.size:
                index_parts.append(selection.indices)

        self.index = (
            np.concatenate(index_parts).astype(np.int64)
            if index_parts
            else np.zeros(0, dtype=np.int64)
        )
        self.rates = np.zeros(self.index.size, dtype=np.float32)

    # -- plumbing -----------------------------------------------------------------

    @property
    def selections(self) -> list[NeuronSelection]:
        return [b.selection for b in self.bindings]

    @property
    def n_driven(self) -> int:
        return int(self.index.size)

    def attach(self, net: LIFNetwork) -> None:
        """Register the drive index with the engine (once, at startup)."""
        net.set_drive(self.index, self.rates)

    # -- per-frame ------------------------------------------------------------------

    def rate_vector(self, percept: Percept) -> np.ndarray:
        """Compute the per-neuron drive rate for this percept."""
        for binding in self.bindings:
            if binding.stop == binding.start:
                binding.last_rate_hz = 0.0
                continue
            group = binding.group
            value = percept.channel(group.driver)
            if value < group.threshold:
                rate = group.base_rate_hz
            else:
                span = group.max_rate_hz - group.base_rate_hz
                rate = group.base_rate_hz + span * float(np.clip(value, 0.0, 1.0))
            binding.last_rate_hz = float(rate)
            self.rates[binding.start : binding.stop] = rate
        return self.rates

    def apply(self, net: LIFNetwork, percept: Percept) -> np.ndarray:
        """Compute and push the drive for this percept."""
        rates = self.rate_vector(percept)
        if self.index.size:
            net.update_drive_rates(rates)
        return rates

    def active_groups(self, min_rate_hz: float = 1.0) -> list[tuple[str, float]]:
        """Groups currently being driven, for the HUD."""
        return [
            (b.group.name, b.last_rate_hz)
            for b in self.bindings
            if b.last_rate_hz >= min_rate_hz and b.selection.size
        ]

    def report(self) -> str:
        return self.registry.report(self.selections)
