"""Connectome loading, conversion and selection."""

from __future__ import annotations

from pathlib import Path

from ..config import Config
from .registry import NeuronSelection, Registry
from .schema import CategoricalColumn, Connectome
from .synthetic import build_synthetic

__all__ = [
    "CategoricalColumn",
    "Connectome",
    "NeuronSelection",
    "Registry",
    "build_synthetic",
    "load_connectome",
]


def load_connectome(cfg: Config, *, log=print) -> Connectome:
    """Load the connectome named by the config.

    ``source = "auto"`` prefers the built cache and falls back to the synthetic
    brain, so a fresh clone runs end to end before any data is downloaded.
    """
    source = cfg.connectome.source
    cache_path = Path(cfg.connectome.cache)

    if source == "auto":
        source = "cache" if cache_path.is_file() else "synthetic"
        if source == "synthetic":
            log(
                f"no connectome cache at {cache_path}; falling back to the synthetic "
                "brain (see docs/data.md to build the real one)"
            )

    if source == "cache":
        conn = Connectome.load(cache_path)
    elif source == "synthetic":
        s = cfg.connectome.synthetic
        conn = build_synthetic(
            n_neurons=s.n_neurons,
            out_degree=s.out_degree,
            syn_count_mean=s.syn_count_mean,
            syn_count_max=s.syn_count_max,
            inhibitory_fraction=s.inhibitory_fraction,
            population_size=s.population_size,
            reflex_syn_count=s.reflex_syn_count,
            w_syn_mv=cfg.lif.w_syn_mv,
            weight_dtype=cfg.connectome.weight_dtype,
            seed=cfg.runtime.seed,
        )
    else:
        raise ValueError(f"connectome.source must be auto, cache or synthetic (got {source!r})")

    budget = cfg.connectome.vram_budget_mb * 1e6
    if conn.nbytes > budget:
        raise MemoryError(
            f"packed connectome is {conn.nbytes / 1e6:.0f} MB, over the configured "
            f"budget of {cfg.connectome.vram_budget_mb:.0f} MB. Raise "
            "connectome.vram_budget_mb if the card can take it, or rebuild the cache "
            "with a higher --min-syn-count."
        )
    return conn
