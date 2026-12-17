"""Shared fixtures. Everything here is tiny and CPU-only so CI stays quick."""

from __future__ import annotations

import numpy as np
import pytest

from flybrain.config import Config, InjectionGroup, Readout
from flybrain.connectome import build_synthetic
from flybrain.connectome.schema import CategoricalColumn, Connectome


@pytest.fixture
def small_brain() -> Connectome:
    return build_synthetic(n_neurons=640, population_size=8, out_degree=8.0, seed=7)


@pytest.fixture
def small_config() -> Config:
    cfg = Config()
    cfg.connectome.source = "synthetic"
    cfg.connectome.synthetic.n_neurons = 640
    cfg.connectome.synthetic.population_size = 8
    cfg.connectome.synthetic.out_degree = 8.0
    cfg.vision.enabled = False
    cfg.viz.enabled = False
    cfg.robot.link = "null"
    cfg.runtime.stats_every = 0
    cfg.runtime.max_brain_ms_per_frame = 5.0
    cfg.injection.groups = [
        InjectionGroup(
            name="looming_left",
            cell_types=["LC4", "LPLC2"],
            side="left",
            driver="threat_left",
            max_rate_hz=150.0,
        ),
        InjectionGroup(
            name="looming_right",
            cell_types=["LC4", "LPLC2"],
            side="right",
            driver="threat_right",
            max_rate_hz=150.0,
        ),
        InjectionGroup(
            name="sugar_left",
            cell_types=["GRN_sugar"],
            side="left",
            driver="food_left",
            max_rate_hz=150.0,
        ),
        InjectionGroup(
            name="sugar_right",
            cell_types=["GRN_sugar"],
            side="right",
            driver="food_right",
            max_rate_hz=150.0,
        ),
        InjectionGroup(
            name="bright_left",
            cell_types=["MeTu1"],
            side="left",
            driver="light_left",
            max_rate_hz=150.0,
        ),
        InjectionGroup(
            name="bright_right",
            cell_types=["MeTu1"],
            side="right",
            driver="light_right",
            max_rate_hz=150.0,
        ),
    ]
    cfg.decoder.readouts = [
        Readout(name="escape", cell_types=["DNp01"], full_rate_hz=80.0),
        Readout(name="forward", cell_types=["DNp09"], full_rate_hz=50.0),
        Readout(name="turn_left", cell_types=["DNa02"], side="left", full_rate_hz=45.0),
        Readout(name="turn_right", cell_types=["DNa02"], side="right", full_rate_hz=45.0),
        Readout(name="light", cell_types=["DNpe014"], full_rate_hz=60.0),
        Readout(name="light_left", cell_types=["DNpe014"], side="left", full_rate_hz=60.0),
        Readout(name="light_right", cell_types=["DNpe014"], side="right", full_rate_hz=60.0),
    ]
    return cfg


def line_connectome(weights_mv: list[float], n: int | None = None) -> Connectome:
    """A chain 0 -> 1 -> 2 ... with the given weights, for exact unit tests."""
    n = n if n is not None else len(weights_mv) + 1
    pre = np.arange(len(weights_mv), dtype=np.int64)
    post = pre + 1
    inhibitory = np.zeros(n, dtype=bool)
    cols = {
        name: CategoricalColumn.from_strings([""] * n)
        for name in ("cell_type", "super_class", "cell_class", "side", "nt_type")
    }
    return Connectome.from_edges(
        n_neurons=n,
        pre=pre,
        post=post,
        syn_count=np.asarray(weights_mv, dtype=np.float64),
        inhibitory=inhibitory,
        root_ids=np.arange(1, n + 1, dtype=np.int64),
        positions=np.zeros((n, 3), dtype=np.float32),
        w_syn_mv=1.0,  # weights are given directly in mV
        weight_dtype="float32",
        meta={"source": "test"},
        **cols,
    )
