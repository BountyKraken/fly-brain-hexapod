"""A synthetic stand-in connectome.

The real FlyWire data needs a signed-in download (see docs/data.md), which makes
it useless for CI and awkward for a first run. This module builds a small brain
with the *same shape* as the real one: the same annotation columns, the same
cell-type names for the populations the config wires up, a random background
graph, and a handful of hard-wired reflex arcs so the full
camera -> brain -> gait pipeline actually produces behaviour.

It is a test fixture, not a model of a fly. Nothing here is biology.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schema import CategoricalColumn, Connectome

__all__ = ["SYNTHETIC_ARCS", "SYNTHETIC_POPULATIONS", "build_synthetic"]


@dataclass(frozen=True)
class _Population:
    cell_type: str
    super_class: str
    cell_class: str
    #: Sides to instantiate.
    sides: tuple[str, ...] = ("left", "right")
    inhibitory: bool = False
    #: Rough anatomical placement, in micrometres, as (x, y, z) of the cluster centre.
    centre: tuple[float, float, float] = (0.0, 0.0, 0.0)


#: Populations the shipped configs reference by name. Cell-type strings follow
#: FlyWire / hemibrain nomenclature so a config written against the synthetic
#: brain keeps working against the real one (see docs/model.md for caveats).
SYNTHETIC_POPULATIONS: tuple[_Population, ...] = (
    _Population("LC4", "optic", "visual_projection", centre=(-140.0, 40.0, 120.0)),
    _Population("LPLC2", "optic", "visual_projection", centre=(-150.0, 20.0, 150.0)),
    _Population("GRN_sugar", "sensory", "gustatory", centre=(0.0, -60.0, -120.0)),
    _Population("DNp01", "descending", "descending", centre=(20.0, -10.0, -80.0)),
    _Population("DNa02", "descending", "descending", centre=(40.0, -20.0, -70.0)),
    _Population("DNp09", "descending", "descending", centre=(10.0, -30.0, -90.0)),
    _Population(
        "IN_escape_gate", "central", "interneuron", inhibitory=True, centre=(0.0, 30.0, 0.0)
    ),
    _Population("IN_feeding", "central", "interneuron", centre=(0.0, -40.0, -40.0)),
)

#: Population size the arc strengths below were tuned at. Arc synapse counts are
#: scaled by ``REFERENCE_POPULATION / population_size`` so that the synthetic
#: brain behaves the same whatever size the populations are: what reaches a
#: target neuron is the *sum* over its presynaptic partners, so doubling the
#: population without halving the per-pair count doubles the drive.
REFERENCE_POPULATION = 24

#: (source cell type, target cell type, synapses per pair, "ipsi" | "all").
#: Tuned so that a saturated percept drives the matching descending neurons to a
#: plausible rate without saturating them, while an empty scene leaves them
#: silent and the two pathways stay out of each other's way.
SYNTHETIC_ARCS: tuple[tuple[str, str, float, str], ...] = (
    # Looming -> giant fibre escape.
    ("LC4", "DNp01", 3, "all"),
    ("LPLC2", "DNp01", 3, "all"),
    # Looming also recruits an inhibitory gate that shuts foraging down.
    ("LC4", "IN_escape_gate", 4, "ipsi"),
    ("LPLC2", "IN_escape_gate", 4, "ipsi"),
    ("IN_escape_gate", "DNa02", 6, "all"),
    ("IN_escape_gate", "DNp09", 6, "all"),
    # Sugar -> feeding interneurons -> steering / forward walking.
    ("GRN_sugar", "IN_feeding", 4, "ipsi"),
    ("IN_feeding", "DNa02", 6, "ipsi"),
    ("IN_feeding", "DNp09", 6, "all"),
)


def build_synthetic(
    *,
    n_neurons: int = 4096,
    out_degree: float = 24.0,
    syn_count_mean: float = 6.0,
    syn_count_max: int = 60,
    inhibitory_fraction: float = 0.25,
    population_size: int = 24,
    reflex_syn_count: float = 3.0,
    w_syn_mv: float = 0.275,
    weight_dtype: str = "float16",
    seed: int = 0,
) -> Connectome:
    """Build a deterministic synthetic connectome."""
    rng = np.random.default_rng(seed)

    named: list[tuple[_Population, str]] = [
        (pop, side) for pop in SYNTHETIC_POPULATIONS for side in pop.sides
    ]
    n_named = len(named) * population_size
    if n_neurons < n_named + population_size:
        raise ValueError(
            f"n_neurons={n_neurons} is too small for {len(named)} populations of "
            f"{population_size}; use at least {n_named + population_size}"
        )

    cell_type = np.empty(n_neurons, dtype=object)
    super_class = np.empty(n_neurons, dtype=object)
    cell_class = np.empty(n_neurons, dtype=object)
    side = np.empty(n_neurons, dtype=object)
    inhibitory = rng.random(n_neurons) < inhibitory_fraction
    positions = np.zeros((n_neurons, 3), dtype=np.float32)

    # -- named populations first, so their indices are stable across runs -------------
    pop_index: dict[tuple[str, str], np.ndarray] = {}
    cursor = 0
    for pop, pop_side in named:
        idx = np.arange(cursor, cursor + population_size)
        cursor += population_size
        pop_index[(pop.cell_type, pop_side)] = idx
        cell_type[idx] = pop.cell_type
        super_class[idx] = pop.super_class
        cell_class[idx] = pop.cell_class
        side[idx] = pop_side
        inhibitory[idx] = pop.inhibitory
        mirror = 1.0 if pop_side == "right" else -1.0
        centre = np.array(pop.centre, dtype=np.float32) * np.array([mirror, 1.0, 1.0])
        positions[idx] = centre + rng.normal(0.0, 12.0, size=(population_size, 3))

    # -- background: unlabelled central neurons ---------------------------------------
    rest = np.arange(cursor, n_neurons)
    cell_type[rest] = ""
    super_class[rest] = "central"
    cell_class[rest] = "interneuron"
    side[rest] = rng.choice(["left", "right", "center"], size=rest.size, p=[0.47, 0.47, 0.06])
    positions[rest] = rng.normal(0.0, 90.0, size=(rest.size, 3))
    positions[rest, 1] *= 0.6  # the brain is flatter than it is wide

    # -- random background connectivity -----------------------------------------------
    n_random = round(out_degree * n_neurons)
    pre = rng.integers(0, n_neurons, size=n_random, dtype=np.int64)
    post = rng.integers(0, n_neurons, size=n_random, dtype=np.int64)
    # Log-normal synapse counts, like the real distribution's long tail.
    sigma = 0.9
    mu = np.log(max(syn_count_mean, 1.0)) - 0.5 * sigma**2
    syn = np.clip(np.round(rng.lognormal(mu, sigma, size=n_random)), 1, syn_count_max)

    # -- hard-wired reflex arcs ---------------------------------------------------------
    arc_pre: list[np.ndarray] = []
    arc_post: list[np.ndarray] = []
    arc_syn: list[np.ndarray] = []
    arc_scale = (reflex_syn_count / 3.0) * (REFERENCE_POPULATION / max(population_size, 1))
    for src, dst, count, mode in SYNTHETIC_ARCS:
        for src_side in ("left", "right"):
            src_idx = pop_index.get((src, src_side))
            if src_idx is None:
                continue
            dst_sides = (src_side,) if mode == "ipsi" else ("left", "right")
            for dst_side in dst_sides:
                dst_idx = pop_index.get((dst, dst_side))
                if dst_idx is None:
                    continue
                aa, bb = np.meshgrid(src_idx, dst_idx, indexing="ij")
                arc_pre.append(aa.ravel())
                arc_post.append(bb.ravel())
                # Fractional counts are fine here: this is a fixture, and keeping
                # them continuous makes the arcs scale smoothly with population size.
                arc_syn.append(np.full(aa.size, count * arc_scale, dtype=np.float64))

    if arc_pre:
        pre = np.concatenate([pre, *arc_pre])
        post = np.concatenate([post, *arc_post])
        syn = np.concatenate([syn, np.concatenate(arc_syn)])

    # Drop self-connections, then collapse duplicate pairs by summing synapses.
    keep = pre != post
    pre, post, syn = pre[keep], post[keep], syn[keep]
    flat = pre * np.int64(n_neurons) + post
    uniq, inverse = np.unique(flat, return_inverse=True)
    syn = np.bincount(inverse, weights=syn)
    pre = (uniq // n_neurons).astype(np.int64)
    post = (uniq % n_neurons).astype(np.int64)

    nt = np.where(inhibitory, "gaba", "acetylcholine")

    return Connectome.from_edges(
        n_neurons=n_neurons,
        pre=pre,
        post=post,
        syn_count=syn,
        inhibitory=inhibitory,
        root_ids=np.arange(1, n_neurons + 1, dtype=np.int64),
        positions=positions,
        cell_type=CategoricalColumn.from_strings(cell_type),
        super_class=CategoricalColumn.from_strings(super_class),
        cell_class=CategoricalColumn.from_strings(cell_class),
        side=CategoricalColumn.from_strings(side),
        nt_type=CategoricalColumn.from_strings(nt),
        w_syn_mv=w_syn_mv,
        weight_dtype=weight_dtype,
        meta={
            "source": "synthetic",
            "seed": seed,
            "w_syn_mv": w_syn_mv,
            "note": "generated stand-in; not biological data",
        },
    )
