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
    #: Rough anatomical placement of the left-side cluster centre, in micrometres,
    #: in FlyWire's frame: x runs left to right, y runs dorsal to ventral (down),
    #: z is depth. The right side is mirrored in x.
    centre: tuple[float, float, float] = (0.0, 0.0, 0.0)


#: Populations the shipped configs reference by name. Cell-type strings follow
#: FlyWire / hemibrain nomenclature so a config written against the synthetic
#: brain keeps working against the real one (see docs/model.md for caveats).
SYNTHETIC_POPULATIONS: tuple[_Population, ...] = (
    # Lobula / lobula plate, inside the optic lobes.
    _Population("LC4", "optic", "visual_projection", centre=(-165.0, -10.0, 0.0)),
    _Population("LPLC2", "optic", "visual_projection", centre=(-172.0, 30.0, 10.0)),
    # Subesophageal zone, bottom centre.
    _Population("GRN_sugar", "sensory", "gustatory", centre=(-25.0, 105.0, -10.0)),
    _Population("DNp01", "descending", "descending", centre=(-35.0, 55.0, 30.0)),
    _Population("DNa02", "descending", "descending", centre=(-55.0, 70.0, 20.0)),
    _Population("DNp09", "descending", "descending", centre=(-20.0, 80.0, 25.0)),
    # Sugar-driven descending neuron of the subesophageal zone: what the real
    # connectome actually puts downstream of the sugar GRNs (docs/model.md).
    _Population("DNge031", "descending", "descending", centre=(-30.0, 100.0, 10.0)),
    # Photoreceptors: the tonic "the eyes are open" drive behind the explore state.
    _Population("R1-6", "optic", "visual", centre=(-265.0, 0.0, 0.0)),
    _Population("L1", "optic", "LA>ME", centre=(-235.0, 0.0, 0.0)),
    # Medulla -> anterior optic tubercle: where "a bright light, over there"
    # leaves the optic lobe on its way to the compass and the steering neurons.
    _Population("MeTu1", "optic", "visual_projection", centre=(-205.0, -5.0, 15.0)),
    # A descending neuron the real light pathway reaches (docs/model.md).
    _Population("DNpe014", "descending", "descending", centre=(-45.0, 60.0, 15.0)),
    _Population(
        "IN_escape_gate", "central", "interneuron", inhibitory=True, centre=(-75.0, 15.0, 0.0)
    ),
    _Population("IN_feeding", "central", "interneuron", centre=(-35.0, 90.0, -15.0)),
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
    ("IN_feeding", "DNge031", 6, "ipsi"),
    # Ambient light -> lamina. Goes nowhere near the descending neurons, which is
    # the point: the explore drive keeps the brain busy without steering the robot.
    ("R1-6", "L1", 4, "ipsi"),
    # A bright light -> MeTu -> steering and the light descending neurons. Same
    # shape as the real connectome: a one-sided bright cue reaches DNa02 on that
    # side, so the robot turns toward it, and no part of this touches DNp01.
    ("MeTu1", "DNa02", 5, "ipsi"),
    ("MeTu1", "DNpe014", 6, "ipsi"),
)


#: Neuropil blobs of the brain-shaped layout, in micrometres (FlyWire frame, left
#: side; mirrored for the right): (share of neurons, centre xyz, radii xyz, shell).
#: ``shell`` > 0 samples a hollow ellipsoid of that relative thickness, which is
#: what gives the optic lobes their layered look in a frontal view. Shares are
#: loose: about 60% of a real fly's neurons are in the optic lobes.
_Blob = tuple[float, tuple[float, float, float], tuple[float, float, float], float]
_NEUROPILS: tuple[_Blob, ...] = (
    (0.20, (-60.0, 0.0, 0.0), (80.0, 100.0, 60.0), 0.0),  # central brain, diffuse
    (0.03, (-75.0, -78.0, 30.0), (28.0, 22.0, 20.0), 0.0),  # mushroom body calyx
    (0.02, (-110.0, -45.0, 10.0), (24.0, 28.0, 20.0), 0.0),  # lateral horn
    (0.03, (-42.0, 32.0, -40.0), (26.0, 26.0, 22.0), 0.0),  # antennal lobe
    (0.02, (-20.0, -22.0, 10.0), (26.0, 12.0, 12.0), 0.0),  # central complex (half)
    (0.06, (-30.0, 92.0, 0.0), (40.0, 28.0, 30.0), 0.0),  # subesophageal zone
    (0.30, (-218.0, 0.0, 0.0), (48.0, 110.0, 60.0), 0.35),  # medulla
    (0.10, (-268.0, 0.0, 0.0), (14.0, 112.0, 55.0), 0.5),  # lamina
    (0.14, (-168.0, 12.0, 10.0), (26.0, 72.0, 40.0), 0.0),  # lobula + lobula plate
    (0.10, (-150.0, -5.0, 0.0), (130.0, 95.0, 55.0), 0.08),  # cortex rind
)


def _brain_shape(n: int, side: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample ``n`` positions shaped like a frontal fly brain.

    Neurons on the left get negative x, on the right positive x, and midline
    neurons land in the central brain near x = 0, so ``side`` stays honest.
    """
    shares = np.array([p[0] for p in _NEUROPILS])
    pick = rng.choice(len(_NEUROPILS), size=n, p=shares / shares.sum())
    out = np.zeros((n, 3), dtype=np.float32)
    for k, (_, centre, radii, shell) in enumerate(_NEUROPILS):
        rows = np.flatnonzero(pick == k)
        if rows.size == 0:
            continue
        d = rng.normal(size=(rows.size, 3))
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        if shell > 0:
            r = 1.0 - shell * rng.random(rows.size)
        else:
            r = rng.random(rows.size) ** (1.0 / 3.0)
        out[rows] = np.asarray(centre) + d * r[:, None] * np.asarray(radii)
    x = np.abs(out[:, 0])
    out[:, 0] = np.where(side == "right", x, -x)
    mid = side == "center"
    out[mid, 0] = rng.normal(0.0, 12.0, size=int(mid.sum()))
    return out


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
    # Draw from the main stream anyway so the connectivity below is unchanged,
    # then place the neurons with a brain-shaped sampler on its own stream.
    rng.normal(0.0, 90.0, size=(rest.size, 3))
    positions[rest] = _brain_shape(rest.size, side[rest], np.random.default_rng(seed + 7919))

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
