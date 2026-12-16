"""Convert raw FlyWire tables into the packed cache the engine loads.

Inputs (see docs/data.md for how to get them):

* a connection table -- Codex ``connections_princeton.csv.gz`` /
  ``connections.csv.gz``, or Zenodo ``proofread_connections_783.feather``;
  one row per (presynaptic neuron, postsynaptic neuron, neuropil);
* an annotation table -- Codex ``classification.csv.gz`` / ``neurons.csv.gz``,
  or ``Supplemental_file1_neuron_annotations.tsv`` from flyconnectome/flywire_annotations;
* optionally a coordinate table, if the annotation table carries no positions.

Sign convention follows Shiu et al. 2024: a neuron is inhibitory when its
predicted transmitter is GABA or glutamate, everything else (acetylcholine,
dopamine, serotonin, octopamine) is excitatory.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .schema import CategoricalColumn, Connectome
from .tables import ColumnNotFound, iter_chunks, read_columns, table_header, to_float32, to_int64

__all__ = ["BuildInputs", "build_cache", "classify_transmitter", "discover_inputs"]

#: Transmitters treated as inhibitory. Everything else is excitatory.
INHIBITORY_NT = {"gaba", "glut", "glutamate", "glu"}
_GLUTAMATE = {"glut", "glutamate", "glu"}

#: Voxel size of the FlyWire EM volume; annotation positions are in voxels.
VOXEL_NM = (4.0, 4.0, 40.0)

#: File-name fragments used to auto-detect each table in a raw data directory.
_CONNECTION_HINTS = ("connections_princeton", "connections", "proofread_connections")
_ANNOTATION_HINTS = ("classification", "neuron_annotations", "neurons", "annotation")
_COORDINATE_HINTS = ("coordinates", "cell_stats")


@dataclass
class BuildInputs:
    connections: Path
    annotations: Path
    coordinates: Path | None = None


def discover_inputs(raw_dir: str | Path) -> BuildInputs:
    """Find the connection / annotation / coordinate tables in a directory."""
    root = Path(raw_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"raw data directory not found: {root}")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise FileNotFoundError(f"no files under {root}; see docs/data.md")

    def pick(hints: tuple[str, ...]) -> Path | None:
        for hint in hints:
            for f in files:
                if hint in f.name.lower():
                    return f
        return None

    connections = pick(_CONNECTION_HINTS)
    annotations = pick(_ANNOTATION_HINTS)
    if connections is None or annotations is None:
        listing = "\n".join(f"  - {f.relative_to(root)}" for f in files[:40])
        raise FileNotFoundError(
            "could not identify the FlyWire tables in "
            f"{root}.\nFound:\n{listing}\n"
            "Expected a connection table (e.g. connections_princeton.csv.gz) and an "
            "annotation table (e.g. classification.csv.gz). Pass --connections / "
            "--annotations explicitly to override."
        )
    coordinates = pick(_COORDINATE_HINTS)
    if coordinates is not None and coordinates in {connections, annotations}:
        coordinates = None
    return BuildInputs(connections=connections, annotations=annotations, coordinates=coordinates)


def classify_transmitter(nt: np.ndarray, *, glutamate_inhibitory: bool = True) -> np.ndarray:
    """Boolean mask: True where the transmitter implies an inhibitory neuron."""
    inhibitory = INHIBITORY_NT if glutamate_inhibitory else INHIBITORY_NT - _GLUTAMATE
    lowered = np.array([str(v).strip().lower() for v in nt], dtype=object)
    return np.array([v in inhibitory for v in lowered], dtype=bool)


def _positions_from_annotations(
    cols: dict[str, np.ndarray], n: int, *, log: Callable[[str], None]
) -> np.ndarray:
    """Pull positions out of whatever coordinate columns the table has."""
    if {"pos_x", "pos_y", "pos_z"} <= cols.keys():
        xyz = np.stack(
            [to_float32(cols["pos_x"]), to_float32(cols["pos_y"]), to_float32(cols["pos_z"])],
            axis=1,
        )
    elif "position" in cols:
        # Codex writes positions as "[x, y, z]" in a single column.
        parsed = np.zeros((n, 3), dtype=np.float32)
        for i, raw in enumerate(cols["position"]):
            text = str(raw).strip().strip("[]()")
            parts = [p for p in text.replace(";", ",").replace(" ", ",").split(",") if p]
            if len(parts) >= 3:
                with contextlib.suppress(ValueError):
                    parsed[i] = [float(parts[0]), float(parts[1]), float(parts[2])]
        xyz = parsed
    else:
        log("  ! no position columns found; the visualiser will show a placeholder layout")
        return np.zeros((n, 3), dtype=np.float32)

    # Voxels -> micrometres. Values this large can only be voxel coordinates
    # (the brain is ~800 um across, i.e. ~2e5 voxels in x).
    if np.nanmax(np.abs(xyz)) > 5_000:
        xyz = xyz * np.array(VOXEL_NM, dtype=np.float32) / 1000.0
    return xyz.astype(np.float32, copy=False)


def build_cache(
    inputs: BuildInputs,
    out_path: str | Path,
    *,
    w_syn_mv: float = 0.275,
    min_syn_count: int = 5,
    weight_dtype: str = "float16",
    glutamate_inhibitory: bool = True,
    chunk_rows: int = 2_000_000,
    log: Callable[[str], None] = print,
) -> Connectome:
    """Build and save the packed connectome cache. Returns the connectome."""
    t0 = time.perf_counter()

    # -- annotations -------------------------------------------------------------------
    log(f"[1/4] reading annotations: {inputs.annotations.name}")
    wanted = [
        "root_id",
        "cell_type",
        "super_class",
        "cell_class",
        "side",
        "nt_type",
        "pos_x",
        "pos_y",
        "pos_z",
        "position",
    ]
    ann = read_columns(inputs.annotations, wanted, required=["root_id"])
    root_ids = to_int64(ann["root_id"])
    keep = root_ids > 0
    if not keep.all():
        for key in list(ann):
            ann[key] = ann[key][keep]
        root_ids = root_ids[keep]
    # Later duplicates lose; FlyWire tables occasionally repeat a root id.
    root_ids, first = np.unique(root_ids, return_index=True)
    for key in list(ann):
        ann[key] = ann[key][first]
    n = int(root_ids.size)
    log(f"      {n:,} annotated neurons")

    def column(name: str) -> np.ndarray:
        return ann.get(name, np.array([""] * n, dtype=object))

    nt = column("nt_type")
    inhibitory = classify_transmitter(nt, glutamate_inhibitory=glutamate_inhibitory)
    positions = _positions_from_annotations(ann, n, log=log)
    if inputs.coordinates is not None and not positions.any():
        log(f"      positions from {inputs.coordinates.name}")
        coord = read_columns(
            inputs.coordinates,
            ["root_id", "pos_x", "pos_y", "pos_z", "position"],
            required=["root_id"],
        )
        coord_ids = to_int64(coord["root_id"])
        coord_xyz = _positions_from_annotations(coord, coord_ids.size, log=log)
        order = np.argsort(coord_ids)
        slot = np.searchsorted(coord_ids[order], root_ids)
        slot = np.clip(slot, 0, max(coord_ids.size - 1, 0))
        hit = coord_ids[order][slot] == root_ids
        positions[hit] = coord_xyz[order][slot[hit]]

    # -- connections ---------------------------------------------------------------------
    log(f"[2/4] streaming connections: {inputs.connections.name}")

    def to_index(root: np.ndarray) -> np.ndarray:
        """Map root IDs to neuron indices (-1 when unannotated).

        ``root_ids`` comes out of ``np.unique`` already sorted, so this is a
        vectorised binary search rather than 22 million dict lookups.
        """
        pos = np.clip(np.searchsorted(root_ids, root), 0, max(n - 1, 0))
        return np.where(root_ids[pos] == root, pos, -1).astype(np.int64)

    pre_parts: list[np.ndarray] = []
    post_parts: list[np.ndarray] = []
    syn_parts: list[np.ndarray] = []
    nt_vote: dict[str, np.ndarray] = {}
    total_rows = 0
    dropped_unknown = 0

    conn_wanted = ["pre_root_id", "post_root_id", "syn_count", "nt_type"]
    for chunk in iter_chunks(
        inputs.connections,
        conn_wanted,
        required=["pre_root_id", "post_root_id", "syn_count"],
        chunk_rows=chunk_rows,
    ):
        pre_root = to_int64(chunk["pre_root_id"])
        post_root = to_int64(chunk["post_root_id"])
        syn = to_int64(chunk["syn_count"])
        total_rows += pre_root.size

        pre_idx = to_index(pre_root)
        post_idx = to_index(post_root)
        good = (pre_idx >= 0) & (post_idx >= 0) & (syn > 0)
        dropped_unknown += int((~good).sum())

        if "nt_type" in chunk:
            labels = np.array([str(v).strip().lower() for v in chunk["nt_type"]], dtype=object)
            for label in np.unique(labels[good]):
                if not label or label == "nan":
                    continue
                acc = nt_vote.setdefault(str(label), np.zeros(n, dtype=np.int64))
                sel = good & (labels == label)
                np.add.at(acc, pre_idx[sel], syn[sel])

        pre_parts.append(pre_idx[good].astype(np.int32))
        post_parts.append(post_idx[good].astype(np.int32))
        syn_parts.append(syn[good].astype(np.int32))
        log(f"      {total_rows:,} rows...")

    if not pre_parts:
        raise ValueError(f"no usable rows in {inputs.connections}")
    pre = np.concatenate(pre_parts).astype(np.int64)
    post = np.concatenate(post_parts).astype(np.int64)
    syn = np.concatenate(syn_parts).astype(np.int64)
    del pre_parts, post_parts, syn_parts

    # -- aggregate per neuron pair (the raw tables split a pair across neuropils) ---------
    log("[3/4] collapsing neuropil rows and thresholding")
    flat = pre * np.int64(n) + post
    uniq, inverse = np.unique(flat, return_inverse=True)
    pair_syn = np.bincount(inverse, weights=syn, minlength=uniq.size).astype(np.int64)
    pre = (uniq // n).astype(np.int64)
    post = (uniq % n).astype(np.int64)
    del flat, uniq, inverse

    before = pair_syn.size
    keep_pair = (pair_syn >= int(min_syn_count)) & (pre != post)
    pre, post, pair_syn = pre[keep_pair], post[keep_pair], pair_syn[keep_pair]
    log(
        f"      {before:,} pairs -> {pair_syn.size:,} at >= {min_syn_count} synapses "
        f"({dropped_unknown:,} rows dropped as unannotated/zero)"
    )

    # Fall back to a per-neuron transmitter vote when the annotation table has none.
    if not nt.astype(bool).any() and nt_vote:
        log("      transmitter from connection-table majority vote")
        nt_labels = sorted(nt_vote)
        stacked = np.stack([nt_vote[k] for k in nt_labels], axis=1)
        winner = stacked.argmax(axis=1)
        has_any = stacked.sum(axis=1) > 0
        voted = [
            nt_labels[w] if ok else ""
            for w, ok in zip(winner.tolist(), has_any.tolist(), strict=True)
        ]
        nt = np.array(voted, dtype=object)
        inhibitory = classify_transmitter(nt, glutamate_inhibitory=glutamate_inhibitory)

    # -- pack ----------------------------------------------------------------------------
    log("[4/4] packing CSR and writing cache")
    conn = Connectome.from_edges(
        n_neurons=n,
        pre=pre,
        post=post,
        syn_count=pair_syn,
        inhibitory=inhibitory,
        root_ids=root_ids,
        positions=positions,
        cell_type=CategoricalColumn.from_strings(column("cell_type")),
        super_class=CategoricalColumn.from_strings(column("super_class")),
        cell_class=CategoricalColumn.from_strings(column("cell_class")),
        side=CategoricalColumn.from_strings(column("side")),
        nt_type=CategoricalColumn.from_strings(nt),
        w_syn_mv=w_syn_mv,
        weight_dtype=weight_dtype,
        meta={
            "source": "flywire",
            "connections_file": inputs.connections.name,
            "annotations_file": inputs.annotations.name,
            "min_syn_count": int(min_syn_count),
            "w_syn_mv": float(w_syn_mv),
            "glutamate_inhibitory": bool(glutamate_inhibitory),
            "rows_read": int(total_rows),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    )
    path = conn.save(out_path)
    log(f"      wrote {path} in {time.perf_counter() - t0:.1f}s")
    log(f"      {conn.summary()}")
    return conn


def describe_table(path: str | Path) -> str:
    """Human-readable header report, for debugging an unfamiliar export."""
    try:
        header = table_header(path)
    except (OSError, ImportError) as exc:
        return f"{path}: unreadable ({exc})"
    try:
        resolved = resolved_summary(header)
    except ColumnNotFound as exc:  # pragma: no cover - defensive
        resolved = str(exc)
    return f"{Path(path).name}\n  header: {header}\n  recognised: {resolved}"


def resolved_summary(header: list[str]) -> str:
    from .tables import resolve_columns

    found = resolve_columns(
        header,
        [
            "root_id",
            "pre_root_id",
            "post_root_id",
            "syn_count",
            "nt_type",
            "cell_type",
            "super_class",
            "cell_class",
            "side",
            "pos_x",
            "position",
        ],
    )
    return ", ".join(f"{k}={v}" for k, v in found.items()) or "nothing recognised"
