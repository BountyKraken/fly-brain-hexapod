"""In-memory representation of a connectome and its on-disk cache format.

The brain is stored as a **presynaptic-major CSR** graph: row ``i`` holds the
postsynaptic partners of neuron ``i``. That orientation is deliberate -- the
engine only ever needs the outgoing edges of the handful of neurons that spiked
in a given 0.1 ms step, which is a contiguous slice per row.

Annotation columns (cell type, side, ...) are stored categorically: an int32
code per neuron plus a small vocabulary. Pattern matching then runs against the
vocabulary (a few thousand strings) instead of 139k per-neuron strings.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["CACHE_FORMAT_VERSION", "CategoricalColumn", "Connectome"]

CACHE_FORMAT_VERSION = 1


@dataclass(frozen=True)
class CategoricalColumn:
    """A per-neuron string annotation, stored as codes into a vocabulary.

    Code ``-1`` means "not annotated".
    """

    codes: np.ndarray  # int32 (n_neurons,)
    vocab: np.ndarray  # <U.. (n_categories,)

    @classmethod
    def from_strings(cls, values: list[str] | np.ndarray) -> CategoricalColumn:
        arr = np.asarray(values, dtype=object)
        cleaned = np.array(["" if v is None else str(v) for v in arr], dtype=object)
        vocab, codes = np.unique(cleaned, return_inverse=True)
        codes = codes.astype(np.int32, copy=False)
        empty = np.flatnonzero(vocab == "")
        if empty.size:
            codes = np.where(codes == empty[0], np.int32(-1), codes)
        return cls(codes=codes, vocab=vocab.astype(str))

    def values(self) -> np.ndarray:
        """Materialise the per-neuron strings (avoid on the hot path)."""
        out = np.full(self.codes.shape, "", dtype=self.vocab.dtype if self.vocab.size else "<U1")
        known = self.codes >= 0
        if self.vocab.size:
            out[known] = self.vocab[self.codes[known]]
        return out

    def match(self, patterns: list[str]) -> np.ndarray:
        """Boolean mask of neurons whose value matches any glob pattern.

        Matching is case-insensitive and supports ``*`` / ``?`` wildcards, so
        ``"LC4"`` hits exactly LC4 while ``"LPLC*"`` hits the whole family.
        """
        mask = np.zeros(self.codes.shape, dtype=bool)
        if not patterns or self.vocab.size == 0:
            return mask
        lowered = [p.lower() for p in patterns]
        hits: list[int] = []
        for code, name in enumerate(self.vocab):
            if name == "":
                continue
            low = name.lower()
            if any(fnmatchcase(low, pat) for pat in lowered):
                hits.append(code)
        if not hits:
            return mask
        return np.isin(self.codes, np.asarray(hits, dtype=np.int32))

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        if self.vocab.size == 0:
            return out
        valid = self.codes[self.codes >= 0]
        if valid.size == 0:
            return out
        uniq, cnt = np.unique(valid, return_counts=True)
        for code, c in zip(uniq.tolist(), cnt.tolist(), strict=True):
            out[str(self.vocab[code])] = int(c)
        return out


@dataclass
class Connectome:
    """A packed connectome ready to be pushed to a device."""

    #: CSR row pointers, presynaptic-major. int64, shape (n_neurons + 1,).
    indptr: np.ndarray
    #: Postsynaptic neuron index per edge. int32, shape (nnz,).
    indices: np.ndarray
    #: Signed weight per edge in millivolts: synapse_count * w_syn * sign(pre).
    weights: np.ndarray
    #: FlyWire root IDs (or synthetic surrogates). int64, shape (n_neurons,).
    root_ids: np.ndarray
    #: Soma / anchor positions in micrometres. float32, shape (n_neurons, 3).
    positions: np.ndarray
    #: True where the presynaptic neuron is inhibitory. bool, shape (n_neurons,).
    inhibitory: np.ndarray
    cell_type: CategoricalColumn
    super_class: CategoricalColumn
    cell_class: CategoricalColumn
    side: CategoricalColumn
    nt_type: CategoricalColumn
    meta: dict[str, Any]

    # -- basics ------------------------------------------------------------------------

    @property
    def n_neurons(self) -> int:
        return int(self.indptr.shape[0] - 1)

    @property
    def n_edges(self) -> int:
        return int(self.indices.shape[0])

    @property
    def nbytes(self) -> int:
        return int(
            self.indptr.nbytes
            + self.indices.nbytes
            + self.weights.nbytes
            + self.positions.nbytes
            + self.inhibitory.nbytes
        )

    def index_of_root_ids(self, root_ids: list[int]) -> np.ndarray:
        """Map FlyWire root IDs to neuron indices, dropping any that are absent."""
        if not root_ids:
            return np.zeros(0, dtype=np.int64)
        order = np.argsort(self.root_ids)
        sorted_ids = self.root_ids[order]
        want = np.asarray(root_ids, dtype=np.int64)
        pos = np.searchsorted(sorted_ids, want)
        pos = np.clip(pos, 0, sorted_ids.size - 1)
        found = sorted_ids[pos] == want
        return order[pos[found]].astype(np.int64)

    def side_mask(self, side: str) -> np.ndarray:
        """Mask for a hemisphere. ``any`` matches everything."""
        if side in {"", "any", "both"}:
            return np.ones(self.n_neurons, dtype=bool)
        return self.side.match([side])

    def validate(self) -> None:
        n = self.n_neurons
        if self.indptr.ndim != 1 or self.indptr[0] != 0:
            raise ValueError("indptr must be 1-D and start at 0")
        if int(self.indptr[-1]) != self.n_edges:
            raise ValueError("indptr[-1] must equal the number of edges")
        if np.any(np.diff(self.indptr) < 0):
            raise ValueError("indptr must be non-decreasing")
        if self.indices.size and (self.indices.min() < 0 or self.indices.max() >= n):
            raise ValueError("edge target out of range")
        if self.weights.shape != self.indices.shape:
            raise ValueError("weights and indices must have the same length")
        for name in ("root_ids", "inhibitory"):
            if getattr(self, name).shape[0] != n:
                raise ValueError(f"{name} must have one entry per neuron")
        if self.positions.shape != (n, 3):
            raise ValueError("positions must be (n_neurons, 3)")
        for name in ("cell_type", "super_class", "cell_class", "side", "nt_type"):
            col: CategoricalColumn = getattr(self, name)
            if col.codes.shape[0] != n:
                raise ValueError(f"{name} codes must have one entry per neuron")

    # -- persistence -------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "indptr": self.indptr,
            "indices": self.indices,
            "weights": self.weights,
            "root_ids": self.root_ids,
            "positions": self.positions,
            "inhibitory": self.inhibitory,
            "meta": np.array(json.dumps({**self.meta, "format": CACHE_FORMAT_VERSION})),
        }
        for name in ("cell_type", "super_class", "cell_class", "side", "nt_type"):
            col: CategoricalColumn = getattr(self, name)
            payload[f"{name}__codes"] = col.codes
            payload[f"{name}__vocab"] = col.vocab
        np.savez(p, **payload)  # type: ignore[arg-type]  # stub types *args as bool
        return p

    @classmethod
    def load(cls, path: str | Path) -> Connectome:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(
                f"connectome cache not found: {p}\n"
                "Build one with:  flybrain build --raw data/raw --out "
                f"{p}\n"
                "or run against the synthetic brain:  flybrain run --synthetic"
            )
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            fmt = int(meta.get("format", 0))
            if fmt != CACHE_FORMAT_VERSION:
                raise ValueError(
                    f"cache {p} has format {fmt}, this build expects "
                    f"{CACHE_FORMAT_VERSION}; rebuild it with `flybrain build`"
                )
            cols = {}
            for name in ("cell_type", "super_class", "cell_class", "side", "nt_type"):
                cols[name] = CategoricalColumn(codes=z[f"{name}__codes"], vocab=z[f"{name}__vocab"])
            conn = cls(
                indptr=z["indptr"],
                indices=z["indices"],
                weights=z["weights"],
                root_ids=z["root_ids"],
                positions=z["positions"],
                inhibitory=z["inhibitory"],
                meta=meta,
                **cols,
            )
        conn.validate()
        return conn

    # -- construction ------------------------------------------------------------------

    @classmethod
    def from_edges(
        cls,
        *,
        n_neurons: int,
        pre: np.ndarray,
        post: np.ndarray,
        syn_count: np.ndarray,
        inhibitory: np.ndarray,
        root_ids: np.ndarray,
        positions: np.ndarray,
        cell_type: CategoricalColumn,
        super_class: CategoricalColumn,
        cell_class: CategoricalColumn,
        side: CategoricalColumn,
        nt_type: CategoricalColumn,
        w_syn_mv: float,
        weight_dtype: str = "float16",
        meta: dict[str, Any] | None = None,
    ) -> Connectome:
        """Pack an edge list into presynaptic-major CSR.

        ``syn_count`` is the FlyWire synapse count for the pair; the stored weight
        is ``syn_count * w_syn_mv``, negated for inhibitory presynaptic neurons.
        """
        pre = np.asarray(pre, dtype=np.int64)
        post = np.asarray(post, dtype=np.int64)
        syn = np.asarray(syn_count, dtype=np.float64)
        if not (pre.shape == post.shape == syn.shape):
            raise ValueError("pre, post and syn_count must have the same length")

        order = np.argsort(pre, kind="stable")
        pre_s, post_s, syn_s = pre[order], post[order], syn[order]
        counts = np.bincount(pre_s, minlength=n_neurons)
        indptr = np.zeros(n_neurons + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])

        sign = np.where(inhibitory[pre_s], -1.0, 1.0)
        weights = (syn_s * w_syn_mv * sign).astype(np.dtype(weight_dtype), copy=False)

        conn = cls(
            indptr=indptr,
            indices=post_s.astype(np.int32, copy=False),
            weights=weights,
            root_ids=np.asarray(root_ids, dtype=np.int64),
            positions=np.asarray(positions, dtype=np.float32),
            inhibitory=np.asarray(inhibitory, dtype=bool),
            cell_type=cell_type,
            super_class=super_class,
            cell_class=cell_class,
            side=side,
            nt_type=nt_type,
            meta=meta or {},
        )
        conn.validate()
        return conn

    def summary(self) -> str:
        inh = float(self.inhibitory.mean()) if self.n_neurons else 0.0
        return (
            f"{self.n_neurons:,} neurons, {self.n_edges:,} connections, "
            f"{inh * 100:.1f}% inhibitory, {self.nbytes / 1e6:.1f} MB packed "
            f"({self.weights.dtype} weights), source={self.meta.get('source', '?')}"
        )
