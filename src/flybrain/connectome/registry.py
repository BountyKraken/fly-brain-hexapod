"""Resolve config-declared populations into neuron indices.

Injection groups and motor readouts name populations the way a fly person does
("LC4, left side"), not the way the arrays do (indices 4096..4119). The registry
does that translation once at startup and reports what it found, so a typo in a
cell type shows up as "matched 0 neurons" at launch instead of as a brain that
mysteriously never moves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import InjectionGroup, Readout
from .schema import Connectome

__all__ = ["NeuronSelection", "Registry"]


@dataclass(frozen=True)
class NeuronSelection:
    name: str
    indices: np.ndarray  # int64
    #: Human-readable account of what matched, for the startup report.
    detail: str

    @property
    def size(self) -> int:
        return int(self.indices.size)

    @property
    def empty(self) -> bool:
        return self.size == 0


class Registry:
    """Looks populations up in a connectome's annotation columns."""

    def __init__(self, conn: Connectome) -> None:
        self.conn = conn

    def select(
        self,
        name: str,
        *,
        cell_types: list[str] | None = None,
        super_classes: list[str] | None = None,
        cell_classes: list[str] | None = None,
        root_ids: list[int] | None = None,
        side: str = "any",
    ) -> NeuronSelection:
        conn = self.conn
        mask = np.zeros(conn.n_neurons, dtype=bool)
        parts: list[str] = []

        if cell_types:
            hit = conn.cell_type.match(cell_types)
            mask |= hit
            parts.append(f"cell_type{cell_types}={int(hit.sum())}")
        if super_classes:
            hit = conn.super_class.match(super_classes)
            mask |= hit
            parts.append(f"super_class{super_classes}={int(hit.sum())}")
        if cell_classes:
            hit = conn.cell_class.match(cell_classes)
            mask |= hit
            parts.append(f"cell_class{cell_classes}={int(hit.sum())}")
        if root_ids:
            idx = conn.index_of_root_ids(root_ids)
            found = np.zeros(conn.n_neurons, dtype=bool)
            found[idx] = True
            mask |= found
            parts.append(f"root_ids={idx.size}/{len(root_ids)}")

        if side not in {"", "any", "both"}:
            before = int(mask.sum())
            mask &= conn.side_mask(side)
            parts.append(f"side={side} ({before}->{int(mask.sum())})")

        return NeuronSelection(
            name=name,
            indices=np.flatnonzero(mask).astype(np.int64),
            detail=", ".join(parts) if parts else "no selectors",
        )

    def for_group(self, group: InjectionGroup) -> NeuronSelection:
        return self.select(
            group.name,
            cell_types=group.cell_types,
            super_classes=group.super_classes,
            cell_classes=group.cell_classes,
            root_ids=group.root_ids,
            side=group.side,
        )

    def for_readout(self, readout: Readout) -> NeuronSelection:
        return self.select(
            readout.name,
            cell_types=readout.cell_types,
            root_ids=readout.root_ids,
            side=readout.side,
        )

    # -- diagnostics ---------------------------------------------------------------------

    def report(self, selections: list[NeuronSelection]) -> str:
        lines = []
        for sel in selections:
            flag = "  !" if sel.empty else "   "
            lines.append(f"{flag} {sel.name:<22} {sel.size:>6} neurons  [{sel.detail}]")
        if any(s.empty for s in selections):
            lines.append(
                "  ! an empty population means the cell type is absent from this "
                "connectome; check `flybrain inspect --cell-types`"
            )
        return "\n".join(lines)

    def search_cell_types(self, pattern: str, limit: int = 40) -> list[tuple[str, int]]:
        """Cell types matching a glob, with their neuron counts."""
        counts = self.conn.cell_type.counts()
        hits = self.conn.cell_type.match([pattern])
        if not hits.any():
            return []
        codes = self.conn.cell_type.codes[hits]
        names = {str(self.conn.cell_type.vocab[c]) for c in np.unique(codes).tolist()}
        out = sorted(((n, counts.get(n, 0)) for n in names), key=lambda kv: -kv[1])
        return out[:limit]
