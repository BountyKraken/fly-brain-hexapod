"""Tolerant readers for the FlyWire table dumps.

FlyWire data reaches you as gzipped CSV from Codex, as TSV from the annotation
repository, or as Feather/Parquet from Zenodo, and the column names drift
between releases. Rather than hard-coding one schema and breaking on the next
release, every column is looked up through a list of aliases and a missing
column produces an error that prints the header it actually found.

Only the standard library is required for CSV/TSV. Feather and Parquet need
pandas + pyarrow, which stay an optional extra.
"""

from __future__ import annotations

import contextlib
import csv
import gzip
import io
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

import numpy as np

__all__ = [
    "ColumnNotFound",
    "iter_chunks",
    "read_columns",
    "resolve_columns",
    "table_header",
]

#: Canonical name -> accepted header spellings, in priority order.
ALIASES: dict[str, tuple[str, ...]] = {
    "pre_root_id": ("pre_root_id", "pre_pt_root_id", "pre", "presynaptic_root_id", "bodyId_pre"),
    "post_root_id": (
        "post_root_id",
        "post_pt_root_id",
        "post",
        "postsynaptic_root_id",
        "bodyId_post",
    ),
    "syn_count": ("syn_count", "synapse_count", "count", "weight", "n_syn"),
    "nt_type": ("nt_type", "neurotransmitter", "top_nt", "nt", "predicted_nt"),
    "neuropil": ("neuropil", "roi", "region"),
    "root_id": ("root_id", "root id", "id", "pt_root_id", "bodyId"),
    "cell_type": ("cell_type", "type", "primary_type", "consolidated_cell_type"),
    "super_class": ("super_class", "superclass", "class"),
    "cell_class": ("cell_class", "cellclass", "sub_class", "cell_sub_class"),
    "side": ("side", "hemisphere", "soma_side"),
    "pos_x": ("pos_x", "x", "position_x", "soma_x"),
    "pos_y": ("pos_y", "y", "position_y", "soma_y"),
    "pos_z": ("pos_z", "z", "position_z", "soma_z"),
    "position": ("position", "pos", "xyz", "soma_position"),
    "nt_conf": ("top_nt_conf", "nt_conf", "confidence"),
    "gaba_avg": ("gaba_avg", "gaba"),
    "ach_avg": ("ach_avg", "ach", "acetylcholine"),
    "glut_avg": ("glut_avg", "glut", "glutamate"),
    "ser_avg": ("ser_avg", "ser", "serotonin"),
    "oct_avg": ("oct_avg", "oct", "octopamine"),
    "da_avg": ("da_avg", "da", "dopamine"),
}


class ColumnNotFound(KeyError):
    """A required column is not present in the table."""


def _open_text(path: Path) -> IO[str]:
    if path.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


def _delimiter_for(path: Path) -> str:
    stem = path.name.lower()
    if ".tsv" in stem or stem.endswith(".tab") or stem.endswith(".tab.gz"):
        return "\t"
    return ","


def _is_binary_table(path: Path) -> bool:
    return path.suffix.lower() in {".feather", ".parquet", ".arrow"}


def table_header(path: str | Path) -> list[str]:
    """Return the column names of a table without reading its body."""
    p = Path(path)
    if _is_binary_table(p):
        frame = _read_binary(p, columns=None, nrows=1)
        return [str(c) for c in frame.columns]
    with _open_text(p) as fh:
        reader = csv.reader(fh, delimiter=_delimiter_for(p))
        for row in reader:
            return [c.strip() for c in row]
    return []


def resolve_columns(
    header: list[str], wanted: list[str], *, required: list[str] | None = None
) -> dict[str, str]:
    """Map canonical column names onto the spellings present in ``header``."""
    lookup = {h.strip().lower(): h for h in header}
    found: dict[str, str] = {}
    for name in wanted:
        for alias in ALIASES.get(name, (name,)):
            hit = lookup.get(alias.lower())
            if hit is not None:
                found[name] = hit
                break
    missing = [n for n in (required or []) if n not in found]
    if missing:
        raise ColumnNotFound(
            f"columns {missing} not found. Header is: {header}. "
            f"Accepted spellings: "
            + "; ".join(f"{m} -> {list(ALIASES.get(m, (m,)))}" for m in missing)
        )
    return found


def _read_binary(path: Path, columns: list[str] | None, nrows: int | None = None) -> Any:
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            f"reading {path.name} needs pandas + pyarrow. Either install them "
            "(pip install 'pandas pyarrow') or use the gzipped CSV export from "
            "FlyWire Codex instead."
        ) from exc
    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path, columns=columns)
    else:
        frame = pd.read_feather(path, columns=columns)
    if nrows is not None:
        frame = frame.head(nrows)
    return frame


def iter_chunks(
    path: str | Path,
    wanted: list[str],
    *,
    required: list[str] | None = None,
    chunk_rows: int = 2_000_000,
) -> Iterator[dict[str, list[str]]]:
    """Stream a table in chunks of raw string columns.

    Streaming matters: the unthresholded FlyWire connection export is ~22 million
    rows, which is fine as numpy arrays but not as a list of Python dicts.
    """
    p = Path(path)
    if _is_binary_table(p):
        header = table_header(p)
        cols = resolve_columns(header, wanted, required=required)
        frame = _read_binary(p, columns=list(cols.values()))
        yield {canon: frame[src].astype(str).tolist() for canon, src in cols.items()}
        return

    with _open_text(p) as fh:
        reader = csv.reader(fh, delimiter=_delimiter_for(p))
        try:
            header = [c.strip() for c in next(reader)]
        except StopIteration:
            return
        cols = resolve_columns(header, wanted, required=required)
        idx = {canon: header.index(src) for canon, src in cols.items()}
        buffer: dict[str, list[str]] = {canon: [] for canon in idx}
        rows = 0
        for row in reader:
            if not row:
                continue
            try:
                for canon, i in idx.items():
                    buffer[canon].append(row[i])
            except IndexError:  # ragged row: skip it rather than die at row 19M
                for canon in idx:
                    del buffer[canon][len(buffer[canon]) - 1 :]
                continue
            rows += 1
            if rows >= chunk_rows:
                yield buffer
                buffer = {canon: [] for canon in idx}
                rows = 0
        if rows:
            yield buffer


def read_columns(
    path: str | Path, wanted: list[str], *, required: list[str] | None = None
) -> dict[str, np.ndarray]:
    """Read a whole (small) table into string arrays."""
    out: dict[str, list[str]] = {}
    for chunk in iter_chunks(path, wanted, required=required, chunk_rows=1 << 62):
        for key, values in chunk.items():
            out.setdefault(key, []).extend(values)
    return {k: np.asarray(v, dtype=object) for k, v in out.items()}


def to_int64(values: list[str] | np.ndarray) -> np.ndarray:
    """Parse a column of integers, mapping blanks and junk to 0.

    Tries numpy's vectorised cast first (tens of millions of rows a second) and
    only falls back to a Python loop when a row is malformed.
    """
    try:
        return np.asarray(values, dtype=np.int64)
    except (ValueError, TypeError, OverflowError):
        pass
    arr = np.asarray(values, dtype=object)
    out = np.zeros(arr.shape[0], dtype=np.int64)
    for i, v in enumerate(arr):
        try:
            out[i] = int(v)
        except (TypeError, ValueError):
            out[i] = 0
    return out


def to_float32(values: list[str] | np.ndarray, default: float = 0.0) -> np.ndarray:
    try:
        return np.asarray(values, dtype=np.float32)
    except (ValueError, TypeError, OverflowError):
        pass
    arr = np.asarray(values, dtype=object)
    out = np.full(arr.shape[0], default, dtype=np.float32)
    for i, v in enumerate(arr):
        with contextlib.suppress(TypeError, ValueError):
            out[i] = float(v)
    return out
