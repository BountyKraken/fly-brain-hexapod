"""Connectome packing, caching, selection and the FlyWire converter."""

from __future__ import annotations

import gzip

import numpy as np
import pytest

from flybrain.connectome import Registry, build_synthetic, load_connectome
from flybrain.connectome.build import (
    BuildInputs,
    build_cache,
    classify_transmitter,
    discover_inputs,
)
from flybrain.connectome.schema import CategoricalColumn, Connectome
from flybrain.connectome.synthetic import SYNTHETIC_POPULATIONS
from flybrain.connectome.tables import ColumnNotFound, read_columns, resolve_columns, table_header

# -- schema ------------------------------------------------------------------------


def test_csr_is_presynaptic_major(small_brain):
    counts = np.diff(small_brain.indptr)
    assert counts.sum() == small_brain.n_edges
    pre = np.repeat(np.arange(small_brain.n_neurons), counts)
    assert pre.shape == small_brain.indices.shape
    # No self connections survive packing.
    assert not np.any(pre == small_brain.indices)


def test_validate_rejects_a_broken_graph(small_brain):
    small_brain.indices[0] = small_brain.n_neurons + 10
    with pytest.raises(ValueError, match="out of range"):
        small_brain.validate()


def test_save_and_load_roundtrip(tmp_path, small_brain):
    path = small_brain.save(tmp_path / "brain.npz")
    loaded = Connectome.load(path)
    assert loaded.n_neurons == small_brain.n_neurons
    assert loaded.n_edges == small_brain.n_edges
    np.testing.assert_array_equal(loaded.indptr, small_brain.indptr)
    np.testing.assert_array_equal(loaded.indices, small_brain.indices)
    np.testing.assert_array_equal(loaded.cell_type.codes, small_brain.cell_type.codes)
    assert loaded.meta["source"] == "synthetic"


def test_load_missing_cache_explains_itself(tmp_path):
    with pytest.raises(FileNotFoundError, match="flybrain build"):
        Connectome.load(tmp_path / "nope.npz")


def test_categorical_matching_is_glob_and_case_insensitive():
    col = CategoricalColumn.from_strings(["LC4", "LPLC2", "lc4", "", "DNp01"])
    assert col.match(["LC4"]).tolist() == [True, False, True, False, False]
    assert col.match(["lplc*"]).tolist() == [False, True, False, False, False]
    assert col.match(["*"]).sum() == 4  # the blank is not a match
    assert col.counts()["LC4"] == 1
    assert col.values()[3] == ""


def test_root_id_lookup_drops_unknown_ids(small_brain):
    want = [int(small_brain.root_ids[5]), int(small_brain.root_ids[9]), 10**18]
    idx = small_brain.index_of_root_ids(want)
    assert sorted(idx.tolist()) == [5, 9]
    assert small_brain.index_of_root_ids([]).size == 0


# -- synthetic ----------------------------------------------------------------------


def test_synthetic_is_deterministic():
    a = build_synthetic(n_neurons=320, population_size=8, seed=1)
    b = build_synthetic(n_neurons=320, population_size=8, seed=1)
    c = build_synthetic(n_neurons=320, population_size=8, seed=2)
    np.testing.assert_array_equal(a.indices, b.indices)
    np.testing.assert_array_equal(np.asarray(a.weights), np.asarray(b.weights))
    assert not np.array_equal(a.indices, c.indices)


def test_synthetic_contains_every_named_population(small_brain):
    registry = Registry(small_brain)
    for pop in SYNTHETIC_POPULATIONS:
        sel = registry.select(pop.cell_type, cell_types=[pop.cell_type])
        assert sel.size == len(pop.sides) * 8, pop.cell_type


def test_arc_strength_is_population_size_invariant():
    """Doubling the population must not double the drive onto a target."""
    totals = []
    for pop_size in (8, 16):
        conn = build_synthetic(n_neurons=2048, population_size=pop_size, seed=0)
        registry = Registry(conn)
        src = registry.select("LC4", cell_types=["LC4"]).indices
        dst = set(registry.select("DNp01", cell_types=["DNp01"]).indices.tolist())
        weights = np.asarray(conn.weights, dtype=np.float64)
        total = 0.0
        for neuron in src.tolist():
            lo, hi = conn.indptr[neuron], conn.indptr[neuron + 1]
            for edge in range(lo, hi):
                if int(conn.indices[edge]) in dst:
                    total += weights[edge]
        totals.append(total / len(dst))
    assert totals[0] == pytest.approx(totals[1], rel=0.1)


def test_too_small_a_synthetic_brain_is_refused():
    with pytest.raises(ValueError, match="too small"):
        build_synthetic(n_neurons=32, population_size=24)


def test_vram_budget_is_enforced(small_config):
    small_config.connectome.vram_budget_mb = 0.001
    with pytest.raises(MemoryError, match="budget"):
        load_connectome(small_config, log=lambda *_: None)


def test_auto_source_falls_back_to_synthetic(small_config, tmp_path):
    small_config.connectome.source = "auto"
    small_config.connectome.cache = str(tmp_path / "missing.npz")
    messages: list[str] = []
    conn = load_connectome(small_config, log=messages.append)
    assert conn.meta["source"] == "synthetic"
    assert any("synthetic" in m for m in messages)


def test_auto_source_prefers_a_built_cache(small_config, tmp_path, small_brain):
    cache = small_brain.save(tmp_path / "brain.npz")
    small_config.connectome.source = "auto"
    small_config.connectome.cache = str(cache)
    conn = load_connectome(small_config, log=lambda *_: None)
    assert conn.n_edges == small_brain.n_edges


# -- tables and the converter ----------------------------------------------------------


def _write_flywire_fixture(root):
    """A miniature FlyWire export, with Codex's column spellings."""
    root.mkdir(parents=True, exist_ok=True)
    conn_path = root / "connections_princeton.csv.gz"
    rows = [
        "pre_root_id,post_root_id,neuropil,syn_count,nt_type",
        "100,200,AVLP_L,4,ACH",  # split across two neuropils: 4 + 3 = 7 >= 5
        "100,200,PVLP_L,3,ACH",
        "100,300,AVLP_L,9,ACH",
        "200,300,GNG,8,GABA",  # inhibitory: weight must come out negative
        "200,100,GNG,2,GABA",  # below threshold, dropped
        "300,100,GNG,12,GABA",
        "999,100,GNG,20,ACH",  # unannotated presynaptic neuron, dropped
        "100,100,GNG,30,ACH",  # self connection, dropped
    ]
    with gzip.open(conn_path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(rows) + "\n")

    ann_path = root / "classification.csv.gz"
    ann = [
        "root_id,super_class,cell_class,cell_type,side,nt_type,pos_x,pos_y,pos_z",
        "100,optic,visual_projection,LC4,left,acetylcholine,120000,50000,2000",
        "200,central,interneuron,,left,gaba,121000,51000,2100",
        "300,descending,descending,DNp01,right,acetylcholine,122000,52000,2200",
    ]
    with gzip.open(ann_path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(ann) + "\n")
    return conn_path, ann_path


def test_column_aliases_resolve_across_export_flavours():
    header = ["pre_pt_root_id", "post_pt_root_id", "syn_count", "gaba_avg"]
    found = resolve_columns(header, ["pre_root_id", "post_root_id", "syn_count"])
    assert found["pre_root_id"] == "pre_pt_root_id"
    assert found["post_root_id"] == "post_pt_root_id"


def test_missing_column_names_the_header():
    with pytest.raises(ColumnNotFound) as exc:
        resolve_columns(["a", "b"], ["root_id"], required=["root_id"])
    assert "Header is: ['a', 'b']" in str(exc.value)


def test_reads_gzipped_csv_and_tsv(tmp_path):
    conn_path, ann_path = _write_flywire_fixture(tmp_path / "raw")
    assert "pre_root_id" in table_header(conn_path)
    cols = read_columns(ann_path, ["root_id", "cell_type"], required=["root_id"])
    assert list(cols["cell_type"]) == ["LC4", "", "DNp01"]

    tsv = tmp_path / "ann.tsv"
    tsv.write_text("root_id\tcell_type\n7\tLC6\n", encoding="utf-8")
    assert read_columns(tsv, ["root_id", "cell_type"])["cell_type"][0] == "LC6"


def test_transmitter_classification_follows_shiu():
    nt = np.array(["acetylcholine", "gaba", "glutamate", "dopamine", "serotonin", ""], dtype=object)
    inhibitory = classify_transmitter(nt)
    assert inhibitory.tolist() == [False, True, True, False, False, False]
    relaxed = classify_transmitter(nt, glutamate_inhibitory=False)
    assert relaxed.tolist() == [False, True, False, False, False, False]


def test_build_cache_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    _write_flywire_fixture(raw)
    inputs = discover_inputs(raw)
    assert inputs.connections.name == "connections_princeton.csv.gz"
    assert inputs.annotations.name == "classification.csv.gz"

    out = tmp_path / "cache" / "brain.npz"
    conn = build_cache(inputs, out, min_syn_count=5, log=lambda *_: None)

    assert conn.n_neurons == 3
    # 100->200 (4+3 merged), 100->300 (9), 200->300 (8), 300->100 (12);
    # 200->100 (2) is below threshold and 100->100 is a self connection
    assert conn.n_edges == 4
    registry = Registry(conn)
    assert registry.select("LC4", cell_types=["LC4"]).size == 1
    assert registry.select("dn", cell_types=["DNp01"], side="right").size == 1

    weights = {}
    for neuron in range(conn.n_neurons):
        for edge in range(conn.indptr[neuron], conn.indptr[neuron + 1]):
            weights[(neuron, int(conn.indices[edge]))] = float(conn.weights[edge])
    pre_lc4 = int(np.flatnonzero(conn.root_ids == 100)[0])
    post_in = int(np.flatnonzero(conn.root_ids == 200)[0])
    pre_dn = int(np.flatnonzero(conn.root_ids == 300)[0])
    assert weights[(pre_lc4, post_in)] == pytest.approx(7 * 0.275, rel=1e-2)
    # The GABAergic neuron's outgoing weight is negative, the cholinergic one positive.
    assert weights[(post_in, pre_dn)] == pytest.approx(-8 * 0.275, rel=1e-2)
    assert weights[(pre_dn, pre_lc4)] == pytest.approx(12 * 0.275, rel=1e-2)

    # Positions: 4 x 4 x 40 nm voxels converted to micrometres.
    assert conn.positions[pre_lc4][0] == pytest.approx(120000 * 4 / 1000, rel=1e-3)
    assert conn.positions[pre_lc4][2] == pytest.approx(2000 * 40 / 1000, rel=1e-3)
    assert Connectome.load(out).n_edges == 4


def test_discover_inputs_reports_what_it_found(tmp_path):
    (tmp_path / "junk.txt").write_text("nothing useful", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="could not identify"):
        discover_inputs(tmp_path)


def test_build_falls_back_to_connection_transmitter_vote(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "connections.csv").write_text(
        "pre_root_id,post_root_id,syn_count,nt_type\n1,2,20,GABA\n2,1,20,ACH\n",
        encoding="utf-8",
    )
    (raw / "classification.csv").write_text("root_id,cell_type\n1,A\n2,B\n", encoding="utf-8")
    conn = build_cache(
        BuildInputs(connections=raw / "connections.csv", annotations=raw / "classification.csv"),
        tmp_path / "out.npz",
        log=lambda *_: None,
    )
    assert conn.inhibitory.tolist() == [True, False]
