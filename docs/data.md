# Getting the connectome

**Nothing in this repository ships FlyWire data.** The dataset is ~1–10 GB,
licensed CC BY 4.0, and the download portal requires an account, so you fetch it
yourself and convert it once.

Until you do, everything still runs: `connectome.source = "auto"` falls back to a
synthetic stand-in brain with the same structure (see
[`synthetic.py`](../src/flybrain/connectome/synthetic.py)).

## Option A — FlyWire Codex (recommended)

Codex serves the current FAFB release (v783) as gzipped CSV.

1. Sign in at <https://codex.flywire.ai/> with a Google account and accept the
   dataset terms.
2. Open your account page and copy your **API token**.
3. Open <https://codex.flywire.ai/api/download?dataset=fafb> to see the list of
   data products, their file names and the citation requirements.
4. Download these two (names as of the v783 release):

   | File | What it is | Columns used here |
   |---|---|---|
   | `connections_princeton.csv.gz` | one row per (pre, post, neuropil) | `pre_root_id`, `post_root_id`, `syn_count`, `nt_type` |
   | `classification.csv.gz` | per-neuron annotations | `root_id`, `super_class`, `cell_class`, `cell_type`, `side`, plus positions if present |

   The older `connections.csv.gz` (Buhmann synapse predictions) works too; the
   Princeton table has been Codex's default since July 2025 and finds more
   synapses. Either is fine — the converter reads whichever columns are there.

5. Put them anywhere, e.g. `data/raw/`, and convert:

```bash
flybrain build --raw data/raw --out data/cache/flywire_783.npz
```

Downloads are token-authenticated, so a plain `curl` of the portal URL will not
work; use the browser, or pass `api_token=...` as the portal documents. This
project deliberately does not fetch the data for you.

## Option B — Zenodo (no account needed)

[Zenodo record 10676866](https://zenodo.org/records/10676866) (CC BY 4.0) holds
`proofread_connections_783.feather` (852 MB): one row per neuron pair per
neuropil, with columns `pre_pt_root_id`, `post_pt_root_id`, `neuropil`,
`syn_count` and per-transmitter averages. The converter reads Feather when
pandas + pyarrow are installed (`pip install -e ".[dev]"` or `pip install pandas
pyarrow`).

That record has no annotation table, so pair it with
[flyconnectome/flywire_annotations](https://github.com/flyconnectome/flywire_annotations)
(`supplemental_files/Supplemental_file1_neuron_annotations.tsv`), whose root IDs
are also the 783 release.

```bash
flybrain build \
  --connections data/raw/proofread_connections_783.feather \
  --annotations data/raw/Supplemental_file1_neuron_annotations.tsv \
  --out data/cache/flywire_783.npz
```

## What `flybrain build` does

1. Reads the annotation table; one row per proofread neuron, deduplicated.
2. Streams the connection table in 2M-row chunks, maps root IDs to indices with
   a vectorised binary search, and drops rows whose neurons are not annotated.
3. Collapses the per-neuropil rows into one entry per neuron pair, summing
   synapse counts, and drops pairs below `--min-syn-count` (default 5, which is
   Codex's own threshold for FAFB) and all self-connections.
4. Decides the sign per neuron from the predicted transmitter — GABA and
   glutamate inhibitory, everything else excitatory — using the annotation
   table's `top_nt` if present, otherwise a synapse-weighted majority vote over
   the connection table.
5. Packs it into presynaptic-major CSR with int32 indices and fp16 weights, and
   writes a single `.npz`.

Expect roughly 5–15 minutes and ~4 GB of RAM for the full dataset. The cache for
the whole brain is about 300 MB.

### Checking what you got

```bash
flybrain inspect                       # population sizes for every config entry
flybrain inspect --cell-types "DN*"    # which descending types exist, with counts
flybrain build --raw data/raw --describe   # just print the table headers
```

`flybrain inspect` exits non-zero if any configured population matched zero
neurons, which is the failure mode to watch for: a cell type spelled
differently in this release gives you a brain that never moves.

## Column names drift

The readers resolve every column through an alias list
([`tables.py`](../src/flybrain/connectome/tables.py)), so `pre_root_id` and
`pre_pt_root_id` are both understood. If a future release renames something, the
error prints the header it actually found and the spellings it accepts — add
yours to `ALIASES`.

## Sugar GRNs

"Sugar GRN" is **not** an annotation in FlyWire. Shiu et al. identified that
population by hierarchically clustering gustatory receptor neuron connectivity
onto second-order neurons. To drive the real connectome you need to supply the
root IDs explicitly:

```toml
[[injection.groups]]
name = "sugar_left"
root_ids = [720575940624319453, 720575940629327659]   # your IDs here
side = "left"
driver = "food_left"
max_rate_hz = 150.0
```

Sources for the IDs: the supplementary tables of Shiu et al. 2024, or a Codex
query for gustatory sensory neurons (`super_class: sensory`, `cell_class:
gustatory`) filtered to the labellar types. As a rough stand-in you can drive
the whole gustatory class with `cell_classes = ["gustatory"]`, which is
biologically wrong — bitter GRNs are in there too — but gets the pipeline
moving.

## Citation and licence

FlyWire data is CC BY 4.0 and the portal states the citation requirement: cite
Dorkenwald et al. 2024 and Schlegel et al. 2024 (and the Princeton synapse
table's own reference if you use it). This repository's MIT licence covers the
code only.
