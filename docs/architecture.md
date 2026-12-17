# Architecture

```
                        ┌──────────────────────────────────────────┐
   webcam ──────────────▶ vision thread                            │
                        │   MOG2 motion blob ──▶ threat + looming  │
                        │   HSV green blob   ──▶ food + offset     │
                        │   bright white blob ─▶ light + offset    │
                        └───────────────┬──────────────────────────┘
                                        │ Percept (0..1 channels,
                                        │ newest only, never queued)
                                        ▼
                        ┌──────────────────────────────────────────┐
                        │ injection map                            │
                        │   percept channel ──▶ Poisson rate on a  │
                        │   named population (LC4/LPLC2, sugar     │
                        │   GRN, MeTu, photoreceptors)             │
                        └───────────────┬──────────────────────────┘
                                        │ rate vector (Hz per driven neuron)
                                        ▼
    FlyWire 783 ──▶ build ──▶ cache ──▶ ┌──────────────────────────────────────────┐
    (CSV/feather)    once    (.npz)     │ LIF engine            [GPU or CPU]       │
                                        │   139k neurons, 50M synapses             │
                                        │   CSR: int32 indices, fp16 weights       │
                                        │   0.1 ms steps, 1.8 ms delay ring        │
                                        │   gather router: only spiking rows       │
                                        └───────────────┬──────────────────────────┘
                                        │ spike counts on readout populations
                                        ▼
                        ┌──────────────────────────────────────────┐
                        │ motor decoder                            │
                        │   smoothed DN rates ──▶ EXPLORE /        │
                        │   FORAGE / ESCAPE + forward, turn        │
                        │   (hysteresis, wander when nothing calls)│
                        └───────────────┬──────────────────────────┘
                                        │ MotorCommand
                        ┌───────────────┴───────────────┐
                        ▼                               ▼
            ┌───────────────────────┐      ┌──────────────────────────┐
            │ gait engine           │      │ visualiser               │
            │   tripod phase ──▶ 18 │      │   fixed camera, 1 px     │
            │   joint angles        │      │   dots, grey at rest,    │
            │                       │      │   red/green/blue live    │
            └───────────┬───────────┘      └──────────────────────────┘
                        ▼
            ┌───────────────────────┐
            │ robot link            │
            │   print | UDP JSON    │──────▶ ESP32-S3 ──▶ 18 servos
            └───────────────────────┘
```

## Why it is shaped like this

**The brain is the budget.** A 6 GB laptop GPU has to hold the graph, the state,
OpenCV's buffers and the visualiser's canvas at once, so the graph is packed to
fp16 weights and int32 indices (25 MB for the 3.7M neuron pairs of release 783)
and the only per-block allocations track the spike count.

**The camera must never block the brain.** Vision runs on its own thread with a
one-slot mailbox. A slow brain frame drops camera frames rather than queueing
stale ones; a stalled camera leaves the last percept in place.

**Brain time is decoupled from wall time.** One frame simulates
`runtime.max_brain_ms_per_frame` of brain time, whatever that takes. At 30 FPS
real time would be 33.3 ms per frame; the default is 10 ms, and `flybrain bench`
reports the real-time factor actually achieved rather than pretending.

**Sparse spiking, sparse work.** At 0.1 ms steps a 139k-neuron brain fires on the
order of 100 spikes per step. The default router gathers only the CSR rows of
neurons that actually spiked, so per-step cost tracks the spike count, not the
synapse count. A full sparse mat-vec (`lif.router = "spmv"`) is kept as a
reference implementation and the two are tested for equality.

**Annotations are categorical.** Cell types are int32 codes into a vocabulary, so
matching `LPLC*` tests a few thousand strings rather than 139k.

## Module map

| Module | Responsibility |
|---|---|
| `flybrain.config` | One typed config tree, loaded from TOML; rejects unknown keys |
| `flybrain.connectome.tables` | Tolerant CSV/TSV/Feather readers with column aliases |
| `flybrain.connectome.build` | FlyWire tables → packed cache |
| `flybrain.connectome.schema` | `Connectome`: CSR graph + categorical annotations + `.npz` I/O |
| `flybrain.connectome.synthetic` | Stand-in brain with the same shape, for tests and dry runs |
| `flybrain.connectome.registry` | Config population names → neuron indices, with a startup report |
| `flybrain.engine.lif` | The simulation |
| `flybrain.vision` | Camera thread, detectors, `Percept` |
| `flybrain.control.injection` | Percept → Poisson drive |
| `flybrain.control.decoder` | DN rates → behaviour, with hysteresis |
| `flybrain.robot.gait` | Behaviour → 18 joint angles (tripod gait) |
| `flybrain.robot.link` | print / UDP JSON / null |
| `flybrain.viz.brain_view` | Fixed-camera scatter render + HUD |
| `flybrain.runtime.loop` | The frame loop and its timing report |
| `flybrain.cli.main` | `run`, `demo`, `build`, `inspect`, `bench` |

## Per-frame cost on the full connectome

Measured with `flybrain bench`, which prints these for your machine. Rough
expectations for 139k neurons / 50M synapses at `max_brain_ms_per_frame = 10`:

| Stage | Cost |
|---|---|
| 100 × LIF substeps | dominated by kernel launch overhead (~15 kernels/step), not arithmetic |
| Synaptic routing | proportional to spikes × mean out-degree |
| Rate readout | one device→host copy per frame |
| Visualiser | 3 × `np.bincount` over the drawn neurons, ~1 ms for 60k |

If the real-time factor is too low, in order: raise `lif.dt_ms` to 0.2–0.5 (the
integrator uses exact exponential decay, so it stays stable), lower
`runtime.max_brain_ms_per_frame`, cut `viz.max_points`, or raise the cache's
`--min-syn-count` to shrink the graph.
