# fly-brain-hexapod

A real-time spiking brain built from the *Drosophila* [FlyWire](https://flywire.ai)
connectome, wired to a webcam on one end and a hexapod on the other.

A person leaning into the camera drives the looming-detector neurons (LC4,
LPLC2), which drive the giant fibre (DNp01), which the decoder reads as **escape**.
A green object drives the sugar pathway, which drives the steering and
forward-walking descending neurons, which comes out as **forage**. A bright
light drives the MeTu neurons that carry a visual cue out of the optic lobe,
which reach DNa02, the fly's steering neuron, and the robot walks toward it.
Nothing in between is hand-written: the signal goes through the real wiring diagram,
139,000 neurons and ~50 million synapses of it, simulated as leaky
integrate-and-fire neurons at a 0.1 ms timestep.

```
camera ─▶ percepts ─▶ Poisson drive ─▶ [ connectome LIF ] ─▶ DN rates ─▶ gait ─▶ servos
                                              ▲
                                       FlyWire release 783
```

**Status: runs end to end, on real data and on a synthetic stand-in brain.** It
is not validated against fly behaviour and is not a claim about how flies work —
see [limitations](#limitations).

---

## Quick start

```bash
git clone https://github.com/BountyKraken/fly-brain-hexapod
cd fly-brain-hexapod
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
# NVIDIA GPU: install a CUDA build of torch first. Plain `pip install torch` on
# Windows is CPU-only. cu132 needs a driver that supports CUDA 13.2+; older
# drivers can use cu126.
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install -e ".[vision]"

flybrain demo --frames 300 --window       # scripted percepts, no camera, no data needed
```

Don't install `.[dev]` into the same environment you run the window from: it
pulls in `opencv-python-headless`, which replaces the GUI build and leaves
`cv2.imshow` without a window. For the tests, `pip install pytest` is enough.

`demo` runs the whole pipeline against a synthetic connectome and a scripted
scene (empty → food left → food right → threat → empty), so you can watch the
behaviour switch before downloading anything.

With a camera:

```bash
flybrain run                      # camera -> brain -> printed motor commands
flybrain run --no-window          # headless, same thing
```

On Windows the run lists every camera by name and picks a real one, the
laptop's own or a USB webcam, ahead of virtual cameras such as a phone over
Phone Link, OBS or DroidCam (those are used only when nothing else is there).
Press `c` in the brain window to move to the next camera, or pin one with
`-s vision.camera_index=1` or `-s vision.camera_name=logitech`.

With the real connectome — download it once ([docs/data.md](docs/data.md)), then:

```bash
flybrain build --raw data/raw --out data/cache/flywire_783.npz
flybrain inspect                  # check every configured population matched neurons
flybrain run
```

### Windows: double-click `FlyBrain.exe`

Once the `.venv` above is set up, build a launcher into the repo folder:

```powershell
powershell -ExecutionPolicy Bypass -File tools\build_launcher.ps1
```

Double-clicking `FlyBrain.exe` then runs `flybrain run` (webcam and brain
window) from the repo folder, whatever folder Windows starts it in. Press `q`
or Esc in the brain window, or Ctrl+C in the console, to stop; the console stays
open afterwards so the run summary can be read. Arguments go straight through:
`FlyBrain.exe demo --window` runs the demo.

It is a 70 KB launcher for this repo's `.venv`, not a frozen copy of the app:
code changes and a rebuilt connectome are picked up without rebuilding it, and
it does not carry the 3 GB of CUDA PyTorch. The build uses the C# compiler that
ships with Windows, so it needs no SDK. The exe is gitignored; rebuild it after
a fresh clone.

### Send it to someone: one standalone `FlyBrain.exe`

```powershell
.venv\Scripts\python tools\build_portable.py
```

builds `dist\FlyBrain.exe` (about 2 GB): the same launcher with a private
Python, CUDA PyTorch, OpenCV, the code and the built connectome appended. The
other PC needs nothing installed. The first double-click unpacks it once to
`%LOCALAPPDATA%\FlyBrain` (about 3.5 GB, about a minute); later starts go
straight to the brain window. With an NVIDIA card (RTX 20 series or newer, any
recent driver; the CUDA runtime is inside) it runs on the GPU; without one, or
on an older card, it runs on the CPU, at a few frames a second.
Windows shows "Windows protected your PC" for an unsigned download: More info,
then Run anyway. To remove it, delete the exe and `%LOCALAPPDATA%\FlyBrain`.
`dist\FlyBrain\` holds the same app unpacked, for zipping instead: the other PC
unzips it and double-clicks `FlyBrain.cmd` in it.

## Commands

| Command | What it does |
|---|---|
| `flybrain run` | Camera → brain → robot, with the live brain view |
| `flybrain demo` | Same loop, scripted percepts, no camera |
| `flybrain build` | FlyWire tables → packed `.npz` cache |
| `flybrain inspect` | What is in a connectome, and what the config matches |
| `flybrain bench` | Throughput, memory and real-time factor |

Every config value can be overridden on the command line:

```bash
flybrain run -s lif.dt_ms=0.2 -s runtime.max_brain_ms_per_frame=20 -s robot.link=udp
```

## How it works

Full diagram and module map in [docs/architecture.md](docs/architecture.md).

**Connectome → cache.** `flybrain build` streams the FlyWire connection table
(5.3M rows in the Codex file), collapses the per-neuropil rows into neuron pairs, drops pairs below
5 synapses, assigns each neuron a sign from its predicted transmitter (GABA and
glutamate inhibitory, per Shiu et al.), and packs the result into
presynaptic-major CSR with int32 indices and fp16 weights. The 3.7M neuron
pairs that are left come to 25 MB, which is the point: it has to sit on a 6 GB laptop GPU next to
OpenCV.

**The engine.** Leaky integrate-and-fire with the published parameters
(−52 mV rest, −45 mV threshold, τ_m 20 ms, τ_s 5 ms, 2.2 ms refractory, 1.8 ms
delay, 0.275 mV per synapse — every one cited in [docs/model.md](docs/model.md)).
Integration uses exact exponential decay, axonal delay is a ring buffer of spike
masks, and synaptic routing gathers only the CSR rows of neurons that actually
spiked — at 0.1 ms steps roughly a hundred of 139,000 neurons fire per step, so
a full sparse mat-vec would be ~99.9% multiplications by zero. That reference
mat-vec is still in the code and the tests assert the two agree.

**Sensory injection.** Percept channels (`threat_left`, `food_right`, `light_left`, …) drive
named populations with Poisson input. Populations are declared in the config by
cell type, class and side, resolved at startup, and **reported** — a cell type
that matches zero neurons is printed at launch instead of producing a brain that
mysteriously never moves.

**Motor decoding.** Descending-neuron populations are smoothed into rates and run
through a small state machine with separate on/off thresholds, a minimum dwell
time and a post-escape hold. Without hysteresis the rates cross any single
threshold several times a second and the robot just vibrates. A light is approached the same way food is — same FORAGE state, and the HUD
says which one it is walking toward. With nothing to
run from and nothing to walk to, the robot does not stop: it **explores**,
walking slowly on a heading that drifts at random and is nudged by the steering
neurons. The camera side has its own hysteresis — a blob has to hold still
enough to be followed for a few frames before it counts, and the threat channel
rises slowly and falls quickly — so a flicker of movement no longer reads as a
predator.

**Legs.** A tripod gait with differential stride: a turn lengthens the stride on
the outside legs and shortens or reverses it on the inside, which spins the body
even at zero forward drive. Output is 18 joint angles, as deflection from
neutral, sent as JSON over UDP (see [docs/hardware.md](docs/hardware.md)).

**The view.** A fixed frontal projection of the real neuron positions (optic
lobes either side, central brain in the middle) — the camera never rotates, on
purpose — with one pixel per neuron, three for the wired populations. Every
neuron is grey at rest, and lights up only when it actually spikes. The colour
says why it is firing, worked out live: **red** while the looming input is on
and the neuron is downstream of it, **green** for the sugar input, **yellow**
for the bright-light input, **blue** for a neuron firing for any other reason — the brain's own business while it
explores. The colours are pushed to full strength so they read on a laptop
outdoors (`viz.active_gain`, `viz.glow`, `viz.glow_sensitivity`); press `b` in
the brain window for the softer indoor look. Resize the window and the view
re-lays itself out to fill it; `f` toggles fullscreen. `viz.style = "classic"`
brings back the old fixed-colour view.

What is real and what is styling is spelled out in
[docs/model.md](docs/model.md#what-the-picture-shows-and-what-it-does-not) —
short version: positions, spikes and timing are the simulation, the colour is a
label for why, and the glow, trail and silhouette are decoration.

| idle | food | threat | light |
| --- | --- | --- | --- |
| ![idle](docs/img/brain_idle.png) | ![food](docs/img/brain_food.png) | ![threat](docs/img/brain_threat.png) | ![light](docs/img/brain_light.png) |

## Performance

Brain time and wall time are tracked separately; `flybrain bench` reports the
real-time factor it actually achieves rather than claiming real time.

```bash
flybrain bench --frames 120 --json bench.json
```

One frame simulates `runtime.max_brain_ms_per_frame` of brain time (default
10 ms). True real time at 30 FPS would be 33.3 ms per frame, which the full
connectome does not reach on a 3060 Laptop.

Measured on an RTX 3060 Laptop (6 GB), full FlyWire 783 connectome, scripted
scene, brain view on:

| `max_brain_ms_per_frame` | fps | brain sim / frame | draw / frame | real-time factor |
|---|---|---|---|---|
| 10 (default) | 32.5 | 16 ms | 13 ms | 0.33x |
| 20 | 22.5 | 30 ms | 13 ms | 0.46x |
| 33.3 | 15.5 | 48 ms | 14 ms | 0.53x |

The whole card sat at 1.1 of 6 GB in use with the desktop running; the brain
itself is under 100 MB. Most of the speed comes from running the brain in
blocks as long as the synaptic delay and replaying each block as a CUDA graph
(`lif.cuda_graphs`); without that, launching ~20 tiny kernels per 0.1 ms step
held the same machine to 6 fps and 0.06x.

If you need more, in order: raise `lif.dt_ms` to 0.2–0.5 (the integrator is
unconditionally stable), lower the brain-time budget, cut `viz.max_points`, or
rebuild the cache with a higher `--min-syn-count`.

## Configuration

One TOML file, [`configs/default.toml`](configs/default.toml), typed by
[`config.py`](src/flybrain/config.py). Unknown keys are an error, not a shrug.
The interesting sections:

```toml
[[injection.groups]]          # percept channel -> population
name = "looming_left"
cell_types = ["LC4", "LPLC2"]
side = "left"
driver = "threat_left"
max_rate_hz = 150.0

[[decoder.readouts]]          # population -> motor channel
name = "escape"
cell_types = ["DNp01"]        # the giant fibre
full_rate_hz = 80.0
```

## Limitations

Stated plainly, because this is the kind of project that invites overclaiming:

* **It is not a fly.** It is a wiring diagram with a point-neuron model on top,
  driven by a webcam. No learning, no neuromodulation, no internal state beyond
  membrane voltage and conductance, and no spontaneous activity of its own: what
  keeps the brain busy between stimuli is a tonic drive on the photoreceptors
  ("the eyes are open"), not the network coming alive by itself.
* **The full brain can lock itself on.** After a run of food and threat input
  the FlyWire network can fall into self-sustaining firing (Kenyon cells and
  antennal lobe local neurons, about 4 Hz across the whole brain) that silences
  the giant fibre. A light, or food, can also leave the light / feeding
  descending neurons firing for good at a near-normal whole-brain rate, so the
  robot keeps "approaching" nothing and a looming threat no longer gets through.
  `runtime.idle_reset_ms` puts the brain back to rest once nothing has been
  driven for 300 ms of brain time and it is either still firing well above its
  tonic level or its descending neurons are still calling for escape or
  approach; escape works again straight after. It does not catch the state
  while a stimulus stays in view the whole time.
* **Food does not reach the walking neurons at all**, and that is the biology: a
  fly that tastes sugar extends its proboscis, it does not walk. Sugar leaves
  DNp09 and DNa02 at 0 Hz, so FORAGE is decoded from the descending neurons the
  sugar GRNs do drive (DNge031, DNge059, DNg103, DNge023, DNge042 — silent for
  looming). Reading "extend the proboscis" as "walk to it" is a robot
  translation, not a fly fact. [docs/model.md](docs/model.md#behavioural-mapping)
* **The legs are not modelled.** A fly's legs are run by the ventral nerve cord,
  which is not in this connectome. Descending rates are turned into a tripod gait
  by about fifty lines of Python.
* **"Green means food" is made up.** A fly has no colour-driven foraging pathway
  of this kind. It is in here because a webcam can find green blobs on a CPU
  while the brain eats the GPU.
* **Walking toward a light is real; this shortcut to it is not.** Flies do walk
  toward light, through photoreceptors → medulla → MeTu → anterior optic
  tubercle → ring neurons → the central-complex compass → steering. This model
  cannot carry a signal that far: a 150 Hz drive on the photoreceptors dies out
  in the medulla and reaches no descending neuron. So the bright-light input is
  injected at MeTu, part-way along the real pathway, and the rest of it — to
  DNa02 and to a handful of descending neurons that fire for nothing else — is
  the connectome's own wiring. Most of those descending neurons have no
  published behaviour. [docs/model.md](docs/model.md#behavioural-mapping)
* **Sugar GRNs are a hand-carried list.** "Sugar GRN" is not a FlyWire
  annotation; Shiu et al. derived that population by clustering. The config
  carries their 31 IDs, moved to release 783. See [docs/data.md](docs/data.md).
* **Two model details are unverified** against the primary methods — the Poisson
  input weight and the refractory handling of driven neurons. Both are flagged
  in [docs/model.md](docs/model.md) rather than quietly presented as published.
* **Not real time on the full connectome** on a 6 GB laptop GPU. The benchmark
  says what it does manage.
* **The two halves of the FlyWire brain are not drawn the same shape.** The left
  lamina hangs below and outside the left optic lobe where the right one lies
  flat against its own, which looks like the left side of the picture bleeding
  dots. The view hides neurons with no mirror partner (`viz.symmetric`); they
  are still simulated.
* **Nothing here is validated against behaviour.** Shiu et al. validated their
  model against real flies for taste and grooming. This does not.

## Development

```bash
pip install -e ".[dev]"   # in its own venv: .[dev] swaps in headless OpenCV
pytest                 # 130 tests, CPU only (one more runs on CUDA), no data required
ruff check . && ruff format --check .
mypy
```

Tests cover the integrator against its analytic solution, the delay line to the
exact step, refractory timing, the two routers against each other, the FlyWire
converter end to end on fixture tables, decoder hysteresis, gait phasing, the UDP
packet over a loopback socket, and the full loop's behaviour (threat → escape,
food → forage with the correct turn direction, a light approached and steered
toward, threat suppressing foraging and beating a light).

## Credits and licence

Code: MIT. **Data: not included.** The FlyWire connectome is distributed by the
FlyWire Consortium / Princeton University under CC BY 4.0 and carries its own
citation requirements:

* Dorkenwald, S. et al. (2024). Neuronal wiring diagram of an adult brain.
  *Nature* **634**, 124–138.
* Schlegel, P. et al. (2024). Whole-brain annotation and multi-connectome cell
  typing of *Drosophila*. *Nature* **634**, 139–152.
* Shiu, P. K. et al. (2024). A *Drosophila* computational brain model reveals
  sensorimotor processing. *Nature* **634**, 210–219. — the LIF model this
  implements.

## Docs

* [docs/architecture.md](docs/architecture.md) — how the pieces fit, and why
* [docs/model.md](docs/model.md) — every parameter with its citation, and what is unverified
* [docs/data.md](docs/data.md) — downloading and converting the connectome
* [docs/hardware.md](docs/hardware.md) — VRAM budget, servo wiring, wire protocol
* [firmware/esp32s3_hexapod](firmware/esp32s3_hexapod) — the robot end
