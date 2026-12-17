# The model, and where every number came from

This file exists so that no parameter in this repository is a magic number. Each
value below is either cited, or flagged as unverified.

## Leaky integrate-and-fire

Per neuron *i*:

```
tau_m dv_i/dt = g_i - (v_i - v_rest)          # membrane
tau_s dg_i/dt = -g_i                          # synaptic conductance
v_i > v_th  ->  spike; v_i := v_reset; g_i := 0; refractory for T_ref
```

A presynaptic spike adds `synapse_count x w_syn` millivolts to the postsynaptic
`g`, `T_delay` after the spike, negative if the presynaptic neuron is inhibitory.

| Parameter | Value | Source |
|---|---|---|
| `v_rest` | −52 mV | Shiu et al. 2024, Methods |
| `v_reset` | −52 mV | Shiu et al. 2024, Methods |
| `v_threshold` | −45 mV | Shiu et al. 2024, Methods |
| `tau_m` (R·C, 10 kΩ·cm² × 2 µF/cm²) | 20 ms | Shiu et al. 2024, Methods |
| `tau_syn` | 5 ms | Shiu et al. 2024, Methods |
| `T_refractory` | 2.2 ms | Shiu et al. 2024, Methods |
| `T_delay` | 1.8 ms | Shiu et al. 2024, Methods |
| `w_syn` | 0.275 mV | Shiu et al. 2024, Methods — *the model's single free parameter* |
| `dt` | 0.1 ms | Brian 2's default step, which that model runs at |
| Glutamate treated as inhibitory | yes | Shiu et al. 2024, Methods (with an excitatory sensitivity test) |
| Dopamine / serotonin / octopamine | excitatory | Shiu et al. 2024, Methods |

The threshold sits 7 mV above rest, so a neuron needs a sustained ~25 synapses
of simultaneous input, or roughly 160 synapses from one partner, to fire on its
own. That is why single synapses look weak in the logs and why the escape arc in
the synthetic brain is wired with hundreds of synapses, not dozens.

### Flagged as unverified

* **Poisson drive weight (`poisson_gain = 250`, i.e. 68.75 mV per event).** The
  Nature methods say sensory neurons were "stimulated with Poisson distributed
  input" but the copy consulted does not state the per-event weight. The 250 ×
  `w_syn` figure comes from a secondary source that reimplements the model
  (arXiv:2610.33881). Treat it as a tunable, not as published.
* **Refractory handling for driven neurons.** The same secondary source says
  receptor neurons follow their drive spike for spike with no refractory period.
  This implementation keeps the refractory period on every neuron, so a neuron
  driven above ~450 Hz saturates. Configure `lif.refractory_ms = 0` to compare.
* **Cell-type names for the wired populations.** `LC4`, `LPLC2`, `DNp01`,
  `DNa02` and `DNp09` follow standard FlyWire / hemibrain nomenclature, but the
  exact annotation strings in a given release were not verified against the
  dataset. Run `flybrain inspect --cell-types "LC*"` after building the cache:
  a population that matches zero neurons is reported at startup, not silently
  ignored.
* **`GRN_sugar` is not a FlyWire annotation.** Shiu et al. identified sugar GRNs
  by hierarchical clustering of GRN connectivity onto second-order neurons, not
  from a label. The shipped config matches `GRN_sugar`, which exists only in the
  synthetic brain; against real data, put root IDs in `injection.groups.root_ids`
  (see [data.md](data.md)).

## What this model does not have

* **No learning.** Weights are synapse counts. Nothing plastic.
* **No neuromodulation, no hunger, no internal state** beyond membrane voltage
  and conductance.
* **No background activity of its own.** With no drive at all the network is
  completely silent, because nothing injects noise. A real brain is never
  silent, which is why the default config keeps a tonic drive on the
  photoreceptors (`ambient_light`): the eyes are open, so the optic lobes work.
  That is a stand-in for ambient light, not spontaneous activity — set
  `max_rate_hz = 0` for a brain that is silent until something happens.
* **No ventral nerve cord.** The fly's legs are run by the VNC, which is not in
  this connectome at all. Descending-neuron rates are decoded into a gait by
  fifty lines of Python, which is a stand-in, not a model of the VNC.
* **Not a fly.** It is a wiring diagram with a plausible point-neuron model on
  top of it, driven by a webcam. Shiu et al. validated their model against real
  behaviour for taste and grooming circuits; nothing here is validated against
  anything.

## Behavioural mapping

The brain has no idea what a hexapod is. The mapping from percepts to neurons
and from neurons to legs is a modelling choice made here, informed by the
literature on these circuits:

| Percept | Population | Why |
|---|---|---|
| Looming person | LC4, LPLC2 | Lobula columnar neurons tuned to angular velocity and expansion; they drive the giant fibre (von Reyn et al. 2017; Ache et al. 2019; Klapoetke et al. 2017) |
| Green object | Sugar GRNs | Stand-in for a sugar source: the fly has no colour-driven foraging pathway of this kind |
| Ambient light (always on) | R1-6, R7, R8 | The photoreceptors. A fixed low rate, standing in for "it is not dark": it reaches the lamina and medulla and no descending neuron, so it keeps the brain working without steering the robot. This is what the EXPLORE state is made of |
| A bright light | MeTu (all subtypes) | Medulla → anterior optic tubercle neurons: where "a bright cue, over there" leaves the optic lobe on the way to the compass and the steering neurons (Omoto et al. 2017; Timaeus et al. 2020; Hulse et al. 2021) |

The sugar GRN drive is deliberately stronger on the right (315 Hz against
150 Hz): the published set has 21 neurons on the left and 10 on the right, so
equal rates would mean half the drive from the right of the camera. Equal drive
per side, not equal rate per neuron.

| Readout | Decoded as | Why |
|---|---|---|
| DNp01 (giant fibre) | ESCAPE | The escape command neuron; a single spike triggers takeoff (Card & Dickinson 2008; von Reyn et al. 2014) |
| DNp09 | forward walking | Drives forward walking and freezing-to-walking transitions (Bidaye et al. 2020) |
| DNa02 | turning | Steering, with a left/right asymmetry (Rayshubskiy et al. 2020) |
| DNge031, DNge059, DNg103, DNge023, DNge042 | FORAGE ("food, go to it") | The descending neurons the sugar GRNs actually drive in this connectome |
| DNpe014, DNpe017, DNpe019, DNpe027, DNp16, DNp51, DNge070 | FORAGE ("a light, go to it") | The descending neurons a one-sided MeTu drive actually reaches, and nothing else does |

**Why there is a feeding readout at all.** DNp09 and DNa02 do not respond to
sugar in the real brain, and that is not a bug in the model: a fly that tastes
sugar on its proboscis extends its proboscis, it does not walk. Measured on
FlyWire 783 with the shipped config, a saturated sugar input leaves DNp09 and
DNa02 at 0 Hz while the five descending neurons above run at 20–60 Hz and stay
at 0 Hz for looming. A robot has legs and no proboscis, so their drive is read
as "food, go to it", and the left/right split steers. Before this, FORAGE was
reachable on the synthetic brain (whose reflex arcs wire sugar straight to the
walking DNs) and effectively unreachable on the real one.

**Why the light input goes in at MeTu and not at the eye.** A walking fly steers
toward light, and the pathway is known: photoreceptors → lamina → medulla →
MeTu → anterior optic tubercle → TuBu → ring neurons → the central-complex
compass → PFL3 → DNa02. This model cannot carry a signal along all of it. Driving
R1-6/R7/R8 at 150 Hz on FlyWire 783 lights up the lamina and medulla (L1, L2,
L3, Lai, Tm1, Tm2, Dm…) and reaches **no** descending neuron at all, however long
it runs — the same wall the tonic ambient drive sits behind. Injecting at MeTu
instead starts the signal part-way along the real pathway, and from there the
connectome does the rest on its own: a one-sided MeTu drive reaches DNa02 on
that side at 30–40 Hz, which is the fly's actual steering neuron, plus the seven
descending neurons in the table. Those seven were picked by measurement, not by
name: every one of them is silent for looming and silent for sugar. Most are
from the recent whole-brain descending-neuron census and have no published
behavioural role, so reading them as "walk toward it" is the same robot
translation as the feeding readout above, and is flagged as such.

The bright-light drive is a little stronger on the right (175 Hz against
150 Hz), for the same reason as the sugar GRNs: 457 MeTu neurons on the left
against 447 on the right, and the left ones reach the descending neurons more
strongly, so equal rates make a light straight ahead read as a light on the
left. Measured with a centred light, the two sides' readouts then sit at 0.55
and 0.54 of full instead of 0.55 and 0.45.

DNa02 is one neuron per side, and one neuron read over 10 ms of brain time is
far too quantised to steer by: it swings a readout between 0 and 1 from frame to
frame. That is why the light readout is also split left/right — those seven
descending neurons are strongly lateralised (a light on the left leaves the
right-hand ones at 0 Hz), so they carry the turn and DNa02 only adds to it.

The EXPLORE state is not a readout: it is what the decoder does when no readout
is calling for anything. The robot walks slowly on a heading that drifts at
random (`decoder.explore_*`), nudged by whatever the steering neurons are
saying, instead of standing still. A fly between stimuli walks around.

The "green object means food" link is the most artificial part of the whole
pipeline and is there because a webcam can find green blobs reliably on a CPU
while the brain is eating the GPU.

## What the picture shows, and what it does not

* Every dot is a real neuron of the loaded connectome, drawn at the position
  that neuron has in the dataset. Nothing is laid out for looks.
* A dot lights up only when that neuron spiked in the simulation during the last
  frame, and its brightness is its firing rate. Nothing is animated.
* The **colour** is worked out per frame from what is driving the brain at that
  moment and the wiring: red if the neuron fired while the looming input was on
  *and* it sits within `viz.pathway_hops` excitatory synapses of that input,
  green for the same with sugar, yellow for the same with the bright-light
  input, blue for every other neuron that fired. The
  pathway distances are a property of the connectome, computed once at startup;
  which colour wins is live.
* So: the shapes, the positions, the timing and which neurons fire are the
  simulation. The colour is a label for *why* a neuron is firing, the glow under
  an active region, the trail and the faint silhouette are styling, and with
  `viz.max_points` set the view draws a fixed random subset of the brain (plus
  every wired population) rather than all 139,248 neurons.
* `viz.symmetric` (on by default) hides the neurons that have no mirror partner
  on the other side. In FlyWire 783 the left lamina hangs below and outside the
  left optic lobe while the right lamina lies flat against its own — the same
  cell types, about the same counts, a different shape in the volume — and that
  asymmetry reads as the left side of the brain bleeding dots. Those neurons are
  still simulated; they are just not drawn. Set it to `false` to see the dataset
  as it is.

## References

* Omoto, J. J. et al. (2017). Visual input to the *Drosophila* central complex
  by developmentally and functionally distinct neuronal populations.
  *Current Biology* **27**, 1098–1110.
  doi:[10.1016/j.cub.2017.02.063](https://doi.org/10.1016/j.cub.2017.02.063)
* Timaeus, L. et al. (2020). Parallel visual pathways with topographic versus
  nontopographic organization connect the *Drosophila* eyes to the central brain.
  *iScience* **23**, 101590.
  doi:[10.1016/j.isci.2020.101590](https://doi.org/10.1016/j.isci.2020.101590)
* Hulse, B. K. et al. (2021). A connectome of the *Drosophila* central complex
  reveals network motifs suitable for flexible navigation and context-dependent
  action selection. *eLife* **10**, e66039.
  doi:[10.7554/eLife.66039](https://doi.org/10.7554/eLife.66039)
* Shiu, P. K. et al. (2024). A *Drosophila* computational brain model reveals
  sensorimotor processing. *Nature* **634**, 210–219.
  doi:[10.1038/s41586-024-07763-9](https://doi.org/10.1038/s41586-024-07763-9).
  Code: [philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model)
* Dorkenwald, S. et al. (2024). Neuronal wiring diagram of an adult brain.
  *Nature* **634**, 124–138.
  doi:[10.1038/s41586-024-07558-y](https://doi.org/10.1038/s41586-024-07558-y)
* Schlegel, P. et al. (2024). Whole-brain annotation and multi-connectome cell
  typing of *Drosophila*. *Nature* **634**, 139–152.
  doi:[10.1038/s41586-024-07686-5](https://doi.org/10.1038/s41586-024-07686-5)
* Stimberg, M., Brette, R. & Goodman, D. F. (2019). Brian 2, an intuitive and
  efficient neural simulator. *eLife* **8**, e47314.
