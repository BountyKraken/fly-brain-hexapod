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
* **No background activity.** With no sensory drive the network is completely
  silent, because nothing injects noise. A real brain is never silent.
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

| Readout | Decoded as | Why |
|---|---|---|
| DNp01 (giant fibre) | ESCAPE | The escape command neuron; a single spike triggers takeoff (Card & Dickinson 2008; von Reyn et al. 2014) |
| DNp09 | forward walking | Drives forward walking and freezing-to-walking transitions (Bidaye et al. 2020) |
| DNa02 | turning | Steering, with a left/right asymmetry (Rayshubskiy et al. 2020) |

The "green object means food" link is the most artificial part of the whole
pipeline and is there because a webcam can find green blobs reliably on a CPU
while the brain is eating the GPU.

## References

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
