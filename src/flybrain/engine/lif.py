"""The spiking brain: a leaky integrate-and-fire network over the connectome.

Model (Shiu et al. 2024, Nature 634:210-219), per neuron i:

    tau_m dv_i/dt = g_i - (v_i - v_rest)
    tau_s dg_i/dt = -g_i
    v_i > v_th  ->  spike, v_i := v_reset, g_i := 0, refractory for T_ref

A presynaptic spike adds ``synapse_count * w_syn`` millivolts to the
postsynaptic ``g``, ``delay`` milliseconds later, negated when the presynaptic
neuron is GABAergic or glutamatergic.

Implementation notes that matter on a 6 GB laptop GPU:

* **Weights are fp16, indices int32.** 50M synapses then cost ~300 MB instead of
  ~600 MB, so the brain fits alongside OpenCV and the visualiser.
* **The default router is "gather", not a sparse mat-vec.** At 0.1 ms steps a
  139k-neuron brain fires on the order of a hundred spikes per step, so touching
  only the outgoing edges of the neurons that actually spiked is orders of
  magnitude less work than multiplying the whole matrix by a vector that is
  ~99.9% zeros.
* **Axonal delay is a ring buffer of spike masks**, 18 steps deep at the default
  1.8 ms / 0.1 ms, costing 18 bits per neuron.
* **Steps run in blocks as long as the delay.** A spike reaches its targets 18
  steps after it fires, so everything delivered during the next 18 steps is
  already in the ring. Each block routes all of it in one gather, then runs its
  integration steps with no host round trip. On CUDA those steps are replayed
  as one captured graph: a step is ~20 kernels on 139k floats, each a few
  microseconds of GPU work, so launching them one by one was the real cost.
* State updates are in-place. The only per-block allocations are a copy of the
  ring slots the block drains (steps x n bools) and the gathered edge slices,
  whose size tracks the spike count.
"""

from __future__ import annotations

import contextlib
import math
import sys
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch

from ..config import Config, LIFConfig
from ..connectome.schema import Connectome

__all__ = ["LIFNetwork", "StepStats", "resolve_device"]


def resolve_device(name: str = "auto") -> torch.device:
    """Pick a torch device. ``auto`` prefers CUDA when it is actually usable."""
    if name == "auto":
        return torch.device("cuda" if _cuda_usable() else "cpu")
    return torch.device(name)


def _cuda_usable() -> bool:
    """CUDA is there *and* this PyTorch build has kernels for the card.

    ``torch.cuda.is_available()`` is true on any NVIDIA card with a driver, but a
    PyTorch build only carries kernels for some GPU generations; on an older card
    the first kernel launch fails ("no kernel image is available"). That matters
    for the standalone app, which runs on whatever PC it is sent to.
    """
    if not torch.cuda.is_available():
        return False
    try:
        major, minor = torch.cuda.get_device_capability(0)
        arches = torch.cuda.get_arch_list()
        if arches and not _arch_supported(arches, major, minor):
            print(
                f"note: this GPU (compute {major}.{minor}) is too old for the installed "
                "PyTorch build; running the brain on the CPU",
                file=sys.stderr,
            )
            return False
        probe = torch.ones(8, device="cuda")
        probe.add_(1)
        torch.cuda.synchronize()
        return True
    except Exception as exc:  # pragma: no cover - depends on the machine
        print(f"note: CUDA is present but not usable ({exc}); running on the CPU", file=sys.stderr)
        return False


def _arch_supported(arches: list[str], major: int, minor: int) -> bool:
    """Whether a build compiled for ``arches`` (e.g. ``sm_75``, ``sm_120``,
    ``compute_90``) runs on a card of compute capability ``major.minor``.

    Real code (sm_XY) runs on the same major version at an equal or higher minor;
    PTX (compute_XY) is compiled by the driver for any newer card.
    """
    for arch in arches:
        kind, _, number = arch.partition("_")
        digits = number.rstrip("abcdefghijklmnopqrstuvwxyz")
        if not digits.isdigit():
            continue
        amajor, aminor = divmod(int(digits), 10)
        if kind == "sm" and amajor == major and aminor <= minor:
            return True
        if kind == "compute" and (amajor, aminor) <= (major, minor):
            return True
    return False


@dataclass
class StepStats:
    """What the brain did over one batch of substeps."""

    substeps: int = 0
    spikes: int = 0
    routed_edges: int = 0
    brain_ms: float = 0.0
    clipped_steps: int = 0

    @property
    def mean_rate_hz(self) -> float:
        """Mean rate across the whole population over this batch."""
        if self.brain_ms <= 0 or self.spikes == 0:
            return 0.0
        return self.spikes / (self.brain_ms / 1000.0)


@dataclass
class _Drive:
    index: torch.Tensor
    rate_hz: torch.Tensor


@dataclass
class _Transpose:
    """Postsynaptic-major copy of the graph, built only for the spmv router."""

    indptr: torch.Tensor
    indices: torch.Tensor
    weights: torch.Tensor
    csr: torch.Tensor | None = field(default=None)


class LIFNetwork:
    """A connectome-sized LIF population on one torch device."""

    def __init__(
        self,
        conn: Connectome,
        cfg: LIFConfig | Config | None = None,
        *,
        device: torch.device | str = "cpu",
        seed: int = 0,
    ) -> None:
        if isinstance(cfg, Config):
            cfg = cfg.lif
        self.p = cfg or LIFConfig()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.n = conn.n_neurons
        self.conn = conn

        dev = self.device
        self.generator = torch.Generator(device=dev)
        self.generator.manual_seed(seed)

        # -- topology (presynaptic-major CSR) -------------------------------------------
        self.indptr = torch.from_numpy(np.ascontiguousarray(conn.indptr, dtype=np.int64)).to(dev)
        self.indices = torch.from_numpy(np.ascontiguousarray(conn.indices, dtype=np.int32)).to(dev)
        weights = conn.weights
        if weights.dtype == np.float16 and dev.type == "cpu":
            # fp16 arithmetic on CPU is emulated and slow; keep CPU runs in fp32.
            weights = weights.astype(np.float32)
        self.weights = torch.from_numpy(np.ascontiguousarray(weights)).to(dev)
        self.row_len = (self.indptr[1:] - self.indptr[:-1]).contiguous()

        # -- state ------------------------------------------------------------------------
        self.v = torch.full((self.n,), self.p.v_rest_mv, dtype=torch.float32, device=dev)
        self.g = torch.zeros(self.n, dtype=torch.float32, device=dev)
        self.refractory = torch.zeros(self.n, dtype=torch.int16, device=dev)
        self.spike_count = torch.zeros(self.n, dtype=torch.int32, device=dev)

        self.delay_steps = max(1, round(self.p.delay_ms / self.p.dt_ms))
        self.refractory_steps = max(0, round(self.p.refractory_ms / self.p.dt_ms))
        self.delay_ring = torch.zeros((self.delay_steps, self.n), dtype=torch.bool, device=dev)
        self._ring_cursor = 0

        # Exact exponential decay over one step: same cost as forward Euler, no
        # stability limit, and dt can be raised without the model blowing up.
        self.g_decay = math.exp(-self.p.dt_ms / self.p.tau_syn_ms)
        self.v_decay = math.exp(-self.p.dt_ms / self.p.tau_m_ms)
        self.dt_s = self.p.dt_ms / 1000.0
        self.poisson_weight = self.p.poisson_gain * self.p.w_syn_mv

        self._drive = _Drive(
            index=torch.zeros(0, dtype=torch.int64, device=dev),
            rate_hz=torch.zeros(0, dtype=torch.float32, device=dev),
        )
        self._target = torch.empty(self.n, dtype=torch.float32, device=dev)
        self._arange = torch.arange(1024, dtype=torch.int64, device=dev)
        self._spike_total = torch.zeros((), dtype=torch.int64, device=dev)
        self._transpose: _Transpose | None = None
        self.brain_time_ms = 0.0

        # -- block stepping ----------------------------------------------------------------
        # Synaptic input delivered on each step of the current block, and the spikes
        # each step produced; both are written in place so a captured graph can
        # replay against the same storage.
        d = self.delay_steps
        self._block_input = torch.zeros((d, self.n), dtype=torch.float32, device=dev)
        self._block_spikes = torch.zeros((d, self.n), dtype=torch.bool, device=dev)
        # Ring slot for "cursor + k", for any cursor and k < delay, without a modulo.
        self._slot_of = torch.arange(2 * d, dtype=torch.int64, device=dev) % d
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._use_graphs = dev.type == "cuda" and self.p.cuda_graphs

    # -- introspection -------------------------------------------------------------------

    @property
    def n_edges(self) -> int:
        return int(self.indices.numel())

    def memory_report(self) -> dict[str, float]:
        """Megabytes held by the network, broken down. Mind the 6 GB ceiling."""
        topology = sum(
            t.element_size() * t.numel() for t in (self.indptr, self.indices, self.weights)
        )
        state = sum(
            t.element_size() * t.numel()
            for t in (
                self.v,
                self.g,
                self.refractory,
                self.spike_count,
                self._target,
                self._block_input,
                self._block_spikes,
            )
        )
        ring = self.delay_ring.element_size() * self.delay_ring.numel()
        return {
            "topology_mb": topology / 1e6,
            "state_mb": state / 1e6,
            "delay_ring_mb": ring / 1e6,
            "total_mb": (topology + state + ring) / 1e6,
        }

    # -- drive --------------------------------------------------------------------------

    def set_drive(
        self, index: np.ndarray | torch.Tensor, rate_hz: np.ndarray | torch.Tensor
    ) -> None:
        """Set the Poisson drive: ``index`` neurons driven at ``rate_hz`` each."""
        idx = torch.as_tensor(index, dtype=torch.int64, device=self.device)
        rate = torch.as_tensor(rate_hz, dtype=torch.float32, device=self.device)
        if idx.shape != rate.shape:
            raise ValueError("drive index and rate must have the same shape")
        # Private copies: update_drive_rates writes into this storage in place, and a
        # captured graph reads it, so it must not alias a tensor the caller owns.
        self._drive = _Drive(index=idx.clone().contiguous(), rate_hz=rate.clone().contiguous())
        # Captured graphs read the old drive tensors; drop them.
        self._graphs.clear()

    def update_drive_rates(self, rate_hz: np.ndarray | torch.Tensor) -> None:
        """Update the rates in place, keeping the same neuron index."""
        rate = torch.as_tensor(rate_hz, dtype=torch.float32, device=self.device)
        if rate.shape != self._drive.rate_hz.shape:
            raise ValueError("rate vector shape does not match the configured drive")
        self._drive.rate_hz.copy_(rate)

    def clear_drive(self) -> None:
        self.set_drive(
            torch.zeros(0, dtype=torch.int64, device=self.device),
            torch.zeros(0, dtype=torch.float32, device=self.device),
        )

    # -- simulation -----------------------------------------------------------------------

    def reset_counters(self) -> None:
        self.spike_count.zero_()
        self._spike_total.zero_()

    def reset_state(self) -> None:
        self.v.fill_(self.p.v_rest_mv)
        self.g.zero_()
        self.refractory.zero_()
        self.delay_ring.zero_()
        self._ring_cursor = 0
        self.reset_counters()
        self.brain_time_ms = 0.0

    def run(self, substeps: int) -> StepStats:
        """Advance the brain by ``substeps`` x ``dt``."""
        before = int(self._spike_total)
        routed = 0
        clipped = 0
        if self.p.router == "spmv" or self.p.max_active_per_step:
            # Reference router and per-step clipping keep the one-step-at-a-time path.
            for _ in range(substeps):
                r, c = self._step()
                routed += r
                clipped += c
        else:
            done = 0
            while done < substeps:
                steps = min(self.delay_steps, substeps - done)
                routed += self._run_block(steps)
                done += steps
        stats = StepStats(
            substeps=substeps,
            spikes=int(self._spike_total) - before,
            routed_edges=routed,
            brain_ms=substeps * self.p.dt_ms,
            clipped_steps=clipped,
        )
        self.brain_time_ms += stats.brain_ms
        return stats

    def _step(self) -> tuple[int, int]:
        p = self.p

        # 1. Deliver the spikes that left their somata `delay` ago.
        delayed = self.delay_ring[self._ring_cursor]
        active = torch.nonzero(delayed, as_tuple=False).flatten()
        routed = 0
        clipped = 0
        if active.numel():
            if p.max_active_per_step and active.numel() > p.max_active_per_step:
                active = active[: p.max_active_per_step]
                clipped = 1
            routed = self._route(active)
        delayed.zero_()

        # 2. Poisson drive, straight into the conductance term.
        drive = self._drive
        if drive.index.numel():
            events = torch.poisson(drive.rate_hz * self.dt_s, generator=self.generator)
            self.g.index_add_(0, drive.index, events * self.poisson_weight)

        # 3. Integrate: g relaxes to 0, v relaxes toward v_rest + g.
        self.g.mul_(self.g_decay)
        torch.add(self.g, p.v_rest_mv, out=self._target)
        self.v.sub_(self._target).mul_(self.v_decay).add_(self._target)

        # 4. Threshold, honouring the refractory counter. The counter is ticked
        #    before the test so that a neuron which spiked at step t is eligible
        #    again at exactly t + refractory_steps.
        if self.refractory_steps:
            self.refractory.sub_((self.refractory > 0).to(torch.int16))
            spikes = (self.v > p.v_threshold_mv) & (self.refractory <= 0)
            self.refractory.masked_fill_(spikes, self.refractory_steps)
        else:
            spikes = self.v > p.v_threshold_mv
        self.v.masked_fill_(spikes, p.v_reset_mv)
        self.g.masked_fill_(spikes, 0.0)
        self.spike_count.add_(spikes)
        self._spike_total.add_(spikes.sum())

        # Queue this step's spikes for delivery `delay_steps` from now: the slot
        # just drained is the one read again after a full lap of the ring.
        delayed |= spikes
        self._ring_cursor = (self._ring_cursor + 1) % self.delay_steps
        return routed, clipped

    # -- block stepping -----------------------------------------------------------------------

    def _run_block(self, steps: int) -> int:
        """Advance ``steps`` (at most one delay) steps; same result as ``_step`` x steps.

        Step k of the block drains ring slot ``cursor + k`` and refills it with its
        own spikes. Because ``steps <= delay``, no step in the block reads a slot
        another step of the block wrote, so all the input the block will receive
        can be routed up front, and the steps themselves need no host round trip.
        """
        routed = self._route_block(steps)

        graph = self._graphs.get(steps)
        if graph is not None:
            graph.replay()
        else:
            # The first block of each length runs eagerly, which also warms up the
            # kernels; later blocks of that length replay a captured graph.
            self._integrate_block(steps)
            if self._use_graphs:
                self._capture(steps)

        c0 = self._ring_cursor
        first = min(steps, self.delay_steps - c0)
        self.delay_ring[c0 : c0 + first].copy_(self._block_spikes[:first])
        if steps > first:
            self.delay_ring[: steps - first].copy_(self._block_spikes[first:steps])
        self._ring_cursor = (c0 + steps) % self.delay_steps
        self._spike_total.add_(self._block_spikes[:steps].sum())
        return routed

    def _route_block(self, steps: int) -> int:
        """Fill ``_block_input[k]`` with the synaptic input step k will receive.

        The gather router for a whole block at once: one gather over every spike
        waiting in the slots this block drains, scattered into a (steps, n) buffer
        instead of into g. Two host syncs per block rather than two per step.
        """
        block_input = self._block_input[:steps]
        block_input.zero_()
        slots = self._slot_of[self._ring_cursor : self._ring_cursor + steps]
        pending = torch.nonzero(self.delay_ring.index_select(0, slots), as_tuple=False)
        if pending.numel() == 0:
            return 0
        step_of, active = pending[:, 0], pending[:, 1]
        starts = self.indptr.index_select(0, active)
        counts = self.row_len.index_select(0, active)
        total = int(counts.sum())
        if total == 0:
            return 0
        if total > self._arange.numel():
            self._arange = torch.arange(total * 2, dtype=torch.int64, device=self.device)
        offsets = torch.cumsum(counts, dim=0).sub_(counts)
        flat = torch.repeat_interleave(starts, counts, output_size=total)
        flat += self._arange[:total] - torch.repeat_interleave(offsets, counts, output_size=total)

        targets = self.indices.index_select(0, flat).to(torch.int64)
        values = self.weights.index_select(0, flat).to(torch.float32)
        targets += torch.repeat_interleave(step_of, counts, output_size=total) * self.n
        block_input.view(-1).index_add_(0, targets, values)
        return total

    def _integrate_block(self, steps: int) -> None:
        """Steps 2-4 of ``_step`` for each step of the block. Graph-capturable.

        Reads ``_block_input`` and the drive, writes ``_block_spikes``; touches only
        persistent tensors, in place, with no host syncs and no Python branching on
        tensor values, so it can be captured once and replayed.
        """
        p = self.p
        drive = self._drive
        driven = drive.index.numel() > 0
        for k in range(steps):
            # 1. Spikes that left their somata `delay` ago (routed by _route_block).
            self.g.add_(self._block_input[k])

            # 2. Poisson drive, straight into the conductance term.
            if driven:
                events = torch.poisson(drive.rate_hz * self.dt_s, generator=self.generator)
                self.g.index_add_(0, drive.index, events * self.poisson_weight)

            # 3. Integrate: g relaxes to 0, v relaxes toward v_rest + g.
            self.g.mul_(self.g_decay)
            torch.add(self.g, p.v_rest_mv, out=self._target)
            self.v.sub_(self._target).mul_(self.v_decay).add_(self._target)

            # 4. Threshold, honouring the refractory counter (same rule as _step).
            spikes = self._block_spikes[k]
            if self.refractory_steps:
                self.refractory.sub_((self.refractory > 0).to(torch.int16))
                torch.gt(self.v, p.v_threshold_mv, out=spikes)
                spikes.logical_and_(self.refractory <= 0)
                self.refractory.masked_fill_(spikes, self.refractory_steps)
            else:
                torch.gt(self.v, p.v_threshold_mv, out=spikes)
            self.v.masked_fill_(spikes, p.v_reset_mv)
            self.g.masked_fill_(spikes, 0.0)
            self.spike_count.add_(spikes)

    def _capture(self, steps: int) -> None:
        """Capture ``_integrate_block(steps)`` as a CUDA graph, or give up on graphs."""
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                self._integrate_block(steps)
        except RuntimeError as exc:  # pragma: no cover - depends on driver / torch build
            # A capture the driver invalidated leaves that error pending, and the
            # next kernel launch would raise it. synchronize() does not clear it;
            # one throwaway launch does.
            with contextlib.suppress(RuntimeError):
                torch.zeros(1, device=self.device).add_(1)
            warnings.warn(
                f"CUDA graph capture failed ({exc}); running eagerly. Set "
                "lif.cuda_graphs = false to silence this.",
                RuntimeWarning,
                stacklevel=3,
            )
            self._use_graphs = False
            self._graphs.clear()
            return
        self._graphs[steps] = graph

    # -- synaptic routing ---------------------------------------------------------------------

    def _route(self, active: torch.Tensor) -> int:
        if self.p.router == "spmv":
            return self._route_spmv(active)
        return self._route_gather(active)

    def _route_gather(self, active: torch.Tensor) -> int:
        """Accumulate the outgoing edges of ``active`` into g.

        Builds one flat index into the CSR arrays covering the concatenation of
        the active neurons' rows, then scatter-adds into g. Cost is proportional
        to the number of synapses that actually carried a spike.
        """
        starts = self.indptr.index_select(0, active)
        counts = self.row_len.index_select(0, active)
        total = int(counts.sum())
        if total == 0:
            return 0
        if total > self._arange.numel():
            self._arange = torch.arange(total * 2, dtype=torch.int64, device=self.device)
        offsets = torch.cumsum(counts, dim=0).sub_(counts)
        flat = torch.repeat_interleave(starts, counts, output_size=total)
        flat += self._arange[:total] - torch.repeat_interleave(offsets, counts, output_size=total)

        # index_add_ takes an int32 index, so the targets never need widening.
        targets = self.indices.index_select(0, flat)
        values = self.weights.index_select(0, flat)
        self.g.index_add_(0, targets, values.to(self.g.dtype))
        return total

    def _route_spmv(self, active: torch.Tensor) -> int:
        """Reference path: a full sparse mat-vec against the transposed graph.

        Correct by construction and useful for validating the gather path, but it
        keeps a second, postsynaptic-major copy of the graph (so roughly double
        the memory) and does O(all synapses) work per step. Not for production.
        """
        t = self._ensure_transpose()
        vec = torch.zeros(self.n, dtype=t.weights.dtype, device=self.device)
        vec[active] = 1
        assert t.csr is not None
        self.g.add_(torch.mv(t.csr, vec).to(self.g.dtype))
        return int(self.row_len.index_select(0, active).sum())

    def _ensure_transpose(self) -> _Transpose:
        if self._transpose is not None:
            return self._transpose
        conn = self.conn
        post = conn.indices.astype(np.int64)
        pre = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(conn.indptr))
        order = np.argsort(post, kind="stable")
        counts = np.bincount(post, minlength=self.n)
        indptr = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        weights = np.asarray(conn.weights)[order]
        if weights.dtype == np.float16 and self.device.type == "cpu":
            weights = weights.astype(np.float32)
        t = _Transpose(
            indptr=torch.from_numpy(indptr).to(self.device),
            indices=torch.from_numpy(pre[order]).to(self.device),
            weights=torch.from_numpy(np.ascontiguousarray(weights)).to(self.device),
        )
        with warnings.catch_warnings():
            # torch is chatty about sparse CSR being beta; this path is opt-in.
            warnings.simplefilter("ignore", UserWarning)
            t.csr = torch.sparse_csr_tensor(t.indptr, t.indices, t.weights, size=(self.n, self.n))
        self._transpose = t
        return t

    # -- readout ------------------------------------------------------------------------------

    def rates_hz(self, window_ms: float) -> torch.Tensor:
        """Per-neuron firing rate over the counter window."""
        if window_ms <= 0:
            return torch.zeros(self.n, dtype=torch.float32, device=self.device)
        return self.spike_count.to(torch.float32) * (1000.0 / window_ms)

    def population_rates(
        self, groups: dict[str, torch.Tensor], window_ms: float
    ) -> dict[str, float]:
        """Mean firing rate (Hz) per named population, in one device round trip."""
        if window_ms <= 0 or not groups:
            return dict.fromkeys(groups, 0.0)
        names = list(groups)
        sums = torch.zeros(len(names), dtype=torch.float32, device=self.device)
        for i, name in enumerate(names):
            idx = groups[name]
            if idx.numel():
                sums[i] = self.spike_count.index_select(0, idx).to(torch.float32).mean()
        scale = 1000.0 / window_ms
        values = (sums * scale).detach().cpu().tolist()
        return dict(zip(names, values, strict=True))

    def snapshot_rates(self, window_ms: float) -> np.ndarray:
        """Per-neuron rate as numpy, for the visualiser."""
        if window_ms <= 0:
            return np.zeros(self.n, dtype=np.float32)
        return (
            (self.spike_count.to(torch.float32) * (1000.0 / window_ms))
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )
