"""Engine tests: the integrator, the delay line, the routers, the signs."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import torch

from flybrain.config import LIFConfig
from flybrain.connectome import build_synthetic
from flybrain.engine import LIFNetwork

from .conftest import line_connectome


def test_resting_network_is_silent(small_brain):
    net = LIFNetwork(small_brain, LIFConfig(), device="cpu", seed=0)
    stats = net.run(500)
    assert stats.spikes == 0
    assert float(net.v.max()) == pytest.approx(LIFConfig().v_rest_mv)


def test_membrane_time_constant_is_exact():
    """With g held (effectively) constant, v must relax with tau_m."""
    cfg = LIFConfig(tau_syn_ms=1e9, v_threshold_mv=1e9)
    conn = line_connectome([1.0])
    net = LIFNetwork(conn, cfg, device="cpu", seed=0)
    net.g.fill_(10.0)
    net.run(int(cfg.tau_m_ms / cfg.dt_ms))  # one time constant
    expected = cfg.v_rest_mv + 10.0 * (1.0 - math.exp(-1.0))
    assert float(net.v[0]) == pytest.approx(expected, rel=1e-3)


def test_synaptic_time_constant_is_exact():
    cfg = LIFConfig(v_threshold_mv=1e9)
    net = LIFNetwork(line_connectome([1.0]), cfg, device="cpu", seed=0)
    net.g.fill_(8.0)
    net.run(int(cfg.tau_syn_ms / cfg.dt_ms))
    assert float(net.g[0]) == pytest.approx(8.0 * math.exp(-1.0), rel=1e-3)


def test_spike_resets_voltage_and_conductance():
    cfg = LIFConfig()
    net = LIFNetwork(line_connectome([1.0]), cfg, device="cpu", seed=0)
    net.v[0] = cfg.v_threshold_mv + 1.0
    net.g[0] = 25.0
    stats = net.run(1)
    assert stats.spikes == 1
    assert float(net.v[0]) == pytest.approx(cfg.v_reset_mv)
    assert float(net.g[0]) == 0.0
    assert int(net.spike_count[0]) == 1


def test_refractory_period_blocks_immediate_respike():
    cfg = LIFConfig()
    net = LIFNetwork(line_connectome([1.0]), cfg, device="cpu", seed=0)
    assert net.refractory_steps == 22  # 2.2 ms / 0.1 ms
    net.v[0] = cfg.v_threshold_mv + 1.0
    net.run(1)
    # Hold it above threshold: it must stay silent for the refractory window.
    for _ in range(net.refractory_steps - 1):
        net.v[0] = cfg.v_threshold_mv + 1.0
        assert net.run(1).spikes == 0
    net.v[0] = cfg.v_threshold_mv + 1.0
    assert net.run(1).spikes == 1


def test_synaptic_delay_is_exactly_1_8_ms():
    """A spike must land on the target 18 steps later, not 17 or 19."""
    cfg = LIFConfig()
    net = LIFNetwork(line_connectome([5.0]), cfg, device="cpu", seed=0)
    assert net.delay_steps == 18
    net.v[0] = cfg.v_threshold_mv + 1.0
    net.run(1)  # neuron 0 spikes on this step
    for _ in range(net.delay_steps - 1):
        net.run(1)
        assert float(net.g[1]) == 0.0, "arrived early"
    net.run(1)
    assert float(net.g[1]) > 0.0, "never arrived"


def test_inhibitory_presynaptic_neuron_flips_the_sign():
    conn = line_connectome([4.0])
    conn.inhibitory[0] = True
    # from_edges applies the sign at pack time, so rebuild through it.
    rebuilt = line_connectome([4.0])
    rebuilt.weights = -np.abs(rebuilt.weights)
    net = LIFNetwork(rebuilt, LIFConfig(), device="cpu", seed=0)
    net.v[0] = LIFConfig().v_threshold_mv + 1.0
    net.run(net.delay_steps + 1)
    assert float(net.g[1]) < 0.0


def test_synthetic_sign_convention_matches_transmitter():
    conn = build_synthetic(n_neurons=320, population_size=8, seed=3)
    pre = np.repeat(np.arange(conn.n_neurons), np.diff(conn.indptr))
    weights = np.asarray(conn.weights, dtype=np.float32)
    assert np.all(weights[conn.inhibitory[pre]] <= 0)
    assert np.all(weights[~conn.inhibitory[pre]] >= 0)


def test_gather_and_spmv_routers_agree(small_brain):
    results = {}
    for router in ("gather", "spmv"):
        cfg = LIFConfig(router=router)
        net = LIFNetwork(small_brain, cfg, device="cpu", seed=11)
        drive = np.arange(32, dtype=np.int64)
        net.set_drive(drive, np.full(drive.size, 200.0, dtype=np.float32))
        net.run(400)
        results[router] = (net.v.clone(), net.g.clone(), int(net.spike_count.sum()))
    v_gather, g_gather, n_gather = results["gather"]
    v_spmv, g_spmv, n_spmv = results["spmv"]
    assert n_gather == n_spmv
    torch.testing.assert_close(v_gather, v_spmv, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(g_gather, g_spmv, rtol=1e-4, atol=1e-3)


def test_poisson_drive_makes_the_driven_neurons_fire(small_brain):
    net = LIFNetwork(small_brain, LIFConfig(), device="cpu", seed=5)
    drive = np.arange(8, dtype=np.int64)
    net.set_drive(drive, np.full(drive.size, 150.0, dtype=np.float32))
    stats = net.run(2000)  # 200 ms
    fired = net.spike_count[:8].to(torch.float32).mean().item()
    rate = fired * (1000.0 / stats.brain_ms)
    # One Poisson event is 250 x 0.275 = 68.75 mV, well above the 7 mV gap, so
    # each event should produce a spike except during the refractory period.
    assert 100.0 < rate < 160.0


def test_drive_rates_can_be_updated_in_place(small_brain):
    net = LIFNetwork(small_brain, LIFConfig(), device="cpu", seed=5)
    drive = np.arange(8, dtype=np.int64)
    net.set_drive(drive, np.zeros(drive.size, dtype=np.float32))
    assert net.run(500).spikes == 0
    net.update_drive_rates(np.full(drive.size, 200.0, dtype=np.float32))
    assert net.run(500).spikes > 0
    with pytest.raises(ValueError):
        net.update_drive_rates(np.zeros(3, dtype=np.float32))


def test_memory_report_scales_with_precision(small_brain):
    fp16 = LIFNetwork(small_brain, LIFConfig(), device="cpu", seed=0).memory_report()
    assert fp16["total_mb"] > 0
    assert set(fp16) == {"topology_mb", "state_mb", "delay_ring_mb", "total_mb"}


def test_reset_state_returns_to_rest(small_brain):
    cfg = LIFConfig()
    net = LIFNetwork(small_brain, cfg, device="cpu", seed=2)
    drive = np.arange(16, dtype=np.int64)
    net.set_drive(drive, np.full(drive.size, 200.0, dtype=np.float32))
    net.run(300)
    net.reset_state()
    assert int(net.spike_count.sum()) == 0
    assert float(net.g.abs().max()) == 0.0
    assert float(net.v.min()) == pytest.approx(cfg.v_rest_mv)
    assert net.brain_time_ms == 0.0


def _per_step(cfg: LIFConfig, n: int) -> LIFConfig:
    """Same config, forced onto the one-step-at-a-time path (a cap that never bites)."""
    return dataclasses.replace(cfg, max_active_per_step=n + 1)


@pytest.mark.parametrize("chunks", [[400], [1, 7, 18, 19, 25, 100, 230], [3] * 50])
def test_block_stepping_matches_per_step_exactly(small_brain, chunks):
    """Blocks route a whole delay's worth of spikes at once; the result must not move.

    Odd chunk sizes walk the ring cursor through every wrap-around case.
    """
    results = []
    for cfg in (_per_step(LIFConfig(), small_brain.n_neurons), LIFConfig()):
        net = LIFNetwork(small_brain, cfg, device="cpu", seed=13)
        drive = np.arange(24, dtype=np.int64)
        net.set_drive(drive, np.full(drive.size, 180.0, dtype=np.float32))
        spikes = [net.run(k).spikes for k in chunks]
        results.append((spikes, net.spike_count.clone(), net.v.clone(), net.g.clone()))
    (s_ref, c_ref, v_ref, g_ref), (s_blk, c_blk, v_blk, g_blk) = results
    assert sum(s_ref) > 0
    assert s_blk == s_ref
    assert torch.equal(c_blk, c_ref)
    torch.testing.assert_close(v_blk, v_ref, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(g_blk, g_ref, rtol=1e-5, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_graph_replay_matches_eager(small_brain):  # pragma: no cover - needs a GPU
    results = []
    for graphs in (False, True):
        net = LIFNetwork(small_brain, LIFConfig(cuda_graphs=graphs), device="cuda", seed=3)
        drive = np.arange(24, dtype=np.int64)
        net.set_drive(drive, np.full(drive.size, 180.0, dtype=np.float32))
        spikes = [net.run(k).spikes for k in (100, 100, 37, 100)]
        # A new drive must drop the captured graphs, not replay stale ones.
        net.set_drive(drive[:8], np.full(8, 300.0, dtype=np.float32))
        spikes.append(net.run(100).spikes)
        results.append((spikes, net.spike_count.cpu(), bool(net._graphs)))
    (s_eager, c_eager, _), (s_graph, c_graph, captured) = results
    assert captured
    assert s_graph == s_eager
    assert torch.equal(c_graph, c_eager)


def test_max_active_per_step_clips_runaway(small_brain):
    cfg = LIFConfig(max_active_per_step=4)
    net = LIFNetwork(small_brain, cfg, device="cpu", seed=4)
    drive = np.arange(64, dtype=np.int64)
    net.set_drive(drive, np.full(drive.size, 400.0, dtype=np.float32))
    stats = net.run(300)
    assert stats.clipped_steps > 0


def test_old_gpus_fall_back_to_the_cpu():
    from flybrain.engine.lif import _arch_supported

    built = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]
    assert not _arch_supported(built, 6, 1)  # GTX 10xx (Pascal)
    assert not _arch_supported(built, 5, 2)  # Maxwell
    assert _arch_supported(built, 7, 5)  # RTX 20xx
    assert _arch_supported(built, 8, 9)  # RTX 40xx runs sm_86 code
    assert _arch_supported(built, 12, 0)
    assert _arch_supported(["sm_80", "compute_90"], 12, 0)  # PTX for newer cards
    assert _arch_supported(["sm_90a"], 9, 0)
