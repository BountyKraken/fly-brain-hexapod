"""Injection, decoding, gait and the robot link."""

from __future__ import annotations

import json
import socket

import numpy as np
import pytest

from flybrain.config import Config, DecoderConfig, InjectionGroup, Readout, RobotConfig
from flybrain.connectome import Registry
from flybrain.control import Behaviour, InjectionMap, MotorCommand, MotorDecoder
from flybrain.engine import LIFNetwork
from flybrain.robot import GaitEngine, NullLink, PrintLink, UdpJsonLink, make_link, payload_for
from flybrain.robot.gait import TRIPOD_A
from flybrain.vision import Percept

# -- percept channels --------------------------------------------------------------


def test_channel_splits_by_horizontal_offset():
    centred = Percept(threat=1.0, threat_offset=0.0)
    assert centred.channel("threat_left") == pytest.approx(0.5)
    assert centred.channel("threat_right") == pytest.approx(0.5)

    left = Percept(threat=1.0, threat_offset=-1.0)
    assert left.channel("threat_left") == pytest.approx(1.0)
    assert left.channel("threat_right") == pytest.approx(0.0)

    food = Percept(food=0.8, food_offset=0.5)
    assert food.channel("food_right") == pytest.approx(0.6)
    assert food.channel("food_left") == pytest.approx(0.2)
    assert food.channel("tonic") == 1.0

    light = Percept(light=1.0, light_offset=-0.5)
    assert light.channel("light_left") == pytest.approx(0.75)
    assert light.channel("light_right") == pytest.approx(0.25)
    assert light.channel("light") == pytest.approx(1.0)


def test_unknown_channel_is_an_error():
    with pytest.raises(KeyError, match="unknown percept channel"):
        Percept().channel("smell")


def test_percept_smoothing_blends_toward_the_new_value():
    old = Percept(threat=1.0, food=1.0, light=1.0)
    new = Percept(threat=0.0, food=0.0, light=0.0)
    blended = new.smoothed(old, 0.75)
    assert blended.threat == pytest.approx(0.75)
    assert blended.light == pytest.approx(0.75)
    assert new.smoothed(old, 0.0).threat == 0.0


# -- injection ----------------------------------------------------------------------


def test_injection_binds_groups_to_neurons_and_drives_them(small_brain, small_config):
    registry = Registry(small_brain)
    mapping = InjectionMap(small_config, registry)
    assert mapping.n_driven == sum(b.selection.size for b in mapping.bindings)
    assert mapping.n_driven > 0

    rates = mapping.rate_vector(Percept(threat=1.0, threat_offset=-1.0))
    by_name = {b.group.name: b.last_rate_hz for b in mapping.bindings}
    assert by_name["looming_left"] == pytest.approx(150.0)
    assert by_name["looming_right"] == pytest.approx(0.0)
    assert by_name["sugar_left"] == pytest.approx(0.0)
    assert rates.max() == pytest.approx(150.0)

    # The flat rate vector lines up with the flat index.
    left = mapping.bindings[0]
    assert np.all(rates[left.start : left.stop] == 150.0)


def test_injection_threshold_gates_weak_percepts(small_brain):
    cfg = Config()
    cfg.injection.groups = [
        InjectionGroup(
            name="lc",
            cell_types=["LC4"],
            driver="threat",
            threshold=0.5,
            base_rate_hz=2.0,
            max_rate_hz=100.0,
        )
    ]
    mapping = InjectionMap(cfg, Registry(small_brain))
    mapping.rate_vector(Percept(threat=0.4))
    assert mapping.bindings[0].last_rate_hz == pytest.approx(2.0)
    mapping.rate_vector(Percept(threat=1.0))
    assert mapping.bindings[0].last_rate_hz == pytest.approx(100.0)


def test_injection_attaches_to_the_engine(small_brain, small_config):
    net = LIFNetwork(small_brain, small_config.lif, device="cpu", seed=0)
    mapping = InjectionMap(small_config, Registry(small_brain))
    mapping.attach(net)
    mapping.apply(net, Percept(food=1.0, food_offset=0.0))
    stats = net.run(600)
    assert stats.spikes > 0


def test_empty_population_is_reported_not_crashed(small_brain):
    cfg = Config()
    cfg.injection.groups = [InjectionGroup(name="ghost", cell_types=["NOPE*"], driver="threat")]
    mapping = InjectionMap(cfg, Registry(small_brain))
    assert mapping.n_driven == 0
    assert "matched 0" in mapping.report() or "0 neurons" in mapping.report()


# -- decoder -------------------------------------------------------------------------


def _decoder(small_brain, **kwargs) -> MotorDecoder:
    cfg = DecoderConfig(
        readouts=[
            Readout(name="escape", cell_types=["DNp01"], full_rate_hz=80.0),
            Readout(name="forward", cell_types=["DNp09"], full_rate_hz=50.0),
            Readout(name="turn_left", cell_types=["DNa02"], side="left", full_rate_hz=45.0),
            Readout(name="turn_right", cell_types=["DNa02"], side="right", full_rate_hz=45.0),
            Readout(name="light", cell_types=["DNpe014"], full_rate_hz=60.0),
            Readout(name="light_left", cell_types=["DNpe014"], side="left", full_rate_hz=60.0),
            Readout(name="light_right", cell_types=["DNpe014"], side="right", full_rate_hz=60.0),
        ],
        smoothing=0.0,
        **kwargs,
    )
    return MotorDecoder(cfg, Registry(small_brain))


def _settle(dec: MotorDecoder, rates: dict, frames: int = 20, dt: float = 1 / 30) -> MotorCommand:
    cmd = dec.command
    for _ in range(frames):
        cmd = dec.update(rates, dt)
    return cmd


def test_explores_when_nothing_fires(small_brain):
    dec = _decoder(small_brain)
    quiet = {"escape": 0.0, "forward": 0.0, "turn_left": 0.0, "turn_right": 0.0}
    cmd = _settle(dec, quiet)
    assert cmd.behaviour is Behaviour.EXPLORE
    assert cmd.forward == pytest.approx(dec.cfg.explore_speed)
    # The heading wanders: it does not sit still, and it stays within its limit.
    turns = [dec.update(quiet, 1 / 30).turn for _ in range(300)]
    assert np.ptp(turns) > 0.1
    assert max(abs(t) for t in turns) <= dec.cfg.explore_turn + 1e-9


def test_wander_is_repeatable_for_a_seed(small_brain):
    quiet = {"escape": 0.0}
    a, b = _decoder(small_brain), _decoder(small_brain)
    assert [a.update(quiet, 0.05).turn for _ in range(50)] == [
        b.update(quiet, 0.05).turn for _ in range(50)
    ]


def test_idle_when_exploring_is_off(small_brain):
    dec = _decoder(small_brain, explore=False)
    cmd = _settle(dec, {"escape": 0.0, "forward": 0.0, "turn_left": 0.0, "turn_right": 0.0})
    assert cmd.behaviour is Behaviour.IDLE
    assert cmd.forward == 0.0 and cmd.turn == 0.0


def test_steering_neurons_pull_the_wander(small_brain):
    dec = _decoder(small_brain, explore_turn=0.0)
    # Below the forage threshold, but the left steering neuron is ticking over.
    cmd = _settle(dec, {"forward": 0.0, "turn_left": 5.0, "turn_right": 0.0})
    assert cmd.behaviour is Behaviour.EXPLORE
    assert cmd.turn < 0


def test_light_is_walked_toward_like_food(small_brain):
    """A light drive puts the robot in FORAGE, walking and steering toward it,
    and says what it is walking toward."""
    dec = _decoder(small_brain)
    cmd = _settle(dec, {"light": 40.0, "light_left": 10.0, "light_right": 55.0})
    assert cmd.behaviour is Behaviour.FORAGE
    assert cmd.target == "light"
    assert cmd.forward > 0.3
    assert cmd.turn > 0.2  # the light is on the right

    mirrored = _settle(dec, {"light": 40.0, "light_left": 55.0, "light_right": 10.0})
    assert mirrored.turn < -0.2


def test_what_is_being_approached_is_named(small_brain):
    dec = _decoder(small_brain)
    assert _settle(dec, {"forward": 50.0}).target == "food"
    assert _settle(dec, {"escape": 80.0}).target == ""


def test_escape_beats_a_light(small_brain):
    dec = _decoder(small_brain)
    cmd = _settle(dec, {"escape": 80.0, "light": 60.0, "light_right": 60.0})
    assert cmd.behaviour is Behaviour.ESCAPE
    assert cmd.forward == -1.0


def test_escape_overrides_foraging(small_brain):
    dec = _decoder(small_brain)
    cmd = _settle(dec, {"escape": 80.0, "forward": 50.0, "turn_left": 45.0, "turn_right": 0.0})
    assert cmd.behaviour is Behaviour.ESCAPE
    assert cmd.forward == -1.0  # back away


def test_escape_holds_after_the_threat_ends(small_brain):
    dec = _decoder(small_brain, escape_hold_s=0.5, min_dwell_s=0.0)
    _settle(dec, {"escape": 80.0}, frames=5)
    assert dec.behaviour is Behaviour.ESCAPE
    # Threat gone: still escaping while the hold lasts...
    _settle(dec, {"escape": 0.0}, frames=5, dt=0.05)
    assert dec.behaviour is Behaviour.ESCAPE
    # ...and released afterwards.
    _settle(dec, {"escape": 0.0}, frames=20, dt=0.05)
    assert dec.behaviour is Behaviour.EXPLORE


def test_forage_turns_toward_the_louder_side(small_brain):
    dec = _decoder(small_brain)
    cmd = _settle(dec, {"forward": 25.0, "turn_left": 45.0, "turn_right": 0.0})
    assert cmd.behaviour is Behaviour.FORAGE
    assert cmd.turn < 0  # left
    cmd = _settle(dec, {"forward": 25.0, "turn_left": 0.0, "turn_right": 45.0})
    assert cmd.turn > 0  # right


def _sided_decoder(small_brain) -> MotorDecoder:
    cfg = DecoderConfig(
        readouts=[
            Readout(name="escape", cell_types=["DNp01"], full_rate_hz=80.0),
            Readout(name="escape_left", cell_types=["DNp01"], side="left", full_rate_hz=80.0),
            Readout(name="escape_right", cell_types=["DNp01"], side="right", full_rate_hz=80.0),
            Readout(name="feed", cell_types=["DNge031"], full_rate_hz=60.0),
            Readout(name="feed_left", cell_types=["DNge031"], side="left", full_rate_hz=60.0),
            Readout(name="feed_right", cell_types=["DNge031"], side="right", full_rate_hz=60.0),
        ],
        smoothing=0.0,
    )
    return MotorDecoder(cfg, Registry(small_brain))


def test_a_side_past_full_rate_still_steers(small_brain):
    """Rates measured on FlyWire 783: both sides far past full_rate_hz, one
    clearly louder. Capped at 1.0 each they used to read as dead ahead."""
    dec = _sided_decoder(small_brain)
    # Threat on the left: the left giant fibre is louder; run away, to the right.
    cmd = _settle(dec, {"escape": 180.0, "escape_left": 198.0, "escape_right": 170.0})
    assert cmd.behaviour is Behaviour.ESCAPE
    assert cmd.turn > 0.2
    cmd = _settle(dec, {"escape": 160.0, "escape_left": 126.0, "escape_right": 193.0})
    assert cmd.turn < -0.2
    # Food on the left: the left feeding DNs are louder; turn toward it.
    dec = _sided_decoder(small_brain)
    cmd = _settle(dec, {"feed": 100.0, "feed_left": 111.0, "feed_right": 87.0})
    assert cmd.behaviour is Behaviour.FORAGE
    assert cmd.turn < -0.2
    # The levels shown on the HUD and used for the thresholds stay within 0..1.
    assert max(cmd.levels.values()) == 1.0


def test_calling_for_action_follows_the_readouts(small_brain):
    dec = _sided_decoder(small_brain)
    _settle(dec, {})
    assert not dec.calling_for_action()
    _settle(dec, {"feed": 30.0})
    assert dec.calling_for_action()
    _settle(dec, {"escape": 30.0})
    assert dec.calling_for_action()


def test_hysteresis_keeps_a_behaviour_through_a_dip(small_brain):
    dec = _decoder(small_brain, forage_on=0.6, forage_off=0.2, min_dwell_s=0.0)
    _settle(dec, {"forward": 50.0}, frames=3)
    assert dec.behaviour is Behaviour.FORAGE
    # Below the on-threshold but above the off-threshold: stays.
    _settle(dec, {"forward": 20.0}, frames=3)
    assert dec.behaviour is Behaviour.FORAGE
    _settle(dec, {"forward": 1.0}, frames=3)
    assert dec.behaviour is Behaviour.EXPLORE


def test_minimum_dwell_time_blocks_instant_switching(small_brain):
    dec = _decoder(small_brain, min_dwell_s=1.0)
    dec.update({"forward": 50.0}, dt=0.01)
    assert dec.behaviour is Behaviour.EXPLORE  # dwell not yet elapsed
    for _ in range(200):
        dec.update({"forward": 50.0}, dt=0.01)
    assert dec.behaviour is Behaviour.FORAGE


def test_decoder_reads_population_rates_from_the_engine(small_brain, small_config):
    net = LIFNetwork(small_brain, small_config.lif, device="cpu", seed=0)
    dec = MotorDecoder(small_config, Registry(small_brain))
    rates = dec.read_rates(net, window_ms=10.0)
    assert set(rates) == {r.name for r in small_config.decoder.readouts}
    assert all(v == 0.0 for v in rates.values())


# -- gait -------------------------------------------------------------------------------


def test_idle_legs_do_not_move():
    gait = GaitEngine(RobotConfig())
    angles = gait.step(MotorCommand(behaviour=Behaviour.IDLE), dt=0.1)
    assert angles.flat() == [0.0] * 18


def test_exploring_legs_walk_slowly():
    gait = GaitEngine(RobotConfig())
    gait.step(MotorCommand(behaviour=Behaviour.EXPLORE, forward=0.35, intensity=0.35), dt=0.1)
    explore_hz = gait.step_hz
    gait.step(MotorCommand(behaviour=Behaviour.FORAGE, forward=1.0, intensity=1.0), dt=0.1)
    assert 0.0 < explore_hz < gait.step_hz


def test_tripod_groups_are_in_antiphase():
    gait = GaitEngine(RobotConfig())
    cmd = MotorCommand(behaviour=Behaviour.FORAGE, forward=1.0, intensity=1.0)
    gait.phase = 0.25  # peak of tripod A's swing
    angles = gait.step(cmd, dt=0.0)
    a = [angles.femur[i] for i in TRIPOD_A]
    b = [angles.femur[i] for i in range(6) if i not in TRIPOD_A]
    # One tripod swings (lifted) while the other is planted.
    assert max(a) > 0 >= max(b)
    assert len(angles.flat()) == 18


def test_stride_signs_distinguish_walking_from_spinning():
    """Legs 0 (front-left) and 4 (mid-right) are in the same tripod, so their
    servo angles can be compared directly. Walking forward mirrors them; spinning
    on the spot drives them the same way."""
    gait = GaitEngine(RobotConfig())
    gait.phase = 0.0
    walk = gait.step(MotorCommand(behaviour=Behaviour.FORAGE, forward=1.0, intensity=1.0), dt=0.0)
    assert np.sign(walk.coxa[0]) == -np.sign(walk.coxa[4])

    gait.phase = 0.0
    spin = gait.step(
        MotorCommand(behaviour=Behaviour.FORAGE, forward=0.0, turn=1.0, intensity=1.0), dt=0.0
    )
    assert spin.coxa[0] != 0.0
    assert np.sign(spin.coxa[0]) == np.sign(spin.coxa[4])


def test_escape_steps_faster_than_foraging():
    gait = GaitEngine(RobotConfig())
    gait.step(MotorCommand(behaviour=Behaviour.FORAGE, forward=1.0), dt=0.01)
    forage_hz = gait.step_hz
    gait.step(MotorCommand(behaviour=Behaviour.ESCAPE, forward=-1.0), dt=0.01)
    assert gait.step_hz > forage_hz


# -- robot link --------------------------------------------------------------------------


def test_payload_is_flat_and_small():
    cmd = MotorCommand(behaviour=Behaviour.FORAGE, forward=0.5, turn=-0.25, intensity=0.8)
    body = payload_for(cmd, None, seq=3)
    assert body == {"seq": 3, "t": 0.0, "mode": "FORAGE", "fwd": 0.5, "turn": -0.25, "gain": 0.8}
    gait = GaitEngine(RobotConfig())
    with_joints = payload_for(cmd, gait.step(cmd, 0.01), seq=4)
    assert len(with_joints["joints"]) == 18


def test_udp_link_sends_json(monkeypatch):
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    server.settimeout(2.0)
    host, port = server.getsockname()
    cfg = RobotConfig(link="udp", host=host, port=port, send_hz=0.0, send_joint_angles=True)
    link = UdpJsonLink(cfg)
    gait = GaitEngine(cfg)
    cmd = MotorCommand(behaviour=Behaviour.ESCAPE, forward=-1.0, turn=0.3, intensity=1.0)
    assert link.send(cmd, gait.step(cmd, 0.01)) is True
    body = json.loads(server.recv(4096).decode("utf-8"))
    assert body["mode"] == "ESCAPE"
    assert len(body["joints"]) == 18
    link.close()
    server.close()


def test_link_rate_limiting_skips_extra_sends(capsys):
    link = PrintLink(RobotConfig(send_hz=1.0))
    cmd = MotorCommand()
    assert link.send(cmd) is True
    assert link.send(cmd) is False  # too soon
    assert link.skipped == 1
    assert "IDLE" in capsys.readouterr().out


def test_make_link_rejects_unknown_kinds():
    assert isinstance(make_link(RobotConfig(link="null")), NullLink)
    with pytest.raises(ValueError, match=r"robot\.link"):
        make_link(RobotConfig(link="carrier-pigeon"))


def test_a_right_turn_lengthens_the_left_stride():
    """turn > 0 means "target on the right" in the decoder, so the left legs (the
    outside of a right turn) must sweep further than the right ones."""

    def sweep(turn: float) -> tuple[float, float]:
        gait = GaitEngine(RobotConfig())
        cmd = MotorCommand(behaviour=Behaviour.FORAGE, forward=1.0, turn=turn, intensity=1.0)
        left = right = 0.0
        for _ in range(200):
            angles = gait.step(cmd, dt=0.01)
            left = max(left, abs(angles.coxa[0]))
            right = max(right, abs(angles.coxa[4]))
        return left, right

    left, right = sweep(0.5)
    assert left > right * 1.5
    left, right = sweep(-0.5)
    assert right > left * 1.5
