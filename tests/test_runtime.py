"""End-to-end tests: config, the visualiser, the loop, and the CLI."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from flybrain.cli.main import build_parser, main
from flybrain.config import Config, ConfigError, apply_overrides, load_config
from flybrain.control import Behaviour
from flybrain.runtime import BrainRuntime
from flybrain.vision import Percept, ScriptedVision

# -- config -----------------------------------------------------------------------


def test_shipped_default_config_loads_and_matches_the_dataclasses():
    cfg = load_config("configs/default.toml")
    assert cfg.lif.w_syn_mv == 0.275
    assert cfg.lif.v_threshold_mv == -45.0
    assert cfg.delay_steps == 18
    assert cfg.refractory_steps == 22
    assert {g.name for g in cfg.injection.groups} == {
        "looming_left",
        "looming_right",
        "sugar_left",
        "sugar_right",
        "ambient_light",
        "bright_left",
        "bright_right",
    }
    assert {r.name for r in cfg.decoder.readouts} >= {
        "escape",
        "forward",
        "turn_left",
        "feed",
        "light",
        "light_left",
        "light_right",
    }


def test_substeps_follow_the_brain_time_budget():
    cfg = Config()
    cfg.runtime.max_brain_ms_per_frame = 33.3
    assert cfg.substeps_per_frame == 333
    cfg.lif.dt_ms = 0.5
    assert cfg.substeps_per_frame == 67


def test_unknown_config_key_is_rejected_with_the_valid_ones(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text("[lif]\nw_syn_mvv = 0.3\n", encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_config(bad)
    assert "unknown key" in str(exc.value)
    assert "w_syn_mv" in str(exc.value)


def test_missing_config_file_is_reported():
    with pytest.raises(ConfigError, match="not found"):
        load_config("configs/does-not-exist.toml")


def test_overrides_coerce_to_the_field_type():
    cfg = apply_overrides(
        Config(),
        [
            "lif.dt_ms=0.25",
            "runtime.seed=7",
            "vision.enabled=false",
            "robot.link=udp",
            "runtime.target_fps=60",
        ],
    )
    assert cfg.lif.dt_ms == 0.25
    assert cfg.runtime.seed == 7
    assert cfg.vision.enabled is False
    assert cfg.robot.link == "udp"
    assert isinstance(cfg.runtime.target_fps, float)


def test_bad_override_is_rejected():
    with pytest.raises(ConfigError, match="no key"):
        apply_overrides(Config(), ["lif.nope=1"])
    with pytest.raises(ConfigError, match=r"section\.key=value"):
        apply_overrides(Config(), ["lif.dt_ms"])


# -- visualiser -----------------------------------------------------------------------


def test_brain_view_renders_without_a_display(small_brain, small_config):
    pytest.importorskip("cv2")
    from flybrain.viz import BrainView

    small_config.viz.width = 320
    small_config.viz.height = 240
    threat = np.arange(8, dtype=np.int64)
    view = BrainView(small_brain, small_config.viz, threat_indices=threat)
    rates = np.zeros(small_brain.n_neurons, dtype=np.float32)
    rates[threat] = 120.0
    frame = view.render(rates, percept=Percept(threat=1.0), command=None, hud={"frame": "1"})
    assert frame.shape == (240, 320, 3)
    assert frame.dtype == np.uint8
    # The threat population is red: more red than green where it is drawn.
    ys, xs = view.pixel_xy[:8, 1], view.pixel_xy[:8, 0]
    patch = frame[ys, xs].astype(np.int32)
    assert patch[:, 2].mean() > patch[:, 1].mean()


def test_brain_view_subsamples_but_keeps_named_populations(small_brain, small_config):
    pytest.importorskip("cv2")
    from flybrain.viz import BrainView

    small_config.viz.max_points = 64
    forced = np.arange(small_brain.n_neurons - 8, small_brain.n_neurons, dtype=np.int64)
    view = BrainView(small_brain, small_config.viz, food_indices=forced)
    assert view.visible.size <= 64 + forced.size
    assert set(forced.tolist()) <= set(view.visible.tolist())


def test_anatomical_view_is_grey_at_rest_and_tints_by_pathway(small_brain, small_config):
    pytest.importorskip("cv2")
    from flybrain.viz import BrainView
    from flybrain.viz.brain_view import FOOD, THREAT

    small_config.viz.style = "anatomical"
    small_config.viz.show_camera = False
    threat = np.flatnonzero(small_brain.cell_type.match(["LC4", "LPLC2"]))
    food = np.flatnonzero(small_brain.cell_type.match(["GRN_sugar"]))
    view = BrainView(small_brain, small_config.viz, threat_indices=threat, food_indices=food)
    assert (view.labels[np.searchsorted(view.visible, threat)] == THREAT).all()
    assert (view.labels[np.searchsorted(view.visible, food)] == FOOD).all()

    rest = view.render(np.zeros(small_brain.n_neurons, dtype=np.float32)).astype(np.int32)
    # Everything is grey at rest: no channel strays far from the others.
    spread = rest.max(axis=2) - rest.min(axis=2)
    brain = rest.sum(axis=2) > 3 * 30
    assert brain.any()
    assert spread[brain].max() <= 12

    for indices, hot, cold in ((threat, 2, 1), (food, 1, 2)):
        view = BrainView(small_brain, small_config.viz, threat_indices=threat, food_indices=food)
        rates = np.zeros(small_brain.n_neurons, dtype=np.float32)
        rates[indices] = 120.0
        frame = view.render(rates).astype(np.int32)
        rows = np.searchsorted(view.visible, indices)
        xs, ys = view.pixel_xy[rows, 0], view.pixel_xy[rows, 1]
        patch = frame[ys, xs]
        assert patch[:, hot].mean() > patch[:, cold].mean() + 40


def test_the_view_fills_a_resized_window(small_brain, small_config):
    pytest.importorskip("cv2")
    from flybrain.viz import BrainView

    small_config.viz.show_camera = False
    view = BrainView(small_brain, small_config.viz)
    assert view.size == (small_config.viz.width, small_config.viz.height)
    small = np.ptp(view.pixel_xy, axis=0)

    assert view.resize(1920, 1080) is True
    assert view.resize(1920, 1080) is False  # already that size
    assert view.size == (1920, 1080)
    frame = view.render(np.zeros(small_brain.n_neurons, dtype=np.float32))
    assert frame.shape == (1080, 1920, 3)
    # The brain grew with the window instead of sitting in a corner of it.
    assert (np.ptp(view.pixel_xy, axis=0) > small * 1.4).all()
    assert view.pixel_xy[:, 0].max() > 1920 * 0.75


def test_render_size_caps_the_pixels_but_keeps_the_shape():
    from flybrain.runtime.loop import render_size

    assert render_size(1600, 900, 2_400_000) == (1600, 900)
    w, h = render_size(3840, 2160, 2_400_000)
    assert w * h <= 2_400_000
    assert w / h == pytest.approx(3840 / 2160, rel=1e-2)


def test_one_sided_tissue_is_not_drawn(small_config):
    """FlyWire's left lamina bulges out where the right one lies flat; the view
    draws only what both halves have, so one side does not bleed dots."""
    from flybrain.viz.brain_view import mirror_mask

    rng = np.random.default_rng(0)
    body = rng.uniform([-1.0, -1.0], [1.0, 1.0], size=(40000, 2))
    bulge = rng.uniform([-1.6, -0.3], [-1.1, 0.3], size=(2000, 2))
    pts = np.concatenate([body, bulge]).astype(np.float32)
    keep = mirror_mask(pts)
    assert keep[: body.shape[0]].mean() > 0.95  # the symmetric body stays
    # Nearly all of the one-sided bulge goes; its innermost edge mirrors onto
    # the body, which is the point of the one-cell margin.
    assert keep[body.shape[0] :].mean() < 0.15


def test_colour_follows_what_is_driving_the_brain(small_brain, small_config):
    """A neuron on the threat pathway is red while looming is on the camera and
    blue when it fires with nothing in view: the colour is the live state, not a
    fixed label."""
    pytest.importorskip("cv2")
    from flybrain.viz import BrainView
    from flybrain.viz.brain_view import EXPLORE, THREAT

    small_config.viz.show_camera = False
    threat = np.flatnonzero(small_brain.cell_type.match(["LC4", "LPLC2"]))
    view = BrainView(small_brain, small_config.viz, threat_indices=threat)
    rows = np.searchsorted(view.visible, threat)
    rates = np.zeros(small_brain.n_neurons, dtype=np.float32)
    rates[threat] = 90.0

    hot = view.render(rates, drive={"threat": 1.0, "food": 0.0}).astype(np.int32)
    assert (view.live_labels[rows] == THREAT).all()
    patch = hot[view.pixel_xy[rows, 1], view.pixel_xy[rows, 0]]
    assert patch[:, 2].mean() > patch[:, 0].mean() + 40  # red, not blue

    view._previous[:] = 0
    cold = view.render(rates, drive={"threat": 0.0, "food": 0.0}).astype(np.int32)
    assert (view.live_labels[rows] == EXPLORE).all()
    patch = cold[view.pixel_xy[rows, 1], view.pixel_xy[rows, 0]]
    assert patch[:, 0].mean() > patch[:, 2].mean() + 40  # blue, not red


def test_a_light_pathway_neuron_is_yellow_only_while_a_light_is_in_view(small_brain, small_config):
    pytest.importorskip("cv2")
    from flybrain.viz import BrainView
    from flybrain.viz.brain_view import EXPLORE, LIGHT

    small_config.viz.show_camera = False
    light = np.flatnonzero(small_brain.cell_type.match(["MeTu1"]))
    view = BrainView(small_brain, small_config.viz, light_indices=light)
    rows = np.searchsorted(view.visible, light)
    rates = np.zeros(small_brain.n_neurons, dtype=np.float32)
    rates[light] = 90.0

    hot = view.render(rates, drive={"threat": 0.0, "food": 0.0, "light": 1.0}).astype(np.int32)
    assert (view.live_labels[rows] == LIGHT).all()
    patch = hot[view.pixel_xy[rows, 1], view.pixel_xy[rows, 0]]
    # Yellow is red and green together, with no blue: that is what tells it
    # apart from the green food pathway and the blue explore state.
    assert patch[:, 1].mean() > patch[:, 0].mean() + 40
    assert patch[:, 2].mean() > patch[:, 0].mean() + 40

    view._previous[:] = 0
    view.render(rates, drive={"threat": 0.0, "food": 0.0, "light": 0.0})
    assert (view.live_labels[rows] == EXPLORE).all()


def test_pathway_labels_do_not_cross_inhibitory_synapses(small_brain):
    from flybrain.viz.brain_view import FOOD, NONE, THREAT, pathway_labels

    threat = np.flatnonzero(small_brain.cell_type.match(["LC4", "LPLC2"]))
    food = np.flatnonzero(small_brain.cell_type.match(["GRN_sugar"]))
    labels = pathway_labels(small_brain, threat, food, hops=2)
    assert set(np.unique(labels).tolist()) <= {NONE, THREAT, FOOD}
    # The escape gate is driven by looming; the walking DN it inhibits is fed by sugar.
    gate = small_brain.cell_type.match(["IN_escape_gate"])
    dna02 = small_brain.cell_type.match(["DNa02"])
    assert (labels[gate] == THREAT).all()
    # Nearly all of DNa02 is on the food pathway. Not every single one: the
    # synthetic brain also sprinkles random background edges, so a couple of them
    # have a direct excitatory synapse from a looming neuron and belong on the
    # threat pathway for a reason that has nothing to do with the gate. If the
    # gate's inhibition were carried through, every one of them would be THREAT.
    assert (labels[dna02] == FOOD).mean() >= 0.75


def test_unknown_viz_style_is_rejected(small_brain, small_config):
    from flybrain.viz import BrainView

    small_config.viz.style = "spinny"
    with pytest.raises(ValueError, match=r"viz\.style"):
        BrainView(small_brain, small_config.viz)


# -- the loop -------------------------------------------------------------------------------


class _Fixed:
    """A percept source stuck on one scene."""

    description = "fixed"

    def __init__(self, percept: Percept) -> None:
        self.percept = percept

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def latest(self) -> Percept:
        return self.percept


def _runtime(cfg, percept: Percept) -> BrainRuntime:
    return BrainRuntime(cfg, vision=_Fixed(percept), enable_viz=False, log=lambda *_: None)


@pytest.mark.slow
def test_threat_produces_escape_and_food_produces_foraging(small_config):
    small_config.runtime.max_brain_ms_per_frame = 10.0

    with _runtime(small_config, Percept(threat=1.0, loom=1.0, threat_offset=0.0)) as rt:
        behaviours = [rt.step(dt=1 / 30).behaviour for _ in range(40)]
    assert behaviours[-1] == Behaviour.ESCAPE.value

    with _runtime(small_config, Percept(food=1.0, food_offset=-0.8)) as rt:
        for _ in range(40):
            report = rt.step(dt=1 / 30)
        assert report.behaviour == Behaviour.FORAGE.value
        assert rt.decoder.command.turn < 0  # turning toward food on the left

    with _runtime(small_config, Percept()) as rt:
        behaviours = [rt.step(dt=1 / 30).behaviour for _ in range(20)]
    assert set(behaviours) == {Behaviour.EXPLORE.value}


@pytest.mark.slow
def test_a_bright_light_is_approached_and_lights_the_light_drive(small_config):
    small_config.runtime.max_brain_ms_per_frame = 10.0

    with _runtime(small_config, Percept(light=1.0, light_offset=0.8)) as rt:
        for _ in range(40):
            report = rt.step(dt=1 / 30)
        assert report.behaviour == Behaviour.FORAGE.value
        assert rt.decoder.command.target == "light"
        assert rt.decoder.command.turn > 0  # turning toward a light on the right
        # The visualiser is told the light input is on and the others are not.
        levels = rt.drive_levels()
        assert levels["light"] > 0.5
        assert levels["threat"] == 0.0 and levels["food"] == 0.0

    # A threat at the same time still wins.
    scene = Percept(threat=1.0, loom=1.0, light=1.0, light_offset=0.8)
    with _runtime(small_config, scene) as rt:
        for _ in range(40):
            report = rt.step(dt=1 / 30)
        assert report.behaviour == Behaviour.ESCAPE.value


@pytest.mark.slow
def test_threat_suppresses_foraging(small_config):
    scene = Percept(threat=1.0, loom=1.0, food=1.0, food_offset=0.5)
    with _runtime(small_config, scene) as rt:
        for _ in range(40):
            rt.step(dt=1 / 30)
        levels = rt.decoder.command.levels
    assert levels["escape"] > 0.4
    assert levels["forward"] < 0.2


def _self_sustaining(rt: BrainRuntime) -> None:
    """Fake the runaway: push every neuron over threshold with no input at all."""
    rt.net.v.fill_(rt.cfg.lif.v_threshold_mv + 5.0)


def test_idle_reset_returns_a_self_firing_brain_to_rest(small_config):
    small_config.runtime.idle_reset_ms = 10.0  # two 5 ms frames
    with _runtime(small_config, Percept()) as rt:
        rt.step(dt=1 / 30)
        rt.step(dt=1 / 30)  # 10 ms with nothing driven
        _self_sustaining(rt)
        report = rt.step(dt=1 / 30)
        assert report.spikes > 0
        assert report.brain_reset
        assert rt.resets == 1
        assert float(rt.net.v.max()) == pytest.approx(small_config.lif.v_rest_mv)
        assert rt.net.brain_time_ms == pytest.approx(15.0)  # the clock survives the reset
        assert not rt.step(dt=1 / 30).brain_reset  # at rest now: nothing to reset


def test_a_tonic_drive_does_not_disable_the_runaway_reset(small_config):
    """Ambient light drives the brain all the time, so "nothing is driving it"
    has to ignore tonic groups, and "still firing" has to be measured against the
    rate that drive produces by itself."""
    from flybrain.config import InjectionGroup

    small_config.runtime.idle_reset_ms = 10.0
    small_config.injection.groups.append(
        InjectionGroup(name="ambient", cell_types=["R1-6"], driver="tonic", max_rate_hz=120.0)
    )
    with _runtime(small_config, Percept()) as rt:
        for _ in range(12):
            report = rt.step(dt=1 / 30)
        assert report.spikes > 0  # the tonic drive is working
        assert rt.resets == 0  # ...and is not mistaken for a runaway
        assert rt._quiet_rate_hz > 0
        _self_sustaining(rt)
        assert rt.step(dt=1 / 30).brain_reset
        assert rt.resets == 1


def test_idle_reset_catches_a_brain_still_acting_on_its_own(small_config):
    """On FlyWire 783 a light can leave the light DNs firing after it is gone,
    at a whole-brain rate close to normal: the robot kept "approaching" nothing
    and a looming threat no longer reached the giant fibre. The readouts calling
    for a behaviour with no input on is a runaway too."""
    small_config.runtime.idle_reset_ms = 10.0
    with _runtime(small_config, Percept()) as rt:
        rt.step(dt=1 / 30)
        rt.step(dt=1 / 30)
        assert rt.resets == 0
        # The light DNs keep firing on their own (as if the brain kept them up).
        rt.decoder.smoothed["light"] = 500.0
        report = rt.step(dt=1 / 30)
        assert rt.decoder.calling_for_action()
        assert report.brain_reset and rt.resets == 1
        # A full idle window before the next reset, while the readouts fall.
        assert not rt.step(dt=1 / 30).brain_reset


def test_idle_reset_catches_a_lock_on_left_behind_by_an_input(small_config):
    """A lock-on that is already there when the last input ends: the quiet level
    must not climb toward it during the idle window that follows."""
    from types import SimpleNamespace

    small_config.runtime.idle_reset_ms = 300.0
    with _runtime(small_config, Percept()) as rt:
        rt.decoder.calling_for_action = lambda: False  # the whole-brain check alone
        n = rt.net.n
        stimulus = next(b for b in rt.injection.bindings if b.group.driver != "tonic")

        def frame(rate_hz: float, driven: bool) -> bool:
            stimulus.last_rate_hz = 100.0 if driven else 0.0
            return rt._idle_reset(SimpleNamespace(spikes=int(rate_hz * n * 0.01), brain_ms=10.0))

        assert not any(frame(0.2, False) for _ in range(60))  # quiet, ~0.2 Hz/neuron
        assert not any(frame(3.0, True) for _ in range(60))  # an input
        resets = [frame(4.0, False) for _ in range(40)]  # gone, but the brain stays on
        assert any(resets)
        assert rt.resets == 1


def test_idle_reset_without_a_quiet_level_yet(small_config):
    """An input on from the very first frame leaves no quiet level to compare
    against: a brain still firing a window after it ends is reset once, and the
    level is then measured from rest."""
    from types import SimpleNamespace

    small_config.runtime.idle_reset_ms = 50.0
    with _runtime(small_config, Percept()) as rt:
        rt.decoder.calling_for_action = lambda: False
        n = rt.net.n
        stimulus = next(b for b in rt.injection.bindings if b.group.driver != "tonic")

        def frame(rate_hz: float, driven: bool) -> bool:
            stimulus.last_rate_hz = 100.0 if driven else 0.0
            return rt._idle_reset(SimpleNamespace(spikes=int(rate_hz * n * 0.01), brain_ms=10.0))

        assert not any(frame(3.0, True) for _ in range(10))
        assert sum(frame(1.0, False) for _ in range(20)) == 1
        assert not any(frame(1.0, False) for _ in range(40))  # 1 Hz is now the quiet level


def test_idle_reset_leaves_a_driven_brain_alone(small_config):
    small_config.runtime.idle_reset_ms = 10.0
    with _runtime(small_config, Percept(threat=1.0, loom=1.0)) as rt:
        for _ in range(3):
            rt.step(dt=1 / 30)
        _self_sustaining(rt)
        assert not rt.step(dt=1 / 30).brain_reset
        assert rt.resets == 0


def test_idle_reset_waits_for_the_window_and_can_be_disabled(small_config):
    small_config.runtime.idle_reset_ms = 50.0
    with _runtime(small_config, Percept()) as rt:
        _self_sustaining(rt)
        assert not rt.step(dt=1 / 30).brain_reset  # only 5 ms without input so far
    small_config.runtime.idle_reset_ms = 0.0
    with _runtime(small_config, Percept()) as rt:
        for _ in range(20):
            _self_sustaining(rt)
            assert not rt.step(dt=1 / 30).brain_reset
        assert rt.resets == 0


def test_frame_report_carries_timings(small_config):
    with _runtime(small_config, Percept()) as rt:
        report = rt.step(dt=1 / 30)
    assert report.frame == 1
    assert report.brain_ms == pytest.approx(small_config.runtime.max_brain_ms_per_frame)
    assert report.wall_ms > 0
    assert report.realtime_factor > 0


def test_describe_lists_every_component(small_config):
    with _runtime(small_config, Percept()) as rt:
        text = rt.describe()
    for needle in ("device", "connectome", "brain memory", "timestep", "robot link", "readouts"):
        assert needle in text


def test_run_stops_when_the_script_ends(small_config):
    clock = itertools.count(0.0, 0.2).__next__
    rt = BrainRuntime(
        small_config,
        vision=ScriptedVision(clock=clock, loop=False),
        enable_viz=False,
        log=lambda *_: None,
    )
    with rt:
        reports = rt.run(max_frames=500)
    assert 0 < len(reports) < 500
    assert "frames" in rt.summarise(reports)


def test_summarise_handles_an_empty_run(small_config):
    with _runtime(small_config, Percept()) as rt:
        assert rt.summarise([]) == "no frames"


# -- CLI ---------------------------------------------------------------------------------------


def test_parser_exposes_every_command():
    parser = build_parser()
    for command in ("run", "demo", "build", "inspect", "bench"):
        assert parser.parse_args([command]).command == command


def test_version_flag(capsys):
    assert main(["--version"]) == 0
    assert "flybrain" in capsys.readouterr().out


def test_no_command_prints_help(capsys):
    assert main([]) == 1
    assert "usage" in capsys.readouterr().out


def test_inspect_json_reports_selections(capsys):
    code = main(["inspect", "--synthetic", "--json", "-s", "connectome.synthetic.n_neurons=1024"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["n_neurons"] == 1024
    assert payload["injection"]["looming_left"]["neurons"] > 0
    assert payload["readouts"]["escape"] > 0


def test_inspect_cell_type_search(capsys):
    assert main(["inspect", "--synthetic", "--cell-types", "LC*"]) == 0
    out = capsys.readouterr().out
    assert "LC4" in out and "LPLC2" not in out  # globs anchor at the start
    assert main(["inspect", "--synthetic", "--cell-types", "*LC*"]) == 0
    out = capsys.readouterr().out
    assert "LC4" in out and "LPLC2" in out


def test_bad_config_value_exits_cleanly(capsys):
    assert main(["inspect", "-s", "lif.nope=1"]) == 2
    assert "config error" in capsys.readouterr().err


@pytest.mark.slow
def test_demo_command_runs(capsys):
    code = main(
        [
            "demo",
            "--synthetic",
            "--frames",
            "12",
            "--no-viz",
            "-s",
            "connectome.synthetic.n_neurons=1024",
            "-s",
            "robot.link=null",
            "-s",
            "runtime.max_brain_ms_per_frame=2.0",
        ]
    )
    assert code == 0
    assert "real-time factor" in capsys.readouterr().out


def test_the_b_key_is_harmless_on_the_classic_view(small_brain, small_config):
    from flybrain.viz import BrainView

    small_config.viz.style = "classic"
    view = BrainView(small_brain, small_config.viz)
    assert view.toggle_vivid() is True


def test_b_switches_between_bright_and_indoor_colours(small_brain, small_config):
    pytest.importorskip("cv2")
    from flybrain.viz import BrainView

    threat = np.arange(8, dtype=np.int64)
    view = BrainView(small_brain, small_config.viz, threat_indices=threat)
    rates = np.zeros(small_brain.n_neurons, dtype=np.float32)
    rates[threat] = 60.0
    bright = view.render(rates).astype(int)
    assert view.toggle_vivid() is False
    view._previous[:] = 0
    indoor = view.render(rates).astype(int)
    # Bright: more red, less of the other channels where the threat neurons are.
    red_minus_rest = lambda img: (img[..., 2] - img[..., :2].mean(axis=-1)).sum()  # noqa: E731
    assert red_minus_rest(bright) > red_minus_rest(indoor)
    assert view.toggle_vivid() is True


def test_user_paths_resolve_from_where_the_exe_was_started(monkeypatch, tmp_path):
    from flybrain.cli.main import _paths_from_user_folder

    monkeypatch.setenv("FLYBRAIN_USER_CWD", str(tmp_path))
    args = build_parser().parse_args(["demo", "--save-frames", "shots", "-c", "my.toml"])
    _paths_from_user_folder(args)
    assert args.save_frames == str(tmp_path / "shots")
    assert args.config == str(tmp_path / "my.toml")
    inspect = build_parser().parse_args(["inspect", "--json"])
    _paths_from_user_folder(inspect)
    assert inspect.json is True
    monkeypatch.delenv("FLYBRAIN_USER_CWD")
    plain = build_parser().parse_args(["demo", "--save-frames", "shots"])
    _paths_from_user_folder(plain)
    assert plain.save_frames == "shots"
