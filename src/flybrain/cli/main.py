"""Command line entry point.

flybrain run       camera -> brain -> robot
flybrain demo      same loop with scripted percepts, no camera
flybrain build     FlyWire tables -> packed cache
flybrain inspect   what is in a connectome / what a config matches
flybrain bench     throughput, memory and real-time factor
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from ..config import Config, ConfigError, load_config

__all__ = ["build_parser", "main"]

DEFAULT_CONFIG = "configs/default.toml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flybrain",
        description="Drosophila connectome spiking brain driving a hexapod",
    )
    parser.add_argument("--version", action="store_true", help="print the version and exit")
    sub = parser.add_subparsers(dest="command")

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "-c",
            "--config",
            default=None,
            help=f"TOML config (default: {DEFAULT_CONFIG} if it exists)",
        )
        p.add_argument(
            "-s",
            "--set",
            dest="overrides",
            action="append",
            default=[],
            metavar="section.key=value",
            help="override a config value; repeatable",
        )
        p.add_argument("--device", choices=["auto", "cpu", "cuda"], help="compute device")
        p.add_argument("--synthetic", action="store_true", help="force the synthetic connectome")

    run = sub.add_parser("run", help="run the full loop against the camera")
    common(run)
    run.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = forever)")
    run.add_argument("--no-viz", action="store_true", help="skip the brain visualiser")
    run.add_argument("--no-window", action="store_true", help="render but do not open a window")

    demo = sub.add_parser("demo", help="run with scripted percepts and no camera")
    common(demo)
    demo.add_argument("--frames", type=int, default=240, help="frames to run")
    demo.add_argument("--no-viz", action="store_true", help="skip the visualiser")
    demo.add_argument("--window", action="store_true", help="open a window")
    demo.add_argument("--save-frames", default="", metavar="DIR", help="write PNGs to DIR")

    build = sub.add_parser("build", help="convert FlyWire tables into the packed cache")
    build.add_argument("--raw", default="data/raw", help="directory holding the FlyWire tables")
    build.add_argument("--connections", default=None, help="connection table (overrides --raw)")
    build.add_argument("--annotations", default=None, help="annotation table (overrides --raw)")
    build.add_argument("--coordinates", default=None, help="optional coordinate table")
    build.add_argument("--out", default="data/cache/flywire_783.npz", help="output cache path")
    build.add_argument(
        "--min-syn-count",
        type=int,
        default=5,
        help="drop connections below this many synapses (FlyWire default: 5)",
    )
    build.add_argument("--w-syn", type=float, default=0.275, help="mV per synapse")
    build.add_argument(
        "--weight-dtype", choices=["float16", "float32"], default="float16", help="weight precision"
    )
    build.add_argument(
        "--glutamate-excitatory",
        action="store_true",
        help="treat glutamate as excitatory (Shiu et al. treat it as inhibitory)",
    )
    build.add_argument("--describe", action="store_true", help="print table headers and exit")

    inspect = sub.add_parser("inspect", help="look inside a connectome or a config's selections")
    common(inspect)
    inspect.add_argument(
        "--cell-types", default="", metavar="GLOB", help="list matching cell types"
    )
    inspect.add_argument("--json", action="store_true", help="machine-readable output")

    bench = sub.add_parser("bench", help="measure throughput, memory and real-time factor")
    common(bench)
    bench.add_argument("--frames", type=int, default=120, help="frames to time")
    bench.add_argument("--warmup", type=int, default=10, help="untimed warmup frames")
    bench.add_argument("--json", default="", metavar="FILE", help="write the report as JSON")
    bench.add_argument("--no-viz", action="store_true", help="exclude the visualiser")
    return parser


#: Arguments naming a file or folder the user gave on the command line.
_PATH_ARGS = ("config", "save_frames", "out", "raw", "connections", "annotations", "coordinates")


def _paths_from_user_folder(args: argparse.Namespace) -> None:
    """Resolve the user's relative paths against the folder they ran from.

    The standalone FlyBrain.exe runs Python in its own unpacked app folder (so the
    bundled config and brain data resolve), and says where the user actually was
    in FLYBRAIN_USER_CWD. Without this, `FlyBrain.exe demo --save-frames shots`
    would write into the hidden app folder.
    """
    base = os.environ.get("FLYBRAIN_USER_CWD")
    if not base:
        return
    names = list(_PATH_ARGS)
    if getattr(args, "command", None) == "bench":
        names.append("json")  # a file name there; inspect's --json is a flag
    for name in names:
        value = getattr(args, name, None)
        if isinstance(value, str) and value and not Path(value).is_absolute():
            setattr(args, name, str(Path(base) / value))


def _load(args: argparse.Namespace) -> Config:
    path = args.config
    if path is None and Path(DEFAULT_CONFIG).is_file():
        path = DEFAULT_CONFIG
    cfg = load_config(path, args.overrides)
    if getattr(args, "device", None):
        cfg.runtime.device = args.device
    if getattr(args, "synthetic", False):
        cfg.connectome.source = "synthetic"
    return cfg


# -- commands ---------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    from ..runtime.loop import BrainRuntime

    cfg = _load(args)
    runtime = BrainRuntime(cfg, enable_viz=not args.no_viz)
    print(runtime.describe())
    with runtime:
        reports = runtime.run(max_frames=args.frames, show=not args.no_window and not args.no_viz)
    print(runtime.summarise(reports))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from ..runtime.loop import BrainRuntime
    from ..vision.pipeline import ScriptedVision

    cfg = _load(args)
    cfg.vision.enabled = False
    runtime = BrainRuntime(cfg, vision=ScriptedVision(loop=False), enable_viz=not args.no_viz)
    print(runtime.describe())
    with runtime:
        reports = runtime.run(max_frames=args.frames, show=args.window)
    print(runtime.summarise(reports))

    if args.save_frames and runtime.view is not None:
        from ..vision.detectors import require_cv2

        cv2 = require_cv2()
        out = Path(args.save_frames)
        out.mkdir(parents=True, exist_ok=True)
        image = getattr(runtime, "frame_image", None)
        if image is not None:
            target = out / f"frame_{runtime.frame:05d}.png"
            cv2.imwrite(str(target), image)
            print(f"wrote {target}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    from ..connectome.build import BuildInputs, build_cache, describe_table, discover_inputs

    if args.connections and args.annotations:
        inputs = BuildInputs(
            connections=Path(args.connections),
            annotations=Path(args.annotations),
            coordinates=Path(args.coordinates) if args.coordinates else None,
        )
    else:
        inputs = discover_inputs(args.raw)
    print(f"connections : {inputs.connections}")
    print(f"annotations : {inputs.annotations}")
    if inputs.coordinates:
        print(f"coordinates : {inputs.coordinates}")

    if args.describe:
        for path in (inputs.connections, inputs.annotations, inputs.coordinates):
            if path is not None:
                print(describe_table(path))
        return 0

    build_cache(
        inputs,
        args.out,
        w_syn_mv=args.w_syn,
        min_syn_count=args.min_syn_count,
        weight_dtype=args.weight_dtype,
        glutamate_inhibitory=not args.glutamate_excitatory,
    )
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    from ..connectome import Registry, load_connectome
    from ..control.decoder import MotorDecoder
    from ..control.injection import InjectionMap

    cfg = _load(args)
    conn = load_connectome(cfg)
    registry = Registry(conn)

    if args.cell_types:
        hits = registry.search_cell_types(args.cell_types)
        if args.json:
            print(json.dumps(dict(hits), indent=2))
        else:
            print(f"cell types matching {args.cell_types!r}:")
            for name, count in hits:
                print(f"  {name:<28} {count:>6}")
            if not hits:
                print("  (nothing matched)")
        return 0

    injection = InjectionMap(cfg, registry)
    decoder = MotorDecoder(cfg, registry)
    if args.json:
        print(
            json.dumps(
                {
                    "connectome": conn.meta,
                    "n_neurons": conn.n_neurons,
                    "n_edges": conn.n_edges,
                    "injection": {
                        b.group.name: {
                            "neurons": b.selection.size,
                            "driver": b.group.driver,
                            "max_rate_hz": b.group.max_rate_hz,
                        }
                        for b in injection.bindings
                    },
                    "readouts": {name: sel.size for name, sel in decoder.selections.items()},
                },
                indent=2,
            )
        )
        return 0

    print(conn.summary())
    print(f"super classes : {_top(conn.super_class.counts())}")
    print(f"sides         : {_top(conn.side.counts())}")
    print(f"transmitters  : {_top(conn.nt_type.counts())}")
    print("\ninjection groups:")
    print(injection.report())
    print("\nreadouts:")
    print(decoder.report())
    empty = [b.group.name for b in injection.bindings if b.selection.empty]
    empty += [n for n, s in decoder.selections.items() if s.empty]
    return 1 if empty else 0


def cmd_bench(args: argparse.Namespace) -> int:
    from ..runtime.loop import BrainRuntime
    from ..vision.pipeline import ScriptedVision

    cfg = _load(args)
    cfg.vision.enabled = False
    cfg.runtime.stats_every = 0
    # Printing a motor command per frame would distort the thing being measured.
    if cfg.robot.link == "print":
        cfg.robot.link = "null"
    runtime = BrainRuntime(cfg, vision=ScriptedVision(), enable_viz=not args.no_viz)
    print(runtime.describe())
    print()
    with runtime:
        if args.warmup:
            runtime.run(max_frames=args.warmup)
            runtime.frame = 0
        reports = runtime.run(max_frames=args.frames)
    summary = runtime.summarise(reports)
    print(summary)

    if args.json:
        mem = runtime.net.memory_report()
        payload = {
            "device": str(runtime.device),
            "n_neurons": runtime.connectome.n_neurons,
            "n_edges": runtime.connectome.n_edges,
            "memory_mb": mem,
            "dt_ms": cfg.lif.dt_ms,
            "substeps_per_frame": cfg.substeps_per_frame,
            "frames": [
                {
                    "frame": r.frame,
                    "wall_ms": r.wall_ms,
                    "sim_ms": r.sim_ms,
                    "draw_ms": r.draw_ms,
                    "spikes": r.spikes,
                    "routed_edges": r.routed_edges,
                    "behaviour": r.behaviour,
                }
                for r in reports
            ],
        }
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


def _top(counts: dict[str, int], limit: int = 6) -> str:
    items = sorted(counts.items(), key=lambda kv: -kv[1])[:limit]
    return ", ".join(f"{k}={v}" for k, v in items) or "(none)"


COMMANDS = {
    "run": cmd_run,
    "demo": cmd_demo,
    "build": cmd_build,
    "inspect": cmd_inspect,
    "bench": cmd_bench,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _paths_from_user_folder(args)
    if args.version:
        from .. import __version__

        print(f"flybrain {__version__}")
        return 0
    if not args.command:
        parser.print_help()
        return 1
    try:
        return COMMANDS[args.command](args)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError, MemoryError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
