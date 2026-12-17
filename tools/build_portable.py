"""Build dist/FlyBrain.exe: the whole app in one file, to send to someone.

The other PC needs nothing installed: no Python, no CUDA toolkit, no repo. The
exe carries a private Python, CUDA PyTorch, OpenCV, the flybrain code, the
config and the built connectome. On its first start it unpacks them once to
%LOCALAPPDATA%\\FlyBrain\\<build> (a few GB, half a minute or so); every later
start goes straight to the brain window. With an NVIDIA card it runs on the GPU,
without one on the CPU (slower than real time on the full brain).

Run it from the repo, with the repo's own environment (the one that already runs
`flybrain run`), after `flybrain build`:

    .venv\\Scripts\\python tools\\build_portable.py

Output, both gitignored:

    dist\\FlyBrain\\      the unpacked app (zip this folder instead, if a single
                         2 GB exe is a problem for the way you send it; the
                         other PC unzips it and double-clicks FlyBrain.cmd)
    dist\\FlyBrain.exe   the one file to send

Why not PyInstaller: a one-file PyInstaller build unpacks all of CUDA PyTorch to
%TEMP% on every start, which is minutes each time, and needs extra packages and
hooks. This copies the Python install the repo already uses and appends it to
the repo's own launcher, which unpacks once.
"""

from __future__ import annotations

import argparse
import compileall
import hashlib
import mmap
import os
import py_compile
import re
import shutil
import struct
import subprocess
import sys
import time
import zlib
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DIST = REPO / "dist"
STAGE = DIST / "FlyBrain"
OUT = DIST / "FlyBrain.exe"

#: Parts of the standard library the app never touches.
STDLIB_SKIP = {
    "site-packages", "test", "idlelib", "tkinter", "turtledemo", "ensurepip",
    "__pycache__", "lib2to3", "pydoc_data",
}  # fmt: skip
DLLS_SKIP = re.compile(r"^(_tkinter\.pyd|tcl\d.*\.dll|tk\d.*\.dll|_test.*\.pyd)$", re.IGNORECASE)
#: Build-time files inside installed packages: headers, import libraries, tests.
SITE_SKIP = re.compile(
    r"(^|/)(__pycache__|tests?|include)/|\.(lib|h|hpp|cuh|pyi)$|^torch/(share|bin)/",
    re.IGNORECASE,
)
#: Microsoft C++ runtime files that may be copied next to an app ("app-local"
#: deployment of the Visual C++ Redistributable).
VC_RUNTIME = re.compile(r"^(msvcp140.*|vcruntime140.*|vcomp140|concrt140|vccorlib140)\.dll$", re.I)

MAGIC = b"FLYBRAIN"


# -- what goes in -------------------------------------------------------------------------


def runtime_distributions() -> list[metadata.Distribution]:
    """The installed packages the app needs at run time: flybrain's own
    requirements, OpenCV for the camera window, and everything they require."""
    try:
        from packaging.requirements import Requirement
    except ImportError:  # pragma: no cover - pip always vendors it
        from pip._vendor.packaging.requirements import Requirement  # type: ignore[no-redef]

    wanted = [Requirement(r) for r in metadata.requires("flybrain-hexapod") or []]
    wanted = [r for r in wanted if not r.marker or r.marker.evaluate({"extra": ""})]
    wanted.append(Requirement("opencv-python"))
    seen: dict[str, metadata.Distribution] = {}
    while wanted:
        req = wanted.pop()
        key = re.sub(r"[-_.]+", "-", req.name).lower()
        if key in seen:
            continue
        try:
            dist = metadata.distribution(req.name)
        except metadata.PackageNotFoundError as exc:
            raise SystemExit(f"{req.name} is required but not installed here") from exc
        seen[key] = dist
        for sub in dist.requires or []:
            r = Requirement(sub)
            if not r.marker or r.marker.evaluate({"extra": ""}):
                wanted.append(r)
    return sorted(seen.values(), key=lambda d: d.metadata["Name"].lower())


def copy_file(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return src.stat().st_size


def copy_python(stage: Path) -> int:
    """The base Python install the repo's .venv was made from, minus its
    site-packages and the parts no one runs."""
    base = Path(sys.base_prefix)
    out = stage / "python"
    total = 0
    for item in base.iterdir():
        if item.is_file() and item.suffix.lower() in {".exe", ".dll", ".txt"}:
            if item.name.lower() in {"pythonw.exe", "news.txt"}:
                continue
            total += copy_file(item, out / item.name)
    for item in (base / "DLLs").iterdir():
        if item.is_file() and not DLLS_SKIP.match(item.name):
            total += copy_file(item, out / "DLLs" / item.name)
    lib = base / "Lib"
    for path in lib.rglob("*"):
        rel = path.relative_to(lib)
        if not path.is_file() or rel.parts[0] in STDLIB_SKIP or "__pycache__" in rel.parts:
            continue
        total += copy_file(path, out / "Lib" / rel)
    return total


def copy_packages(stage: Path, dists: list[metadata.Distribution]) -> int:
    site = stage / "python" / "Lib" / "site-packages"
    total = 0
    for dist in dists:
        files = dist.files
        if files is None:
            raise SystemExit(f"{dist.metadata['Name']} has no file list (RECORD); reinstall it")
        for rel in files:
            posix = rel.as_posix()
            if posix.startswith("..") or SITE_SKIP.search(posix):
                continue
            src = Path(str(dist.locate_file(rel)))
            if src.is_file():
                total += copy_file(src, site / posix)
    # flybrain itself, as a plain package (the repo has it installed editable).
    package = REPO / "src" / "flybrain"
    for path in package.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            total += copy_file(path, site / "flybrain" / path.relative_to(package))
    return total


def copy_app(stage: Path) -> int:
    """Config and the built connectome, laid out the way the CLI expects them
    relative to its working folder."""
    sys.path.insert(0, str(REPO / "src"))
    from flybrain.config import load_config

    os.chdir(REPO)
    cfg = load_config("configs/default.toml", [])
    cache = Path(cfg.connectome.cache)
    if cache.is_absolute():
        raise SystemExit(f"connectome.cache must be a path inside the repo, not {cache}")
    if cfg.connectome.source == "synthetic" or not cache.is_file():
        raise SystemExit(f"no built connectome at {cache}: run `flybrain build` first")
    total = 0
    for toml in (REPO / "configs").glob("*.toml"):
        total += copy_file(toml, stage / "app" / "configs" / toml.name)
    total += copy_file(REPO / cache, stage / "app" / cache)
    for name in ("LICENSE", "README.md"):
        if (REPO / name).is_file():
            total += copy_file(REPO / name, stage / "app" / name)
    return total


#: Starts the unpacked app (dist\\FlyBrain\\, when it is zipped and sent instead of
#: the exe) the way FlyBrain.exe starts its own copy: Python in app\\, where the
#: config and the brain data are, with the user's folder kept for relative paths.
START_CMD = r"""@echo off
setlocal
set "FLYBRAIN_USER_CWD=%CD%"
set "PYTHONUNBUFFERED=1"
cd /d "%~dp0app"
if "%~1"=="" (
  echo FlyBrain: run. Press q or Esc in the brain window to stop.
  "%~dp0python\python.exe" -I -u -m flybrain run
  pause
) else (
  "%~dp0python\python.exe" -I -u -m flybrain %*
)
"""


def write_start_cmd(stage: Path) -> int:
    path = stage / "FlyBrain.cmd"
    path.write_bytes(START_CMD.replace("\n", "\r\n").encode("ascii"))
    return path.stat().st_size


def precompile(stage: Path) -> None:
    """Compile every module ahead of time, as pycs Python trusts without looking
    at the source. Unpacking does not keep file times, so ordinary pycs would be
    thrown away and rebuilt (slowly: torch is big) on the first start."""
    ok = compileall.compile_dir(
        stage / "python" / "Lib",
        quiet=2,
        workers=0,
        invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
    )
    if not ok:
        print("  (some files did not compile; they are left as source)")


# -- Microsoft C++ runtime ----------------------------------------------------------------


def pe_imports(path: Path) -> set[str]:
    """DLL names a PE file imports (normal and delay-load), lower case."""
    names: set[str] = set()
    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as m:
        if m[:2] != b"MZ":
            return names
        pe = struct.unpack_from("<I", m, 0x3C)[0]
        if m[pe : pe + 4] != b"PE\0\0":
            return names
        n_sections = struct.unpack_from("<H", m, pe + 6)[0]
        opt_size = struct.unpack_from("<H", m, pe + 20)[0]
        opt = pe + 24
        magic = struct.unpack_from("<H", m, opt)[0]
        dirs = opt + (112 if magic == 0x20B else 96)
        sections = []
        for i in range(n_sections):
            s = opt + opt_size + 40 * i
            vsize, va, rawsize, rawptr = struct.unpack_from("<IIII", m, s + 8)
            sections.append((va, max(vsize, rawsize), rawptr))

        def offset(rva: int) -> int | None:
            for va, size, raw in sections:
                if va <= rva < va + size:
                    return rva - va + raw
            return None

        def cstr(rva: int) -> str:
            off = offset(rva)
            if off is None:
                return ""
            end = m.find(b"\0", off, off + 512)
            return m[off:end].decode("ascii", "replace").lower()

        imp_rva = struct.unpack_from("<I", m, dirs + 8)[0]
        off = offset(imp_rva) if imp_rva else None
        while off is not None:
            desc = struct.unpack_from("<IIIII", m, off)
            if not any(desc):
                break
            names.add(cstr(desc[3]))
            off += 20
        delay_rva = struct.unpack_from("<I", m, dirs + 13 * 8)[0]
        off = offset(delay_rva) if delay_rva else None
        while off is not None:
            attrs, name_rva = struct.unpack_from("<II", m, off)
            if not attrs and not name_rva:
                break
            if attrs & 1:  # RVA-based descriptor (the only kind in 64-bit files)
                names.add(cstr(name_rva))
            off += 32
    names.discard("")
    return names


def add_vc_runtime(stage: Path) -> list[str]:
    """Copy the Visual C++ runtime DLLs the bundle imports but does not carry,
    from this PC's System32, next to python.exe. PCs without the Redistributable
    installed (a clean Windows) then still load torch and OpenCV."""
    present = {p.name.lower() for p in stage.rglob("*") if p.suffix.lower() in {".dll", ".pyd"}}
    needed: set[str] = set()
    for path in stage.rglob("*"):
        if path.suffix.lower() in {".dll", ".pyd", ".exe"} and path.is_file():
            needed |= pe_imports(path)
    system32 = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32"
    added = []
    for name in sorted(needed - present):
        if VC_RUNTIME.match(name) and (system32 / name).is_file():
            copy_file(system32 / name, stage / "python" / name)
            added.append(name)
    return added


# -- packing ------------------------------------------------------------------------------


def build_launcher(out: Path) -> None:
    script = REPO / "tools" / "build_launcher.ps1"
    command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)]
    subprocess.run([*command, "-Out", str(out)], check=True)


def pack(stage: Path, launcher: Path, out: Path, level: int) -> tuple[int, int]:
    """Append every file under ``stage`` to a copy of ``launcher``. Returns the
    number of files and their total size."""
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    total = sum(p.stat().st_size for p in files)
    digest = hashlib.sha256()
    tmp = out.with_suffix(".exe.tmp")
    done = 0
    with open(tmp, "wb") as fh:
        fh.write(launcher.read_bytes())
        start = fh.tell()
        for i, path in enumerate(files, 1):
            rel = path.relative_to(stage).as_posix().encode("utf-8")
            size = path.stat().st_size
            header_at = fh.tell()
            fh.write(struct.pack("<H", len(rel)) + rel + struct.pack("<qq", size, 0))
            data_at = fh.tell()
            comp = zlib.compressobj(level, zlib.DEFLATED, -15)
            with open(path, "rb") as src:
                while chunk := src.read(1 << 22):
                    packed = comp.compress(chunk)
                    fh.write(packed)
                    digest.update(packed)
                packed = comp.flush()
                fh.write(packed)
                digest.update(packed)
            end = fh.tell()
            fh.seek(header_at + 2 + len(rel) + 8)
            fh.write(struct.pack("<q", end - data_at))
            fh.seek(end)
            digest.update(rel + struct.pack("<q", size))
            done += size
            if i % 200 == 0 or i == len(files):
                print(f"\r  packed {done / 1e9:5.2f} / {total / 1e9:.2f} GB", end="", flush=True)
        build_id = digest.hexdigest()[:32].encode("ascii")
        fh.write(build_id + struct.pack("<qqi", start, total, len(files)) + MAGIC)
    print()
    tmp.replace(out)
    return len(files), total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--level", type=int, default=6, help="zlib level 1-9 (default 6)")
    parser.add_argument("--keep-stage", action="store_true", help="reuse dist\\FlyBrain as it is")
    args = parser.parse_args()
    if sys.platform != "win32":
        raise SystemExit("the standalone app is Windows-only")
    if sys.prefix == sys.base_prefix:
        raise SystemExit(
            "run this with the repo's environment: .venv\\Scripts\\python tools\\build_portable.py"
        )

    t0 = time.perf_counter()
    if not args.keep_stage:
        if STAGE.exists():
            shutil.rmtree(STAGE)
        dists = runtime_distributions()
        print("packages:", ", ".join(f"{d.metadata['Name']} {d.version}" for d in dists))
        sizes = {
            "python": copy_python(STAGE),
            "packages": copy_packages(STAGE, dists),
            "app + brain data": copy_app(STAGE) + write_start_cmd(STAGE),
        }
        for what, size in sizes.items():
            print(f"  {what:<17} {size / 1e9:5.2f} GB")
        added = add_vc_runtime(STAGE)
        print("  C++ runtime      ", ", ".join(added) if added else "nothing missing")
        precompile(STAGE)

    launcher = DIST / "launcher.tmp.exe"
    build_launcher(launcher)
    n, total = pack(STAGE, launcher, OUT, args.level)
    launcher.unlink()
    size = OUT.stat().st_size
    print(f"built {OUT}: {size / 1e9:.2f} GB ({n} files, {total / 1e9:.2f} GB unpacked) "
          f"in {time.perf_counter() - t0:.0f} s")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
