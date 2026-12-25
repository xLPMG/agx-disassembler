#!/usr/bin/env python3
"""Offline cross-compilation of Metal compute probes for any applegpu_* slice.

Locates ``metal``, ``metallib``, ``metal-tt``, and ``applegpu-nt`` directly inside the
installed ``Metal.xctoolchain`` (via :func:`agx_disasm.macho.find_metal_lipo`, avoiding
``xcrun metal``) and emits native GPU binaries that plug directly into
``scripts/diff_arches.py --dirs`` and ``scripts/coverage.py --corpus``.

Note on MetalPerformancePrimitives (MPP): offline ``metal-tt`` does not invoke the host
``Metal.framework`` lowering pipeline for ``libTensorOps.rtlib``, so ``cooperative_tensor``
probes fail and ``matmul2d::run`` probes emit unlowered code. Pass ``--skip-mpp`` to skip
probes that include ``MetalPerformancePrimitives.h``.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
for extra in (REPO_ROOT / "src", REPO_ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from agx_disasm.macho import MACHO_MAGIC_64, MetallibInfo, find_metal_lipo, parse_metallib_info

PROBES_DIR = REPO_ROOT / "probes"
_MPP_MARKER = "MetalPerformancePrimitives"
_MTLB_TYPE_COMPUTE = 2


@dataclass(frozen=True)
class MetalToolchain:
    """Paths to Metal offline compilation executables inside ``Metal.xctoolchain``."""

    bin_dir: Path
    metal: Path
    metallib: Path
    metal_tt: Path
    applegpu_nt: Path


@dataclass(frozen=True)
class CrossJob:
    """One MSL compilation target for offline cross-compilation."""

    label: str
    out_name: str
    entry: str
    msl: str
    source: str


@dataclass(frozen=True)
class CrossResult:
    """Outcome of compiling one :class:`CrossJob`."""

    job: CrossJob
    out_path: Optional[Path]
    cputype: Optional[int] = None
    cpusubtype: Optional[int] = None
    skipped_existing: bool = False
    error: str = ""


def locate_toolchain() -> MetalToolchain:
    """Locate offline Metal compiler tools alongside ``metal-lipo``.

    Returns:
        Resolved :class:`MetalToolchain`.

    Raises:
        ValueError: If any required executable is missing or not executable.
    """
    lipo_path = Path(find_metal_lipo())
    bin_dir = lipo_path.parent
    required = {
        "metal": bin_dir / "metal",
        "metallib": bin_dir / "metallib",
        "metal_tt": bin_dir / "metal-tt",
        "applegpu_nt": bin_dir / "applegpu-nt",
    }
    for name, tool_path in required.items():
        if not (tool_path.is_file() and os.access(tool_path, os.X_OK)):
            raise ValueError(f"Missing executable {name!r} at {str(tool_path)!r}")
    return MetalToolchain(
        bin_dir=bin_dir,
        metal=required["metal"],
        metallib=required["metallib"],
        metal_tt=required["metal_tt"],
        applegpu_nt=required["applegpu_nt"],
    )


def default_macos_version() -> str:
    """Return the host macOS ``major.minor`` version string (falling back to ``"26.0"``)."""
    ver = platform.mac_ver()[0]
    parts = [part for part in ver.split(".") if part.isdigit()]
    if len(parts) >= 2:
        return f"{parts[0]}.{parts[1]}"
    if len(parts) == 1:
        return f"{parts[0]}.0"
    return "26.0"


def list_available_archs(toolchain: MetalToolchain, macos_version: str) -> List[str]:
    """Query ``applegpu-nt`` for available ``applegpu_*`` architectures on macOS.

    Args:
        toolchain: Resolved :class:`MetalToolchain`.
        macos_version: macOS deployment version (e.g. ``"27.3"``).

    Returns:
        Sorted list of ``applegpu_*`` slice names.

    Raises:
        ValueError: If ``applegpu-nt`` fails.
    """
    proc = subprocess.run(
        [str(toolchain.applegpu_nt), "-available-archs", "macos", macos_version],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ValueError(
            f"applegpu-nt -available-archs failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    archs: List[str] = []
    for token in proc.stdout.split():
        if token.startswith("applegpu_"):
            archs.append(token)
    archs.sort()
    return archs


def _discover_families() -> List[str]:
    families: List[str] = []
    for path in sorted(PROBES_DIR.glob("*.py")):
        if path.stem == "__init__":
            continue
        families.append(f"probes.{path.stem}")
    return families


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", text)


def _read_macho_cpu(path: Path) -> Tuple[Optional[int], Optional[int]]:
    raw = path.read_bytes()
    if len(raw) < 12:
        return (None, None)
    magic, cputype, cpusubtype = struct.unpack_from("<III", raw, 0)
    if magic == MACHO_MAGIC_64:
        return (cputype, cpusubtype)
    return (None, None)


def _select_compute_entries(info: MetallibInfo) -> Tuple[str, ...]:
    """Return compute-kernel function names from parsed ``MTLB`` metadata.

    Functions whose ``TYPE`` TLV byte is recorded as a non-compute stage
    (e.g., vertex = 0, fragment = 1) are excluded; functions with ``TYPE == 2``
    or no recorded type byte are retained.
    """
    selected: List[str] = []
    for fn_name in info.function_names:
        if fn_name in info.function_types and info.function_types[fn_name] != _MTLB_TYPE_COMPUTE:
            continue
        selected.append(fn_name)
    return tuple(selected)


def _unique_out_name(base_stem: str, used: set[str]) -> str:
    candidate = f"{base_stem}.archive"
    if candidate not in used:
        used.add(candidate)
        return candidate
    suffix = 2
    while True:
        candidate = f"{base_stem}_{suffix}.archive"
        if candidate not in used:
            used.add(candidate)
            return candidate
        suffix += 1


def _collect_jobs(args: argparse.Namespace) -> Tuple[List[CrossJob], int]:
    jobs: List[CrossJob] = []
    used_out_names: set[str] = set()
    skipped_mpp = 0
    families: List[str] = []
    if args.all_families:
        families = _discover_families()
    elif args.family:
        families = list(args.family)

    wanted: Optional[List[str]] = None
    if args.names:
        if len(families) != 1:
            raise SystemExit("--names requires exactly one --family")
        wanted = [item.strip() for item in args.names.split(",") if item.strip()]

    for family in families:
        probes = getattr(importlib.import_module(family), "PROBES")
        names = list(probes.keys())
        if wanted is not None:
            for name in wanted:
                if name not in probes:
                    raise SystemExit(f"Unknown probe {name!r} in {family}")
            names = wanted
        short = family.split(".")[-1]
        for name in names:
            entry, source = probes[name]
            if args.skip_mpp and _MPP_MARKER in source:
                skipped_mpp += 1
                continue
            out_name = _unique_out_name(_safe_name(f"{short}__{name}"), used_out_names)
            jobs.append(
                CrossJob(
                    label=f"{short}.{name}",
                    out_name=out_name,
                    entry=entry,
                    msl=args.msl,
                    source=source,
                )
            )

    file_paths = [Path(file_arg) for file_arg in args.files]
    stem_counts: Dict[str, int] = {}
    for path in file_paths:
        safe_stem = _safe_name(path.stem)
        stem_counts[safe_stem] = stem_counts[safe_stem] + 1 if safe_stem in stem_counts else 1

    for path in file_paths:
        if not path.is_file():
            raise SystemExit(f"Input .metal file does not exist: {str(path)!r}")
        source = path.read_text(encoding="utf-8")
        if args.skip_mpp and _MPP_MARKER in source:
            skipped_mpp += 1
            continue
        entry = "*" if args.all_entries else args.entry
        safe_stem = _safe_name(path.stem)
        if stem_counts[safe_stem] > 1 or f"{safe_stem}.archive" in used_out_names:
            parent_name = _safe_name(path.parent.name) if path.parent.name else ""
            base_stem = f"{parent_name}__{safe_stem}" if parent_name else safe_stem
        else:
            base_stem = safe_stem
        out_name = _unique_out_name(base_stem, used_out_names)
        jobs.append(
            CrossJob(
                label=str(path),
                out_name=out_name,
                entry=entry,
                msl=args.msl,
                source=source,
            )
        )
    return (jobs, skipped_mpp)


def compile_job(
    job: CrossJob,
    toolchain: MetalToolchain,
    arch: str,
    macos_version: str,
    out_dir: Path,
    skip_existing: bool = False,
) -> CrossResult:
    """Compile a single :class:`CrossJob` to a native GPU binary via ``metal-tt``.

    Args:
        job: Probe or ``.metal`` file job specification.
        toolchain: Resolved :class:`MetalToolchain`.
        arch: Target ``applegpu_*`` slice name.
        macos_version: macOS deployment version (e.g. ``"27.3"``).
        out_dir: Output directory for compiled ``.archive`` binaries.
        skip_existing: If True, reuse an existing non-empty output file.

    Returns:
        :class:`CrossResult` recording output path, Mach-O CPU subtype, or error text.
    """
    out_path = out_dir / job.out_name
    if skip_existing and out_path.is_file() and out_path.stat().st_size > 0:
        cputype, cpusubtype = _read_macho_cpu(out_path)
        return CrossResult(
            job=job,
            out_path=out_path,
            cputype=cputype,
            cpusubtype=cpusubtype,
            skipped_existing=True,
        )

    with tempfile.TemporaryDirectory(prefix="agx_cross_") as tmp_name:
        tmp = Path(tmp_name)
        src_path = tmp / "kernel.metal"
        air_path = tmp / "kernel.air"
        mlib_path = tmp / "kernel.metallib"
        mtlp_path = tmp / "pipeline.mtlp-json"
        native_path = tmp / "kernel.native"

        src_path.write_text(job.source, encoding="utf-8")

        p_metal = subprocess.run(
            [
                str(toolchain.metal),
                f"-std=metal{job.msl}",
                f"-mmacos-version-min={macos_version}",
                "-c",
                str(src_path),
                "-o",
                str(air_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if p_metal.returncode != 0:
            return CrossResult(
                job=job,
                out_path=None,
                error=f"metal failed (rc={p_metal.returncode}): {p_metal.stderr.strip()}",
            )

        p_mlib = subprocess.run(
            [str(toolchain.metallib), str(air_path), "-o", str(mlib_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if p_mlib.returncode != 0:
            return CrossResult(
                job=job,
                out_path=None,
                error=f"metallib failed (rc={p_mlib.returncode}): {p_mlib.stderr.strip()}",
            )

        entries: Sequence[str]
        if job.entry == "*":
            try:
                info = parse_metallib_info(mlib_path.read_bytes())
            except ValueError as exc:
                return CrossResult(job=job, out_path=None, error=f"metallib parse failed: {exc}")
            entries = _select_compute_entries(info)
            if not entries:
                return CrossResult(
                    job=job,
                    out_path=None,
                    error="no compute functions in compiled metallib",
                )
        else:
            entries = (job.entry,)

        pipelines = [{"compute_function": f"alias:L#{fn}"} for fn in entries]
        mtlp_payload = {
            "libraries": {"paths": [{"label": "L", "path": str(mlib_path)}]},
            "pipelines": {"compute_pipelines": pipelines},
        }
        mtlp_path.write_text(json.dumps(mtlp_payload), encoding="utf-8")

        p_tt = subprocess.run(
            [
                str(toolchain.metal_tt),
                "-macos-version-min",
                macos_version,
                "-arch",
                arch,
                str(mtlp_path),
                "-o",
                str(native_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if p_tt.returncode != 0:
            return CrossResult(
                job=job,
                out_path=None,
                error=f"metal-tt failed (rc={p_tt.returncode}): {p_tt.stderr.strip()}",
            )

        data = native_path.read_bytes()
        out_path.write_bytes(data)
        cputype, cpusubtype = _read_macho_cpu(out_path)
        return CrossResult(
            job=job,
            out_path=out_path,
            cputype=cputype,
            cpusubtype=cpusubtype,
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cross-compile Metal compute probes offline for any applegpu_* slice via metal-tt.",
    )
    parser.add_argument(
        "--list-archs",
        action="store_true",
        help="List applegpu_* architectures supported by the installed MetalToolchain and exit",
    )
    parser.add_argument(
        "--arch",
        help="Target Metal GPU slice (e.g., applegpu_g15g, applegpu_g15d, applegpu_g15s)",
    )
    parser.add_argument(
        "--out",
        help="Output directory for compiled native .archive files",
    )
    parser.add_argument(
        "--all-families",
        action="store_true",
        help="Compile every probe family under probes/",
    )
    parser.add_argument(
        "--family",
        action="append",
        help="Probe family module (e.g., probes.basic); repeatable",
    )
    parser.add_argument(
        "--names",
        help="Comma-separated probe names (requires exactly one --family)",
    )
    parser.add_argument(
        "--skip-mpp",
        action="store_true",
        help="Skip probes using MetalPerformancePrimitives (unsupported by offline metal-tt)",
    )
    parser.add_argument(
        "--entry",
        default="probe",
        help="Kernel entry point name for positional .metal files (default: probe)",
    )
    parser.add_argument(
        "--all-entries",
        action="store_true",
        help="Compile all functions in each positional .metal file",
    )
    parser.add_argument(
        "--msl",
        default="4.0",
        choices=("3.1", "3.2", "4.0"),
        help="Metal language version (default: 4.0)",
    )
    parser.add_argument(
        "--macos-version",
        default=default_macos_version(),
        help="macOS deployment version for metal and metal-tt (default: host major.minor)",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Number of parallel compilation workers (default: min(8, cpu_count))",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse existing non-empty .archive files in --out",
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Optional .metal source files to cross-compile",
    )
    args = parser.parse_args()

    try:
        toolchain = locate_toolchain()
    except ValueError as exc:
        raise SystemExit(str(exc))

    if args.list_archs:
        try:
            archs = list_available_archs(toolchain, args.macos_version)
        except ValueError as exc:
            raise SystemExit(str(exc))
        for item in archs:
            print(item)
        return 0

    if not args.arch:
        raise SystemExit("Specify --arch <applegpu_*> (or --list-archs)")
    if not args.out:
        raise SystemExit("Specify --out <directory>")
    if args.jobs < 1:
        raise SystemExit("--jobs must be >= 1")

    jobs, skipped_mpp = _collect_jobs(args)
    if not jobs:
        raise SystemExit("Specify --all-families, --family, or at least one .metal file")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"; cross-compiling {len(jobs)} job(s) for {args.arch} "
        f"(msl={args.msl}, macos={args.macos_version}, jobs={args.jobs}) -> {out_dir}",
        file=sys.stderr,
    )

    results_by_label: Dict[str, CrossResult] = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(
                compile_job,
                job,
                toolchain,
                args.arch,
                args.macos_version,
                out_dir,
                args.skip_existing,
            )
            for job in jobs
        ]
        for fut in as_completed(futures):
            res = fut.result()
            results_by_label[res.job.label] = res

    ok_count = 0
    cached_count = 0
    failures: List[CrossResult] = []
    seen_cpus: set[Tuple[int, int]] = set()
    for job in jobs:
        res = results_by_label[job.label]
        if res.error:
            failures.append(res)
        else:
            ok_count += 1
            if res.skipped_existing:
                cached_count += 1
            if res.cputype is not None and res.cpusubtype is not None:
                seen_cpus.add((res.cputype, res.cpusubtype))

    cpu_summary = ", ".join(
        f"cputype={ct:#x} cpusubtype={cst:#x}" for ct, cst in sorted(seen_cpus)
    )
    if not cpu_summary:
        cpu_summary = "none"

    print(
        f"arch={args.arch} ok={ok_count}/{len(jobs)} cached={cached_count} "
        f"failed={len(failures)} skipped_mpp={skipped_mpp} macho=[{cpu_summary}]"
    )
    for fail in failures:
        first_line = fail.error.splitlines()[0] if fail.error else "unknown error"
        print(f"  FAIL {fail.job.label}: {first_line[:180]}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
