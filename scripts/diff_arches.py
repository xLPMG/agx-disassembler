#!/usr/bin/env python3
"""Cross-generation differential: compile identical probes for two Apple GPUs and compare them.

Side A is always the local GPU (``build/archive``). Side B is compiled on ``--remote HOST`` over
SSH (needs only Xcode Command Line Tools there: ``/usr/bin/clang++`` + Metal.framework), so a
single run compares e.g. ``applegpu_g15s`` (M3) with ``applegpu_g16g``/``applegpu_g16s`` (M4/M4 Max). Alternatively,
``--dirs DIR_A DIR_B`` compares two directories of precompiled archives paired by file name.

For every pair the script reports byte identity of ``_agc.main``, decode coverage and invalid
branch targets per arch (with each arch's registered ISA profile or ``--decode-as``), opcode
usage only present on one side, and differing verified metadata/preamble fields.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import difflib
import hashlib
import importlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
for extra in (REPO_ROOT / "src", REPO_ROOT, Path(__file__).resolve().parent):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from compile_cache import ARCHIVE_BIN, CACHE_DIR, cache_key, compile_msl_archive

from agx_disasm.decoder import DecodeResult, decode, format_instruction
from agx_disasm.isa import IsaProfile, get_isa
from agx_disasm.macho import KernelBinary, extract_kernels
from agx_disasm.metadata import (
    RegisterBoundsViolation,
    check_register_bounds,
    decode_preamble,
    extract_metadata,
    metadata_to_dict,
    preamble_to_dict,
)

ARCHIVE_SRC = REPO_ROOT / "tools" / "archive.mm"
PROBES_DIR = REPO_ROOT / "probes"
DEFAULT_REMOTE_DIR = "agx-disasm-remote"
# Compiler timing counters and explicitly unverified FlatBuffers fields are expected to vary.
IGNORED_METADATA_KEYS = ("md.stats", "md.unverified_fields")

_REMOTE_RUNNER = """set -eu
HASH={hash}
if [ ! -x archive ] || [ "$(cat archive.sha256 2>/dev/null || true)" != "$HASH" ]; then
    /usr/bin/clang++ -std=c++17 -O2 -Wall -Wextra -fobjc-arc \\
        -framework Foundation -framework Metal archive.mm -o archive 1>&2
    printf '%s\\n' "$HASH" > archive.sha256
fi
mkdir -p out
./archive --info > out/device.json
while read -r key entry msl; do
    if [ "$entry" = "*" ]; then set -- --all-entries; else set -- --entry "$entry"; fi
    if ! ./archive "$@" --msl "$msl" --out "out/$key.archive" "jobs/$key.metal" \\
            > /dev/null 2> "out/$key.err"; then
        rm -f "out/$key.archive"
    fi
done < jobs.txt
tar cf - out
"""


@dataclass(frozen=True)
class ProbeJob:
    """One MSL probe compiled identically on both sides.

    Attributes:
        label: Display label (``family.name`` or ``.metal`` file stem).
        name: File-system safe probe name.
        entry: Kernel entry point.
        msl: Metal language version.
        source: MSL source code.
        key: Content-addressed cache key of ``(source, entry, msl)``.
    """

    label: str
    name: str
    entry: str
    msl: str
    source: str
    key: str


@dataclass(frozen=True)
class SideResult:
    """Decoded kernel (or failure) for one side of a pair.

    Attributes:
        binary: Extracted kernel, or None on failure.
        result: Decode result of ``_agc.main``, or None on failure.
        flat_metadata: Flattened metadata/preamble dictionary used for field comparison.
        preamble_unknown: Unknown bytes in the constant-program preamble.
        error: Failure description (empty on success).
    """

    binary: Optional[KernelBinary]
    result: Optional[DecodeResult]
    flat_metadata: Dict[str, object]
    preamble_unknown: int
    error: str = ""
    reg_violations: Tuple[RegisterBoundsViolation, ...] = ()


def _discover_families() -> List[str]:
    families: List[str] = []
    for path in sorted(PROBES_DIR.glob("*.py")):
        if path.stem == "__init__":
            continue
        families.append(f"probes.{path.stem}")
    return families


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", text)


def _collect_jobs(args: argparse.Namespace) -> List[ProbeJob]:
    jobs: List[ProbeJob] = []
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
            jobs.append(
                ProbeJob(
                    label=f"{short}.{name}",
                    name=_safe_name(f"{short}__{name}"),
                    entry=entry,
                    msl=args.msl,
                    source=source,
                    key=cache_key(source, entry, args.msl, include_env=False),
                )
            )

    for file_arg in args.files:
        path = Path(file_arg)
        source = path.read_text(encoding="utf-8")
        jobs.append(
            ProbeJob(
                label=str(path),
                name=_safe_name(path.stem),
                entry=args.entry,
                msl=args.msl,
                source=source,
                key=cache_key(source, args.entry, args.msl, include_env=False),
            )
        )
    return jobs


def _local_device() -> str:
    if not ARCHIVE_BIN.is_file():
        raise SystemExit(f"Missing {str(ARCHIVE_BIN)!r}; run ./scripts/build_tools.sh first")
    proc = subprocess.run([str(ARCHIVE_BIN), "--info"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"build/archive --info failed: {proc.stderr.strip()}")
    return str(json.loads(proc.stdout).get("device", "local"))


def _compile_local(jobs: List[ProbeJob]) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for job in jobs:
        try:
            out[job.label] = compile_msl_archive(job.source, entry=job.entry, msl=job.msl, name=job.name)
        except ValueError as exc:
            out[job.label] = str(exc)
    return out


def _add_tar_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    info.mode = 0o644
    tar.addfile(info, io.BytesIO(data))


def _compile_remote(
    jobs: List[ProbeJob],
    host: str,
    remote_dir: str,
) -> Tuple[str, Dict[str, object]]:
    """Compile ``jobs`` on ``host`` over SSH, caching archives under ``.cache/remote/<host>/``.

    Args:
        jobs: Probe jobs to compile.
        host: SSH destination (alias from ``~/.ssh/config`` or ``user@host``).
        remote_dir: Working directory on the remote host (relative to its home directory).

    Returns:
        ``(device_name, {label: archive_path | error_text})``.

    Raises:
        SystemExit: If the SSH session or remote build fails.
    """
    host_cache = CACHE_DIR / "remote" / _safe_name(host)
    device_path = host_cache / "device.json"
    results: Dict[str, object] = {}
    pending: Dict[str, ProbeJob] = {}
    for job in jobs:
        archive_path = host_cache / job.key / "kernel.archive"
        if archive_path.is_file():
            results[job.label] = archive_path
        else:
            pending[job.key] = job

    if pending:
        tool_src = ARCHIVE_SRC.read_bytes()
        tool_hash = hashlib.sha256(tool_src).hexdigest()
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            _add_tar_bytes(tar, "archive.mm", tool_src)
            _add_tar_bytes(tar, "run.sh", _REMOTE_RUNNER.format(hash=tool_hash).encode("utf-8"))
            job_lines: List[str] = []
            for key in sorted(pending):
                job = pending[key]
                job_lines.append(f"{key} {job.entry} {job.msl}\n")
                _add_tar_bytes(tar, f"jobs/{key}.metal", job.source.encode("utf-8"))
            _add_tar_bytes(tar, "jobs.txt", "".join(job_lines).encode("utf-8"))

        quoted_dir = shlex.quote(remote_dir)
        remote_cmd = (
            f"mkdir -p {quoted_dir} && cd {quoted_dir} && rm -rf jobs out jobs.txt "
            "&& tar xf - && /bin/sh run.sh"
        )
        print(f"; compiling {len(pending)} probe(s) on {host}:{remote_dir} ...", file=sys.stderr)
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, remote_cmd],
            input=buf.getvalue(),
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            raise SystemExit(f"Remote compile on {host!r} failed (returncode={proc.returncode}): {stderr}")

        errors: Dict[str, str] = {}
        received: Dict[str, bytes] = {}
        with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                handle = tar.extractfile(member)
                if handle is None:
                    continue
                data = handle.read()
                base = Path(member.name).name
                if base == "device.json":
                    host_cache.mkdir(parents=True, exist_ok=True)
                    device_path.write_bytes(data)
                elif base.endswith(".archive"):
                    received[base[: -len(".archive")]] = data
                elif base.endswith(".err"):
                    errors[base[: -len(".err")]] = data.decode("utf-8", errors="replace").strip()

        for job in jobs:
            if job.label in results:
                continue
            archive_path = host_cache / job.key / "kernel.archive"
            if job.key in received:
                archive_path.parent.mkdir(parents=True, exist_ok=True)
                if not archive_path.is_file():
                    archive_path.write_bytes(received[job.key])
                results[job.label] = archive_path
            else:
                detail = errors.get(job.key, "") or "no archive returned"
                results[job.label] = f"remote compile failed: {detail}"

    device = host
    if device_path.is_file():
        device = str(json.loads(device_path.read_text(encoding="utf-8")).get("device", host))
    return device, results


def _collect_dir(directory: Path, pattern: str) -> Dict[str, object]:
    if not directory.is_dir():
        raise SystemExit(f"Archive directory does not exist: {str(directory)!r}")
    out: Dict[str, object] = {}
    for path in sorted(directory.glob(pattern)):
        if path.is_file():
            out[path.name] = path
    return out


def _flatten(prefix: str, value: object, out: Dict[str, object]) -> None:
    if isinstance(value, dict):
        for key in value:
            _flatten(f"{prefix}.{key}", value[key], out)
    else:
        out[prefix] = value


def _analyze_binary(binary: KernelBinary, isa: Optional[IsaProfile]) -> SideResult:
    try:
        profile = isa if isa is not None else get_isa(binary.arch)
    except ValueError as exc:
        return SideResult(None, None, {}, 0, f"{exc}; pass --decode-as ARCH for bring-up")
    try:
        result = decode(binary, isa=profile)
        meta = extract_metadata(binary)
        reg_violations = check_register_bounds(result, meta)
        flat: Dict[str, object] = {}
        _flatten("md", metadata_to_dict(meta), flat)
        preamble_unknown = 0
        preamble = decode_preamble(binary, isa=profile)
        if preamble is not None:
            _flatten("pre", preamble_to_dict(preamble), flat)
            preamble_unknown = preamble.decode_result.unknown_bytes
    except ValueError as exc:
        return SideResult(binary, None, {}, 0, str(exc))
    return SideResult(binary, result, flat, preamble_unknown, reg_violations=reg_violations)


def _analyze(item: object, isa: Optional[IsaProfile]) -> List[Tuple[str, SideResult]]:
    if not isinstance(item, Path):
        return [("", SideResult(None, None, {}, 0, str(item)))]
    try:
        kernels = extract_kernels(item)
    except ValueError as exc:
        return [("", SideResult(None, None, {}, 0, str(exc)))]
    out: List[Tuple[str, SideResult]] = []
    seen_keys: Dict[str, int] = {}
    for kernel in kernels:
        raw_key = kernel.name if kernel.name else f"#{kernel.kernel_index}"
        if raw_key in seen_keys:
            seen_keys[raw_key] += 1
            key = f"{raw_key}#{seen_keys[raw_key]}"
        else:
            seen_keys[raw_key] = 1
            key = raw_key
        out.append((key, _analyze_binary(kernel, isa)))
    return out


def _pair_sides(
    analyzed_a: List[Tuple[str, SideResult]],
    analyzed_b: List[Tuple[str, SideResult]],
) -> List[Tuple[str, SideResult, SideResult]]:
    """Pair analyzed kernels across side A and side B by kernel name."""
    if len(analyzed_a) == 1 and len(analyzed_b) == 1:
        key_a, side_a = analyzed_a[0]
        key_b, side_b = analyzed_b[0]
        if key_a == key_b or not key_a or not key_b:
            return [("", side_a, side_b)]
        if side_a.binary is None or side_b.binary is None:
            return [("", side_a, side_b)]
        # Both sides hold a single named kernel with distinct names: compare by name.
        return [
            (f":{key_a}", side_a, SideResult(None, None, {}, 0, "kernel missing on side B")),
            (f":{key_b}", SideResult(None, None, {}, 0, "kernel missing on side A"), side_b),
        ]

    # Archive-level failure on one side: pair once so errors are not multiplied per kernel.
    if len(analyzed_a) == 1 and analyzed_a[0][0] == "" and analyzed_a[0][1].binary is None:
        return [
            (f":{key_b}" if key_b else "", analyzed_a[0][1], side_b)
            for key_b, side_b in analyzed_b
        ]
    if len(analyzed_b) == 1 and analyzed_b[0][0] == "" and analyzed_b[0][1].binary is None:
        return [
            (f":{key_a}" if key_a else "", side_a, analyzed_b[0][1])
            for key_a, side_a in analyzed_a
        ]

    map_a: Dict[str, SideResult] = {key: side for key, side in analyzed_a}
    map_b: Dict[str, SideResult] = {key: side for key, side in analyzed_b}
    ordered_keys: List[str] = []
    for key, _ in analyzed_a:
        if key not in ordered_keys:
            ordered_keys.append(key)
    for key, _ in analyzed_b:
        if key not in ordered_keys:
            ordered_keys.append(key)

    paired: List[Tuple[str, SideResult, SideResult]] = []
    for key in ordered_keys:
        side_a = map_a[key] if key in map_a else SideResult(None, None, {}, 0, "kernel missing on side A")
        side_b = map_b[key] if key in map_b else SideResult(None, None, {}, 0, "kernel missing on side B")
        suffix = f":{key}" if key else ""
        paired.append((suffix, side_a, side_b))
    return paired


def _main_bytes(side: SideResult) -> bytes:
    if side.binary is None:
        return b""
    return side.binary.text[side.binary.main_offset :]


def _listing(side: SideResult) -> List[str]:
    lines: List[str] = []
    if side.result is None:
        return lines
    for inst in side.result.instructions:
        lines.append(format_instruction(inst).split("  ", 1)[1].strip())
    return lines


def _diff_metadata(a: SideResult, b: SideResult) -> List[str]:
    keys: List[str] = []
    for key in sorted(set(a.flat_metadata) | set(b.flat_metadata)):
        ignored = False
        for prefix in IGNORED_METADATA_KEYS:
            if key == prefix or key.startswith(prefix + "."):
                ignored = True
        if key.startswith("md.source") or key.startswith("pre.instructions"):
            ignored = True
        if ignored:
            continue
        if a.flat_metadata.get(key) != b.flat_metadata.get(key):
            keys.append(key)
    return keys


class _Totals:
    def __init__(self) -> None:
        self.arches: Counter = Counter()
        self.bytes = 0
        self.unknown = 0
        self.preamble_unknown = 0
        self.bad_branches = 0
        self.bad_regs = 0
        self.failures = 0
        self.mnemonics: Counter = Counter()
        self.unknown_chunks: Counter = Counter()

    def add(self, side: SideResult) -> None:
        if side.result is None or side.binary is None:
            self.failures += 1
            return
        self.arches[side.binary.arch] += 1
        self.bytes += side.result.total_bytes
        self.unknown += side.result.unknown_bytes
        self.preamble_unknown += side.preamble_unknown
        self.bad_branches += len(side.result.invalid_branch_targets)
        self.bad_regs += len(side.reg_violations)
        for inst in side.result.instructions:
            if inst.is_unknown:
                for idx in range(0, len(inst.raw) - 1, 2):
                    self.unknown_chunks[inst.raw[idx : idx + 2].hex()] += 1
            else:
                self.mnemonics[inst.mnemonic] += 1

    def coverage(self) -> float:
        if self.bytes == 0:
            return 100.0
        return 100.0 * (self.bytes - self.unknown) / self.bytes


def _fit(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    return "..." + text[len(text) - width + 3 :]


def _cov(side: SideResult) -> str:
    if side.result is None:
        return "  FAIL"
    return f"{side.result.coverage_pct:5.1f}%"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare compiled probes across two Apple GPU generations.")
    parser.add_argument("files", nargs="*", help="Optional .metal files to compile on both sides.")
    parser.add_argument("--family", action="append", default=None, help="Probe module (repeatable), e.g., probes.mma.")
    parser.add_argument("--all-families", action="store_true", help="Use every probes/*.py family.")
    parser.add_argument("--names", default=None, help="Comma-separated probe names (single --family only).")
    parser.add_argument("--entry", default="probe", help="Kernel entry point for positional .metal files ('*' = all entries).")
    parser.add_argument("--msl", default="4.0", help="MSL language version (default: 4.0).")
    parser.add_argument("--remote", default=None, help="SSH host compiling side B (e.g., an M4 Mac).")
    parser.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR, help="Remote work dir relative to $HOME.")
    parser.add_argument("--dirs", nargs=2, metavar=("DIR_A", "DIR_B"), default=None, help="Compare precompiled archives by file name instead of compiling.")
    parser.add_argument("--glob", default="*.archive", help="Archive glob used with --dirs.")
    parser.add_argument("--decode-as", default=None, help="Decode both sides with this registered ISA profile (bring-up).")
    parser.add_argument("--show-diff", action="store_true", help="Print instruction-level diffs for non-identical pairs.")
    parser.add_argument("--max-diff-lines", type=int, default=60, help="Max diff lines per pair (0 = unlimited).")
    parser.add_argument("--quiet", action="store_true", help="Only print non-identical or failing rows and the summary.")
    parser.add_argument("--top", type=int, default=10, help="Top unknown 2-byte chunks to print per side.")
    args = parser.parse_args()

    if args.dirs is not None:
        if args.remote or args.files or args.family or args.all_families:
            raise SystemExit("--dirs cannot be combined with --remote, --family, --all-families, or .metal files")
        name_a = str(args.dirs[0])
        name_b = str(args.dirs[1])
        items_a = _collect_dir(Path(args.dirs[0]), args.glob)
        items_b = _collect_dir(Path(args.dirs[1]), args.glob)
        labels = sorted(set(items_a) | set(items_b))
        if not labels:
            raise SystemExit(
                f"No archives matching {args.glob!r} in {name_a!r} or {name_b!r}"
            )
        for label in labels:
            if label not in items_a:
                items_a[label] = f"missing in {name_a}"
            if label not in items_b:
                items_b[label] = f"missing in {name_b}"
    else:
        if not args.remote:
            raise SystemExit("Pass --remote HOST (or --dirs DIR_A DIR_B)")
        jobs = _collect_jobs(args)
        if not jobs:
            raise SystemExit("No probes selected; pass --family, --all-families, or .metal files")
        name_a = f"local ({_local_device()})"
        items_a = _compile_local(jobs)
        device_b, items_b = _compile_remote(jobs, args.remote, args.remote_dir)
        name_b = f"{args.remote} ({device_b})"
        labels = []
        for job in jobs:
            if job.label not in labels:
                labels.append(job.label)

    isa = get_isa(args.decode_as) if args.decode_as else None
    totals_a = _Totals()
    totals_b = _Totals()
    metadata_diffs: Counter = Counter()
    metadata_examples: Dict[str, str] = {}
    identical = 0
    pairs = 0
    rows_shown = 0

    print(f"; A = {name_a}")
    print(f"; B = {name_b}")
    header = (
        f"{'probe':<44s} {'arch_a':<14s} {'arch_b':<14s} {'bytes_a':>7s} {'bytes_b':>7s} "
        f"{'same':>5s} {'cov_a':>6s} {'cov_b':>6s} {'bad_br':>6s} {'md':>3s}"
    )
    print(header)
    print("-" * len(header))
    for label in labels:
        analyzed_a = _analyze(items_a[label], isa)
        analyzed_b = _analyze(items_b[label], isa)
        for suffix, side_a, side_b in _pair_sides(analyzed_a, analyzed_b):
            pairs += 1
            totals_a.add(side_a)
            totals_b.add(side_b)
            bytes_a = _main_bytes(side_a)
            bytes_b = _main_bytes(side_b)
            ok = side_a.result is not None and side_b.result is not None
            same = ok and bytes_a == bytes_b
            if same:
                identical += 1
            md_keys: List[str] = []
            if ok:
                md_keys = _diff_metadata(side_a, side_b)
                for key in md_keys:
                    metadata_diffs[key] += 1
                    if key not in metadata_examples:
                        metadata_examples[key] = (
                            f"{label}{suffix}: {str(side_a.flat_metadata.get(key))[:40]} -> "
                            f"{str(side_b.flat_metadata.get(key))[:40]}"
                        )
            bad = 0
            arch_a = "-"
            arch_b = "-"
            if side_a.result is not None and side_a.binary is not None:
                bad += len(side_a.result.invalid_branch_targets)
                arch_a = side_a.binary.arch
            if side_b.result is not None and side_b.binary is not None:
                bad += len(side_b.result.invalid_branch_targets)
                arch_b = side_b.binary.arch
            bad_rg = len(side_a.reg_violations) + len(side_b.reg_violations)
            clean = (
                same
                and bad == 0
                and bad_rg == 0
                and side_a.preamble_unknown == 0
                and side_b.preamble_unknown == 0
            )
            if side_a.result is not None and side_a.result.unknown_bytes > 0:
                clean = False
            if side_b.result is not None and side_b.result.unknown_bytes > 0:
                clean = False
            if args.quiet and clean:
                continue
            rows_shown += 1
            print(
                f"{_fit(label + suffix, 44):<44s} {arch_a:<14s} {arch_b:<14s} {len(bytes_a):>7d} "
                f"{len(bytes_b):>7d} {str(same):>5s} {_cov(side_a):>6s} {_cov(side_b):>6s} "
                f"{bad:>6d} {len(md_keys):>3d}"
            )
            for tag, side in (("A", side_a), ("B", side_b)):
                if side.error:
                    print(f"    {tag} error: {side.error.splitlines()[0][:160]}")
                if side.preamble_unknown > 0:
                    print(f"    {tag} preamble_unknown: {side.preamble_unknown} bytes")
                if side.reg_violations:
                    first = side.reg_violations[0].format()
                    print(f"    {tag} bad_reg ({len(side.reg_violations)}): {first}")
            if args.show_diff and ok and not same:
                diff_lines = list(
                    difflib.unified_diff(_listing(side_a), _listing(side_b), "A", "B", n=1, lineterm="")
                )
                limit = len(diff_lines)
                if args.max_diff_lines > 0:
                    limit = min(limit, args.max_diff_lines)
                for line in diff_lines[:limit]:
                    print(f"    {line}")
                if limit < len(diff_lines):
                    print(f"    ... ({len(diff_lines) - limit} more diff lines)")
    if args.quiet and rows_shown == 0:
        print("(all pairs identical and fully decoded)")
    print("-" * len(header))

    print(f"identical _agc.main: {identical}/{pairs}")
    for tag, totals in (("A", totals_a), ("B", totals_b)):
        arch_text = ", ".join(f"{arch}x{n}" for arch, n in sorted(totals.arches.items()))
        print(
            f"{tag}: arch=[{arch_text}] bytes={totals.bytes} unknown={totals.unknown} "
            f"coverage={totals.coverage():.2f}% preamble_unknown={totals.preamble_unknown} "
            f"bad_br={totals.bad_branches} bad_reg={totals.bad_regs} failures={totals.failures}"
        )
    only_a = sorted(set(totals_a.mnemonics) - set(totals_b.mnemonics))
    only_b = sorted(set(totals_b.mnemonics) - set(totals_a.mnemonics))
    print(f"opcodes used: A={len(totals_a.mnemonics)} B={len(totals_b.mnemonics)} only_A={only_a} only_B={only_b}")
    if metadata_diffs:
        print("differing verified metadata/preamble fields (pairs):")
        for key, count in metadata_diffs.most_common():
            print(f"  {count:4d}  {key}  example: {metadata_examples[key]}")
    else:
        print("differing verified metadata/preamble fields: none")
    if args.top > 0:
        for tag, totals in (("A", totals_a), ("B", totals_b)):
            if totals.unknown_chunks:
                print(f"top unknown 2-byte chunks on {tag}:")
                for chunk, count in totals.unknown_chunks.most_common(args.top):
                    print(f"  {chunk}  {count}")

    failed = totals_a.failures + totals_b.failures
    unknown = totals_a.unknown + totals_b.unknown + totals_a.preamble_unknown + totals_b.preamble_unknown
    bad_br = totals_a.bad_branches + totals_b.bad_branches
    bad_rg = totals_a.bad_regs + totals_b.bad_regs
    if failed or unknown or bad_br or bad_rg:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
