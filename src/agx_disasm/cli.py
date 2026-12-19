"""Command-line interface for agx-disasm."""

import argparse
import contextlib
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

from agx_disasm import __version__
from agx_disasm.cfg import CFG, build_cfg, format_cfg
from agx_disasm.dataflow import (
    DataflowResult,
    analyze_dataflow,
    format_cfg_dot,
    format_dataflow,
    to_json_dict,
)
from agx_disasm.decoder import DecodeResult, decode, format_disassembly
from agx_disasm.diff import (
    DiffGranularity,
    compare_kernels,
    diff_to_dict,
    format_kernel_diff,
)
from agx_disasm.macho import KernelBinary, extract_kernel, extract_kernels, list_kernels
from agx_disasm.metadata import (
    PipelineMetadata,
    PreambleSummary,
    decode_preamble,
    extract_metadata,
    format_metadata,
    format_preamble,
    uniform_binding_labels,
)
from agx_disasm.scoreboard import (
    LoopStallSummary,
    ScoreboardResult,
    analyze_scoreboard,
    format_scoreboard,
)
from agx_disasm.stats import (
    KernelStats,
    analyze_kernel_stats,
    corpus_stats_to_dict,
    count_instructions,
    format_kernel_stats,
    format_stats_csv,
    format_stats_table,
    kernel_stats_to_dict,
)
from agx_disasm.svg import format_cfg_svg

_SUPPORTED_MSL_VERSIONS: Tuple[str, ...] = ("3.1", "3.2", "4.0")
_STATS_GROUPS: Tuple[str, ...] = ("all", "kind", "mnemonic", "subop")


def find_archive_compiler(explicit: Optional[str] = None) -> Path:
    """Locate the native ``build/archive`` Metal compiler wrapper.

    Search order:
      1. ``explicit`` path if provided (the CLI ``--compiler`` option).
      2. ``AGX_ARCHIVE_BIN`` environment variable if set.
      3. ``<repo_root>/build/archive`` relative to this package.
      4. ``./build/archive`` relative to the current working directory.

    Args:
        explicit: Optional explicit filesystem path to the compiler binary.

    Returns:
        Path to an executable ``archive`` binary.

    Raises:
        ValueError: If no executable compiler binary is found.
    """
    if explicit is not None:
        candidate = Path(explicit)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
        raise ValueError(
            f"Archive compiler {str(candidate)!r} does not exist or is not executable"
        )

    env_path = os.environ.get("AGX_ARCHIVE_BIN")
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
        raise ValueError(
            f"AGX_ARCHIVE_BIN={env_path!r} does not exist or is not executable"
        )

    repo_candidate = Path(__file__).resolve().parent.parent.parent / "build" / "archive"
    cwd_candidate = Path.cwd() / "build" / "archive"
    for candidate in (repo_candidate, cwd_candidate):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    raise ValueError(
        "Cannot compile '.metal' input: native archive compiler 'build/archive' not found. "
        "Run ./scripts/build_tools.sh in a repository checkout, then pass --compiler PATH "
        "or set AGX_ARCHIVE_BIN."
    )


def compile_metal_archive(
    metal_path: Union[Path, str],
    out_path: Union[Path, str],
    entries: Optional[Sequence[str]] = None,
    msl: str = "4.0",
    compiler: Optional[Union[Path, str]] = None,
) -> Path:
    """Compile a ``.metal`` source file into an ``MTLBinaryArchive`` using ``build/archive``.

    Args:
        metal_path: Path to the ``.metal`` source file.
        out_path: Destination path for the compiled ``.archive`` file.
        entries: Optional sequence of kernel entry point names. When omitted or empty,
            compiles every kernel entry point in the file (``--all-entries``).
        msl: Metal Shading Language version (``"3.1"``, ``"3.2"``, or ``"4.0"``).
        compiler: Optional explicit path to the ``archive`` binary.

    Returns:
        Path to the compiled archive file (``Path(out_path)``).

    Raises:
        ValueError: If the source file is missing, ``msl`` is unsupported, the compiler
            binary cannot be found, or compilation fails.
    """
    src = Path(metal_path)
    if not src.is_file():
        raise ValueError(f"Metal source file not found: {str(src)!r}")
    if msl not in _SUPPORTED_MSL_VERSIONS:
        supported = ", ".join(_SUPPORTED_MSL_VERSIONS)
        raise ValueError(f"Unsupported MSL version {msl!r} (expected one of: {supported})")

    compiler_path = find_archive_compiler(str(compiler) if compiler is not None else None)
    dest = Path(out_path)

    cmd: List[str] = [str(compiler_path)]
    if entries:
        for entry_name in entries:
            cmd.extend(["--entry", entry_name])
    else:
        cmd.append("--all-entries")
    cmd.extend(["--msl", msl, "--out", str(dest), str(src)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip()
        if not detail:
            detail = proc.stdout.strip()
        if not detail:
            detail = "no compiler output"
        raise ValueError(
            f"Failed to compile {str(src)!r} with {str(compiler_path)!r} "
            f"(returncode={proc.returncode}): {detail}"
        )
    return dest


@contextlib.contextmanager
def _resolve_input_archive(
    input_path: str,
    entries: Optional[Sequence[str]] = None,
    msl: str = "4.0",
    compiler: Optional[str] = None,
) -> Iterator[Tuple[str, bool]]:
    """Yield ``(archive_path, was_compiled_from_metal)`` for an archive or ``.metal`` input."""
    is_metal = Path(input_path).suffix.lower() == ".metal"
    if not is_metal:
        if entries:
            raise ValueError(
                "--entry is only supported for .metal source inputs; "
                "use --kernel to select a kernel from an archive"
            )
        yield (input_path, False)
        return

    with tempfile.TemporaryDirectory(prefix="agx_disasm_") as tmp_dir:
        out_archive = Path(tmp_dir) / f"{Path(input_path).stem}.archive"
        compile_metal_archive(
            input_path, out_archive, entries=entries, msl=msl, compiler=compiler
        )
        yield (str(out_archive), True)


def _load_binaries(args: argparse.Namespace) -> Tuple[bool, Tuple[KernelBinary, ...]]:
    entries: Optional[List[str]] = getattr(args, "entry", None)
    msl: str = getattr(args, "msl", "4.0")
    compiler: Optional[str] = getattr(args, "compiler", None)
    with _resolve_input_archive(args.archive, entries=entries, msl=msl, compiler=compiler) as (
        archive_path,
        was_compiled,
    ):
        if args.all_kernels:
            is_multi = True
            loaded = extract_kernels(archive_path, arch=args.arch)
        elif args.kernel is not None:
            is_multi = False
            loaded = (extract_kernel(archive_path, arch=args.arch, kernel=args.kernel),)
        else:
            is_multi = False
            loaded = (extract_kernel(archive_path, arch=args.arch),)

    if was_compiled:
        rewritten: List[KernelBinary] = []
        for binary in loaded:
            rewritten.append(replace(binary, source_path=args.archive))
        return (is_multi, tuple(rewritten))
    return (is_multi, loaded)


def _format_uniform_ranges(indices: Sequence[int]) -> str:
    if not indices:
        return "none"
    ranges: List[str] = []
    start = indices[0]
    end = indices[0]
    for idx in indices[1:]:
        if idx == end + 1:
            end = idx
        else:
            if start == end:
                ranges.append(f"u{start}")
            else:
                ranges.append(f"u{start}..u{end}")
            start = idx
            end = idx
    if start == end:
        ranges.append(f"u{start}")
    else:
        ranges.append(f"u{start}..u{end}")
    return ", ".join(ranges)


def _format_ranked_counts(counts: Dict[str, int]) -> str:
    if not counts:
        return "none"
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    parts: List[str] = []
    for name, cnt in ranked:
        parts.append(f"{name}={cnt}")
    return ", ".join(parts)


def format_kernel_summary(
    binary: KernelBinary,
    result: DecodeResult,
    cfg: CFG,
    df: DataflowResult,
    metadata: PipelineMetadata,
    scoreboard: ScoreboardResult,
    preamble: Optional[PreambleSummary] = None,
) -> str:
    """Format a compact kernel summary without printing individual instructions.

    Combines pipeline metadata, instruction kind/mnemonic/subop counts,
    register-pressure/dataflow totals, scoreboard/stall totals, and per-loop summaries.

    Args:
        binary: Extracted kernel binary metadata.
        result: Decoded instruction stream result.
        cfg: Control-flow graph for ``result``.
        df: Dataflow analysis for ``cfg``.
        metadata: Extracted pipeline metadata.
        scoreboard: Scoreboard/stall analysis for ``cfg``.
        preamble: Optional decoded constant-program preamble summary.

    Returns:
        Multi-line compact summary report.
    """
    label = binary.name if binary.name else f"kernel_{binary.kernel_index}"
    kernel_scope = count_instructions(result.instructions, label="kernel")
    kind_counts = kernel_scope.kind_counts()
    kind_parts: List[str] = []
    for key in kind_counts:
        kind_parts.append(f"{key}={kind_counts[key]}")
    kinds_str = ", ".join(kind_parts) if kind_parts else "none"
    mnemonics_str = _format_ranked_counts(kernel_scope.mnemonic_counts())
    subops_str = _format_ranked_counts(kernel_scope.subop_counts())

    block_word = "block" if len(cfg.blocks) == 1 else "blocks"
    loop_word = "loop" if len(cfg.loops) == 1 else "loops"
    unk_spans_suffix = (
        f", unknown_spans={result.unknown_span_count}"
        if result.unknown_span_count > 0
        else ""
    )
    lines: List[str] = [
        f"KERNEL: {label} ({binary.arch})",
        f"  source: {binary.source_path}",
        (
            f"  code: {result.decoded_instruction_count} insts, {result.total_bytes}B "
            f"(coverage={result.coverage_pct:.1f}%, unknown={result.unknown_bytes}B"
            f"{unk_spans_suffix}, bad_branches={len(result.invalid_branch_targets)})"
        ),
        f"  cfg: {len(cfg.blocks)} {block_word}, {len(cfg.loops)} {loop_word}",
        f"  kinds: {kinds_str}",
        f"  mnemonics: {mnemonics_str}",
        f"  subops: {subops_str}",
    ]
    if preamble is not None:
        lines.append(
            f"  preamble: active={preamble.active_bytes}B / {preamble.total_bytes}B "
            f"(unknown={preamble.decode_result.unknown_bytes}B)"
        )

    if metadata.present_sections:
        meta_parts: List[str] = []
        if metadata.gpr_count is not None:
            meta_parts.append(f"gprs={metadata.gpr_count}")
        if metadata.uniform_reg_count is not None:
            meta_parts.append(f"uniforms={metadata.uniform_reg_count}")
        if metadata.threadgroup_memory_bytes is not None:
            tg_str = f"{metadata.threadgroup_memory_bytes}B"
            if metadata.uses_dynamic_threadgroup_memory:
                tg_str = f"{tg_str} (dynamic)"
            meta_parts.append(f"tg_mem={tg_str}")
        if metadata.spill_bytes is not None:
            meta_parts.append(f"spill={metadata.spill_bytes}B")
        if metadata.has_barrier is not None:
            meta_parts.append(f"barrier={'yes' if metadata.has_barrier else 'no'}")
        if metadata.max_total_threads_per_threadgroup is not None:
            meta_parts.append(f"max_threads={metadata.max_total_threads_per_threadgroup}")

        lines.append("")
        lines.append("METADATA:")
        if meta_parts:
            lines.append("  " + "  ".join(meta_parts))
        if metadata.bindings:
            lines.append("  bindings:")
            for binding in metadata.bindings:
                b_name = binding.name if binding.name else "<unnamed>"
                addr = binding.address_space if binding.address_space else "unknown"
                reg_suffix = f" @ {binding.uniform_reg}" if binding.uniform_reg else ""
                lines.append(f"    [{binding.index}] {b_name} ({addr}){reg_suffix}")

    max_gpr_str = f"r{df.max_gpr_index}" if df.max_gpr_index is not None else "none"
    sr_str = ", ".join(df.sr_names_read) if df.sr_names_read else "none"
    lines.extend(
        [
            "",
            "DATAFLOW:",
            (
                f"  peak_regs={df.peak_regs} (peak_half={df.peak_half_regs})  "
                f"max_gpr={max_gpr_str}  def_use_edges={len(df.def_use_edges)}"
            ),
            f"  uniforms_read={_format_uniform_ranges(df.uniform_regs_read)}",
            f"  special_regs={sr_str}",
            "",
            "SCOREBOARD / STALLS:",
            (
                f"  async_producers={scoreboard.total_async_producers}  "
                f"wait_points={scoreboard.total_wait_points}  "
                f"barriers={scoreboard.total_barriers}  "
                f"max_in_flight={scoreboard.max_in_flight}  "
                f"high_stalls={scoreboard.high_stall_count}"
            ),
        ]
    )
    if scoreboard.barriers:
        bar_parts: List[str] = []
        for bar in scoreboard.barriers:
            flags_s = ",".join(bar.mem_flags) if bar.mem_flags else bar.scope
            bar_parts.append(f"0x{bar.offset:04x}({flags_s}, pending={bar.pending_async_count})")
        lines.append(f"  barrier_drains: {', '.join(bar_parts)}")

    if df.loop_summaries:
        stall_by_header: Dict[int, LoopStallSummary] = {}
        for ls in scoreboard.loop_summaries:
            stall_by_header[ls.header] = ls

        lines.append("")
        lines.append(f"LOOPS ({len(df.loop_summaries)}):")
        for summary in df.loop_summaries:
            back_str = ", ".join(f"BB_0x{b:04x}" for b in summary.back_edges)
            l_kind_parts: List[str] = []
            for key in summary.kind_counts:
                l_kind_parts.append(f"{key}={summary.kind_counts[key]}")
            lines.append(
                f"  LOOP BB_0x{summary.header:04x} "
                f"(blocks={len(summary.blocks)}, back_edges=[{back_str}]):"
            )
            lines.append(
                f"    insts={summary.instruction_count}  bytes={summary.total_bytes}  "
                f"peak_regs={summary.peak_regs} (half={summary.peak_half_regs})  "
                f"live_in_half={summary.live_in_half_regs}"
            )
            lines.append(f"    kinds: {', '.join(l_kind_parts)}")
            lines.append(f"    mnemonics: {_format_ranked_counts(summary.mnemonic_counts)}")
            lines.append(f"    subops: {_format_ranked_counts(summary.subop_counts)}")
            if summary.header in stall_by_header:
                ls = stall_by_header[summary.header]
                min_s = str(ls.min_distance) if ls.min_distance is not None else "none"
                avg_s = f"{ls.avg_distance:.1f}" if ls.avg_distance is not None else "none"
                lines.append(
                    f"    stalls: async={ls.async_producers}  waits={ls.wait_points}  "
                    f"barriers={ls.barrier_count}  max_in_flight={ls.max_in_flight}  "
                    f"min_dist={min_s}  avg_dist={avg_s}  high_stalls={ls.high_stall_count}  "
                    f"loop_carried={ls.loop_carried_deps}"
                )

    return "\n".join(lines)


def _format_kernel_info(binary: KernelBinary) -> str:
    lines: List[str] = [
        f"source: {binary.source_path}",
        f"index: {binary.kernel_index}",
    ]
    if binary.name:
        lines.append(f"name: {binary.name}")
    lines.extend(
        [
            f"arch: {binary.arch}",
            f"text_bytes: {len(binary.text)}",
            f"main_offset: 0x{binary.main_offset:04x} ({binary.main_offset})",
            f"main_bytes: {len(binary.text) - binary.main_offset}",
            f"sha256: {binary.sha256}",
            "symbols:",
        ]
    )
    for name in sorted(binary.symbols):
        lines.append(f"  0x{binary.symbols[name]:04x}  {name}")
    meta = extract_metadata(binary)
    if meta.present_sections:
        lines.append(format_metadata(meta))
    pre = decode_preamble(binary)
    if pre is not None:
        lines.append(
            f"preamble: active={pre.active_bytes}B total={pre.total_bytes}B "
            f"padding={pre.padding_bytes}B unknown={pre.decode_result.unknown_bytes}B"
        )
    return "\n".join(lines)


def _cmd_list(args: argparse.Namespace) -> int:
    with _resolve_input_archive(
        args.archive, entries=args.entry, msl=args.msl, compiler=args.compiler
    ) as (
        archive_path,
        _was_compiled,
    ):
        entries = list_kernels(archive_path, arch=args.arch)
    if args.json:
        payload: List[Dict[str, object]] = []
        for entry in entries:
            payload.append(
                {
                    "index": entry.index,
                    "name": entry.name,
                    "arch": entry.arch,
                    "text_bytes": entry.text_bytes,
                    "main_offset": entry.main_offset,
                    "symbols": entry.symbols,
                    "sha256": entry.sha256,
                }
            )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    for entry in entries:
        print(
            f"[{entry.index}] {entry.name}  arch={entry.arch}  "
            f"text_bytes={entry.text_bytes}  main=0x{entry.main_offset:04x}  "
            f"sha256={entry.sha256[:12]}"
        )
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    is_multi, binaries = _load_binaries(args)
    for idx, binary in enumerate(binaries):
        if is_multi:
            label = binary.name if binary.name else f"kernel_{binary.kernel_index}"
            if idx > 0:
                print()
            print(f"=== kernel [{binary.kernel_index}] {label} ===")
        print(_format_kernel_info(binary))
    return 0


def _kernel_to_json(binary: KernelBinary) -> Dict[str, object]:
    result = decode(binary)
    cfg = build_cfg(result)
    df = analyze_dataflow(cfg)
    sb = analyze_scoreboard(cfg, df)
    meta = extract_metadata(binary)
    pre = decode_preamble(binary)
    return to_json_dict(
        binary,
        result,
        cfg,
        df,
        metadata=meta,
        preamble=pre,
        scoreboard=sb,
    )


def _emit_output(text: str, out_path: Optional[str]) -> None:
    if out_path is None:
        print(text, end="" if text.endswith("\n") else "\n")
        return
    dest = Path(out_path)
    try:
        if dest.parent and str(dest.parent) != ".":
            dest.parent.mkdir(parents=True, exist_ok=True)
        payload = text if text.endswith("\n") else f"{text}\n"
        dest.write_text(payload, encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Failed to write output file {str(dest)!r}: {exc}") from exc


def _cmd_disasm(args: argparse.Namespace) -> int:
    is_multi, binaries = _load_binaries(args)
    show_hex = not args.no_hex
    out_path: Optional[str] = getattr(args, "out", None)

    if args.svg and out_path is not None and is_multi and len(binaries) > 1:
        raise ValueError(
            "--out with --svg requires a single kernel; select one with --kernel NAME"
        )

    if args.json:
        if is_multi:
            kernel_dicts: List[Dict[str, object]] = []
            for binary in binaries:
                kernel_dicts.append(_kernel_to_json(binary))
            payload = json.dumps(
                {"source_path": args.archive, "kernels": kernel_dicts},
                indent=2,
                sort_keys=True,
            )
        else:
            payload = json.dumps(
                _kernel_to_json(binaries[0]),
                indent=2,
                sort_keys=True,
            )
        _emit_output(payload, out_path)
        return 0

    chunks: List[str] = []
    for idx, binary in enumerate(binaries):
        result = decode(binary)
        meta = extract_metadata(binary)
        u_labels = uniform_binding_labels(meta)
        label = binary.name if binary.name else f"kernel_{binary.kernel_index}"
        if is_multi:
            if idx > 0:
                chunks.append("")
            if args.dot:
                chunks.append(f"// === kernel [{binary.kernel_index}] {label} ===")
            elif args.svg:
                chunks.append(f"<!-- === kernel [{binary.kernel_index}] {label} === -->")
            elif args.summary:
                chunks.append(f"=== kernel [{binary.kernel_index}] {label} ===")
            else:
                chunks.append(f"; === kernel [{binary.kernel_index}] {label} ===")

        if args.dot:
            cfg = build_cfg(result)
            df = analyze_dataflow(cfg) if (args.dataflow or args.stalls) else None
            sb = analyze_scoreboard(cfg, df) if args.stalls else None
            chunks.append(
                format_cfg_dot(
                    cfg,
                    df=df if args.dataflow else None,
                    sb=sb,
                    uniform_labels=u_labels,
                )
            )
        elif args.svg:
            cfg = build_cfg(result)
            df = analyze_dataflow(cfg) if (args.dataflow or args.stalls) else None
            sb = analyze_scoreboard(cfg, df) if args.stalls else None
            title = f"{label} ({binary.arch}) - {binary.source_path}"
            chunks.append(
                format_cfg_svg(
                    cfg,
                    df=df if args.dataflow else None,
                    sb=sb,
                    title=title,
                    uniform_labels=u_labels,
                )
            )
        elif args.summary:
            cfg = build_cfg(result)
            df = analyze_dataflow(cfg)
            sb = analyze_scoreboard(cfg, df)
            pre = decode_preamble(binary)
            chunks.append(format_kernel_summary(binary, result, cfg, df, meta, sb, preamble=pre))
        elif args.cfg or args.loops or args.dataflow or args.stalls or args.counts:
            if args.preamble:
                pre = decode_preamble(binary)
                if pre is not None:
                    chunks.append(format_preamble(pre, show_hex=show_hex))
                    chunks.append("")
            cfg = build_cfg(result)
            src_hdr = (
                f"; source={binary.source_path} arch={binary.arch} "
                f"insts={result.decoded_instruction_count} coverage={result.coverage_pct:.1f}%"
            )
            if result.unknown_span_count > 0:
                src_hdr = f"{src_hdr} unknown_spans={result.unknown_span_count}"
            chunks.append(src_hdr)
            if args.cfg or args.loops:
                chunks.append(
                    format_cfg(
                        cfg,
                        show_hex=show_hex,
                        loops_only=args.loops and not args.cfg,
                        uniform_labels=u_labels,
                    )
                )
            df = analyze_dataflow(cfg) if (args.dataflow or args.stalls) else None
            if args.dataflow and df is not None:
                if args.cfg or args.loops:
                    chunks.append("")
                chunks.append(format_dataflow(cfg, df))
            if args.stalls:
                if args.cfg or args.loops or args.dataflow:
                    chunks.append("")
                sb = analyze_scoreboard(cfg, df)
                chunks.append(format_scoreboard(cfg, sb))
            if args.counts:
                if args.cfg or args.loops or args.dataflow or args.stalls:
                    chunks.append("")
                kstats = analyze_kernel_stats(binary, result=result, cfg=cfg)
                chunks.append(format_kernel_stats(kstats))
        else:
            if args.preamble:
                pre = decode_preamble(binary)
                if pre is not None:
                    chunks.append(format_preamble(pre, show_hex=show_hex))
                    chunks.append("")
            chunks.append(format_disassembly(result, show_hex=show_hex, uniform_labels=u_labels))

    _emit_output("\n".join(chunks), out_path)
    return 0


def _load_single_binary(
    input_path: str,
    arch: Optional[str],
    kernel: Optional[str],
    entry: Optional[str],
    msl: str,
    compiler: Optional[str] = None,
) -> KernelBinary:
    entries: Optional[List[str]] = [entry] if entry is not None else None
    with _resolve_input_archive(input_path, entries=entries, msl=msl, compiler=compiler) as (
        archive_path,
        was_compiled,
    ):
        if kernel is not None:
            loaded = extract_kernel(archive_path, arch=arch, kernel=kernel)
        else:
            loaded = extract_kernel(archive_path, arch=arch)
    if was_compiled:
        return replace(loaded, source_path=input_path)
    return loaded


def _expand_stats_inputs(raw_inputs: Sequence[str], glob_pattern: str) -> Tuple[bool, List[str]]:
    expanded: List[str] = []
    saw_dir = False
    for item in raw_inputs:
        path = Path(item)
        if path.is_dir():
            saw_dir = True
            matches = sorted(path.glob(glob_pattern))
            files: List[str] = []
            for match in matches:
                if match.is_file():
                    files.append(str(match))
            if not files:
                raise ValueError(
                    f"No files matching {glob_pattern!r} in directory {str(path)!r}"
                )
            expanded.extend(files)
        else:
            expanded.append(item)
    return (saw_dir or len(expanded) > 1, expanded)


def _load_binaries_from_path(
    input_path: str,
    arch: Optional[str],
    kernel: Optional[str],
    all_kernels: bool,
    entries: Optional[Sequence[str]],
    msl: str,
    compiler: Optional[str] = None,
) -> Tuple[bool, Tuple[KernelBinary, ...]]:
    with _resolve_input_archive(input_path, entries=entries, msl=msl, compiler=compiler) as (
        archive_path,
        was_compiled,
    ):
        if all_kernels:
            is_multi = True
            loaded = extract_kernels(archive_path, arch=arch)
        elif kernel is not None:
            is_multi = False
            loaded = (extract_kernel(archive_path, arch=arch, kernel=kernel),)
        else:
            is_multi = False
            loaded = (extract_kernel(archive_path, arch=arch),)

    if was_compiled:
        rewritten: List[KernelBinary] = []
        for binary in loaded:
            rewritten.append(replace(binary, source_path=input_path))
        return (is_multi, tuple(rewritten))
    return (is_multi, loaded)


def _cmd_stats(args: argparse.Namespace) -> int:
    if args.top is not None and args.top <= 0:
        raise ValueError(f"--top must be a positive integer, got {args.top}")

    multi_input, input_paths = _expand_stats_inputs(args.inputs, args.glob)
    entries: Optional[List[str]] = getattr(args, "entry", None)
    msl: str = getattr(args, "msl", "4.0")
    compiler: Optional[str] = getattr(args, "compiler", None)

    all_binaries: List[KernelBinary] = []
    all_stats: List[KernelStats] = []
    is_multi = multi_input or args.all_kernels
    for path_str in input_paths:
        _src_multi, binaries = _load_binaries_from_path(
            path_str,
            arch=args.arch,
            kernel=args.kernel,
            all_kernels=args.all_kernels,
            entries=entries,
            msl=msl,
            compiler=compiler,
        )
        for binary in binaries:
            all_binaries.append(binary)
            all_stats.append(analyze_kernel_stats(binary))

    if args.csv:
        print(format_stats_csv(all_stats))
        return 0

    if args.json:
        if is_multi:
            payload = corpus_stats_to_dict(all_stats)
            if len(input_paths) == 1:
                payload["source_path"] = input_paths[0]
            else:
                payload["sources"] = input_paths
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(json.dumps(kernel_stats_to_dict(all_stats[0]), indent=2, sort_keys=True))
        return 0

    if args.table:
        print(
            format_stats_table(
                all_stats,
                group=args.group,
                top=args.top,
                include_aggregate=not args.no_aggregate,
            )
        )
        return 0

    for idx, kstats in enumerate(all_stats):
        if is_multi:
            if idx > 0:
                print()
            print(f"=== kernel [{all_binaries[idx].kernel_index}] {kstats.label} ===")
        print(
            format_kernel_stats(
                kstats,
                group=args.group,
                loops_only=args.loops_only,
                top=args.top,
            )
        )
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    arch_a = args.arch_a if args.arch_a is not None else args.arch
    arch_b = args.arch_b if args.arch_b is not None else args.arch
    bin_a = _load_single_binary(
        args.input_a,
        arch=arch_a,
        kernel=args.kernel_a,
        entry=args.entry_a,
        msl=args.msl,
        compiler=args.compiler,
    )
    bin_b = _load_single_binary(
        args.input_b,
        arch=arch_b,
        kernel=args.kernel_b,
        entry=args.entry_b,
        msl=args.msl,
        compiler=args.compiler,
    )
    granularity: DiffGranularity = "kind"
    if args.by_mnemonic:
        granularity = "mnemonic"
    elif args.by_subop:
        granularity = "subop"
    diff = compare_kernels(bin_a, bin_b, granularity=granularity)
    if args.json:
        print(json.dumps(diff_to_dict(diff), indent=2, sort_keys=True))
    else:
        print(format_kernel_diff(diff))
    return 0


def _add_kernel_selection_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--kernel",
        default=None,
        help="Kernel name or 0-based index for multi-kernel archives.",
    )
    group.add_argument(
        "--all-kernels",
        action="store_true",
        help="Process every kernel in a multi-kernel archive.",
    )


def _add_metal_compile_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--entry",
        action="append",
        default=None,
        help=(
            "Kernel entry point name(s) to compile when input is a .metal file "
            "(repeatable; defaults to all entries in the file)."
        ),
    )
    parser.add_argument(
        "--msl",
        default="4.0",
        choices=_SUPPORTED_MSL_VERSIONS,
        help="MSL language version when compiling a .metal file (default: 4.0).",
    )
    _add_compiler_arg(parser)


def _add_compiler_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--compiler",
        metavar="PATH",
        default=None,
        help=(
            "Native archive compiler used for .metal inputs (built by "
            "./scripts/build_tools.sh; default: $AGX_ARCHIVE_BIN, then build/archive)."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``agx-disasm``."""
    parser = argparse.ArgumentParser(
        prog="agx-disasm",
        description="Empirically verified Apple GPU (AGX3) compute/MPP disassembler.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser(
        "list",
        help="List kernels inside an archive, .metallib, or .metal file.",
    )
    list_parser.add_argument(
        "archive",
        metavar="INPUT",
        help="Path to .archive, .metallib, or .metal file.",
    )
    list_parser.add_argument("--arch", default=None, help="Optional applegpu_* slice name.")
    _add_metal_compile_args(list_parser)
    list_parser.add_argument("--json", action="store_true", help="Emit kernel list as JSON.")
    list_parser.set_defaults(func=_cmd_list)

    info_parser = subparsers.add_parser(
        "info",
        help="Show archive slice, symbols, and pipeline metadata.",
    )
    info_parser.add_argument(
        "archive",
        metavar="INPUT",
        help="Path to .archive, .metallib, or .metal file.",
    )
    info_parser.add_argument("--arch", default=None, help="Optional applegpu_* slice name.")
    _add_kernel_selection_args(info_parser)
    _add_metal_compile_args(info_parser)
    info_parser.set_defaults(func=_cmd_info)

    disasm_parser = subparsers.add_parser(
        "disasm",
        help="Disassemble or summarize _agc.main from an archive, .metallib, or .metal file.",
    )
    disasm_parser.add_argument(
        "archive",
        metavar="INPUT",
        help="Path to .archive, .metallib, or .metal file.",
    )
    disasm_parser.add_argument("--arch", default=None, help="Optional applegpu_* slice name.")
    _add_kernel_selection_args(disasm_parser)
    _add_metal_compile_args(disasm_parser)
    disasm_parser.add_argument(
        "--preamble",
        action="store_true",
        help="Decode and print _agc.main.constant_program preamble before _agc.main.",
    )
    disasm_parser.add_argument("--cfg", action="store_true", help="Print basic blocks and CFG.")
    disasm_parser.add_argument("--loops", action="store_true", help="Print detected natural loops.")
    disasm_parser.add_argument(
        "--dataflow",
        action="store_true",
        help="Print dataflow liveness, register pressure, and loop summaries.",
    )
    disasm_parser.add_argument(
        "--stalls",
        action="store_true",
        help="Print scoreboard, wait, barrier drain, and stall analysis.",
    )
    disasm_parser.add_argument(
        "--counts",
        action="store_true",
        help="Print instruction count histograms by kind, mnemonic, and subop.",
    )
    fmt_group = disasm_parser.add_mutually_exclusive_group()
    fmt_group.add_argument(
        "--summary",
        action="store_true",
        help="Print a compact summary (metadata, mix, loops, stalls) without instructions.",
    )
    fmt_group.add_argument("--dot", action="store_true", help="Emit CFG in Graphviz DOT format.")
    fmt_group.add_argument(
        "--svg",
        action="store_true",
        help="Render CFG as standalone SVG (pure Python, no Graphviz required).",
    )
    fmt_group.add_argument(
        "--json",
        action="store_true",
        help="Emit disassembly, CFG, and dataflow as JSON.",
    )
    disasm_parser.add_argument(
        "--out",
        default=None,
        metavar="PATH",
        help="Write output directly to PATH instead of stdout.",
    )
    disasm_parser.add_argument("--no-hex", action="store_true", help="Omit raw hex bytes.")
    disasm_parser.set_defaults(func=_cmd_disasm)

    stats_parser = subparsers.add_parser(
        "stats",
        help=(
            "Count instructions and bytes by kind, mnemonic, and subop "
            "(single kernel, multi-kernel, or corpus directory)."
        ),
    )
    stats_parser.add_argument(
        "inputs",
        nargs="+",
        metavar="INPUT",
        help="Path(s) to .archive, .metallib, .metal files, or directories.",
    )
    stats_parser.add_argument("--arch", default=None, help="Optional applegpu_* slice name.")
    stats_parser.add_argument(
        "--glob",
        default="*.archive",
        help="Glob pattern used when an INPUT is a directory (default: *.archive).",
    )
    _add_kernel_selection_args(stats_parser)
    _add_metal_compile_args(stats_parser)
    stats_parser.add_argument(
        "--group",
        default="all",
        choices=_STATS_GROUPS,
        help="Histogram grouping to display (default: all).",
    )
    stats_parser.add_argument(
        "--loops-only",
        action="store_true",
        help="Show only per-loop instruction count histograms.",
    )
    stats_parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="Limit each histogram table to the top N entries.",
    )
    stats_parser.add_argument(
        "--no-aggregate",
        action="store_true",
        help="With --table, omit the aggregate opcode histogram below the per-kernel table.",
    )
    stats_fmt_group = stats_parser.add_mutually_exclusive_group()
    stats_fmt_group.add_argument(
        "--table",
        action="store_true",
        help="Emit a compact multi-kernel / corpus summary table with aggregate totals.",
    )
    stats_fmt_group.add_argument(
        "--csv",
        action="store_true",
        help="Emit per-kernel instruction counts as CSV.",
    )
    stats_fmt_group.add_argument(
        "--json",
        action="store_true",
        help="Emit instruction stats as JSON.",
    )
    stats_parser.set_defaults(func=_cmd_stats)

    diff_parser = subparsers.add_parser(
        "diff",
        help="Compare static metrics of two compiled kernels or .metal sources side-by-side.",
    )
    diff_parser.add_argument(
        "input_a",
        metavar="INPUT_A",
        help="Baseline .archive, .metallib, or .metal file.",
    )
    diff_parser.add_argument(
        "input_b",
        metavar="INPUT_B",
        help="Candidate .archive, .metallib, or .metal file.",
    )
    diff_parser.add_argument("--arch", default=None, help="Optional applegpu_* slice for both inputs.")
    diff_parser.add_argument("--arch-a", default=None, help="Override applegpu_* slice for INPUT_A.")
    diff_parser.add_argument("--arch-b", default=None, help="Override applegpu_* slice for INPUT_B.")
    diff_parser.add_argument(
        "--kernel-a",
        default=None,
        help="Kernel name or 0-based index to select from INPUT_A.",
    )
    diff_parser.add_argument(
        "--kernel-b",
        default=None,
        help="Kernel name or 0-based index to select from INPUT_B.",
    )
    diff_parser.add_argument(
        "--entry-a",
        default=None,
        help="Kernel entry point to compile when INPUT_A is a .metal file.",
    )
    diff_parser.add_argument(
        "--entry-b",
        default=None,
        help="Kernel entry point to compile when INPUT_B is a .metal file.",
    )
    diff_parser.add_argument(
        "--msl",
        default="4.0",
        choices=_SUPPORTED_MSL_VERSIONS,
        help="MSL language version when compiling .metal inputs (default: 4.0).",
    )
    _add_compiler_arg(diff_parser)
    diff_gran_group = diff_parser.add_mutually_exclusive_group()
    diff_gran_group.add_argument(
        "--by-mnemonic",
        action="store_true",
        help="Include per-mnemonic instruction count deltas (kernel-wide and per-loop).",
    )
    diff_gran_group.add_argument(
        "--by-subop",
        action="store_true",
        help="Include per-subop (mnemonic/subop) instruction count deltas (kernel-wide and per-loop).",
    )
    diff_parser.add_argument("--json", action="store_true", help="Emit comparison as JSON.")
    diff_parser.set_defaults(func=_cmd_diff)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code: ``0`` on success, ``1`` when the input is malformed or a
        file cannot be read or written (reported on stderr without a traceback).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as exc:
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
