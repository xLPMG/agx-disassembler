"""Command-line interface for agx-disasm."""

import argparse
import json
import sys
from typing import Dict, List, Optional, Tuple

from agx_disasm.cfg import build_cfg, format_cfg
from agx_disasm.dataflow import (
    analyze_dataflow,
    format_cfg_dot,
    format_dataflow,
    to_json_dict,
)
from agx_disasm.decoder import decode, format_disassembly
from agx_disasm.macho import KernelBinary, extract_kernel, extract_kernels, list_kernels
from agx_disasm.metadata import (
    decode_preamble,
    extract_metadata,
    format_metadata,
    format_preamble,
    uniform_binding_labels,
)
from agx_disasm.scoreboard import analyze_scoreboard, format_scoreboard


def _load_binaries(args: argparse.Namespace) -> Tuple[bool, Tuple[KernelBinary, ...]]:
    if args.all_kernels:
        return (True, extract_kernels(args.archive, arch=args.arch))
    if args.kernel is not None:
        return (False, (extract_kernel(args.archive, arch=args.arch, kernel=args.kernel),))
    return (False, (extract_kernel(args.archive, arch=args.arch),))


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
    entries = list_kernels(args.archive, arch=args.arch)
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


def _cmd_disasm(args: argparse.Namespace) -> int:
    is_multi, binaries = _load_binaries(args)
    show_hex = not args.no_hex

    if args.json:
        if is_multi:
            kernel_dicts: List[Dict[str, object]] = []
            for binary in binaries:
                kernel_dicts.append(_kernel_to_json(binary))
            print(
                json.dumps(
                    {"source_path": args.archive, "kernels": kernel_dicts},
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(
                json.dumps(
                    _kernel_to_json(binaries[0]),
                    indent=2,
                    sort_keys=True,
                )
            )
        return 0

    for idx, binary in enumerate(binaries):
        result = decode(binary)
        meta = extract_metadata(binary)
        u_labels = uniform_binding_labels(meta)
        if is_multi:
            label = binary.name if binary.name else f"kernel_{binary.kernel_index}"
            if idx > 0:
                print()
            if args.dot:
                print(f"// === kernel [{binary.kernel_index}] {label} ===")
            else:
                print(f"; === kernel [{binary.kernel_index}] {label} ===")

        if args.dot:
            cfg = build_cfg(result)
            df = analyze_dataflow(cfg) if (args.dataflow or args.stalls) else None
            sb = analyze_scoreboard(cfg, df) if args.stalls else None
            print(format_cfg_dot(cfg, df=df if args.dataflow else None, sb=sb))
        elif args.cfg or args.loops or args.dataflow or args.stalls:
            if args.preamble:
                pre = decode_preamble(binary)
                if pre is not None:
                    print(format_preamble(pre, show_hex=show_hex))
                    print()
            cfg = build_cfg(result)
            print(
                f"; source={binary.source_path} arch={binary.arch} coverage={result.coverage_pct:.1f}%"
            )
            if args.cfg or args.loops:
                print(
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
                    print()
                print(format_dataflow(cfg, df))
            if args.stalls:
                if args.cfg or args.loops or args.dataflow:
                    print()
                sb = analyze_scoreboard(cfg, df)
                print(format_scoreboard(cfg, sb))
        else:
            if args.preamble:
                pre = decode_preamble(binary)
                if pre is not None:
                    print(format_preamble(pre, show_hex=show_hex))
                    print()
            print(format_disassembly(result, show_hex=show_hex, uniform_labels=u_labels))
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


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``agx-disasm``."""
    parser = argparse.ArgumentParser(
        prog="agx-disasm",
        description="Empirically verified Apple GPU (AGX3) compute/MPP disassembler.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List kernels inside an archive or .metallib.")
    list_parser.add_argument("archive", help="Path to .archive or .metallib file.")
    list_parser.add_argument("--arch", default=None, help="Optional applegpu_* slice name.")
    list_parser.add_argument("--json", action="store_true", help="Emit kernel list as JSON.")
    list_parser.set_defaults(func=_cmd_list)

    info_parser = subparsers.add_parser("info", help="Show archive slice, symbols, and sizes.")
    info_parser.add_argument("archive", help="Path to .archive or .metallib file.")
    info_parser.add_argument("--arch", default=None, help="Optional applegpu_* slice name.")
    _add_kernel_selection_args(info_parser)
    info_parser.set_defaults(func=_cmd_info)

    disasm_parser = subparsers.add_parser("disasm", help="Disassemble _agc.main from an archive.")
    disasm_parser.add_argument("archive", help="Path to .archive or .metallib file.")
    disasm_parser.add_argument("--arch", default=None, help="Optional applegpu_* slice name.")
    _add_kernel_selection_args(disasm_parser)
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
    fmt_group = disasm_parser.add_mutually_exclusive_group()
    fmt_group.add_argument("--dot", action="store_true", help="Emit CFG in Graphviz DOT format.")
    fmt_group.add_argument(
        "--json",
        action="store_true",
        help="Emit disassembly, CFG, and dataflow as JSON.",
    )
    disasm_parser.add_argument("--no-hex", action="store_true", help="Omit raw hex bytes.")
    disasm_parser.set_defaults(func=_cmd_disasm)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
