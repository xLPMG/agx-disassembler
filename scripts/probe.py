#!/usr/bin/env python3
"""Compile and inspect a single Metal probe."""

import argparse
import importlib
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
for extra in (REPO_ROOT / "src", REPO_ROOT, Path(__file__).resolve().parent):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from agx_disasm.cfg import build_cfg, format_cfg
from agx_disasm.decoder import decode, format_disassembly
from compile_cache import compile_msl


def _hex_dump(data: bytes, base_offset: int) -> str:
    lines = []
    for i in range(0, len(data), 16):
        chunk = data[i : i + 16]
        pairs = " ".join(chunk[j : j + 2].hex() for j in range(0, len(chunk), 2))
        lines.append(f"{base_offset + i:04x}  {pairs}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile and inspect a Metal probe.")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--file", help="Path to a .metal source file.")
    src_group.add_argument("--code", help="Inline MSL source string.")
    src_group.add_argument("--family", help="Python probe module (e.g., probes.smoke).")

    parser.add_argument("--name", default=None, help="Probe name inside --family.")
    parser.add_argument("--entry", default="probe", help="Kernel entry point (default: probe).")
    parser.add_argument("--msl", default="4.0", help="MSL language version (default: 4.0).")
    parser.add_argument("--disasm", action="store_true", help="Print disassembly.")
    parser.add_argument("--cfg", action="store_true", help="Print CFG and loops.")
    args = parser.parse_args()

    entry = args.entry
    probe_name = "probe"
    if args.file:
        path = Path(args.file)
        source = path.read_text(encoding="utf-8")
        probe_name = path.stem
    elif args.code:
        source = args.code
    else:
        mod = importlib.import_module(args.family)
        probes = getattr(mod, "PROBES")
        if args.name is None:
            if len(probes) == 1:
                probe_name = next(iter(probes))
            else:
                raise SystemExit(
                    f"--name is required for {args.family} (available: {', '.join(sorted(probes))})"
                )
        else:
            probe_name = args.name
        if probe_name not in probes:
            raise SystemExit(
                f"Unknown probe {probe_name!r} in {args.family} (available: {', '.join(sorted(probes))})"
            )
        entry, source = probes[probe_name]

    binary = compile_msl(source, entry=entry, msl=args.msl, name=probe_name)
    main_bytes = binary.text[binary.main_offset :]
    print(
        f"probe={probe_name} arch={binary.arch} text_bytes={len(binary.text)} "
        f"main_offset=0x{binary.main_offset:04x} main_bytes={len(main_bytes)} sha256={binary.sha256}"
    )

    if args.cfg:
        result = decode(binary)
        cfg = build_cfg(result)
        print(format_cfg(cfg))
    elif args.disasm:
        result = decode(binary)
        print(format_disassembly(result))
    else:
        print(_hex_dump(main_bytes, binary.main_offset))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
