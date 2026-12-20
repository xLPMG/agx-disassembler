#!/usr/bin/env python3
"""Aligned byte and bit diff across parameterizable Metal probes."""

import argparse
from difflib import SequenceMatcher
import importlib
from pathlib import Path
import sys
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
for extra in (REPO_ROOT / "src", REPO_ROOT, Path(__file__).resolve().parent):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from compile_cache import compile_msl


def _to_halfwords(data: bytes) -> List[bytes]:
    words: List[bytes] = []
    for i in range(0, len(data), 2):
        words.append(data[i : i + 2])
    return words


def _changed_bits(a: bytes, b: bytes) -> List[int]:
    changed: List[int] = []
    limit = min(len(a), len(b))
    for byte_idx in range(limit):
        diff = a[byte_idx] ^ b[byte_idx]
        if diff == 0:
            continue
        for bit in range(8):
            if (diff >> bit) & 1:
                changed.append(byte_idx * 8 + bit)
    return changed


def _format_diff(
    name_a: str,
    off_a: int,
    bytes_a: bytes,
    name_b: str,
    off_b: int,
    bytes_b: bytes,
    max_hunks: int,
) -> List[str]:
    words_a = _to_halfwords(bytes_a)
    words_b = _to_halfwords(bytes_b)
    matcher = SequenceMatcher(None, words_a, words_b, autojunk=False)
    lines: List[str] = [
        f"=== diff {name_a} ({len(bytes_a)} B) vs {name_b} ({len(bytes_b)} B) ==="
    ]
    hunk_count = 0
    omitted = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        hunk_count += 1
        if max_hunks > 0 and hunk_count > max_hunks:
            omitted += 1
            continue
        chunk_a = b"".join(words_a[i1:i2])
        chunk_b = b"".join(words_b[j1:j2])
        pos_a = off_a + i1 * 2
        pos_b = off_b + j1 * 2
        lines.append(
            f"  [{tag}] {name_a}@0x{pos_a:04x} ({len(chunk_a)}B) vs {name_b}@0x{pos_b:04x} ({len(chunk_b)}B)"
        )
        lines.append(f"    {name_a}: {chunk_a.hex()}")
        lines.append(f"    {name_b}: {chunk_b.hex()}")
        if len(chunk_a) == len(chunk_b) and len(chunk_a) > 0:
            xor_bytes = bytes(x ^ y for x, y in zip(chunk_a, chunk_b))
            bits = _changed_bits(chunk_a, chunk_b)
            lines.append(f"    xor : {xor_bytes.hex()}")
            lines.append(f"    bits: {bits}")
    if hunk_count == 0:
        lines.append("  (identical)")
    elif omitted > 0:
        lines.append(f"  ... ({omitted} more hunks omitted; pass --max-hunks 0 to show all)")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Diff compiled _agc.main bytes across probes.")
    parser.add_argument("files", nargs="*", help="Two or more .metal files to compare.")
    parser.add_argument("--family", default=None, help="Python probe module (e.g., probes.smoke).")
    parser.add_argument("--names", default=None, help="Comma-separated probe names within --family.")
    parser.add_argument("--entry", default="probe", help="Kernel entry point for .metal files.")
    parser.add_argument("--msl", default="4.0", help="MSL language version (default: 4.0).")
    parser.add_argument("--max-hunks", type=int, default=20, help="Max differing hunks to print per pair (0 = unlimited).")
    args = parser.parse_args()

    compiled: List[Tuple[str, int, bytes]] = []
    if args.family:
        mod = importlib.import_module(args.family)
        probes = getattr(mod, "PROBES")
        if args.names:
            names = [item.strip() for item in args.names.split(",") if item.strip()]
        else:
            names = list(probes.keys())
        if len(names) < 2:
            raise SystemExit("Need at least two probes to diff")
        for name in names:
            if name not in probes:
                raise SystemExit(f"Unknown probe {name!r} in {args.family}")
            entry, source = probes[name]
            binary = compile_msl(source, entry=entry, msl=args.msl, name=name)
            compiled.append((name, binary.main_offset, binary.text[binary.main_offset :]))
    else:
        if len(args.files) < 2:
            raise SystemExit("Pass at least two .metal files or use --family")
        for file_arg in args.files:
            path = Path(file_arg)
            source = path.read_text(encoding="utf-8")
            binary = compile_msl(source, entry=args.entry, msl=args.msl, name=path.stem)
            compiled.append((path.stem, binary.main_offset, binary.text[binary.main_offset :]))

    base_name, base_off, base_bytes = compiled[0]
    for other_name, other_off, other_bytes in compiled[1:]:
        for line in _format_diff(
            base_name,
            base_off,
            base_bytes,
            other_name,
            other_off,
            other_bytes,
            max_hunks=args.max_hunks,
        ):
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
