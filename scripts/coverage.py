#!/usr/bin/env python3
"""Measure ISA decode coverage and top unknown prefixes across an archive corpus."""

import argparse
from collections import Counter
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agx_disasm.cfg import build_cfg
from agx_disasm.decoder import decode
from agx_disasm.macho import extract_kernels
from agx_disasm.metadata import check_register_bounds, extract_metadata

def main() -> int:
    parser = argparse.ArgumentParser(description="Report decode coverage on a corpus of .archive files.")
    parser.add_argument(
        "--corpus",
        default=os.environ.get("AGX_CORPUS_DIR"),
        help="Directory containing .archive files (defaults to AGX_CORPUS_DIR).",
    )
    parser.add_argument("--glob", default="*.archive", help="Glob pattern inside --corpus.")
    parser.add_argument("--arch", default=None, help="Optional applegpu_* slice override.")
    parser.add_argument("--top", type=int, default=15, help="Number of top unknown 2-byte prefixes to print.")
    parser.add_argument("--summary", action="store_true", help="Print only totals and top unknown prefixes.")
    parser.add_argument("--max-rows", type=int, default=20, help="Max per-archive rows to print (0 = unlimited).")
    args = parser.parse_args()

    if not args.corpus:
        raise SystemExit("Pass --corpus or set AGX_CORPUS_DIR to a directory of .archive files.")

    corpus_dir = Path(args.corpus)
    if not corpus_dir.is_dir():
        raise SystemExit(f"Corpus directory does not exist: {str(corpus_dir)!r}")

    archives = sorted(path for path in corpus_dir.glob(args.glob) if path.is_file())
    if not archives:
        raise SystemExit(f"No archives matching {args.glob!r} in {str(corpus_dir)!r}")

    prefix_counts: Counter[str] = Counter()
    total_kernels = 0
    total_scanned = 0
    total_decoded = 0
    total_insts = 0
    total_unknown_spans = 0
    total_bad_branches = 0
    total_bad_regs = 0
    reg_violation_samples: list[str] = []

    header = (
        f"{'file':<36s} {'arch':<14s} {'insts':>6s} {'unk_sp':>6s} {'bytes':>6s} {'dec':>6s} "
        f"{'unk':>6s} {'cov%':>6s} {'blk':>4s} {'loop':>4s} {'bad_br':>6s} {'bad_rg':>6s}"
    )
    if not args.summary:
        print(header)
        print("-" * len(header))

    shown_rows = 0
    omitted_rows = 0
    for archive_path in archives:
        kernels = extract_kernels(archive_path, arch=args.arch)
        for binary in kernels:
            total_kernels += 1
            result = decode(binary)
            cfg = build_cfg(result)
            meta = extract_metadata(binary)
            reg_violations = check_register_bounds(result, meta)
            total_scanned += result.total_bytes
            total_decoded += result.decoded_bytes
            total_insts += result.decoded_instruction_count
            total_unknown_spans += result.unknown_span_count
            total_bad_branches += len(result.invalid_branch_targets)
            total_bad_regs += len(reg_violations)

            row_label = archive_path.name
            if len(kernels) > 1:
                row_label = f"{archive_path.name}:{binary.name or binary.kernel_index}"
            for viol in reg_violations:
                if len(reg_violation_samples) < max(args.top, 10):
                    reg_violation_samples.append(f"{row_label} {viol.format()}")

            for inst in result.instructions:
                if not inst.is_unknown:
                    continue
                for idx in range(0, len(inst.raw) - 1, 2):
                    prefix_counts[inst.raw[idx : idx + 2].hex()] += 1

            if not args.summary:
                if args.max_rows == 0 or shown_rows < args.max_rows:
                    print(
                        f"{row_label:<36s} {result.arch:<14s} "
                        f"{result.decoded_instruction_count:>6d} {result.unknown_span_count:>6d} "
                        f"{result.total_bytes:>6d} {result.decoded_bytes:>6d} "
                        f"{result.unknown_bytes:>6d} {result.coverage_pct:>5.1f}% "
                        f"{len(cfg.blocks):>4d} {len(cfg.loops):>4d} "
                        f"{len(result.invalid_branch_targets):>6d} {len(reg_violations):>6d}"
                    )
                    shown_rows += 1
                else:
                    omitted_rows += 1

    overall_pct = (100.0 * total_decoded / total_scanned) if total_scanned else 100.0
    if not args.summary:
        if omitted_rows > 0:
            print(f"... ({omitted_rows} more rows omitted; pass --max-rows 0 to show all)")
        print("-" * len(header))
    print(
        f"Total archives={len(archives)} kernels={total_kernels} insts={total_insts} "
        f"unk_spans={total_unknown_spans} bytes={total_scanned} decoded={total_decoded} "
        f"unknown={total_scanned - total_decoded} coverage={overall_pct:.1f}% "
        f"bad_br={total_bad_branches} bad_reg={total_bad_regs}"
    )

    if reg_violation_samples:
        print(f"\nRegister-bounds violations (showing {len(reg_violation_samples)} of {total_bad_regs}):")
        for sample in reg_violation_samples:
            print(f"  {sample}")

    if prefix_counts and args.top > 0:
        print(f"\nTop {args.top} unknown 2-byte aligned chunks (by occurrence count):")
        for prefix, count in prefix_counts.most_common(args.top):
            print(f"  {prefix}  {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
