#!/usr/bin/env python3
"""Programmatic usage example for the agx_disasm Python library.

Run with no arguments to inspect an embedded 42-byte applegpu_g15s kernel
offline (the compiled ``_agc.main`` of ``examples/01_add_const/kernel.metal``),
or pass the path to any ``.archive`` or ``.metallib`` file.
"""

import argparse
import hashlib
from pathlib import Path
import sys
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agx_disasm import (
    KernelBinary,
    analyze_dataflow,
    analyze_kernel_stats,
    analyze_scoreboard,
    build_cfg,
    decode,
    decode_preamble,
    extract_kernel,
    extract_metadata,
    format_disassembly,
)

# Exact _agc.main machine code of examples/01_add_const/kernel.metal on applegpu_g15s:
#   out[tid] = in[tid] + 1.0f;
SAMPLE_G15S_TEXT = bytes.fromhex(
    "1ca01006"                      # get_sr r1, tid.x
    "6710440000012000510100404600"  # device_load reg=r0, base=u0:u1, idx=r1
    "09b1140180c0"                  # f32_alu fadd32.imm r0, 1.0, r0 (raw fimm8 0x30)
    "e700540001012100110000901100"  # device_store reg=r0, base=u2:u3, idx=r1
    "0e000000"                      # stop
)


def _make_offline_sample() -> KernelBinary:
    """Build an in-memory KernelBinary for offline demonstration."""
    digest = hashlib.sha256(SAMPLE_G15S_TEXT).hexdigest()
    return KernelBinary(
        arch="applegpu_g15s",
        text=SAMPLE_G15S_TEXT,
        main_offset=0,
        symbols={"_agc.main": 0},
        sha256=digest,
        source_path="<embedded 01_add_const sample>",
        name="probe",
    )


def analyze_binary(binary: KernelBinary, from_archive: bool) -> None:
    """Decode, build CFG, run dataflow & scoreboard analyses, and print a summary."""
    print(f"Kernel: {binary.name or '<unnamed>'}  arch={binary.arch}  source={binary.source_path}")

    if from_archive:
        meta = extract_metadata(binary)
        if meta.present_sections:
            print(
                f"Metadata: gprs={meta.gpr_count} uniforms={meta.uniform_reg_count} "
                f"tg_mem={meta.threadgroup_memory_bytes}B spill={meta.spill_bytes}B"
            )
            for binding in meta.bindings:
                print(
                    f"  binding[{binding.index}] {binding.address_space} {binding.access} "
                    f"{binding.type_name} {binding.name}"
                )
        preamble = decode_preamble(binary)
        if preamble is not None:
            print(
                f"Preamble: active={preamble.active_bytes}B total={preamble.total_bytes}B "
                f"padding={preamble.padding_bytes}B"
            )

    result = decode(binary)
    cfg = build_cfg(result)
    df = analyze_dataflow(cfg)
    sb = analyze_scoreboard(cfg, df)
    kstats = analyze_kernel_stats(binary, result=result, cfg=cfg)

    print(
        f"Decoded: {result.decoded_instruction_count} instructions, {result.total_bytes} bytes, "
        f"coverage={result.coverage_pct:.1f}%, invalid_branches={len(result.invalid_branch_targets)}"
    )
    print(f"Instruction kinds: {kstats.kernel.kind_counts()}")
    print(f"Instruction subops: {kstats.kernel.subop_counts()}")
    print()
    print(format_disassembly(result))
    print()
    print(f"CFG: {len(cfg.blocks)} basic block(s), {len(cfg.loops)} natural loop(s)")
    for loop in cfg.loops:
        print(f"  loop header=0x{loop.header:04x} blocks={len(loop.blocks)}")

    uniforms_str = ", ".join(f"u{idx}" for idx in df.uniform_regs_read)
    if not uniforms_str:
        uniforms_str = "none"
    max_gpr_str = f"r{df.max_gpr_index}" if df.max_gpr_index is not None else "none"
    print(
        f"Dataflow: peak_regs={df.peak_regs} peak_half_regs={df.peak_half_regs} "
        f"max_gpr={max_gpr_str} uniforms_read=[{uniforms_str}]"
    )
    print(
        f"Scoreboard: async_producers={sb.total_async_producers} wait_points={sb.total_wait_points} "
        f"barriers={sb.total_barriers} max_in_flight={sb.max_in_flight} "
        f"high_stalls={sb.high_stall_count}"
    )
    for dep in sb.dependencies:
        regs = ",".join(dep.registers)
        wait_str = f"0x{dep.wait_offset:04x}" if dep.wait_offset is not None else "none"
        print(
            f"  async 0x{dep.producer_offset:04x}({dep.producer_mnemonic}) -> "
            f"0x{dep.consumer_offset:04x}({dep.consumer_mnemonic}) [{regs}] "
            f"dist={dep.inst_distance} wait={wait_str} severity={dep.severity}"
        )


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for the Python API example."""
    parser = argparse.ArgumentParser(
        description="Demonstrate programmatic agx_disasm usage on an archive or embedded sample."
    )
    parser.add_argument(
        "archive",
        nargs="?",
        default=None,
        help="Optional path to a .archive or .metallib file (runs embedded sample if omitted).",
    )
    parser.add_argument(
        "--kernel",
        default=None,
        help="Optional kernel name or 0-based index when reading a multi-kernel archive.",
    )
    args = parser.parse_args(argv)

    if args.archive is None:
        binary = _make_offline_sample()
        analyze_binary(binary, from_archive=False)
    else:
        binary = extract_kernel(args.archive, kernel=args.kernel)
        analyze_binary(binary, from_archive=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
