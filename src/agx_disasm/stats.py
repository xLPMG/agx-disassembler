"""Static instruction counting, histograms, and mix ratios for AGX compute kernels."""

import csv
from dataclasses import dataclass
import io
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from agx_disasm.cfg import CFG, build_cfg
from agx_disasm.decoder import DecodeResult, Instruction, decode
from agx_disasm.macho import KernelBinary

GroupBy = Literal["all", "kind", "mnemonic", "subop"]

_FP_ALU_MNEMONICS = frozenset({"f32_alu", "f16_alu", "sfu", "conv"})
_FP_CMP_SUBOPS = frozenset(
    {
        "fmin",
        "fmax",
        "feq",
        "fne",
        "flt",
        "fgt",
        "fle",
        "fge",
        "fnle",
        "fnge",
    }
)
_MOV_SR_MNEMONICS = frozenset({"get_sr", "mov", "mov_imm8", "mov_imm32"})


def _is_fp_alu(inst: Instruction) -> bool:
    if inst.mnemonic in _FP_ALU_MNEMONICS:
        return True
    if inst.mnemonic in ("icmp", "icmpsel") and inst.subop:
        if inst.subop in _FP_CMP_SUBOPS or inst.subop.startswith("fcmpsel."):
            return True
    return False


def subop_label(inst: Instruction) -> str:
    """Return a normalized ``mnemonic/subop`` key for ``inst``.

    When ``inst.subop`` is empty, returns ``inst.mnemonic`` directly so subop
    histograms partition 100% of decoded instructions without dropping unsplit ops.

    Args:
        inst: Decoded instruction.

    Returns:
        Normalized opcode/subop label string.
    """
    if inst.subop:
        return f"{inst.mnemonic}/{inst.subop}"
    return inst.mnemonic


@dataclass(frozen=True)
class OpcodeCount:
    """Instruction and byte count entry for one histogram bucket.

    Attributes:
        name: Bucket label (kind, mnemonic, or ``mnemonic/subop``).
        count: Number of decoded instructions in this bucket.
        bytes: Total encoded byte length of instructions in this bucket.
        inst_pct: Percentage of decoded instructions in the containing scope.
        byte_pct: Percentage of decoded bytes in the containing scope.
    """

    name: str
    count: int
    bytes: int
    inst_pct: float
    byte_pct: float


@dataclass(frozen=True)
class MixSummary:
    """Functional instruction-mix breakdown and compute-to-memory ratios.

    Attributes:
        mma: Decoded instructions with ``kind == "mma"``.
        fp_alu: Floating-point / SFU / conversion ALU instructions.
        int_alu: Integer, bitwise, shift, compare, and SIMD ALU instructions.
        mov_sr: Move and special-register read instructions (``mov*``, ``get_sr``).
        mem: Memory instructions (``kind == "mem"``).
        ctrl: Control-flow, sync, and termination instructions (``branch``, ``sync``, ``stop``).
        other: Remaining decoded non-unknown instructions (e.g. ``nop``).
        alu_mma_to_mem: Ratio ``(mma + fp_alu + int_alu) / mem``, or ``None`` if ``mem == 0``.
        fp_mma_to_mem: Ratio ``(mma + fp_alu) / mem``, or ``None`` if ``mem == 0``.
    """

    mma: int
    fp_alu: int
    int_alu: int
    mov_sr: int
    mem: int
    ctrl: int
    other: int
    alu_mma_to_mem: Optional[float]
    fp_mma_to_mem: Optional[float]


@dataclass(frozen=True)
class ScopeStats:
    """Instruction histograms and mix summary for a kernel or natural loop.

    Attributes:
        label: Scope label (e.g. ``"kernel"`` or ``"LOOP BB_0x0064"``).
        decoded_instructions: Number of decoded instructions (excluding unknown spans).
        unknown_spans: Number of coalesced unknown byte spans in this scope.
        total_bytes: Total instruction bytes (decoded + unknown).
        decoded_bytes: Decoded instruction bytes.
        unknown_bytes: Undecoded instruction bytes.
        by_kind: Histogram grouped by ``Instruction.kind`` (sorted by count desc, bytes desc, name asc).
        by_mnemonic: Histogram grouped by ``Instruction.mnemonic``.
        by_subop: Histogram grouped by ``subop_label(inst)``.
        mix: Functional instruction-mix breakdown and ratios.
    """

    label: str
    decoded_instructions: int
    unknown_spans: int
    total_bytes: int
    decoded_bytes: int
    unknown_bytes: int
    by_kind: Tuple[OpcodeCount, ...]
    by_mnemonic: Tuple[OpcodeCount, ...]
    by_subop: Tuple[OpcodeCount, ...]
    mix: MixSummary

    def kind_counts(self) -> Dict[str, int]:
        """Return an alphabetically sorted ``kind -> count`` mapping."""
        result: Dict[str, int] = {}
        for entry in sorted(self.by_kind, key=lambda item: item.name):
            result[entry.name] = entry.count
        return result

    def mnemonic_counts(self) -> Dict[str, int]:
        """Return an alphabetically sorted ``mnemonic -> count`` mapping."""
        result: Dict[str, int] = {}
        for entry in sorted(self.by_mnemonic, key=lambda item: item.name):
            result[entry.name] = entry.count
        return result

    def subop_counts(self) -> Dict[str, int]:
        """Return an alphabetically sorted ``subop_label -> count`` mapping."""
        result: Dict[str, int] = {}
        for entry in sorted(self.by_subop, key=lambda item: item.name):
            result[entry.name] = entry.count
        return result


@dataclass(frozen=True)
class LoopStats:
    """Instruction count summary for one natural loop.

    Attributes:
        header: Byte offset of the loop header basic block.
        blocks: Sorted tuple of basic block offsets in the loop.
        back_edges: Sorted tuple of tail block offsets branching to ``header``.
        stats: ``ScopeStats`` covering all instructions inside ``blocks``.
    """

    header: int
    blocks: Tuple[int, ...]
    back_edges: Tuple[int, ...]
    stats: ScopeStats


@dataclass(frozen=True)
class KernelStats:
    """Complete kernel-wide and per-loop instruction count analysis.

    Attributes:
        label: Kernel symbol/reflection name, or ``kernel_<index>`` fallback.
        source_path: Origin file path.
        arch: Apple GPU architecture slice name.
        sha256: SHA-256 digest of ``__text``.
        kernel: Kernel-wide ``ScopeStats``.
        loops: Ordered tuple of per-loop ``LoopStats`` sorted by header offset.
    """

    label: str
    source_path: str
    arch: str
    sha256: str
    kernel: ScopeStats
    loops: Tuple[LoopStats, ...]


def _build_histogram(
    counts: Dict[str, int],
    byte_totals: Dict[str, int],
    total_insts: int,
    total_bytes: int,
) -> Tuple[OpcodeCount, ...]:
    rows: List[OpcodeCount] = []
    for name in counts:
        cnt = counts[name]
        b_len = byte_totals[name]
        inst_pct = (100.0 * cnt / total_insts) if total_insts > 0 else 0.0
        byte_pct = (100.0 * b_len / total_bytes) if total_bytes > 0 else 0.0
        rows.append(
            OpcodeCount(
                name=name,
                count=cnt,
                bytes=b_len,
                inst_pct=inst_pct,
                byte_pct=byte_pct,
            )
        )
    rows.sort(key=lambda item: (-item.count, -item.bytes, item.name))
    return tuple(rows)


def _add_bucket(
    counts: Dict[str, int],
    byte_totals: Dict[str, int],
    key: str,
    nbytes: int,
) -> None:
    if key in counts:
        counts[key] += 1
        byte_totals[key] += nbytes
    else:
        counts[key] = 1
        byte_totals[key] = nbytes


def count_instructions(
    instructions: Sequence[Instruction],
    label: str = "kernel",
) -> ScopeStats:
    """Count decoded instructions, byte totals, histograms, and mix ratios.

    Coalesced ``unknown`` spans (``inst.is_unknown == True``) are tracked separately
    in ``unknown_spans`` / ``unknown_bytes`` and excluded from decoded histograms.

    Args:
        instructions: Sequence of decoded :class:`Instruction` entries.
        label: Human-readable scope label.

    Returns:
        Populated :class:`ScopeStats`.
    """
    decoded_insts = 0
    unknown_spans = 0
    decoded_bytes = 0
    unknown_bytes = 0

    kind_counts: Dict[str, int] = {}
    kind_bytes: Dict[str, int] = {}
    mnem_counts: Dict[str, int] = {}
    mnem_bytes: Dict[str, int] = {}
    sub_counts: Dict[str, int] = {}
    sub_bytes: Dict[str, int] = {}

    mma = 0
    fp_alu = 0
    int_alu = 0
    mov_sr = 0
    mem = 0
    ctrl = 0
    other = 0

    for inst in instructions:
        nbytes = len(inst.raw)
        if inst.is_unknown:
            unknown_spans += 1
            unknown_bytes += nbytes
            continue

        decoded_insts += 1
        decoded_bytes += nbytes

        _add_bucket(kind_counts, kind_bytes, inst.kind, nbytes)
        _add_bucket(mnem_counts, mnem_bytes, inst.mnemonic, nbytes)
        _add_bucket(sub_counts, sub_bytes, subop_label(inst), nbytes)

        if inst.kind == "mma":
            mma += 1
        elif inst.kind == "mem":
            mem += 1
        elif inst.kind in ("branch", "sync", "stop"):
            ctrl += 1
        elif inst.kind == "alu":
            if _is_fp_alu(inst):
                fp_alu += 1
            elif inst.mnemonic in _MOV_SR_MNEMONICS:
                mov_sr += 1
            else:
                int_alu += 1
        else:
            other += 1

    alu_mma_to_mem: Optional[float] = None
    fp_mma_to_mem: Optional[float] = None
    if mem > 0:
        alu_mma_to_mem = (mma + fp_alu + int_alu) / mem
        fp_mma_to_mem = (mma + fp_alu) / mem

    mix = MixSummary(
        mma=mma,
        fp_alu=fp_alu,
        int_alu=int_alu,
        mov_sr=mov_sr,
        mem=mem,
        ctrl=ctrl,
        other=other,
        alu_mma_to_mem=alu_mma_to_mem,
        fp_mma_to_mem=fp_mma_to_mem,
    )

    return ScopeStats(
        label=label,
        decoded_instructions=decoded_insts,
        unknown_spans=unknown_spans,
        total_bytes=decoded_bytes + unknown_bytes,
        decoded_bytes=decoded_bytes,
        unknown_bytes=unknown_bytes,
        by_kind=_build_histogram(kind_counts, kind_bytes, decoded_insts, decoded_bytes),
        by_mnemonic=_build_histogram(mnem_counts, mnem_bytes, decoded_insts, decoded_bytes),
        by_subop=_build_histogram(sub_counts, sub_bytes, decoded_insts, decoded_bytes),
        mix=mix,
    )


def analyze_kernel_stats(
    binary: KernelBinary,
    result: Optional[DecodeResult] = None,
    cfg: Optional[CFG] = None,
) -> KernelStats:
    """Compute kernel-wide and per-loop instruction count histograms for a kernel.

    Args:
        binary: Extracted ``KernelBinary``.
        result: Optional precomputed ``DecodeResult``.
        cfg: Optional precomputed ``CFG``.

    Returns:
        Populated ``KernelStats``.

    Raises:
        ValueError: If a detected loop references a block absent from ``cfg.blocks``.
    """
    dec = result if result is not None else decode(binary)
    graph = cfg if cfg is not None else build_cfg(dec)

    kernel_scope = count_instructions(dec.instructions, label="kernel")
    loop_entries: List[LoopStats] = []
    for loop in graph.loops:
        loop_insts: List[Instruction] = []
        for b_start in sorted(loop.blocks):
            if b_start not in graph.blocks:
                raise ValueError(
                    f"Loop header {loop.header:#x} references missing block {b_start:#x}"
                )
            for inst in graph.blocks[b_start].instructions:
                loop_insts.append(inst)
        loop_scope = count_instructions(loop_insts, label=f"LOOP BB_0x{loop.header:04x}")
        loop_entries.append(
            LoopStats(
                header=loop.header,
                blocks=loop.blocks,
                back_edges=loop.back_edges,
                stats=loop_scope,
            )
        )

    label = binary.name if binary.name else f"kernel_{binary.kernel_index}"
    return KernelStats(
        label=label,
        source_path=binary.source_path,
        arch=binary.arch,
        sha256=binary.sha256,
        kernel=kernel_scope,
        loops=tuple(loop_entries),
    )


def _format_pct(count: int, total: int) -> str:
    pct = (100.0 * count / total) if total > 0 else 0.0
    return f"{pct:.1f}%"


def _format_mix_line(scope: ScopeStats) -> str:
    total = scope.decoded_instructions
    m = scope.mix
    parts: List[str] = [
        f"mma={m.mma} ({_format_pct(m.mma, total)})",
        f"fp_alu={m.fp_alu} ({_format_pct(m.fp_alu, total)})",
        f"int_alu={m.int_alu} ({_format_pct(m.int_alu, total)})",
        f"mov_sr={m.mov_sr} ({_format_pct(m.mov_sr, total)})",
        f"mem={m.mem} ({_format_pct(m.mem, total)})",
        f"ctrl={m.ctrl} ({_format_pct(m.ctrl, total)})",
    ]
    if m.other > 0:
        parts.append(f"other={m.other} ({_format_pct(m.other, total)})")
    ratio_parts: List[str] = []
    if m.alu_mma_to_mem is not None:
        ratio_parts.append(f"alu+mma/mem={m.alu_mma_to_mem:.2f}")
    else:
        ratio_parts.append("alu+mma/mem=n/a")
    if m.fp_mma_to_mem is not None:
        ratio_parts.append(f"fp+mma/mem={m.fp_mma_to_mem:.2f}")
    else:
        ratio_parts.append("fp+mma/mem=n/a")
    return "  ".join(parts) + "  |  " + "  ".join(ratio_parts)


def _format_histogram_table(
    title: str,
    rows: Tuple[OpcodeCount, ...],
    indent: str,
    top: Optional[int],
) -> List[str]:
    lines: List[str] = [f"{indent}{title}:"]
    if not rows:
        lines.append(f"{indent}  (none)")
        return lines

    shown = rows[:top] if top is not None else rows
    omitted = len(rows) - len(shown)

    w_name = len("Name")
    for row in shown:
        if len(row.name) > w_name:
            w_name = len(row.name)
    w_name = max(w_name, 16) + 2

    hdr = f"{'Name':<{w_name}}{'Count':>6}  {'Inst%':>6}  {'Bytes':>6}  {'Byte%':>6}"
    lines.append(f"{indent}  {hdr}")
    lines.append(f"{indent}  {'-' * len(hdr)}")
    for row in shown:
        lines.append(
            f"{indent}  {row.name:<{w_name}}{row.count:>6d}  "
            f"{row.inst_pct:>5.1f}%  {row.bytes:>6d}  {row.byte_pct:>5.1f}%"
        )
    if omitted > 0:
        lines.append(f"{indent}  ... ({omitted} more omitted)")
    return lines


def format_scope_stats(
    scope: ScopeStats,
    group: GroupBy = "all",
    top: Optional[int] = None,
    indent: str = "  ",
) -> str:
    """Format one :class:`ScopeStats` as aligned human-readable tables.

    Args:
        scope: Scope instruction counts to render.
        group: Which histogram(s) to display (``"all"``, ``"kind"``, ``"mnemonic"``, or ``"subop"``).
        top: Optional positive cap on rows per histogram table.
        indent: Leading indentation prefix for every line.

    Returns:
        Multi-line formatted report.

    Raises:
        ValueError: If ``group`` is invalid or ``top`` is non-positive.
    """
    if group not in ("all", "kind", "mnemonic", "subop"):
        raise ValueError(f"Unsupported group {group!r} (expected all, kind, mnemonic, or subop)")
    if top is not None and top <= 0:
        raise ValueError(f"top must be a positive integer, got {top}")

    unk_suffix = (
        f", unknown_spans={scope.unknown_spans}" if scope.unknown_spans > 0 else ""
    )
    lines: List[str] = [
        (
            f"{indent}totals: {scope.decoded_instructions} insts, {scope.total_bytes}B "
            f"(decoded={scope.decoded_bytes}B, unknown={scope.unknown_bytes}B{unk_suffix})"
        ),
        f"{indent}mix: {_format_mix_line(scope)}",
    ]

    if group in ("all", "kind"):
        lines.append("")
        lines.extend(_format_histogram_table("BY KIND", scope.by_kind, indent, top))
    if group in ("all", "mnemonic"):
        lines.append("")
        lines.extend(_format_histogram_table("BY MNEMONIC", scope.by_mnemonic, indent, top))
    if group in ("all", "subop"):
        lines.append("")
        lines.extend(_format_histogram_table("BY SUBOP", scope.by_subop, indent, top))

    return "\n".join(lines)


def format_kernel_stats(
    stats: KernelStats,
    group: GroupBy = "all",
    loops_only: bool = False,
    top: Optional[int] = None,
) -> str:
    """Format a :class:`KernelStats` report for terminal display.

    Args:
        stats: Computed ``KernelStats`` object.
        group: Histogram granularity (``"all"``, ``"kind"``, ``"mnemonic"``, or ``"subop"``).
        loops_only: When True, omit the kernel-wide section and display only loops.
        top: Optional positive cap on rows per histogram table.

    Returns:
        Multi-line formatted report.

    Raises:
        ValueError: If ``group`` is invalid or ``top`` is non-positive.
    """
    if group not in ("all", "kind", "mnemonic", "subop"):
        raise ValueError(f"Unsupported group {group!r} (expected all, kind, mnemonic, or subop)")
    if top is not None and top <= 0:
        raise ValueError(f"top must be a positive integer, got {top}")

    lines: List[str] = [
        f"INSTRUCTION COUNTS: {stats.label} ({stats.arch})",
        f"  source: {stats.source_path}",
    ]

    if not loops_only:
        lines.append(format_scope_stats(stats.kernel, group=group, top=top, indent="  "))

    if stats.loops:
        lines.append("")
        lines.append(f"LOOP INSTRUCTION COUNTS ({len(stats.loops)}):")
        for lp in stats.loops:
            back_str = ", ".join(f"BB_0x{b:04x}" for b in lp.back_edges)
            lines.append(
                f"  LOOP BB_0x{lp.header:04x} "
                f"(blocks={len(lp.blocks)}, back_edges=[{back_str}]):"
            )
            lines.append(format_scope_stats(lp.stats, group=group, top=top, indent="    "))
    elif loops_only:
        lines.append("")
        lines.append("LOOP INSTRUCTION COUNTS (0): none")

    return "\n".join(lines)


def _opcode_count_to_dict(row: OpcodeCount) -> Dict[str, object]:
    return {
        "name": row.name,
        "count": row.count,
        "bytes": row.bytes,
        "inst_pct": row.inst_pct,
        "byte_pct": row.byte_pct,
    }


def _scope_stats_to_dict(scope: ScopeStats) -> Dict[str, object]:
    return {
        "label": scope.label,
        "decoded_instructions": scope.decoded_instructions,
        "unknown_spans": scope.unknown_spans,
        "total_bytes": scope.total_bytes,
        "decoded_bytes": scope.decoded_bytes,
        "unknown_bytes": scope.unknown_bytes,
        "by_kind": [_opcode_count_to_dict(r) for r in scope.by_kind],
        "by_mnemonic": [_opcode_count_to_dict(r) for r in scope.by_mnemonic],
        "by_subop": [_opcode_count_to_dict(r) for r in scope.by_subop],
        "kind_counts": scope.kind_counts(),
        "mnemonic_counts": scope.mnemonic_counts(),
        "subop_counts": scope.subop_counts(),
        "mix": {
            "mma": scope.mix.mma,
            "fp_alu": scope.mix.fp_alu,
            "int_alu": scope.mix.int_alu,
            "mov_sr": scope.mix.mov_sr,
            "mem": scope.mix.mem,
            "ctrl": scope.mix.ctrl,
            "other": scope.mix.other,
            "alu_mma_to_mem": scope.mix.alu_mma_to_mem,
            "fp_mma_to_mem": scope.mix.fp_mma_to_mem,
        },
    }


def kernel_stats_to_dict(stats: KernelStats) -> Dict[str, object]:
    """Serialize a :class:`KernelStats` to a JSON-compatible dictionary.

    Args:
        stats: Computed ``KernelStats``.

    Returns:
        Dictionary suitable for ``json.dumps``.
    """
    loops_list: List[Dict[str, object]] = []
    for lp in stats.loops:
        loops_list.append(
            {
                "header": lp.header,
                "blocks": list(lp.blocks),
                "back_edges": list(lp.back_edges),
                "stats": _scope_stats_to_dict(lp.stats),
            }
        )
    return {
        "label": stats.label,
        "source_path": stats.source_path,
        "arch": stats.arch,
        "sha256": stats.sha256,
        "kernel": _scope_stats_to_dict(stats.kernel),
        "loops": loops_list,
    }


def _merge_opcode_counts(
    counts: Dict[str, int],
    byte_totals: Dict[str, int],
    rows: Tuple[OpcodeCount, ...],
) -> None:
    for row in rows:
        if row.name in counts:
            counts[row.name] += row.count
            byte_totals[row.name] += row.bytes
        else:
            counts[row.name] = row.count
            byte_totals[row.name] = row.bytes


def aggregate_scope_stats(
    scopes: Sequence[ScopeStats],
    label: str = "total",
) -> ScopeStats:
    """Aggregate multiple :class:`ScopeStats` into one combined summary.

    Args:
        scopes: Sequence of ``ScopeStats`` objects to combine.
        label: Label assigned to the aggregated ``ScopeStats``.

    Returns:
        Combined :class:`ScopeStats` with recomputed percentages and mix ratios.
    """
    decoded_insts = 0
    unknown_spans = 0
    decoded_bytes = 0
    unknown_bytes = 0

    kind_counts: Dict[str, int] = {}
    kind_bytes: Dict[str, int] = {}
    mnem_counts: Dict[str, int] = {}
    mnem_bytes: Dict[str, int] = {}
    sub_counts: Dict[str, int] = {}
    sub_bytes: Dict[str, int] = {}

    mma = 0
    fp_alu = 0
    int_alu = 0
    mov_sr = 0
    mem = 0
    ctrl = 0
    other = 0

    for scope in scopes:
        decoded_insts += scope.decoded_instructions
        unknown_spans += scope.unknown_spans
        decoded_bytes += scope.decoded_bytes
        unknown_bytes += scope.unknown_bytes
        _merge_opcode_counts(kind_counts, kind_bytes, scope.by_kind)
        _merge_opcode_counts(mnem_counts, mnem_bytes, scope.by_mnemonic)
        _merge_opcode_counts(sub_counts, sub_bytes, scope.by_subop)
        mma += scope.mix.mma
        fp_alu += scope.mix.fp_alu
        int_alu += scope.mix.int_alu
        mov_sr += scope.mix.mov_sr
        mem += scope.mix.mem
        ctrl += scope.mix.ctrl
        other += scope.mix.other

    alu_mma_to_mem: Optional[float] = None
    fp_mma_to_mem: Optional[float] = None
    if mem > 0:
        alu_mma_to_mem = (mma + fp_alu + int_alu) / mem
        fp_mma_to_mem = (mma + fp_alu) / mem

    mix = MixSummary(
        mma=mma,
        fp_alu=fp_alu,
        int_alu=int_alu,
        mov_sr=mov_sr,
        mem=mem,
        ctrl=ctrl,
        other=other,
        alu_mma_to_mem=alu_mma_to_mem,
        fp_mma_to_mem=fp_mma_to_mem,
    )

    return ScopeStats(
        label=label,
        decoded_instructions=decoded_insts,
        unknown_spans=unknown_spans,
        total_bytes=decoded_bytes + unknown_bytes,
        decoded_bytes=decoded_bytes,
        unknown_bytes=unknown_bytes,
        by_kind=_build_histogram(kind_counts, kind_bytes, decoded_insts, decoded_bytes),
        by_mnemonic=_build_histogram(mnem_counts, mnem_bytes, decoded_insts, decoded_bytes),
        by_subop=_build_histogram(sub_counts, sub_bytes, decoded_insts, decoded_bytes),
        mix=mix,
    )


def _coverage_pct(scope: ScopeStats) -> float:
    if scope.total_bytes == 0:
        return 100.0
    return (100.0 * scope.decoded_bytes) / scope.total_bytes


def format_stats_table(
    stats_list: Sequence[KernelStats],
    group: GroupBy = "all",
    top: Optional[int] = None,
    include_aggregate: bool = True,
) -> str:
    """Format a compact multi-kernel / corpus summary table with optional aggregate histograms.

    Args:
        stats_list: Ordered sequence of ``KernelStats`` entries.
        group: Histogram granularity for the aggregate section.
        top: Optional positive cap on rows per aggregate histogram table.
        include_aggregate: When True, append an aggregate histogram across all kernels.

    Returns:
        Multi-line aligned table report.

    Raises:
        ValueError: If ``group`` is invalid or ``top`` is non-positive.
    """
    if group not in ("all", "kind", "mnemonic", "subop"):
        raise ValueError(f"Unsupported group {group!r} (expected all, kind, mnemonic, or subop)")
    if top is not None and top <= 0:
        raise ValueError(f"top must be a positive integer, got {top}")

    if not stats_list:
        return "KERNEL INSTRUCTION TABLE (0 kernels): none"

    row_labels: List[str] = []
    distinct_sources = set()
    for ks in stats_list:
        distinct_sources.add(ks.source_path)
    multi_source = len(distinct_sources) > 1

    for ks in stats_list:
        if multi_source:
            row_labels.append(f"{ks.source_path}:{ks.label}")
        else:
            row_labels.append(ks.label)

    w_lbl = len("Kernel")
    for lbl in row_labels:
        if len(lbl) > w_lbl:
            w_lbl = len(lbl)
    w_lbl = max(w_lbl, len("TOTAL")) + 2

    w_arch = len("Arch")
    for ks in stats_list:
        if len(ks.arch) > w_arch:
            w_arch = len(ks.arch)
    w_arch += 2

    header = (
        f"{'Kernel':<{w_lbl}}{'Arch':<{w_arch}}"
        f"{'Insts':>6}  {'Bytes':>6}  {'Loops':>5}  "
        f"{'ALU':>5}  {'MEM':>5}  {'MMA':>5}  {'BR':>4}  {'SYNC':>4}  {'UnkSp':>5}  {'Cov%':>6}"
    )
    rule = "-" * len(header)
    lines: List[str] = [
        f"KERNEL INSTRUCTION TABLE ({len(stats_list)} kernels):",
        header,
        rule,
    ]

    total_loops = 0
    for lbl, ks in zip(row_labels, stats_list):
        kc = ks.kernel.kind_counts()
        alu_n = kc["alu"] if "alu" in kc else 0
        mem_n = kc["mem"] if "mem" in kc else 0
        mma_n = kc["mma"] if "mma" in kc else 0
        br_n = kc["branch"] if "branch" in kc else 0
        sync_n = kc["sync"] if "sync" in kc else 0
        total_loops += len(ks.loops)
        lines.append(
            f"{lbl:<{w_lbl}}{ks.arch:<{w_arch}}"
            f"{ks.kernel.decoded_instructions:>6d}  {ks.kernel.total_bytes:>6d}  {len(ks.loops):>5d}  "
            f"{alu_n:>5d}  {mem_n:>5d}  {mma_n:>5d}  {br_n:>4d}  {sync_n:>4d}  "
            f"{ks.kernel.unknown_spans:>5d}  {_coverage_pct(ks.kernel):>5.1f}%"
        )

    agg = aggregate_scope_stats([ks.kernel for ks in stats_list], label="aggregate")
    agg_kc = agg.kind_counts()
    agg_alu = agg_kc["alu"] if "alu" in agg_kc else 0
    agg_mem = agg_kc["mem"] if "mem" in agg_kc else 0
    agg_mma = agg_kc["mma"] if "mma" in agg_kc else 0
    agg_br = agg_kc["branch"] if "branch" in agg_kc else 0
    agg_sync = agg_kc["sync"] if "sync" in agg_kc else 0

    lines.append(rule)
    lines.append(
        f"{'TOTAL':<{w_lbl}}{'':<{w_arch}}"
        f"{agg.decoded_instructions:>6d}  {agg.total_bytes:>6d}  {total_loops:>5d}  "
        f"{agg_alu:>5d}  {agg_mem:>5d}  {agg_mma:>5d}  {agg_br:>4d}  {agg_sync:>4d}  "
        f"{agg.unknown_spans:>5d}  {_coverage_pct(agg):>5.1f}%"
    )

    if include_aggregate:
        lines.append("")
        lines.append(f"AGGREGATE INSTRUCTION COUNTS ({len(stats_list)} kernels):")
        lines.append(format_scope_stats(agg, group=group, top=top, indent="  "))

    return "\n".join(lines)


def format_stats_csv(stats_list: Sequence[KernelStats]) -> str:
    """Format per-kernel instruction counts as RFC 4180 CSV text.

    Args:
        stats_list: Ordered sequence of ``KernelStats`` entries.

    Returns:
        CSV string with header row and one row per kernel.
    """
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "source_path",
            "label",
            "arch",
            "insts",
            "unknown_spans",
            "total_bytes",
            "decoded_bytes",
            "unknown_bytes",
            "coverage_pct",
            "loops",
            "alu",
            "mem",
            "mma",
            "branch",
            "sync",
            "stop",
            "other",
            "mix_mma",
            "mix_fp_alu",
            "mix_int_alu",
            "mix_mov_sr",
            "mix_mem",
            "mix_ctrl",
            "mix_other",
        ]
    )
    for ks in stats_list:
        sc = ks.kernel
        kc = sc.kind_counts()
        writer.writerow(
            [
                ks.source_path,
                ks.label,
                ks.arch,
                sc.decoded_instructions,
                sc.unknown_spans,
                sc.total_bytes,
                sc.decoded_bytes,
                sc.unknown_bytes,
                f"{_coverage_pct(sc):.2f}",
                len(ks.loops),
                kc["alu"] if "alu" in kc else 0,
                kc["mem"] if "mem" in kc else 0,
                kc["mma"] if "mma" in kc else 0,
                kc["branch"] if "branch" in kc else 0,
                kc["sync"] if "sync" in kc else 0,
                kc["stop"] if "stop" in kc else 0,
                kc["other"] if "other" in kc else 0,
                sc.mix.mma,
                sc.mix.fp_alu,
                sc.mix.int_alu,
                sc.mix.mov_sr,
                sc.mix.mem,
                sc.mix.ctrl,
                sc.mix.other,
            ]
        )
    return buf.getvalue().rstrip("\n")


def corpus_stats_to_dict(stats_list: Sequence[KernelStats]) -> Dict[str, object]:
    """Serialize a multi-kernel or corpus collection of stats to a JSON-compatible dictionary.

    Args:
        stats_list: Ordered sequence of ``KernelStats`` entries.

    Returns:
        Dictionary containing ``kernel_count``, ``aggregate``, and ``kernels``.
    """
    agg = aggregate_scope_stats([ks.kernel for ks in stats_list], label="aggregate")
    return {
        "kernel_count": len(stats_list),
        "aggregate": _scope_stats_to_dict(agg),
        "kernels": [kernel_stats_to_dict(ks) for ks in stats_list],
    }
