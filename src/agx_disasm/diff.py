"""Side-by-side static metric comparison between two compiled AGX compute kernels."""

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

from agx_disasm.cfg import CFG, build_cfg
from agx_disasm.dataflow import DataflowResult, LoopSummary, analyze_dataflow
from agx_disasm.decoder import DecodeResult, decode
from agx_disasm.macho import KernelBinary
from agx_disasm.metadata import (
    PipelineMetadata,
    PreambleSummary,
    decode_preamble,
    extract_metadata,
)
from agx_disasm.scoreboard import LoopStallSummary, ScoreboardResult, analyze_scoreboard
from agx_disasm.stats import count_instructions

DiffGranularity = Literal["kind", "mnemonic", "subop"]
MetricSection = Literal[
    "metadata",
    "code",
    "kinds",
    "mnemonics",
    "subops",
    "dataflow",
    "stalls",
]


@dataclass(frozen=True)
class LoopMetrics:
    """Compact metric snapshot for a single natural loop.

    Attributes:
        header: Byte offset of the loop header basic block.
        block_count: Number of basic blocks in the natural loop.
        instruction_count: Total decoded instructions across loop blocks.
        total_bytes: Total instruction byte length across loop blocks.
        kind_counts: Instruction counts grouped by ``Instruction.kind``.
        peak_regs: Maximum active 32-bit GPRs across loop blocks.
        peak_half_regs: Maximum simultaneously live 16-bit GPR slots across loop blocks.
        live_in_half_regs: Number of 16-bit GPR slots live on entry to the loop header.
        async_producers: Async producer instructions inside the loop.
        wait_points: Explicit wait instructions inside the loop.
        barrier_count: Barrier instructions inside the loop.
        max_in_flight: Peak concurrent in-flight async ops inside the loop.
        min_distance: Minimum producer-to-consumer instruction distance, or ``None``.
        avg_distance: Mean producer-to-consumer instruction distance, or ``None``.
        high_stall_count: Number of high-severity stall dependencies inside the loop.
        loop_carried_deps: Number of loop-carried async dependencies.
        mnemonic_counts: Decoded instruction counts grouped by ``Instruction.mnemonic``.
        subop_counts: Decoded instruction counts grouped by ``subop_label(inst)``.
    """

    header: int
    block_count: int
    instruction_count: int
    total_bytes: int
    kind_counts: Dict[str, int]
    peak_regs: int
    peak_half_regs: int
    live_in_half_regs: int
    async_producers: int
    wait_points: int
    barrier_count: int
    max_in_flight: int
    min_distance: Optional[int]
    avg_distance: Optional[float]
    high_stall_count: int
    loop_carried_deps: int
    mnemonic_counts: Dict[str, int] = field(default_factory=dict)
    subop_counts: Dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class KernelMetrics:
    """Normalized static metrics extracted from one compiled kernel.

    Attributes:
        label: Kernel symbol/reflection name, or ``kernel_<index>`` fallback.
        source_path: Origin file path (``.archive``, ``.metallib``, or ``.metal``).
        arch: Apple GPU architecture slice name.
        sha256: SHA-256 digest of the extracted ``__text`` section.
        gpr_count: Hardware GPR count from pipeline metadata, if available.
        uniform_reg_count: Hardware uniform register count from metadata, if available.
        threadgroup_memory_bytes: Static threadgroup memory allocation in bytes, if available.
        uses_dynamic_threadgroup_memory: Whether dynamic threadgroup memory is enabled.
        spill_bytes: Stack/scratch spill allocation in bytes, if available.
        has_barrier: Whether pipeline metadata marks a barrier, if available.
        max_total_threads_per_threadgroup: Max threadgroup thread limit, if available.
        binding_count: Number of reflected buffer/constant bindings.
        preamble_active_bytes: Active instruction bytes in ``constant_program``, if present.
        preamble_total_bytes: Total bytes before ``_agc.main``, if preamble present.
        instruction_count: Number of decoded instructions in ``_agc.main``.
        code_bytes: Total decoded byte length of ``_agc.main``.
        unknown_bytes: Number of undecoded bytes in ``_agc.main``.
        coverage_pct: Percentage of bytes decoded cleanly.
        invalid_branch_count: Count of branch targets failing boundary validation.
        block_count: Number of CFG basic blocks.
        loop_count: Number of detected natural loops.
        kind_counts: Kernel-wide instruction counts grouped by ``Instruction.kind``.
        peak_regs: Kernel-wide peak simultaneously active 32-bit GPRs.
        peak_half_regs: Kernel-wide peak simultaneously live 16-bit GPR slots.
        max_gpr_index: Highest 32-bit GPR index referenced, or ``None``.
        def_use_edge_count: Number of GPR half-slot def-use edges.
        uniforms_read_count: Number of distinct 32-bit uniform registers read.
        async_producers: Total async producer instructions in the kernel.
        wait_points: Total explicit wait points in the kernel.
        barriers: Total barrier instructions in the kernel.
        max_in_flight: Peak concurrent in-flight async operations.
        high_stalls: Total high-severity static stall dependencies.
        loops: Ordered tuple of per-loop metric snapshots.
        mnemonic_counts: Kernel-wide instruction counts grouped by ``Instruction.mnemonic``.
        subop_counts: Kernel-wide instruction counts grouped by ``subop_label(inst)``.
    """

    label: str
    source_path: str
    arch: str
    sha256: str
    gpr_count: Optional[int]
    uniform_reg_count: Optional[int]
    threadgroup_memory_bytes: Optional[int]
    uses_dynamic_threadgroup_memory: bool
    spill_bytes: Optional[int]
    has_barrier: Optional[bool]
    max_total_threads_per_threadgroup: Optional[int]
    binding_count: int
    preamble_active_bytes: Optional[int]
    preamble_total_bytes: Optional[int]
    instruction_count: int
    code_bytes: int
    unknown_bytes: int
    coverage_pct: float
    invalid_branch_count: int
    block_count: int
    loop_count: int
    kind_counts: Dict[str, int]
    peak_regs: int
    peak_half_regs: int
    max_gpr_index: Optional[int]
    def_use_edge_count: int
    uniforms_read_count: int
    async_producers: int
    wait_points: int
    barriers: int
    max_in_flight: int
    high_stalls: int
    loops: Tuple[LoopMetrics, ...]
    mnemonic_counts: Dict[str, int] = field(default_factory=dict)
    subop_counts: Dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class MetricDelta:
    """One scalar metric row comparing kernel A against kernel B.

    Attributes:
        name: Metric identifier.
        section: Logical grouping section for table presentation.
        a: Value in kernel A (or ``None`` if unavailable).
        b: Value in kernel B (or ``None`` if unavailable).
        delta: Signed numeric difference ``b - a`` when both are numeric, else ``None``.
        unit: Optional display unit suffix (e.g. ``"B"`` or ``"%"``).
    """

    name: str
    section: MetricSection
    a: Optional[Union[int, float, bool]]
    b: Optional[Union[int, float, bool]]
    delta: Optional[Union[int, float]]
    unit: str = ""


@dataclass(frozen=True)
class LoopComparison:
    """Side-by-side comparison of index-paired natural loops from kernel A and B.

    Attributes:
        index: Zero-based loop slot index.
        loop_a: Loop metrics from kernel A, or ``None`` if A has fewer loops.
        loop_b: Loop metrics from kernel B, or ``None`` if B has fewer loops.
    """

    index: int
    loop_a: Optional[LoopMetrics]
    loop_b: Optional[LoopMetrics]


@dataclass(frozen=True)
class KernelDiff:
    """Complete side-by-side comparison between two kernels.

    Attributes:
        a: Extracted metrics for the baseline kernel (A).
        b: Extracted metrics for the candidate kernel (B).
        deltas: Ordered tuple of scalar ``MetricDelta`` rows.
        loop_comparisons: Ordered tuple of paired ``LoopComparison`` entries.
        granularity: Instruction count breakdown granularity (``"kind"``, ``"mnemonic"``, or ``"subop"``).
    """

    a: KernelMetrics
    b: KernelMetrics
    deltas: Tuple[MetricDelta, ...]
    loop_comparisons: Tuple[LoopComparison, ...]
    granularity: DiffGranularity = "kind"


def extract_kernel_metrics(
    binary: KernelBinary,
    result: Optional[DecodeResult] = None,
    cfg: Optional[CFG] = None,
    df: Optional[DataflowResult] = None,
    metadata: Optional[PipelineMetadata] = None,
    scoreboard: Optional[ScoreboardResult] = None,
    preamble: Optional[PreambleSummary] = None,
) -> KernelMetrics:
    """Extract normalized static metrics from a compiled kernel binary.

    Any omitted analysis objects are computed automatically from ``binary``.

    Args:
        binary: Extracted ``KernelBinary``.
        result: Optional precomputed ``DecodeResult``.
        cfg: Optional precomputed ``CFG``.
        df: Optional precomputed ``DataflowResult``.
        metadata: Optional precomputed ``PipelineMetadata``.
        scoreboard: Optional precomputed ``ScoreboardResult``.
        preamble: Optional precomputed ``PreambleSummary``.

    Returns:
        Populated ``KernelMetrics`` snapshot.
    """
    dec = result if result is not None else decode(binary)
    graph = cfg if cfg is not None else build_cfg(dec)
    dataflow = df if df is not None else analyze_dataflow(graph)
    meta = metadata if metadata is not None else extract_metadata(binary)
    sb = scoreboard if scoreboard is not None else analyze_scoreboard(graph, dataflow)
    pre = preamble if preamble is not None else decode_preamble(binary)

    stall_by_header: Dict[int, LoopStallSummary] = {}
    for ls in sb.loop_summaries:
        stall_by_header[ls.header] = ls

    loops: List[LoopMetrics] = []
    for summary in dataflow.loop_summaries:
        l_async = 0
        l_waits = 0
        l_bars = 0
        l_mif = 0
        l_min: Optional[int] = None
        l_avg: Optional[float] = None
        l_high = 0
        l_carried = 0
        if summary.header in stall_by_header:
            ls = stall_by_header[summary.header]
            l_async = ls.async_producers
            l_waits = ls.wait_points
            l_bars = ls.barrier_count
            l_mif = ls.max_in_flight
            l_min = ls.min_distance
            l_avg = ls.avg_distance
            l_high = ls.high_stall_count
            l_carried = ls.loop_carried_deps
        loops.append(
            LoopMetrics(
                header=summary.header,
                block_count=len(summary.blocks),
                instruction_count=summary.instruction_count,
                total_bytes=summary.total_bytes,
                kind_counts=dict(summary.kind_counts),
                peak_regs=summary.peak_regs,
                peak_half_regs=summary.peak_half_regs,
                live_in_half_regs=summary.live_in_half_regs,
                async_producers=l_async,
                wait_points=l_waits,
                barrier_count=l_bars,
                max_in_flight=l_mif,
                min_distance=l_min,
                avg_distance=l_avg,
                high_stall_count=l_high,
                loop_carried_deps=l_carried,
                mnemonic_counts=dict(summary.mnemonic_counts),
                subop_counts=dict(summary.subop_counts),
            )
        )

    kernel_scope = count_instructions(dec.instructions, label="kernel")
    label = binary.name if binary.name else f"kernel_{binary.kernel_index}"
    return KernelMetrics(
        label=label,
        source_path=binary.source_path,
        arch=binary.arch,
        sha256=binary.sha256,
        gpr_count=meta.gpr_count,
        uniform_reg_count=meta.uniform_reg_count,
        threadgroup_memory_bytes=meta.threadgroup_memory_bytes,
        uses_dynamic_threadgroup_memory=meta.uses_dynamic_threadgroup_memory,
        spill_bytes=meta.spill_bytes,
        has_barrier=meta.has_barrier,
        max_total_threads_per_threadgroup=meta.max_total_threads_per_threadgroup,
        binding_count=len(meta.bindings),
        preamble_active_bytes=pre.active_bytes if pre is not None else None,
        preamble_total_bytes=pre.total_bytes if pre is not None else None,
        instruction_count=dec.decoded_instruction_count,
        code_bytes=dec.total_bytes,
        unknown_bytes=dec.unknown_bytes,
        coverage_pct=dec.coverage_pct,
        invalid_branch_count=len(dec.invalid_branch_targets),
        block_count=len(graph.blocks),
        loop_count=len(graph.loops),
        kind_counts=kernel_scope.kind_counts(),
        peak_regs=dataflow.peak_regs,
        peak_half_regs=dataflow.peak_half_regs,
        max_gpr_index=dataflow.max_gpr_index,
        def_use_edge_count=len(dataflow.def_use_edges),
        uniforms_read_count=len(dataflow.uniform_regs_read),
        async_producers=sb.total_async_producers,
        wait_points=sb.total_wait_points,
        barriers=sb.total_barriers,
        max_in_flight=sb.max_in_flight,
        high_stalls=sb.high_stall_count,
        loops=tuple(loops),
        mnemonic_counts=kernel_scope.mnemonic_counts(),
        subop_counts=kernel_scope.subop_counts(),
    )


def _make_delta(
    name: str,
    section: MetricSection,
    val_a: Optional[Union[int, float, bool]],
    val_b: Optional[Union[int, float, bool]],
    unit: str = "",
) -> MetricDelta:
    diff_val: Optional[Union[int, float]] = None
    if (
        val_a is not None
        and val_b is not None
        and not isinstance(val_a, bool)
        and not isinstance(val_b, bool)
    ):
        diff_val = val_b - val_a
    return MetricDelta(
        name=name,
        section=section,
        a=val_a,
        b=val_b,
        delta=diff_val,
        unit=unit,
    )


def compare_kernels(
    a: Union[KernelBinary, KernelMetrics],
    b: Union[KernelBinary, KernelMetrics],
    granularity: DiffGranularity = "kind",
) -> KernelDiff:
    """Compare two compiled kernels (or pre-extracted ``KernelMetrics``) side-by-side.

    Args:
        a: Baseline kernel binary or metrics snapshot.
        b: Candidate kernel binary or metrics snapshot.
        granularity: Instruction count breakdown granularity: ``"kind"`` (default),
            ``"mnemonic"`` (adds ``[mnemonics]`` deltas), or ``"subop"`` (adds ``[subops]`` deltas).

    Returns:
        Populated ``KernelDiff`` containing metric deltas and loop comparisons.

    Raises:
        ValueError: If ``granularity`` is not one of ``"kind"``, ``"mnemonic"``, or ``"subop"``.
    """
    if granularity not in ("kind", "mnemonic", "subop"):
        raise ValueError(
            f"Unsupported diff granularity {granularity!r} (expected kind, mnemonic, or subop)"
        )
    ma = a if isinstance(a, KernelMetrics) else extract_kernel_metrics(a)
    mb = b if isinstance(b, KernelMetrics) else extract_kernel_metrics(b)

    deltas: List[MetricDelta] = [
        _make_delta("gpr_count", "metadata", ma.gpr_count, mb.gpr_count),
        _make_delta("uniform_reg_count", "metadata", ma.uniform_reg_count, mb.uniform_reg_count),
        _make_delta(
            "threadgroup_memory_bytes",
            "metadata",
            ma.threadgroup_memory_bytes,
            mb.threadgroup_memory_bytes,
            unit="B",
        ),
        _make_delta("spill_bytes", "metadata", ma.spill_bytes, mb.spill_bytes, unit="B"),
        _make_delta("has_barrier", "metadata", ma.has_barrier, mb.has_barrier),
        _make_delta("bindings", "metadata", ma.binding_count, mb.binding_count),
    ]
    if (
        ma.max_total_threads_per_threadgroup is not None
        or mb.max_total_threads_per_threadgroup is not None
    ):
        deltas.append(
            _make_delta(
                "max_threads",
                "metadata",
                ma.max_total_threads_per_threadgroup,
                mb.max_total_threads_per_threadgroup,
            )
        )
    if ma.preamble_active_bytes is not None or mb.preamble_active_bytes is not None:
        deltas.append(
            _make_delta(
                "preamble_active_bytes",
                "metadata",
                ma.preamble_active_bytes,
                mb.preamble_active_bytes,
                unit="B",
            )
        )

    deltas.extend(
        [
            _make_delta("instructions", "code", ma.instruction_count, mb.instruction_count),
            _make_delta("code_bytes", "code", ma.code_bytes, mb.code_bytes, unit="B"),
            _make_delta("coverage_pct", "code", ma.coverage_pct, mb.coverage_pct, unit="%"),
            _make_delta("unknown_bytes", "code", ma.unknown_bytes, mb.unknown_bytes, unit="B"),
            _make_delta("blocks", "code", ma.block_count, mb.block_count),
            _make_delta("loops", "code", ma.loop_count, mb.loop_count),
        ]
    )

    all_kinds = sorted(set(ma.kind_counts.keys()) | set(mb.kind_counts.keys()))
    for kind in all_kinds:
        cnt_a = ma.kind_counts[kind] if kind in ma.kind_counts else 0
        cnt_b = mb.kind_counts[kind] if kind in mb.kind_counts else 0
        deltas.append(_make_delta(kind, "kinds", cnt_a, cnt_b))

    if granularity == "mnemonic":
        all_mnems = sorted(set(ma.mnemonic_counts.keys()) | set(mb.mnemonic_counts.keys()))
        for mnem in all_mnems:
            cnt_a = ma.mnemonic_counts[mnem] if mnem in ma.mnemonic_counts else 0
            cnt_b = mb.mnemonic_counts[mnem] if mnem in mb.mnemonic_counts else 0
            deltas.append(_make_delta(mnem, "mnemonics", cnt_a, cnt_b))
    elif granularity == "subop":
        all_subops = sorted(set(ma.subop_counts.keys()) | set(mb.subop_counts.keys()))
        for subop in all_subops:
            cnt_a = ma.subop_counts[subop] if subop in ma.subop_counts else 0
            cnt_b = mb.subop_counts[subop] if subop in mb.subop_counts else 0
            deltas.append(_make_delta(subop, "subops", cnt_a, cnt_b))

    deltas.extend(
        [
            _make_delta("peak_regs", "dataflow", ma.peak_regs, mb.peak_regs),
            _make_delta("peak_half_regs", "dataflow", ma.peak_half_regs, mb.peak_half_regs),
            _make_delta("max_gpr_index", "dataflow", ma.max_gpr_index, mb.max_gpr_index),
            _make_delta("def_use_edges", "dataflow", ma.def_use_edge_count, mb.def_use_edge_count),
            _make_delta("uniforms_read", "dataflow", ma.uniforms_read_count, mb.uniforms_read_count),
            _make_delta("async_producers", "stalls", ma.async_producers, mb.async_producers),
            _make_delta("wait_points", "stalls", ma.wait_points, mb.wait_points),
            _make_delta("barriers", "stalls", ma.barriers, mb.barriers),
            _make_delta("max_in_flight", "stalls", ma.max_in_flight, mb.max_in_flight),
            _make_delta("high_stalls", "stalls", ma.high_stalls, mb.high_stalls),
        ]
    )

    max_loops = max(len(ma.loops), len(mb.loops))
    loop_comps: List[LoopComparison] = []
    for idx in range(max_loops):
        la = ma.loops[idx] if idx < len(ma.loops) else None
        lb = mb.loops[idx] if idx < len(mb.loops) else None
        loop_comps.append(LoopComparison(index=idx, loop_a=la, loop_b=lb))

    return KernelDiff(
        a=ma,
        b=mb,
        deltas=tuple(deltas),
        loop_comparisons=tuple(loop_comps),
        granularity=granularity,
    )


def _format_scalar(val: Optional[Union[int, float, bool]], unit: str) -> str:
    if val is None:
        return "-"
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, float):
        return f"{val:.1f}{unit}"
    return f"{val}{unit}"


def _format_delta(row: MetricDelta) -> str:
    if isinstance(row.a, bool) or isinstance(row.b, bool):
        if row.a is None or row.b is None:
            return "-"
        if row.a == row.b:
            return "same"
        return f"{_format_scalar(row.a, '')} -> {_format_scalar(row.b, '')}"

    if row.delta is None:
        return "-"

    if isinstance(row.delta, float):
        if abs(row.delta) < 1e-9:
            return f"0.0{row.unit}"
        sign = "+" if row.delta > 0 else ""
        return f"{sign}{row.delta:.1f}{row.unit}"

    if row.delta == 0:
        return f"0{row.unit}"

    sign = "+" if row.delta > 0 else ""
    base = f"{sign}{row.delta}{row.unit}"
    if isinstance(row.a, (int, float)) and not isinstance(row.a, bool) and row.a != 0:
        pct = (row.delta / row.a) * 100.0
        pct_sign = "+" if pct > 0 else ""
        return f"{base} ({pct_sign}{pct:.1f}%)"
    return base


def _format_pair_delta(a_val: int, b_val: int, unit: str = "") -> str:
    diff = b_val - a_val
    if diff == 0:
        return f"{a_val}{unit}->{b_val}{unit} (0)"
    sign = "+" if diff > 0 else ""
    return f"{a_val}{unit}->{b_val}{unit} ({sign}{diff}{unit})"


def _format_opt_int_pair(a_val: Optional[int], b_val: Optional[int]) -> str:
    sa = str(a_val) if a_val is not None else "none"
    sb = str(b_val) if b_val is not None else "none"
    if a_val is not None and b_val is not None:
        diff = b_val - a_val
        sign = "+" if diff > 0 else ""
        return f"{sa}->{sb} ({sign}{diff})" if diff != 0 else f"{sa}->{sb} (0)"
    return f"{sa}->{sb}"


def _format_count_map(counts: Dict[str, int]) -> str:
    parts: List[str] = []
    for key in sorted(counts):
        parts.append(f"{key}={counts[key]}")
    return ", ".join(parts) if parts else "none"


def _format_count_map_delta(a_counts: Dict[str, int], b_counts: Dict[str, int]) -> str:
    keys = sorted(set(a_counts.keys()) | set(b_counts.keys()))
    parts: List[str] = []
    for key in keys:
        ka = a_counts[key] if key in a_counts else 0
        kb = b_counts[key] if key in b_counts else 0
        parts.append(f"{key} {_format_pair_delta(ka, kb)}")
    return ", ".join(parts) if parts else "none"


def _format_single_loop(
    tag: str,
    lp: LoopMetrics,
    granularity: DiffGranularity = "kind",
) -> List[str]:
    min_s = str(lp.min_distance) if lp.min_distance is not None else "none"
    rows: List[str] = [
        f"    {tag}: BB_0x{lp.header:04x} ({lp.block_count} blk, {lp.instruction_count} insts, {lp.total_bytes}B)",
        f"      regs:   peak_regs={lp.peak_regs}, peak_half={lp.peak_half_regs}, live_in_half={lp.live_in_half_regs}",
        f"      kinds:  {_format_count_map(lp.kind_counts)}",
    ]
    if granularity == "mnemonic":
        rows.append(f"      mnems:  {_format_count_map(lp.mnemonic_counts)}")
    elif granularity == "subop":
        rows.append(f"      subops: {_format_count_map(lp.subop_counts)}")
    rows.append(
        (
            f"      stalls: async={lp.async_producers}, waits={lp.wait_points}, "
            f"barriers={lp.barrier_count}, max_in_flight={lp.max_in_flight}, "
            f"min_dist={min_s}, high_stalls={lp.high_stall_count}, "
            f"loop_carried={lp.loop_carried_deps}"
        )
    )
    return rows


def format_kernel_diff(
    diff: KernelDiff,
    label_a: Optional[str] = None,
    label_b: Optional[str] = None,
) -> str:
    """Format a ``KernelDiff`` as a compact side-by-side terminal report.

    Args:
        diff: Computed ``KernelDiff`` to render.
        label_a: Optional display override for kernel A header.
        label_b: Optional display override for kernel B header.

    Returns:
        Multi-line aligned comparison report.
    """
    hdr_a = label_a if label_a is not None else diff.a.label
    hdr_b = label_b if label_b is not None else diff.b.label

    rendered_rows: List[Tuple[MetricSection, str, str, str, str]] = []
    for row in diff.deltas:
        rendered_rows.append(
            (
                row.section,
                row.name,
                _format_scalar(row.a, row.unit),
                _format_scalar(row.b, row.unit),
                _format_delta(row),
            )
        )

    w_name = len("Metric")
    w_a = len("A")
    w_b = len("B")
    w_d = len("Delta")
    for _sec, r_name, r_a, r_b, r_d in rendered_rows:
        if len(r_name) > w_name:
            w_name = len(r_name)
        if len(r_a) > w_a:
            w_a = len(r_a)
        if len(r_b) > w_b:
            w_b = len(r_b)
        if len(r_d) > w_d:
            w_d = len(r_d)

    w_name += 2
    w_a = max(w_a + 2, 10)
    w_b = max(w_b + 2, 10)
    total_w = w_name + w_a + w_b + w_d

    lines: List[str] = [
        "KERNEL DIFF:",
        f"  A: {hdr_a} ({diff.a.arch})  [{diff.a.source_path}]",
        f"  B: {hdr_b} ({diff.b.arch})  [{diff.b.source_path}]",
        "",
        f"{'Metric':<{w_name}}{'A':<{w_a}}{'B':<{w_b}}Delta",
        "-" * total_w,
    ]

    last_section: Optional[MetricSection] = None
    for sec, r_name, r_a, r_b, r_d in rendered_rows:
        if sec != last_section:
            if last_section is not None:
                lines.append("")
            lines.append(f"[{sec}]")
            last_section = sec
        lines.append(f"{r_name:<{w_name}}{r_a:<{w_a}}{r_b:<{w_b}}{r_d}")

    if diff.loop_comparisons:
        lines.append("")
        lines.append("LOOP COMPARISON:")
        for comp in diff.loop_comparisons:
            la = comp.loop_a
            lb = comp.loop_b
            if la is not None and lb is not None:
                lines.append(
                    f"  Loop #{comp.index}  "
                    f"A=BB_0x{la.header:04x} ({la.block_count} blk)  vs  "
                    f"B=BB_0x{lb.header:04x} ({lb.block_count} blk):"
                )
                lines.append(
                    f"    size:   insts {_format_pair_delta(la.instruction_count, lb.instruction_count)}, "
                    f"bytes {_format_pair_delta(la.total_bytes, lb.total_bytes, 'B')}"
                )
                lines.append(
                    f"    regs:   peak_regs {_format_pair_delta(la.peak_regs, lb.peak_regs)}, "
                    f"peak_half {_format_pair_delta(la.peak_half_regs, lb.peak_half_regs)}, "
                    f"live_in_half {_format_pair_delta(la.live_in_half_regs, lb.live_in_half_regs)}"
                )
                lines.append(
                    f"    kinds:  {_format_count_map_delta(la.kind_counts, lb.kind_counts)}"
                )
                if diff.granularity == "mnemonic":
                    lines.append(
                        f"    mnems:  {_format_count_map_delta(la.mnemonic_counts, lb.mnemonic_counts)}"
                    )
                elif diff.granularity == "subop":
                    lines.append(
                        f"    subops: {_format_count_map_delta(la.subop_counts, lb.subop_counts)}"
                    )
                lines.append(
                    f"    stalls: async {_format_pair_delta(la.async_producers, lb.async_producers)}, "
                    f"waits {_format_pair_delta(la.wait_points, lb.wait_points)}, "
                    f"barriers {_format_pair_delta(la.barrier_count, lb.barrier_count)}, "
                    f"max_in_flight {_format_pair_delta(la.max_in_flight, lb.max_in_flight)}, "
                    f"min_dist {_format_opt_int_pair(la.min_distance, lb.min_distance)}, "
                    f"high_stalls {_format_pair_delta(la.high_stall_count, lb.high_stall_count)}, "
                    f"loop_carried {_format_pair_delta(la.loop_carried_deps, lb.loop_carried_deps)}"
                )
            elif la is not None:
                lines.append(f"  Loop #{comp.index}  (only in A):")
                lines.extend(_format_single_loop("A", la, granularity=diff.granularity))
            elif lb is not None:
                lines.append(f"  Loop #{comp.index}  (only in B):")
                lines.extend(_format_single_loop("B", lb, granularity=diff.granularity))

    return "\n".join(lines)


def _loop_metrics_to_dict(lp: LoopMetrics) -> Dict[str, object]:
    return {
        "header": lp.header,
        "block_count": lp.block_count,
        "instruction_count": lp.instruction_count,
        "total_bytes": lp.total_bytes,
        "kind_counts": dict(lp.kind_counts),
        "mnemonic_counts": dict(lp.mnemonic_counts),
        "subop_counts": dict(lp.subop_counts),
        "peak_regs": lp.peak_regs,
        "peak_half_regs": lp.peak_half_regs,
        "live_in_half_regs": lp.live_in_half_regs,
        "async_producers": lp.async_producers,
        "wait_points": lp.wait_points,
        "barrier_count": lp.barrier_count,
        "max_in_flight": lp.max_in_flight,
        "min_distance": lp.min_distance,
        "avg_distance": lp.avg_distance,
        "high_stall_count": lp.high_stall_count,
        "loop_carried_deps": lp.loop_carried_deps,
    }


def _kernel_metrics_to_dict(km: KernelMetrics) -> Dict[str, object]:
    loop_list: List[Dict[str, object]] = []
    for lp in km.loops:
        loop_list.append(_loop_metrics_to_dict(lp))
    return {
        "label": km.label,
        "source_path": km.source_path,
        "arch": km.arch,
        "sha256": km.sha256,
        "gpr_count": km.gpr_count,
        "uniform_reg_count": km.uniform_reg_count,
        "threadgroup_memory_bytes": km.threadgroup_memory_bytes,
        "uses_dynamic_threadgroup_memory": km.uses_dynamic_threadgroup_memory,
        "spill_bytes": km.spill_bytes,
        "has_barrier": km.has_barrier,
        "max_total_threads_per_threadgroup": km.max_total_threads_per_threadgroup,
        "binding_count": km.binding_count,
        "preamble_active_bytes": km.preamble_active_bytes,
        "preamble_total_bytes": km.preamble_total_bytes,
        "instruction_count": km.instruction_count,
        "code_bytes": km.code_bytes,
        "unknown_bytes": km.unknown_bytes,
        "coverage_pct": km.coverage_pct,
        "invalid_branch_count": km.invalid_branch_count,
        "block_count": km.block_count,
        "loop_count": km.loop_count,
        "kind_counts": dict(km.kind_counts),
        "mnemonic_counts": dict(km.mnemonic_counts),
        "subop_counts": dict(km.subop_counts),
        "peak_regs": km.peak_regs,
        "peak_half_regs": km.peak_half_regs,
        "max_gpr_index": km.max_gpr_index,
        "def_use_edge_count": km.def_use_edge_count,
        "uniforms_read_count": km.uniforms_read_count,
        "async_producers": km.async_producers,
        "wait_points": km.wait_points,
        "barriers": km.barriers,
        "max_in_flight": km.max_in_flight,
        "high_stalls": km.high_stalls,
        "loops": loop_list,
    }


def diff_to_dict(diff: KernelDiff) -> Dict[str, object]:
    """Serialize a ``KernelDiff`` to a JSON-compatible dictionary.

    Args:
        diff: Computed ``KernelDiff``.

    Returns:
        Dictionary suitable for ``json.dumps``.
    """
    delta_list: List[Dict[str, object]] = []
    for row in diff.deltas:
        delta_list.append(
            {
                "name": row.name,
                "section": row.section,
                "a": row.a,
                "b": row.b,
                "delta": row.delta,
                "unit": row.unit,
            }
        )
    loop_list: List[Dict[str, object]] = []
    for comp in diff.loop_comparisons:
        loop_list.append(
            {
                "index": comp.index,
                "a": _loop_metrics_to_dict(comp.loop_a) if comp.loop_a is not None else None,
                "b": _loop_metrics_to_dict(comp.loop_b) if comp.loop_b is not None else None,
            }
        )
    return {
        "granularity": diff.granularity,
        "a": _kernel_metrics_to_dict(diff.a),
        "b": _kernel_metrics_to_dict(diff.b),
        "deltas": delta_list,
        "loops": loop_list,
    }
