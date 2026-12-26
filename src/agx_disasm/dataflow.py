"""Dataflow, liveness, register-pressure, and loop-summary analyses for AGX CFGs."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Iterable, List, Literal, Optional, Set, Tuple

if TYPE_CHECKING:
    from agx_disasm.scoreboard import LoopStallSummary, ScoreboardResult

from agx_disasm.cfg import (
    BasicBlock,
    BlockNode,
    CFG,
    Loop,
    PredicatedRegion,
    build_predicated_block_nodes,
)
from agx_disasm.decoder import DecodeResult, Instruction
from agx_disasm.isa.base import Register
from agx_disasm.macho import KernelBinary
from agx_disasm.metadata import (
    PipelineMetadata,
    PreambleSummary,
    metadata_to_dict,
    preamble_to_dict,
)
from agx_disasm.stats import count_instructions, subop_label


@dataclass(frozen=True)
class DefUseEdge:
    """One reaching-definition edge between two instructions on a 16-bit slot.

    Attributes:
        def_offset: Byte offset of the defining instruction.
        use_offset: Byte offset of the consuming instruction.
        half_slot: 16-bit half-slot index (``index * 2 + (1 if h else 0)``).
        file: Storage file (``"r"`` GPR or ``"s"`` per-thread spill/local slot).
    """

    def_offset: int
    use_offset: int
    half_slot: int
    file: Literal["r", "s"] = "r"

    def __post_init__(self) -> None:
        if self.def_offset < 0:
            raise ValueError(f"DefUseEdge def_offset must be >= 0, got {self.def_offset}")
        if self.use_offset < 0:
            raise ValueError(f"DefUseEdge use_offset must be >= 0, got {self.use_offset}")
        if self.half_slot < 0:
            raise ValueError(f"DefUseEdge half_slot must be >= 0, got {self.half_slot}")
        if self.file not in ("r", "s"):
            raise ValueError(f"DefUseEdge file must be 'r' or 's', got {self.file!r}")


@dataclass(frozen=True)
class BlockLiveness:
    """Per-basic-block GPR liveness and register-pressure summary.

    Attributes:
        block_start: Start byte offset of the basic block.
        use_slots: Sorted tuple of upward-exposed 16-bit GPR half-slots read before written.
        def_slots: Sorted tuple of 16-bit GPR half-slots written in the block.
        live_in: Sorted tuple of 16-bit GPR half-slots live at block entry.
        live_out: Sorted tuple of 16-bit GPR half-slots live at block exit.
        peak_half_regs: Maximum number of simultaneously live 16-bit GPR slots in the block.
        peak_regs: Maximum number of distinct 32-bit GPRs (``slot >> 1``) simultaneously active.
    """

    block_start: int
    use_slots: Tuple[int, ...]
    def_slots: Tuple[int, ...]
    live_in: Tuple[int, ...]
    live_out: Tuple[int, ...]
    peak_half_regs: int
    peak_regs: int


@dataclass(frozen=True)
class LoopSummary:
    """Static instruction mix and register-pressure summary for one natural loop.

    Attributes:
        header: Byte offset of the loop header basic block.
        back_edges: Sorted tuple of source block offsets branching back to ``header``.
        blocks: Sorted tuple of block start offsets belonging to the natural loop.
        instruction_count: Total decoded instructions across ``blocks`` (excluding unknown spans).
        total_bytes: Total instruction byte length across ``blocks``.
        kind_counts: Decoded instruction count grouped by ``Instruction.kind``.
        mnemonic_counts: Decoded instruction count grouped by ``Instruction.mnemonic``.
        peak_half_regs: Maximum ``peak_half_regs`` observed across blocks in the loop.
        peak_regs: Maximum ``peak_regs`` observed across blocks in the loop.
        live_in_half_regs: Number of GPR half-slots live on entry to the loop header.
        uniform_regs_read: Sorted tuple of 32-bit uniform register indices read in the loop.
        unknown_span_count: Number of coalesced unknown byte spans inside ``blocks``.
        subop_counts: Decoded instruction count grouped by ``subop_label(inst)``.
    """

    header: int
    back_edges: Tuple[int, ...]
    blocks: Tuple[int, ...]
    instruction_count: int
    total_bytes: int
    kind_counts: Dict[str, int]
    mnemonic_counts: Dict[str, int]
    peak_half_regs: int
    peak_regs: int
    live_in_half_regs: int
    uniform_regs_read: Tuple[int, ...]
    unknown_span_count: int = 0
    subop_counts: Dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class DataflowResult:
    """Complete dataflow, register-pressure, and loop-summary analysis for a CFG.

    Attributes:
        blocks: Mapping from basic block start offset to ``BlockLiveness``.
        def_use_edges: Sorted tuple of all GPR half-slot ``DefUseEdge`` links.
        peak_half_regs: Kernel-wide maximum simultaneously live 16-bit GPR half-slots.
        peak_regs: Kernel-wide maximum simultaneously active 32-bit GPRs.
        max_gpr_index: Highest 32-bit GPR index referenced anywhere, or ``None`` if none.
        uniform_regs_read: Sorted tuple of all 32-bit uniform indices read in the CFG.
        sr_names_read: Sorted tuple of formatted special-register names read in the CFG.
        loop_summaries: Tuple of ``LoopSummary`` entries ordered by loop header offset.
    """

    blocks: Dict[int, BlockLiveness]
    def_use_edges: Tuple[DefUseEdge, ...]
    peak_half_regs: int
    peak_regs: int
    max_gpr_index: Optional[int]
    uniform_regs_read: Tuple[int, ...]
    sr_names_read: Tuple[str, ...]
    loop_summaries: Tuple[LoopSummary, ...]

    def uses_of(self, def_offset: int) -> Tuple[DefUseEdge, ...]:
        """Return all def-use edges originating at ``def_offset``.

        Args:
            def_offset: Defining instruction byte offset.

        Returns:
            Tuple of matching ``DefUseEdge`` objects in sorted order.
        """
        matches: List[DefUseEdge] = []
        for edge in self.def_use_edges:
            if edge.def_offset == def_offset:
                matches.append(edge)
        return tuple(matches)

    def defs_for(self, use_offset: int) -> Tuple[DefUseEdge, ...]:
        """Return all def-use edges consumed by ``use_offset``.

        Args:
            use_offset: Consuming instruction byte offset.

        Returns:
            Tuple of matching ``DefUseEdge`` objects in sorted order.
        """
        matches: List[DefUseEdge] = []
        for edge in self.def_use_edges:
            if edge.use_offset == use_offset:
                matches.append(edge)
        return tuple(matches)


def _inst_gpr_slots(regs: Tuple[Register, ...]) -> Set[int]:
    slots: Set[int] = set()
    for reg in regs:
        if reg.file == "r":
            for slot in reg.half_slots():
                slots.add(slot)
    return slots


def _inst_tracked_slots(regs: Tuple[Register, ...]) -> Set[Tuple[Literal["r", "s"], int]]:
    slots: Set[Tuple[Literal["r", "s"], int]] = set()
    for reg in regs:
        if reg.file == "r":
            for slot in reg.half_slots():
                slots.add(("r", slot))
        elif reg.file == "s":
            for slot in reg.half_slots():
                slots.add(("s", slot))
    return slots


def _inst_uniform_indices(regs: Tuple[Register, ...]) -> Set[int]:
    indices: Set[int] = set()
    for reg in regs:
        if reg.file == "u":
            for slot in reg.half_slots():
                indices.add(slot >> 1)
    return indices


def _count_regs_from_slots(slots: Iterable[int]) -> int:
    regs: Set[int] = set()
    for slot in slots:
        regs.add(slot >> 1)
    return len(regs)


def _format_slot(slot: int, file: str = "r") -> str:
    reg = slot >> 1
    suffix = "h" if (slot & 1) != 0 else "l"
    return f"{file}{reg}{suffix}"


def _format_slots(slots: Tuple[int, ...]) -> str:
    if not slots:
        return "none"
    parts: List[str] = []
    for slot in slots:
        parts.append(_format_slot(slot))
    return ", ".join(parts)


def _format_uniforms(indices: Tuple[int, ...]) -> str:
    if not indices:
        return "none"
    parts: List[str] = []
    for idx in indices:
        parts.append(f"u{idx}")
    return ", ".join(parts)


_TrackedSlot = Tuple[Literal["r", "s"], int]


def _clone_reach_map(reach: Dict[_TrackedSlot, Set[int]]) -> Dict[_TrackedSlot, Set[int]]:
    cloned: Dict[_TrackedSlot, Set[int]] = {}
    for key in reach:
        cloned[key] = set(reach[key])
    return cloned


def _merge_reach_maps(
    target: Dict[_TrackedSlot, Set[int]],
    incoming: Dict[_TrackedSlot, Set[int]],
) -> bool:
    changed = False
    for key in incoming:
        defs = incoming[key]
        if key in target:
            before = len(target[key])
            target[key].update(defs)
            if len(target[key]) != before:
                changed = True
        else:
            target[key] = set(defs)
            changed = True
    return changed


def _transfer_reach_nodes(
    nodes: Tuple[BlockNode, ...],
    state: Dict[_TrackedSlot, Set[int]],
    edge_set: Optional[Set[Tuple[int, int, Literal["r", "s"], int]]] = None,
) -> Dict[_TrackedSlot, Set[int]]:
    cur = state
    for node in nodes:
        if isinstance(node, PredicatedRegion):
            pre = _clone_reach_map(cur)
            then_out = _transfer_reach_nodes(node.then_nodes, _clone_reach_map(pre), edge_set)
            if node.else_nodes is not None:
                else_out = _transfer_reach_nodes(node.else_nodes, _clone_reach_map(pre), edge_set)
                _merge_reach_maps(then_out, else_out)
                cur = then_out
            else:
                # Predicated if without else (or unmatched else): inactive lanes bypass.
                _merge_reach_maps(then_out, pre)
                cur = then_out
            continue
        inst = node
        if edge_set is not None:
            read_slots = _inst_tracked_slots(inst.reads)
            for key in read_slots:
                if key in cur:
                    reg_file, slot = key
                    for def_off in cur[key]:
                        edge_set.add((def_off, inst.offset, reg_file, slot))
        write_slots = _inst_tracked_slots(inst.writes)
        for key in write_slots:
            cur[key] = {inst.offset}
    return cur


def _transfer_reaching_defs(
    nodes: Tuple[BlockNode, ...],
    reach_in: Dict[_TrackedSlot, Set[int]],
) -> Dict[_TrackedSlot, Set[int]]:
    return _transfer_reach_nodes(nodes, _clone_reach_map(reach_in), edge_set=None)


def _compute_reaching_defs(
    cfg: CFG,
    sorted_starts: List[int],
    block_nodes: Dict[int, Tuple[BlockNode, ...]],
) -> Tuple[Tuple[DefUseEdge, ...], Dict[int, Dict[_TrackedSlot, Set[int]]]]:
    reach_in: Dict[int, Dict[_TrackedSlot, Set[int]]] = {}
    reach_out: Dict[int, Dict[_TrackedSlot, Set[int]]] = {}
    for start in sorted_starts:
        reach_in[start] = {}
        reach_out[start] = {}

    changed = True
    while changed:
        changed = False
        for start in sorted_starts:
            block = cfg.blocks[start]
            new_in: Dict[_TrackedSlot, Set[int]] = {}
            for pred in block.predecessors:
                if pred in reach_out:
                    _merge_reach_maps(new_in, reach_out[pred])
            reach_in[start] = new_in
            new_out = _transfer_reaching_defs(block_nodes[start], new_in)
            if _merge_reach_maps(reach_out[start], new_out):
                changed = True
            reach_out[start] = new_out

    edge_set: Set[Tuple[int, int, Literal["r", "s"], int]] = set()
    for start in sorted_starts:
        _transfer_reach_nodes(block_nodes[start], _clone_reach_map(reach_in[start]), edge_set=edge_set)

    edges: List[DefUseEdge] = []
    for def_off, use_off, reg_file, slot in sorted(edge_set):
        edges.append(
            DefUseEdge(def_offset=def_off, use_offset=use_off, half_slot=slot, file=reg_file)
        )
    return (tuple(edges), reach_in)


@dataclass(frozen=True)
class _RegionLivenessInfo:
    defined_before: Set[int]
    then_must_def: Set[int]
    else_must_def: Set[int]


def _summarize_liveness_nodes(
    nodes: Tuple[BlockNode, ...],
    defined_in: Set[int],
    region_info: Dict[int, _RegionLivenessInfo],
) -> Tuple[Set[int], Set[int], Set[int]]:
    """Return ``(upward_exposed_uses, must_defs, may_defined_out)`` across structured block nodes."""
    up_use: Set[int] = set()
    must_def: Set[int] = set()
    defined: Set[int] = set(defined_in)
    for node in nodes:
        if isinstance(node, PredicatedRegion):
            defined_before = set(defined)
            if node.is_unmatched_else:
                eu, ed, e_def_out = _summarize_liveness_nodes(
                    node.then_nodes, set(defined_before), region_info
                )
                region_info[id(node)] = _RegionLivenessInfo(
                    defined_before=defined_before,
                    then_must_def=ed,
                    else_must_def=set(),
                )
                for slot in eu:
                    if slot not in must_def:
                        up_use.add(slot)
                must_def.update(ed)
                defined = e_def_out
            elif node.else_nodes is None:
                tu, td, t_def_out = _summarize_liveness_nodes(
                    node.then_nodes, set(defined_before), region_info
                )
                region_info[id(node)] = _RegionLivenessInfo(
                    defined_before=defined_before,
                    then_must_def=td,
                    else_must_def=set(),
                )
                for slot in tu:
                    if slot not in must_def:
                        up_use.add(slot)
                # Inactive lanes preserve pre-if values for slots defined before the region.
                # Slots defined only inside the predicated `if` (e.g., lane-0 atomic return
                # broadcast via simd_shuffle) have no pre-if value to expose upward.
                for slot in td:
                    if slot not in defined_before:
                        must_def.add(slot)
                defined = defined_before | t_def_out
            else:
                tu, td, t_def_out = _summarize_liveness_nodes(
                    node.then_nodes, set(defined_before), region_info
                )
                eu, ed, e_def_out = _summarize_liveness_nodes(
                    node.else_nodes, set(defined_before), region_info
                )
                region_info[id(node)] = _RegionLivenessInfo(
                    defined_before=defined_before,
                    then_must_def=td,
                    else_must_def=ed,
                )
                for slot in tu | eu:
                    if slot not in must_def:
                        up_use.add(slot)
                must_def.update(td & ed)
                for slot in td | ed:
                    if slot not in defined_before:
                        must_def.add(slot)
                defined = defined_before | t_def_out | e_def_out
            continue
        read_slots = _inst_gpr_slots(node.reads)
        write_slots = _inst_gpr_slots(node.writes)
        for slot in read_slots:
            if slot not in must_def:
                up_use.add(slot)
        must_def.update(write_slots)
        defined.update(write_slots)
    return (up_use, must_def, defined)


def _backward_liveness_peak(
    nodes: Tuple[BlockNode, ...],
    live_out: Set[int],
    pinned: Set[int],
    region_info: Dict[int, _RegionLivenessInfo],
) -> Tuple[Set[int], int, int]:
    """Walk structured nodes backward to compute ``(live_in, peak_half, peak_full)``.

    ``pinned`` holds GPR half-slots that inactive SIMT lanes keep live in hardware
    registers across the current predicated branch.
    """
    live: Set[int] = set(live_out)
    init_active = live | pinned
    peak_half = len(init_active)
    peak_full = _count_regs_from_slots(init_active)

    for node in reversed(nodes):
        if isinstance(node, PredicatedRegion):
            info = region_info[id(node)]
            if node.is_unmatched_else:
                live, sub_ph, sub_pf = _backward_liveness_peak(
                    node.then_nodes, live, pinned, region_info
                )
                if sub_ph > peak_half:
                    peak_half = sub_ph
                if sub_pf > peak_full:
                    peak_full = sub_pf
            elif node.else_nodes is None:
                # Inactive lanes preserve `bypass` across the predicated `if` body.
                bypass: Set[int] = set()
                for slot in live:
                    if slot not in info.then_must_def or slot in info.defined_before:
                        bypass.add(slot)
                then_pinned = pinned | bypass
                then_in, sub_ph, sub_pf = _backward_liveness_peak(
                    node.then_nodes, set(live), then_pinned, region_info
                )
                if sub_ph > peak_half:
                    peak_half = sub_ph
                if sub_pf > peak_full:
                    peak_full = sub_pf
                live = bypass | then_in
            else:
                else_live_out: Set[int] = set()
                then_live_out: Set[int] = set()
                for slot in live:
                    only_in_then = (slot in info.then_must_def) and (slot not in info.else_must_def)
                    only_in_else = (slot in info.else_must_def) and (slot not in info.then_must_def)
                    if not (only_in_then and slot not in info.defined_before):
                        else_live_out.add(slot)
                    if not (only_in_else and slot not in info.defined_before):
                        then_live_out.add(slot)
                # During `else`, `then`-lanes hold `live` (post-merge values).
                else_pinned = pinned | live
                else_in, e_ph, e_pf = _backward_liveness_peak(
                    node.else_nodes, else_live_out, else_pinned, region_info
                )
                # During `then`, `else`-lanes hold `else_in` (pre-if values read in `else`).
                then_pinned = pinned | else_in
                then_in, t_ph, t_pf = _backward_liveness_peak(
                    node.then_nodes, then_live_out, then_pinned, region_info
                )
                if e_ph > peak_half:
                    peak_half = e_ph
                if t_ph > peak_half:
                    peak_half = t_ph
                if e_pf > peak_full:
                    peak_full = e_pf
                if t_pf > peak_full:
                    peak_full = t_pf
                live = then_in | else_in
            cur_active = live | pinned
            if len(cur_active) > peak_half:
                peak_half = len(cur_active)
            cur_full = _count_regs_from_slots(cur_active)
            if cur_full > peak_full:
                peak_full = cur_full
            continue

        read_slots = _inst_gpr_slots(node.reads)
        write_slots = _inst_gpr_slots(node.writes)
        active: Set[int] = set(live)
        active.update(pinned)
        active.update(write_slots)
        if len(active) > peak_half:
            peak_half = len(active)
        active_full = _count_regs_from_slots(active)
        if active_full > peak_full:
            peak_full = active_full

        next_live: Set[int] = set()
        for slot in live:
            if slot not in write_slots:
                next_live.add(slot)
        next_live.update(read_slots)
        live = next_live

        after_active = live | pinned
        if len(after_active) > peak_half:
            peak_half = len(after_active)
        after_full = _count_regs_from_slots(after_active)
        if after_full > peak_full:
            peak_full = after_full

    return (live, peak_half, peak_full)


def _compute_liveness(
    cfg: CFG,
    sorted_starts: List[int],
    block_nodes: Dict[int, Tuple[BlockNode, ...]],
    reach_in: Dict[int, Dict[_TrackedSlot, Set[int]]],
) -> Dict[int, BlockLiveness]:
    use_map: Dict[int, Set[int]] = {}
    def_map: Dict[int, Set[int]] = {}
    live_in_map: Dict[int, Set[int]] = {}
    live_out_map: Dict[int, Set[int]] = {}
    region_info_by_block: Dict[int, Dict[int, _RegionLivenessInfo]] = {}

    for start in sorted_starts:
        entry_defined: Set[int] = set()
        for reg_file, slot in reach_in[start]:
            if reg_file == "r":
                entry_defined.add(slot)
        r_info: Dict[int, _RegionLivenessInfo] = {}
        up_use, must_def, _def_out = _summarize_liveness_nodes(
            block_nodes[start], entry_defined, r_info
        )
        region_info_by_block[start] = r_info
        use_map[start] = up_use
        def_map[start] = must_def
        live_in_map[start] = set(up_use)
        live_out_map[start] = set()

    changed = True
    while changed:
        changed = False
        for start in reversed(sorted_starts):
            block = cfg.blocks[start]
            new_out: Set[int] = set()
            for succ in block.successors:
                if succ in live_in_map:
                    new_out.update(live_in_map[succ])
            new_in: Set[int] = set(use_map[start])
            for slot in new_out:
                if slot not in def_map[start]:
                    new_in.add(slot)
            if new_out != live_out_map[start] or new_in != live_in_map[start]:
                live_out_map[start] = new_out
                live_in_map[start] = new_in
                changed = True

    result: Dict[int, BlockLiveness] = {}
    for start in sorted_starts:
        _live_in, peak_half, peak_full = _backward_liveness_peak(
            block_nodes[start], set(live_out_map[start]), set(), region_info_by_block[start]
        )
        result[start] = BlockLiveness(
            block_start=start,
            use_slots=tuple(sorted(use_map[start])),
            def_slots=tuple(sorted(def_map[start])),
            live_in=tuple(sorted(live_in_map[start])),
            live_out=tuple(sorted(live_out_map[start])),
            peak_half_regs=peak_half,
            peak_regs=peak_full,
        )
    return result


def _summarize_loop(
    cfg: CFG,
    loop: Loop,
    block_liveness: Dict[int, BlockLiveness],
) -> LoopSummary:
    inst_count = 0
    unknown_spans = 0
    total_bytes = 0
    raw_kind_counts: Dict[str, int] = {}
    raw_mnemonic_counts: Dict[str, int] = {}
    raw_subop_counts: Dict[str, int] = {}
    peak_half = 0
    peak_full = 0
    uniform_indices: Set[int] = set()

    for b_start in sorted(loop.blocks):
        if b_start not in cfg.blocks:
            raise ValueError(f"Loop header {loop.header:#x} references missing block {b_start:#x}")
        block = cfg.blocks[b_start]
        if b_start in block_liveness:
            bl = block_liveness[b_start]
            if bl.peak_half_regs > peak_half:
                peak_half = bl.peak_half_regs
            if bl.peak_regs > peak_full:
                peak_full = bl.peak_regs

        for inst in block.instructions:
            total_bytes += len(inst.raw)
            if inst.is_unknown:
                unknown_spans += 1
                continue
            inst_count += 1
            if inst.kind in raw_kind_counts:
                raw_kind_counts[inst.kind] += 1
            else:
                raw_kind_counts[inst.kind] = 1
            if inst.mnemonic in raw_mnemonic_counts:
                raw_mnemonic_counts[inst.mnemonic] += 1
            else:
                raw_mnemonic_counts[inst.mnemonic] = 1
            s_key = subop_label(inst)
            if s_key in raw_subop_counts:
                raw_subop_counts[s_key] += 1
            else:
                raw_subop_counts[s_key] = 1
            uniform_indices.update(_inst_uniform_indices(inst.reads))

    kind_counts: Dict[str, int] = {}
    for key in sorted(raw_kind_counts):
        kind_counts[key] = raw_kind_counts[key]

    mnemonic_counts: Dict[str, int] = {}
    for key in sorted(raw_mnemonic_counts):
        mnemonic_counts[key] = raw_mnemonic_counts[key]

    subop_counts: Dict[str, int] = {}
    for key in sorted(raw_subop_counts):
        subop_counts[key] = raw_subop_counts[key]

    live_in_half = 0
    if loop.header in block_liveness:
        live_in_half = len(block_liveness[loop.header].live_in)

    return LoopSummary(
        header=loop.header,
        back_edges=loop.back_edges,
        blocks=loop.blocks,
        instruction_count=inst_count,
        total_bytes=total_bytes,
        kind_counts=kind_counts,
        mnemonic_counts=mnemonic_counts,
        peak_half_regs=peak_half,
        peak_regs=peak_full,
        live_in_half_regs=live_in_half,
        uniform_regs_read=tuple(sorted(uniform_indices)),
        unknown_span_count=unknown_spans,
        subop_counts=subop_counts,
    )


def analyze_dataflow(cfg: CFG) -> DataflowResult:
    """Run reaching-definitions, liveness, register-pressure, and loop-mix analyses.

    Args:
        cfg: Control-flow graph built from a decoded kernel.

    Returns:
        Populated ``DataflowResult`` covering GPR half-slot def-use chains, per-block
        liveness/pressure, kernel-wide register footprint, and per-loop summaries.

    Raises:
        ValueError: If a loop references a block absent from ``cfg.blocks``.
    """
    sorted_starts = sorted(cfg.blocks.keys())

    all_gpr_slots: Set[int] = set()
    uniform_indices: Set[int] = set()
    sr_names: Set[str] = set()

    for start in sorted_starts:
        block = cfg.blocks[start]
        for inst in block.instructions:
            all_gpr_slots.update(_inst_gpr_slots(inst.reads))
            all_gpr_slots.update(_inst_gpr_slots(inst.writes))
            uniform_indices.update(_inst_uniform_indices(inst.reads))
            for reg in inst.reads:
                if reg.file == "sr":
                    sr_names.add(reg.format())

    max_gpr_index: Optional[int] = None
    if all_gpr_slots:
        highest = 0
        for slot in all_gpr_slots:
            reg_idx = slot >> 1
            if reg_idx > highest:
                highest = reg_idx
        max_gpr_index = highest

    block_nodes: Dict[int, Tuple[BlockNode, ...]] = {}
    for start in sorted_starts:
        block_nodes[start] = build_predicated_block_nodes(cfg.blocks[start].instructions)

    def_use_edges, reach_in = _compute_reaching_defs(cfg, sorted_starts, block_nodes)
    block_liveness = _compute_liveness(cfg, sorted_starts, block_nodes, reach_in)

    peak_half_regs = 0
    peak_regs = 0
    for start in sorted_starts:
        bl = block_liveness[start]
        if bl.peak_half_regs > peak_half_regs:
            peak_half_regs = bl.peak_half_regs
        if bl.peak_regs > peak_regs:
            peak_regs = bl.peak_regs

    loop_summaries: List[LoopSummary] = []
    for loop in cfg.loops:
        loop_summaries.append(_summarize_loop(cfg, loop, block_liveness))

    return DataflowResult(
        blocks=block_liveness,
        def_use_edges=def_use_edges,
        peak_half_regs=peak_half_regs,
        peak_regs=peak_regs,
        max_gpr_index=max_gpr_index,
        uniform_regs_read=tuple(sorted(uniform_indices)),
        sr_names_read=tuple(sorted(sr_names)),
        loop_summaries=tuple(loop_summaries),
    )


def format_dataflow(cfg: CFG, df: DataflowResult) -> str:
    """Format dataflow, liveness, register-pressure, and loop summaries as text.

    Args:
        cfg: Control-flow graph matching ``df``.
        df: Dataflow analysis result.

    Returns:
        Multi-line human-readable report.
    """
    max_gpr_str = f"r{df.max_gpr_index}" if df.max_gpr_index is not None else "none"
    sr_str = ", ".join(df.sr_names_read) if df.sr_names_read else "none"

    lines: List[str] = [
        "DATAFLOW SUMMARY:",
        (
            f"  peak_half_regs={df.peak_half_regs} peak_regs={df.peak_regs}"
            f" max_gpr={max_gpr_str} def_use_edges={len(df.def_use_edges)}"
        ),
        f"  uniforms_read={_format_uniforms(df.uniform_regs_read)}",
        f"  special_regs_read={sr_str}",
        "",
        "BLOCK LIVENESS:",
    ]

    for start in sorted(cfg.blocks.keys()):
        bl = df.blocks[start]
        lines.append(
            f"  BB_0x{start:04x}: peak_half={bl.peak_half_regs} peak_regs={bl.peak_regs}"
            f" | live_in=[{_format_slots(bl.live_in)}]"
            f" | live_out=[{_format_slots(bl.live_out)}]"
        )

    if df.loop_summaries:
        lines.append("")
        lines.append("LOOP SUMMARIES:")
        for summary in df.loop_summaries:
            blk_str = ", ".join(f"BB_0x{b:04x}" for b in summary.blocks)
            back_str = ", ".join(f"BB_0x{b:04x}" for b in summary.back_edges)
            kind_parts: List[str] = []
            for key in summary.kind_counts:
                kind_parts.append(f"{key}={summary.kind_counts[key]}")
            mnem_parts: List[str] = []
            for key in summary.mnemonic_counts:
                mnem_parts.append(f"{key}={summary.mnemonic_counts[key]}")
            subop_parts: List[str] = []
            for key in summary.subop_counts:
                subop_parts.append(f"{key}={summary.subop_counts[key]}")
            lines.append(
                f"  LOOP header=BB_0x{summary.header:04x} blocks=[{blk_str}] back_edges=[{back_str}]"
            )
            lines.append(
                f"    insts={summary.instruction_count} bytes={summary.total_bytes}"
                f" peak_half={summary.peak_half_regs} peak_regs={summary.peak_regs}"
                f" live_in_half={summary.live_in_half_regs}"
            )
            lines.append(f"    kinds={{{', '.join(kind_parts)}}}")
            lines.append(f"    mnemonics={{{', '.join(mnem_parts)}}}")
            if subop_parts:
                lines.append(f"    subops={{{', '.join(subop_parts)}}}")
            lines.append(f"    uniforms_read={_format_uniforms(summary.uniform_regs_read)}")

    return "\n".join(lines)


def _escape_dot_label(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _format_dot_node(
    block: BasicBlock,
    df: Optional[DataflowResult],
    sb: Optional["ScoreboardResult"] = None,
) -> str:
    label_lines: List[str] = [f"BB_0x{block.start:04x}"]
    if df is not None and block.start in df.blocks:
        bl = df.blocks[block.start]
        label_lines.append(
            f"peak_half={bl.peak_half_regs} peak_regs={bl.peak_regs}"
            f" live_in={len(bl.live_in)} live_out={len(bl.live_out)}"
        )
    has_high_stall = False
    if sb is not None and block.start in sb.blocks:
        bs = sb.blocks[block.start]
        min_s = str(bs.min_distance) if bs.min_distance is not None else "none"
        label_lines.append(
            f"async={bs.async_producers} waits={bs.wait_points}"
            f" min_dist={min_s} high_stalls={bs.high_stall_count}"
        )
        has_high_stall = bs.high_stall_count > 0
    for inst in block.instructions:
        op = f" {inst.operands}" if inst.operands else ""
        label_lines.append(f"0x{inst.offset:04x}: {inst.mnemonic}{op}")
    escaped_lines: List[str] = []
    for line in label_lines:
        escaped_lines.append(_escape_dot_label(line))
    joined = "\\l".join(escaped_lines) + "\\l"
    if has_high_stall:
        return f'bb_0x{block.start:04x} [color="orange", penwidth=2, label="{joined}"];'
    return f'bb_0x{block.start:04x} [label="{joined}"];'


def format_cfg_dot(
    cfg: CFG,
    df: Optional[DataflowResult] = None,
    sb: Optional["ScoreboardResult"] = None,
    uniform_labels: Optional[Dict[int, str]] = None,
) -> str:
    """Format the CFG (and optional dataflow/scoreboard annotations) as Graphviz DOT.

    Args:
        cfg: Control-flow graph to render.
        df: Optional dataflow result used to annotate block nodes and loop clusters.
        sb: Optional scoreboard result used to annotate stall metrics on blocks and loops.
        uniform_labels: Optional mapping from 32-bit uniform register index to binding name.

    Returns:
        Valid Graphviz ``digraph cfg`` string.
    """
    summary_by_header: Dict[int, LoopSummary] = {}
    if df is not None:
        for summary in df.loop_summaries:
            summary_by_header[summary.header] = summary

    stall_by_header: Dict[int, "LoopStallSummary"] = {}
    if sb is not None:
        for ls in sb.loop_summaries:
            stall_by_header[ls.header] = ls

    back_edge_pairs: Set[Tuple[int, int]] = set()
    for loop in cfg.loops:
        for src in loop.back_edges:
            back_edge_pairs.add((src, loop.header))

    lines: List[str] = [
        "digraph cfg {",
        "  rankdir=TB;",
        '  node [shape=box, fontname="Courier", fontsize=10];',
        "",
    ]

    for start in sorted(cfg.blocks.keys()):
        lines.append(f"  {_format_dot_node(cfg.blocks[start], df, sb)}")

    if cfg.loops:
        # Place each block into its innermost loop cluster so Graphviz clusters
        # remain disjoint and valid even for nested loops.
        loops_by_size = sorted(cfg.loops, key=lambda lp: (len(lp.blocks), lp.header))
        assigned_blocks: Set[int] = set()
        for loop in loops_by_size:
            cluster_blocks: List[int] = []
            for b_start in loop.blocks:
                if b_start not in assigned_blocks:
                    cluster_blocks.append(b_start)
                    assigned_blocks.add(b_start)
            if not cluster_blocks:
                continue
            lines.append("")
            lines.append(f"  subgraph cluster_loop_0x{loop.header:04x} {{")
            lines.append('    color="blue";')
            lines.append('    style="dashed";')
            lbl_parts: List[str] = [f"Loop 0x{loop.header:04x}"]
            detail_parts: List[str] = []
            if loop.header in summary_by_header:
                sm = summary_by_header[loop.header]
                detail_parts.append(f"{sm.instruction_count} insts")
                detail_parts.append(f"peak_regs={sm.peak_regs}")
            else:
                detail_parts.append(f"{len(loop.blocks)} blocks")
            if loop.header in stall_by_header:
                ls = stall_by_header[loop.header]
                min_s = str(ls.min_distance) if ls.min_distance is not None else "none"
                detail_parts.append(f"waits={ls.wait_points}")
                detail_parts.append(f"min_dist={min_s}")
                detail_parts.append(f"high_stalls={ls.high_stall_count}")
            cluster_lbl = f"{lbl_parts[0]} ({', '.join(detail_parts)})"
            lines.append(f'    label="{_escape_dot_label(cluster_lbl)}";')
            for b_start in sorted(cluster_blocks):
                lines.append(f"    bb_0x{b_start:04x};")
            lines.append("  }")

    lines.append("")
    for start in sorted(cfg.blocks.keys()):
        block = cfg.blocks[start]
        for succ in block.successors:
            cond_label = cfg.edge_label(start, succ, uniform_labels=uniform_labels)
            attrs: List[str] = []
            if (start, succ) in back_edge_pairs:
                attrs.append('color="red"')
                attrs.append('style="bold"')
            if cond_label:
                attrs.append(f'label="{_escape_dot_label(cond_label)}"')
            if attrs:
                lines.append(f"  bb_0x{start:04x} -> bb_0x{succ:04x} [{', '.join(attrs)}];")
            else:
                lines.append(f"  bb_0x{start:04x} -> bb_0x{succ:04x};")

    lines.append("}")
    return "\n".join(lines)


def _inst_to_dict(inst: Instruction) -> Dict[str, object]:
    reads_list: List[Dict[str, object]] = []
    for reg in inst.reads:
        reads_list.append(reg.to_dict())
    writes_list: List[Dict[str, object]] = []
    for reg in inst.writes:
        writes_list.append(reg.to_dict())
    imm_list: List[Dict[str, object]] = []
    for imm in inst.immediates:
        imm_list.append(imm.to_dict())

    return {
        "offset": inst.offset,
        "raw": inst.raw.hex(),
        "mnemonic": inst.mnemonic,
        "subop": inst.subop,
        "operands": inst.operands,
        "kind": inst.kind,
        "branch_target": inst.branch_target,
        "is_unknown": inst.is_unknown,
        "note": inst.note,
        "reads": reads_list,
        "writes": writes_list,
        "immediates": imm_list,
        "sync": inst.sync.to_dict() if inst.sync is not None else None,
    }


def to_json_dict(
    binary: KernelBinary,
    result: DecodeResult,
    cfg: CFG,
    df: DataflowResult,
    metadata: Optional[PipelineMetadata] = None,
    preamble: Optional[PreambleSummary] = None,
    scoreboard: Optional["ScoreboardResult"] = None,
) -> Dict[str, object]:
    """Serialize disassembly, CFG, dataflow, and optional metadata/preamble/scoreboard to JSON.

    Args:
        binary: Extracted ``KernelBinary`` metadata.
        result: Decoded instruction stream result.
        cfg: Control-flow graph for ``result``.
        df: Dataflow analysis for ``cfg``.
        metadata: Optional extracted ``PipelineMetadata``.
        preamble: Optional decoded ``PreambleSummary``.
        scoreboard: Optional ``ScoreboardResult``.

    Returns:
        Dictionary suitable for ``json.dumps``.
    """
    instructions_list: List[Dict[str, object]] = []
    for inst in result.instructions:
        instructions_list.append(_inst_to_dict(inst))

    bad_branches: List[Dict[str, int]] = []
    for src_off, dst_off in result.invalid_branch_targets:
        bad_branches.append({"source_offset": src_off, "target_offset": dst_off})

    cfg_blocks: List[Dict[str, object]] = []
    for start in sorted(cfg.blocks.keys()):
        block = cfg.blocks[start]
        inst_offsets: List[int] = []
        for inst in block.instructions:
            inst_offsets.append(inst.offset)
        cfg_blocks.append(
            {
                "start": block.start,
                "end": block.end,
                "instruction_offsets": inst_offsets,
                "predecessors": list(block.predecessors),
                "successors": list(block.successors),
            }
        )

    cfg_loops: List[Dict[str, object]] = []
    for loop in cfg.loops:
        cfg_loops.append(
            {
                "header": loop.header,
                "back_edges": list(loop.back_edges),
                "blocks": list(loop.blocks),
            }
        )

    df_blocks: List[Dict[str, object]] = []
    for start in sorted(df.blocks.keys()):
        bl = df.blocks[start]
        df_blocks.append(
            {
                "block_start": bl.block_start,
                "use_slots": [_format_slot(slot) for slot in bl.use_slots],
                "def_slots": [_format_slot(slot) for slot in bl.def_slots],
                "live_in_slots": [_format_slot(slot) for slot in bl.live_in],
                "live_out_slots": [_format_slot(slot) for slot in bl.live_out],
                "peak_half_regs": bl.peak_half_regs,
                "peak_regs": bl.peak_regs,
            }
        )

    df_edges: List[Dict[str, object]] = []
    for edge in df.def_use_edges:
        df_edges.append(
            {
                "def_offset": edge.def_offset,
                "use_offset": edge.use_offset,
                "half_slot": edge.half_slot,
                "reg": _format_slot(edge.half_slot, edge.file),
            }
        )

    kernel_scope = count_instructions(result.instructions, label="kernel")

    df_loops: List[Dict[str, object]] = []
    for summary in df.loop_summaries:
        df_loops.append(
            {
                "header": summary.header,
                "back_edges": list(summary.back_edges),
                "blocks": list(summary.blocks),
                "instruction_count": summary.instruction_count,
                "unknown_span_count": summary.unknown_span_count,
                "total_bytes": summary.total_bytes,
                "kind_counts": summary.kind_counts,
                "mnemonic_counts": summary.mnemonic_counts,
                "subop_counts": summary.subop_counts,
                "peak_half_regs": summary.peak_half_regs,
                "peak_regs": summary.peak_regs,
                "live_in_half_regs": summary.live_in_half_regs,
                "uniform_regs_read": list(summary.uniform_regs_read),
            }
        )

    payload: Dict[str, object] = {
        "binary": {
            "source_path": binary.source_path,
            "name": binary.name,
            "kernel_index": binary.kernel_index,
            "arch": binary.arch,
            "main_offset": binary.main_offset,
            "sha256": binary.sha256,
            "text_bytes": len(binary.text),
        },
        "decode": {
            "arch": result.arch,
            "main_offset": result.main_offset,
            "total_bytes": result.total_bytes,
            "decoded_bytes": result.decoded_bytes,
            "unknown_bytes": result.unknown_bytes,
            "coverage_pct": result.coverage_pct,
            "instruction_count": result.decoded_instruction_count,
            "unknown_span_count": result.unknown_span_count,
            "kind_counts": kernel_scope.kind_counts(),
            "mnemonic_counts": kernel_scope.mnemonic_counts(),
            "subop_counts": kernel_scope.subop_counts(),
            "invalid_branch_targets": bad_branches,
        },
        "instructions": instructions_list,
        "cfg": {
            "entry": cfg.entry,
            "blocks": cfg_blocks,
            "loops": cfg_loops,
        },
        "dataflow": {
            "peak_half_regs": df.peak_half_regs,
            "peak_regs": df.peak_regs,
            "max_gpr_index": df.max_gpr_index,
            "uniform_regs_read": list(df.uniform_regs_read),
            "sr_names_read": list(df.sr_names_read),
            "blocks": df_blocks,
            "def_use_edges": df_edges,
            "loop_summaries": df_loops,
        },
    }
    if metadata is not None:
        payload["metadata"] = metadata_to_dict(metadata)
    if preamble is not None:
        payload["preamble"] = preamble_to_dict(preamble)
    if scoreboard is not None:
        from agx_disasm.scoreboard import scoreboard_to_dict

        payload["scoreboard"] = scoreboard_to_dict(scoreboard)
    return payload
