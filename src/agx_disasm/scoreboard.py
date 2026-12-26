"""Scoreboard, async wait, barrier drain, and stall analysis for AGX CFGs."""

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Literal, Optional, Set, Tuple

from agx_disasm.cfg import BlockNode, CFG, Loop, PredicatedRegion, build_predicated_block_nodes
from agx_disasm.dataflow import DataflowResult, analyze_dataflow
from agx_disasm.decoder import Instruction
from agx_disasm.isa.base import AsyncDomain, SyncInfo


StallSeverity = Literal["none", "low", "medium", "high"]

_ASYNC_STORE_DOMAINS: Dict[str, AsyncDomain] = {
    "device_store": "device",
    "threadgroup_store": "threadgroup",
    "local_store": "local",
}


@dataclass(frozen=True)
class AsyncDependency:
    """Producer-to-consumer latency and wait relationship for one async instruction.

    Attributes:
        producer_offset: Byte offset of the async producer instruction.
        consumer_offset: Byte offset of the consuming instruction.
        producer_mnemonic: Mnemonic of the producer instruction.
        consumer_mnemonic: Mnemonic of the consumer instruction.
        async_domain: Async domain (``"device"``, ``"threadgroup"``, ``"local"``,
            ``"atomic"``, ``"mma"``, or ``"move"``).
        registers: Formatted register names carried from producer to consumer.
        inst_distance: Shortest count of instructions strictly between producer and consumer.
        alu_between: Minimum independent non-async ALU instructions between producer and consumer.
        has_explicit_wait: True if the consumer or an intervening wait point carried wait bits.
        wait_offset: Byte offset where the wait occurred, if any.
        barrier_between: True if a barrier drained between producer and consumer.
        cross_block: True if producer and consumer lie in different basic blocks.
        loop_carried: True if the reaching path crossed a natural loop back-edge.
        severity: Heuristic stall risk (``"none"``, ``"low"``, ``"medium"``, ``"high"``).
        producer_slot: Optional scoreboard slot tag decoded on the producer instruction.
    """

    producer_offset: int
    consumer_offset: int
    producer_mnemonic: str
    consumer_mnemonic: str
    async_domain: AsyncDomain
    registers: Tuple[str, ...]
    inst_distance: int
    alu_between: int
    has_explicit_wait: bool
    wait_offset: Optional[int]
    barrier_between: bool
    cross_block: bool
    loop_carried: bool
    severity: StallSeverity
    producer_slot: Optional[int] = None


@dataclass(frozen=True)
class BarrierDrain:
    """Summary of one barrier instruction and the async ops pending before it.

    Attributes:
        offset: Byte offset of the barrier instruction.
        block_start: Start byte offset of the containing basic block.
        scope: Barrier scope (e.g. ``"threadgroup"``).
        mem_flags: Memory fence domains (e.g. ``("device",)``, ``("threadgroup",)``).
        pending_async_count: Number of un-drained async producers active on barrier entry.
        pending_domains: Sorted tuple of active async domains entering the barrier.
    """

    offset: int
    block_start: int
    scope: str
    mem_flags: Tuple[str, ...]
    pending_async_count: int
    pending_domains: Tuple[str, ...]


@dataclass(frozen=True)
class BlockStallSummary:
    """Per-basic-block scoreboard and stall summary.

    Attributes:
        block_start: Start byte offset of the basic block.
        async_producers: Number of async producer instructions in this block.
        wait_points: Number of instructions carrying verified wait bits in this block.
        barrier_count: Number of barrier instructions in this block.
        max_in_flight: Peak simultaneously un-drained async producers observed in this block.
        min_distance: Minimum ``inst_distance`` among dependencies consumed in this block, or None.
        avg_distance: Mean ``inst_distance`` among dependencies consumed in this block, or None.
        high_stall_count: Number of ``severity == "high"`` dependencies consumed in this block.
        dependencies: Tuple of :class:`AsyncDependency` records consumed in this block.
    """

    block_start: int
    async_producers: int
    wait_points: int
    barrier_count: int
    max_in_flight: int
    min_distance: Optional[int]
    avg_distance: Optional[float]
    high_stall_count: int
    dependencies: Tuple[AsyncDependency, ...]


@dataclass(frozen=True)
class LoopStallSummary:
    """Per-natural-loop scoreboard and stall summary.

    Attributes:
        header: Byte offset of the loop header basic block.
        blocks: Sorted tuple of basic block offsets in the loop.
        async_producers: Total async producers across loop blocks.
        wait_points: Total wait-bearing instructions across loop blocks.
        barrier_count: Total barriers across loop blocks.
        max_in_flight: Maximum ``max_in_flight`` across loop blocks.
        min_distance: Minimum ``inst_distance`` consumed inside the loop, or None.
        avg_distance: Mean ``inst_distance`` consumed inside the loop, or None.
        high_stall_count: Total high-severity stalls consumed inside the loop.
        loop_carried_deps: Count of dependencies inside the loop that cross a back-edge.
    """

    header: int
    blocks: Tuple[int, ...]
    async_producers: int
    wait_points: int
    barrier_count: int
    max_in_flight: int
    min_distance: Optional[int]
    avg_distance: Optional[float]
    high_stall_count: int
    loop_carried_deps: int


@dataclass(frozen=True)
class ScoreboardResult:
    """Complete scoreboard, wait, barrier, and stall analysis for a CFG.

    Attributes:
        blocks: Mapping from basic block start offset to :class:`BlockStallSummary`.
        loop_summaries: Tuple of :class:`LoopStallSummary` entries ordered by header offset.
        dependencies: Ordered tuple of all :class:`AsyncDependency` links.
        barriers: Ordered tuple of all :class:`BarrierDrain` points.
        total_async_producers: Total async producer instructions in the CFG.
        total_wait_points: Total instructions with explicit wait bits in the CFG.
        total_barriers: Total barrier instructions in the CFG.
        max_in_flight: Kernel-wide peak simultaneously un-drained async producers.
        high_stall_count: Kernel-wide count of ``severity == "high"`` dependencies.
    """

    blocks: Dict[int, BlockStallSummary]
    loop_summaries: Tuple[LoopStallSummary, ...]
    dependencies: Tuple[AsyncDependency, ...]
    barriers: Tuple[BarrierDrain, ...]
    total_async_producers: int
    total_wait_points: int
    total_barriers: int
    max_in_flight: int
    high_stall_count: int


@dataclass(frozen=True)
class _InFlightState:
    producer_offset: int
    producer_block: int
    domain: AsyncDomain
    producer_slot: Optional[int]
    inst_distance: int
    alu_between: int
    wait_offset: Optional[int]
    barrier_between: bool
    crossed_back_edges: Tuple[Tuple[int, int], ...]
    stall_charged: bool = False
    is_store: bool = False
    live_reg_slots: FrozenSet[Tuple[str, int]] = frozenset()


def _inst_written_slots(inst: Instruction) -> FrozenSet[Tuple[str, int]]:
    slots: Set[Tuple[str, int]] = set()
    for reg in inst.writes:
        if reg.file in ("r", "s"):
            for hs in reg.half_slots():
                slots.add((reg.file, hs))
    return frozenset(slots)


def _format_half_slot(file: str, slot: int) -> str:
    reg = slot >> 1
    suffix = "h" if (slot & 1) != 0 else "l"
    return f"{file}{reg}{suffix}"


def _classify_severity(
    alu_between: int,
    has_explicit_wait: bool,
    barrier_between: bool,
    already_drained: bool = False,
) -> StallSeverity:
    if barrier_between or already_drained:
        return "none"
    if alu_between == 0:
        return "high" if has_explicit_wait else "medium"
    if alu_between <= 3:
        return "medium"
    return "low"


def _path_rank(entry: _InFlightState) -> Tuple[int, int, int, Tuple[Tuple[int, int], ...]]:
    return (
        entry.inst_distance,
        entry.alu_between,
        len(entry.crossed_back_edges),
        entry.crossed_back_edges,
    )


def _merge_entry(a: _InFlightState, b: _InFlightState) -> _InFlightState:
    # Must-wait join semantics: a producer is guaranteed drained at a merge point
    # only when every incoming path has already waited on it. Keep distance and
    # back-edge witnesses paired from the shortest path so same-iteration paths
    # never inherit loop_carried from a strictly longer back-edge path.
    wait_off: Optional[int]
    if a.wait_offset is not None and b.wait_offset is not None:
        wait_off = min(a.wait_offset, b.wait_offset)
    else:
        wait_off = None

    primary = a if _path_rank(a) <= _path_rank(b) else b

    return _InFlightState(
        producer_offset=a.producer_offset,
        producer_block=a.producer_block,
        domain=a.domain,
        producer_slot=a.producer_slot,
        inst_distance=primary.inst_distance,
        alu_between=primary.alu_between,
        wait_offset=wait_off,
        barrier_between=a.barrier_between and b.barrier_between,
        crossed_back_edges=primary.crossed_back_edges,
        stall_charged=a.stall_charged and b.stall_charged,
        is_store=a.is_store,
        live_reg_slots=a.live_reg_slots | b.live_reg_slots,
    )


def _merge_state_maps(
    target: Dict[int, _InFlightState],
    incoming: Dict[int, _InFlightState],
    edge_pair: Tuple[int, int],
    back_edges: Set[Tuple[int, int]],
) -> bool:
    changed = False
    is_back_edge = edge_pair in back_edges
    for prod_off, entry in incoming.items():
        # Do not carry already barrier-drained states across back-edges endlessly.
        if entry.barrier_between and is_back_edge:
            continue
        if is_back_edge and edge_pair not in entry.crossed_back_edges:
            edges = tuple(sorted(set(entry.crossed_back_edges) | {edge_pair}))
            adjusted = _InFlightState(
                producer_offset=entry.producer_offset,
                producer_block=entry.producer_block,
                domain=entry.domain,
                producer_slot=entry.producer_slot,
                inst_distance=entry.inst_distance,
                alu_between=entry.alu_between,
                wait_offset=entry.wait_offset,
                barrier_between=entry.barrier_between,
                crossed_back_edges=edges,
                stall_charged=entry.stall_charged,
                is_store=entry.is_store,
                live_reg_slots=entry.live_reg_slots,
            )
        else:
            adjusted = entry

        if prod_off in target:
            merged = _merge_entry(target[prod_off], adjusted)
            if merged != target[prod_off]:
                target[prod_off] = merged
                changed = True
        else:
            target[prod_off] = adjusted
            changed = True
    return changed


def _merge_predicated_states(
    state_a: Dict[int, _InFlightState],
    state_b: Dict[int, _InFlightState],
) -> Dict[int, _InFlightState]:
    """Merge two predicated branch states using must-wait join for shared producers."""
    merged: Dict[int, _InFlightState] = {}
    for prod_off, entry in state_a.items():
        if prod_off in state_b:
            merged[prod_off] = _merge_entry(entry, state_b[prod_off])
        else:
            merged[prod_off] = entry
    for prod_off, entry in state_b.items():
        if prod_off not in merged:
            merged[prod_off] = entry
    return merged


def _is_independent_hiding_alu(inst: Instruction) -> bool:
    if inst.kind != "alu":
        return False
    if inst.sync is not None and (
        inst.sync.is_async_producer
        or inst.sync.wait_mask != 0
        or bool(inst.sync.wait_slots)
    ):
        return False
    return True


def _wait_drains_entry(sync: Optional[SyncInfo], entry: _InFlightState) -> bool:
    """Return True if ``sync`` drains the in-flight producer ``entry``.

    When ``sync.wait_slots`` names specific scoreboard slots, only producers
    tagged with one of those slots are drained; untagged producers (such as
    ``mma``, async stores, or instructions without a decoded scoreboard slot)
    are not drained by an unrelated slot-specific wait. An unmasked/generic
    wait carrying ``wait_mask != 0`` without decoded ``wait_slots`` drains any
    non-store in-flight producer conservatively.
    """
    if sync is None or entry.is_store:
        return False
    if sync.wait_mask == 0 and not sync.wait_slots:
        return False
    if sync.wait_slots:
        if entry.producer_slot is None:
            return False
        return entry.producer_slot in sync.wait_slots
    return True


def _active_in_flight_count(state: Dict[int, _InFlightState]) -> int:
    """Count simultaneously un-drained scoreboard-slot-backed async producers."""
    count = 0
    for entry in state.values():
        if (
            entry.producer_slot is not None
            and not entry.barrier_between
            and entry.wait_offset is None
        ):
            count += 1
    return count


def _mark_stall_charged(
    state: Dict[int, _InFlightState],
    prod_off: int,
    wait_off: int,
    producer_slot: Optional[int],
) -> None:
    """Mark ``prod_off`` and any sibling entries sharing ``(wait_off, producer_slot)`` charged."""
    for key, entry in list(state.items()):
        same_event = (
            key == prod_off
            or (
                entry.wait_offset == wait_off
                and entry.producer_slot == producer_slot
            )
        )
        if same_event and not entry.stall_charged:
            state[key] = _InFlightState(
                producer_offset=entry.producer_offset,
                producer_block=entry.producer_block,
                domain=entry.domain,
                producer_slot=entry.producer_slot,
                inst_distance=entry.inst_distance,
                alu_between=entry.alu_between,
                wait_offset=entry.wait_offset,
                barrier_between=entry.barrier_between,
                crossed_back_edges=entry.crossed_back_edges,
                stall_charged=True,
                is_store=entry.is_store,
                live_reg_slots=entry.live_reg_slots,
            )


def _transfer_nodes(
    block_start: int,
    nodes: Tuple[BlockNode, ...],
    in_state: Dict[int, _InFlightState],
    inst_by_offset: Dict[int, Instruction],
    df: DataflowResult,
    loops: Tuple[Loop, ...],
    record_outputs: bool,
) -> Tuple[
    Dict[int, _InFlightState],
    int,
    int,
    int,
    int,
    List[AsyncDependency],
    List[BarrierDrain],
]:
    state: Dict[int, _InFlightState] = dict(in_state)
    async_producers = 0
    wait_points = 0
    barrier_count = 0
    max_in_flight = _active_in_flight_count(state)
    deps: List[AsyncDependency] = []
    barriers: List[BarrierDrain] = []

    for node in nodes:
        if isinstance(node, PredicatedRegion):
            pre = dict(state)
            if node.is_unmatched_else:
                state, ap, wp, bc, sub_mif, sub_deps, sub_bars = _transfer_nodes(
                    block_start=block_start,
                    nodes=node.then_nodes,
                    in_state=pre,
                    inst_by_offset=inst_by_offset,
                    df=df,
                    loops=loops,
                    record_outputs=record_outputs,
                )
                async_producers += ap
                wait_points += wp
                barrier_count += bc
                if sub_mif > max_in_flight:
                    max_in_flight = sub_mif
                deps.extend(sub_deps)
                barriers.extend(sub_bars)
            elif node.else_nodes is None:
                then_out, ap, wp, bc, sub_mif, sub_deps, sub_bars = _transfer_nodes(
                    block_start=block_start,
                    nodes=node.then_nodes,
                    in_state=dict(pre),
                    inst_by_offset=inst_by_offset,
                    df=df,
                    loops=loops,
                    record_outputs=record_outputs,
                )
                async_producers += ap
                wait_points += wp
                barrier_count += bc
                if sub_mif > max_in_flight:
                    max_in_flight = sub_mif
                deps.extend(sub_deps)
                barriers.extend(sub_bars)
                state = _merge_predicated_states(pre, then_out)
            else:
                then_out, t_ap, t_wp, t_bc, t_mif, t_deps, t_bars = _transfer_nodes(
                    block_start=block_start,
                    nodes=node.then_nodes,
                    in_state=dict(pre),
                    inst_by_offset=inst_by_offset,
                    df=df,
                    loops=loops,
                    record_outputs=record_outputs,
                )
                else_out, e_ap, e_wp, e_bc, e_mif, e_deps, e_bars = _transfer_nodes(
                    block_start=block_start,
                    nodes=node.else_nodes,
                    in_state=dict(pre),
                    inst_by_offset=inst_by_offset,
                    df=df,
                    loops=loops,
                    record_outputs=record_outputs,
                )
                async_producers += t_ap + e_ap
                wait_points += t_wp + e_wp
                barrier_count += t_bc + e_bc
                if t_mif > max_in_flight:
                    max_in_flight = t_mif
                if e_mif > max_in_flight:
                    max_in_flight = e_mif
                deps.extend(t_deps)
                deps.extend(e_deps)
                barriers.extend(t_bars)
                barriers.extend(e_bars)
                state = _merge_predicated_states(then_out, else_out)
            active_now = _active_in_flight_count(state)
            if active_now > max_in_flight:
                max_in_flight = active_now
            continue

        inst = node
        sync = inst.sync
        is_producer = sync is not None and sync.is_async_producer
        has_wait = sync is not None and (sync.wait_mask != 0 or bool(sync.wait_slots))
        is_barrier = sync is not None and sync.is_barrier

        if is_producer:
            async_producers += 1
        if has_wait:
            wait_points += 1
        if is_barrier:
            barrier_count += 1

        slots_by_prod: Dict[int, List[Tuple[str, int]]] = {}
        for edge in df.defs_for(inst.offset):
            if edge.def_offset not in slots_by_prod:
                slots_by_prod[edge.def_offset] = []
            slots_by_prod[edge.def_offset].append((edge.file, edge.half_slot))

        consumed_waited_prods: Set[int] = set()
        consumed_waited_slots: Set[Optional[int]] = set()
        prior_waits_to_charge: List[Tuple[int, int, Optional[int]]] = []

        for prod_off in sorted(slots_by_prod):
            if prod_off not in state or prod_off not in inst_by_offset:
                continue
            prod_inst = inst_by_offset[prod_off]
            if prod_inst.sync is None or not prod_inst.sync.is_async_producer:
                continue
            entry = state[prod_off]
            if entry.is_store:
                continue

            waited_earlier = entry.wait_offset is not None
            drains_here = (not waited_earlier) and _wait_drains_entry(sync, entry)
            if waited_earlier:
                wait_off: Optional[int] = entry.wait_offset
            elif drains_here:
                wait_off = inst.offset
            else:
                wait_off = None

            already_charged = entry.stall_charged
            explicit_wait = wait_off is not None

            if drains_here:
                consumed_waited_prods.add(prod_off)
                consumed_waited_slots.add(entry.producer_slot)
            elif waited_earlier and not already_charged and not entry.barrier_between and wait_off is not None:
                prior_waits_to_charge.append((prod_off, wait_off, entry.producer_slot))

            if record_outputs:
                reg_labels = tuple(
                    _format_half_slot(reg_file, slot)
                    for reg_file, slot in sorted(set(slots_by_prod[prod_off]))
                )
                cross_block = entry.producer_block != block_start
                loop_carried = False
                for loop in loops:
                    if entry.producer_block in loop.blocks and block_start in loop.blocks:
                        for src_blk, dst_blk in entry.crossed_back_edges:
                            if dst_blk == loop.header and src_blk in loop.back_edges:
                                loop_carried = True
                                break
                    if loop_carried:
                        break

                severity = _classify_severity(
                    alu_between=entry.alu_between,
                    has_explicit_wait=explicit_wait,
                    barrier_between=entry.barrier_between,
                    already_drained=already_charged,
                )
                deps.append(
                    AsyncDependency(
                        producer_offset=prod_off,
                        consumer_offset=inst.offset,
                        producer_mnemonic=prod_inst.mnemonic,
                        consumer_mnemonic=inst.mnemonic,
                        async_domain=entry.domain,
                        registers=reg_labels,
                        inst_distance=entry.inst_distance,
                        alu_between=entry.alu_between,
                        has_explicit_wait=explicit_wait,
                        wait_offset=wait_off,
                        barrier_between=entry.barrier_between,
                        cross_block=cross_block,
                        loop_carried=loop_carried,
                        severity=severity,
                        producer_slot=entry.producer_slot,
                    )
                )

        for prod_off, wait_off, prod_slot in prior_waits_to_charge:
            _mark_stall_charged(state, prod_off, wait_off, prod_slot)

        if is_barrier and sync is not None:
            pending_cnt = 0
            domains: Set[str] = set()
            for entry in state.values():
                if (
                    (entry.producer_slot is not None or entry.is_store)
                    and not entry.barrier_between
                    and entry.wait_offset is None
                ):
                    pending_cnt += 1
                    if entry.domain:
                        domains.add(entry.domain)
            if record_outputs:
                barriers.append(
                    BarrierDrain(
                        offset=inst.offset,
                        block_start=block_start,
                        scope=sync.barrier_scope,
                        mem_flags=sync.barrier_mem_flags,
                        pending_async_count=pending_cnt,
                        pending_domains=tuple(sorted(domains)),
                    )
                )
            for prod_off, entry in list(state.items()):
                state[prod_off] = _InFlightState(
                    producer_offset=entry.producer_offset,
                    producer_block=entry.producer_block,
                    domain=entry.domain,
                    producer_slot=entry.producer_slot,
                    inst_distance=entry.inst_distance,
                    alu_between=entry.alu_between,
                    wait_offset=entry.wait_offset if entry.wait_offset is not None else inst.offset,
                    barrier_between=True,
                    crossed_back_edges=entry.crossed_back_edges,
                    stall_charged=True,
                    is_store=entry.is_store,
                    live_reg_slots=entry.live_reg_slots,
                )

        if has_wait:
            for prod_off, entry in list(state.items()):
                if entry.wait_offset is None and _wait_drains_entry(sync, entry):
                    charged_now = (
                        prod_off in consumed_waited_prods
                        or entry.producer_slot in consumed_waited_slots
                    )
                    state[prod_off] = _InFlightState(
                        producer_offset=entry.producer_offset,
                        producer_block=entry.producer_block,
                        domain=entry.domain,
                        producer_slot=entry.producer_slot,
                        inst_distance=entry.inst_distance,
                        alu_between=entry.alu_between,
                        wait_offset=inst.offset,
                        barrier_between=entry.barrier_between,
                        crossed_back_edges=entry.crossed_back_edges,
                        stall_charged=charged_now,
                        is_store=entry.is_store,
                        live_reg_slots=entry.live_reg_slots,
                    )

        written_slots = _inst_written_slots(inst)
        if written_slots:
            for prod_off, entry in list(state.items()):
                if entry.producer_slot is None and not entry.is_store and entry.live_reg_slots:
                    remaining = entry.live_reg_slots - written_slots
                    if not remaining:
                        del state[prod_off]
                    elif remaining != entry.live_reg_slots:
                        state[prod_off] = _InFlightState(
                            producer_offset=entry.producer_offset,
                            producer_block=entry.producer_block,
                            domain=entry.domain,
                            producer_slot=entry.producer_slot,
                            inst_distance=entry.inst_distance,
                            alu_between=entry.alu_between,
                            wait_offset=entry.wait_offset,
                            barrier_between=entry.barrier_between,
                            crossed_back_edges=entry.crossed_back_edges,
                            stall_charged=entry.stall_charged,
                            is_store=entry.is_store,
                            live_reg_slots=remaining,
                        )

        hiding_alu = _is_independent_hiding_alu(inst)
        for prod_off, entry in list(state.items()):
            # Freeze distance counters once the producer has been waited on or drained by a barrier.
            if entry.wait_offset is not None or entry.barrier_between:
                continue
            state[prod_off] = _InFlightState(
                producer_offset=entry.producer_offset,
                producer_block=entry.producer_block,
                domain=entry.domain,
                producer_slot=entry.producer_slot,
                inst_distance=entry.inst_distance + 1,
                alu_between=entry.alu_between + (1 if hiding_alu else 0),
                wait_offset=entry.wait_offset,
                barrier_between=entry.barrier_between,
                crossed_back_edges=entry.crossed_back_edges,
                stall_charged=entry.stall_charged,
                is_store=entry.is_store,
                live_reg_slots=entry.live_reg_slots,
            )

        if is_producer and sync is not None:
            state[inst.offset] = _InFlightState(
                producer_offset=inst.offset,
                producer_block=block_start,
                domain=sync.async_domain,
                producer_slot=sync.producer_slot,
                inst_distance=0,
                alu_between=0,
                wait_offset=None,
                barrier_between=False,
                crossed_back_edges=(),
                stall_charged=False,
                is_store=False,
                live_reg_slots=written_slots,
            )
            active_now = _active_in_flight_count(state)
            if active_now > max_in_flight:
                max_in_flight = active_now
        elif inst.mnemonic in _ASYNC_STORE_DOMAINS:
            state[inst.offset] = _InFlightState(
                producer_offset=inst.offset,
                producer_block=block_start,
                domain=_ASYNC_STORE_DOMAINS[inst.mnemonic],
                producer_slot=None,
                inst_distance=0,
                alu_between=0,
                wait_offset=None,
                barrier_between=False,
                crossed_back_edges=(),
                stall_charged=False,
                is_store=True,
                live_reg_slots=frozenset(),
            )

    return (
        state,
        async_producers,
        wait_points,
        barrier_count,
        max_in_flight,
        deps,
        barriers,
    )


def _transfer_block(
    block_start: int,
    nodes: Tuple[BlockNode, ...],
    in_state: Dict[int, _InFlightState],
    inst_by_offset: Dict[int, Instruction],
    df: DataflowResult,
    loops: Tuple[Loop, ...],
    record_outputs: bool,
) -> Tuple[
    Dict[int, _InFlightState],
    int,
    int,
    int,
    int,
    List[AsyncDependency],
    List[BarrierDrain],
]:
    return _transfer_nodes(
        block_start=block_start,
        nodes=nodes,
        in_state=in_state,
        inst_by_offset=inst_by_offset,
        df=df,
        loops=loops,
        record_outputs=record_outputs,
    )


def analyze_scoreboard(
    cfg: CFG,
    df: Optional[DataflowResult] = None,
) -> ScoreboardResult:
    """Analyze async producer-to-consumer distances, explicit waits, barriers, and stalls.

    Args:
        cfg: Control-flow graph built from a decoded kernel.
        df: Optional precomputed :class:`DataflowResult` (computed if None).

    Returns:
        Populated :class:`ScoreboardResult`.
    """
    dataflow = df if df is not None else analyze_dataflow(cfg)
    sorted_starts = sorted(cfg.blocks.keys())

    inst_by_offset: Dict[int, Instruction] = {}
    block_nodes: Dict[int, Tuple[BlockNode, ...]] = {}
    for start in sorted_starts:
        block = cfg.blocks[start]
        block_nodes[start] = build_predicated_block_nodes(block.instructions)
        for inst in block.instructions:
            inst_by_offset[inst.offset] = inst

    back_edge_set: Set[Tuple[int, int]] = set()
    for loop in cfg.loops:
        for src_blk in loop.back_edges:
            back_edge_set.add((src_blk, loop.header))

    in_states: Dict[int, Dict[int, _InFlightState]] = {}
    out_states: Dict[int, Dict[int, _InFlightState]] = {}
    for start in sorted_starts:
        in_states[start] = {}
        out_states[start] = {}

    changed = True
    while changed:
        changed = False
        for start in sorted_starts:
            block = cfg.blocks[start]
            merged_in: Dict[int, _InFlightState] = {}
            for pred in block.predecessors:
                if pred in out_states:
                    _merge_state_maps(merged_in, out_states[pred], (pred, start), back_edge_set)
            in_states[start] = merged_in
            new_out, _ap, _wp, _bc, _mif, _deps, _bars = _transfer_block(
                block_start=start,
                nodes=block_nodes[start],
                in_state=merged_in,
                inst_by_offset=inst_by_offset,
                df=dataflow,
                loops=cfg.loops,
                record_outputs=False,
            )
            if new_out != out_states[start]:
                out_states[start] = new_out
                changed = True

    block_summaries: Dict[int, BlockStallSummary] = {}
    all_deps: List[AsyncDependency] = []
    all_barriers: List[BarrierDrain] = []
    total_async = 0
    total_waits = 0
    total_barriers = 0
    kernel_max_in_flight = 0
    kernel_high_stalls = 0

    for start in sorted_starts:
        _out, async_p, waits, bars, mif, deps, b_drains = _transfer_block(
            block_start=start,
            nodes=block_nodes[start],
            in_state=in_states[start],
            inst_by_offset=inst_by_offset,
            df=dataflow,
            loops=cfg.loops,
            record_outputs=True,
        )
        deps_sorted = tuple(sorted(deps, key=lambda d: (d.consumer_offset, d.producer_offset)))
        all_deps.extend(deps_sorted)
        all_barriers.extend(b_drains)

        min_dist: Optional[int] = None
        avg_dist: Optional[float] = None
        high_cnt = 0
        if deps_sorted:
            dists = [d.inst_distance for d in deps_sorted]
            min_dist = min(dists)
            avg_dist = sum(dists) / len(dists)
            for d in deps_sorted:
                if d.severity == "high":
                    high_cnt += 1

        block_summaries[start] = BlockStallSummary(
            block_start=start,
            async_producers=async_p,
            wait_points=waits,
            barrier_count=bars,
            max_in_flight=mif,
            min_distance=min_dist,
            avg_distance=avg_dist,
            high_stall_count=high_cnt,
            dependencies=deps_sorted,
        )

        total_async += async_p
        total_waits += waits
        total_barriers += bars
        if mif > kernel_max_in_flight:
            kernel_max_in_flight = mif
        kernel_high_stalls += high_cnt

    loop_summaries: List[LoopStallSummary] = []
    for loop in cfg.loops:
        l_async = 0
        l_waits = 0
        l_bars = 0
        l_mif = 0
        l_high = 0
        l_carried = 0
        l_dists: List[int] = []
        for b_start in loop.blocks:
            if b_start not in block_summaries:
                continue
            bs = block_summaries[b_start]
            l_async += bs.async_producers
            l_waits += bs.wait_points
            l_bars += bs.barrier_count
            if bs.max_in_flight > l_mif:
                l_mif = bs.max_in_flight
            l_high += bs.high_stall_count
            for d in bs.dependencies:
                l_dists.append(d.inst_distance)
                if d.loop_carried:
                    l_carried += 1

        l_min: Optional[int] = min(l_dists) if l_dists else None
        l_avg: Optional[float] = (sum(l_dists) / len(l_dists)) if l_dists else None
        loop_summaries.append(
            LoopStallSummary(
                header=loop.header,
                blocks=loop.blocks,
                async_producers=l_async,
                wait_points=l_waits,
                barrier_count=l_bars,
                max_in_flight=l_mif,
                min_distance=l_min,
                avg_distance=l_avg,
                high_stall_count=l_high,
                loop_carried_deps=l_carried,
            )
        )

    all_deps_sorted = tuple(
        sorted(all_deps, key=lambda d: (d.consumer_offset, d.producer_offset))
    )
    all_barriers_sorted = tuple(sorted(all_barriers, key=lambda b: b.offset))

    return ScoreboardResult(
        blocks=block_summaries,
        loop_summaries=tuple(loop_summaries),
        dependencies=all_deps_sorted,
        barriers=all_barriers_sorted,
        total_async_producers=total_async,
        total_wait_points=total_waits,
        total_barriers=total_barriers,
        max_in_flight=kernel_max_in_flight,
        high_stall_count=kernel_high_stalls,
    )


def format_scoreboard(cfg: CFG, sb: ScoreboardResult) -> str:
    """Format scoreboard, wait, barrier, and stall summaries as human-readable text."""
    lines: List[str] = [
        "SCOREBOARD / STALL SUMMARY:",
        (
            f"  async_producers={sb.total_async_producers}"
            f" wait_points={sb.total_wait_points}"
            f" barriers={sb.total_barriers}"
            f" max_in_flight={sb.max_in_flight}"
            f" high_stalls={sb.high_stall_count}"
        ),
        "",
        "BLOCK STALLS:",
    ]

    for start in sorted(cfg.blocks.keys()):
        bs = sb.blocks[start]
        min_s = str(bs.min_distance) if bs.min_distance is not None else "none"
        avg_s = f"{bs.avg_distance:.1f}" if bs.avg_distance is not None else "none"
        lines.append(
            f"  BB_0x{start:04x}: async={bs.async_producers} waits={bs.wait_points}"
            f" barriers={bs.barrier_count} max_in_flight={bs.max_in_flight}"
            f" min_dist={min_s} avg_dist={avg_s} high_stalls={bs.high_stall_count}"
        )

    if sb.loop_summaries:
        lines.append("")
        lines.append("LOOP STALLS:")
        for ls in sb.loop_summaries:
            min_s = str(ls.min_distance) if ls.min_distance is not None else "none"
            avg_s = f"{ls.avg_distance:.1f}" if ls.avg_distance is not None else "none"
            lines.append(
                f"  LOOP header=BB_0x{ls.header:04x}: async={ls.async_producers}"
                f" waits={ls.wait_points} barriers={ls.barrier_count}"
                f" max_in_flight={ls.max_in_flight} min_dist={min_s}"
                f" avg_dist={avg_s} high_stalls={ls.high_stall_count}"
                f" loop_carried={ls.loop_carried_deps}"
            )

    if sb.barriers:
        lines.append("")
        lines.append("BARRIER DRAINS:")
        for bar in sb.barriers:
            flags_s = ",".join(bar.mem_flags) if bar.mem_flags else "none"
            doms_s = ",".join(bar.pending_domains) if bar.pending_domains else "none"
            lines.append(
                f"  0x{bar.offset:04x} (BB_0x{bar.block_start:04x}):"
                f" scope={bar.scope} flags={flags_s}"
                f" pending_async={bar.pending_async_count} domains={doms_s}"
            )

    if sb.dependencies:
        lines.append("")
        lines.append("ASYNC DEPENDENCIES:")
        for dep in sb.dependencies:
            regs_s = ",".join(dep.registers) if dep.registers else "implicit"
            wait_s = f"0x{dep.wait_offset:04x}" if dep.wait_offset is not None else "none"
            flags: List[str] = [f"severity={dep.severity}"]
            if dep.cross_block:
                flags.append("cross_block")
            if dep.loop_carried:
                flags.append("loop_carried")
            if dep.barrier_between:
                flags.append("barrier_drained")
            slot_s = f" slot={dep.producer_slot}" if dep.producer_slot is not None else ""
            lines.append(
                f"  0x{dep.producer_offset:04x}({dep.producer_mnemonic}:{dep.async_domain})"
                f" -> 0x{dep.consumer_offset:04x}({dep.consumer_mnemonic})"
                f" [{regs_s}]{slot_s} dist={dep.inst_distance} alu={dep.alu_between}"
                f" wait={wait_s} ({', '.join(flags)})"
            )

    return "\n".join(lines)


def scoreboard_to_dict(sb: ScoreboardResult) -> Dict[str, object]:
    """Serialize :class:`ScoreboardResult` into a JSON-compatible dictionary."""
    block_list: List[Dict[str, object]] = []
    for start in sorted(sb.blocks.keys()):
        bs = sb.blocks[start]
        block_list.append(
            {
                "block_start": bs.block_start,
                "async_producers": bs.async_producers,
                "wait_points": bs.wait_points,
                "barrier_count": bs.barrier_count,
                "max_in_flight": bs.max_in_flight,
                "min_distance": bs.min_distance,
                "avg_distance": bs.avg_distance,
                "high_stall_count": bs.high_stall_count,
            }
        )

    loop_list: List[Dict[str, object]] = []
    for ls in sb.loop_summaries:
        loop_list.append(
            {
                "header": ls.header,
                "blocks": list(ls.blocks),
                "async_producers": ls.async_producers,
                "wait_points": ls.wait_points,
                "barrier_count": ls.barrier_count,
                "max_in_flight": ls.max_in_flight,
                "min_distance": ls.min_distance,
                "avg_distance": ls.avg_distance,
                "high_stall_count": ls.high_stall_count,
                "loop_carried_deps": ls.loop_carried_deps,
            }
        )

    dep_list: List[Dict[str, object]] = []
    for dep in sb.dependencies:
        dep_list.append(
            {
                "producer_offset": dep.producer_offset,
                "consumer_offset": dep.consumer_offset,
                "producer_mnemonic": dep.producer_mnemonic,
                "consumer_mnemonic": dep.consumer_mnemonic,
                "async_domain": dep.async_domain,
                "producer_slot": dep.producer_slot,
                "registers": list(dep.registers),
                "inst_distance": dep.inst_distance,
                "alu_between": dep.alu_between,
                "has_explicit_wait": dep.has_explicit_wait,
                "wait_offset": dep.wait_offset,
                "barrier_between": dep.barrier_between,
                "cross_block": dep.cross_block,
                "loop_carried": dep.loop_carried,
                "severity": dep.severity,
            }
        )

    bar_list: List[Dict[str, object]] = []
    for bar in sb.barriers:
        bar_list.append(
            {
                "offset": bar.offset,
                "block_start": bar.block_start,
                "scope": bar.scope,
                "mem_flags": list(bar.mem_flags),
                "pending_async_count": bar.pending_async_count,
                "pending_domains": list(bar.pending_domains),
            }
        )

    return {
        "total_async_producers": sb.total_async_producers,
        "total_wait_points": sb.total_wait_points,
        "total_barriers": sb.total_barriers,
        "max_in_flight": sb.max_in_flight,
        "high_stall_count": sb.high_stall_count,
        "blocks": block_list,
        "loop_summaries": loop_list,
        "dependencies": dep_list,
        "barriers": bar_list,
    }
