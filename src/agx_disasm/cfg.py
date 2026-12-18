"""Basic-block construction, dominators, and natural loop detection."""

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from agx_disasm.decoder import DecodeResult, Instruction, format_instruction


@dataclass(frozen=True)
class BasicBlock:
    """Contiguous straight-line sequence of decoded instructions/spans.

    Attributes:
        start: Byte offset of the first instruction in the block.
        end: Byte offset immediately after the last instruction in the block.
        instructions: Ordered instructions in this block.
        successors: Sorted tuple of successor block start offsets.
        predecessors: Sorted tuple of predecessor block start offsets.
    """

    start: int
    end: int
    instructions: Tuple[Instruction, ...]
    successors: Tuple[int, ...]
    predecessors: Tuple[int, ...]

    @property
    def decoded_instruction_count(self) -> int:
        """Number of decoded instructions in this block (excluding unknown spans)."""
        count = 0
        for inst in self.instructions:
            if not inst.is_unknown:
                count += 1
        return count

    @property
    def unknown_span_count(self) -> int:
        """Number of coalesced unknown byte spans in this block."""
        count = 0
        for inst in self.instructions:
            if inst.is_unknown:
                count += 1
        return count


@dataclass(frozen=True)
class Loop:
    """Natural loop identified by a back-edge ``u -> header``.

    Attributes:
        header: Byte offset of the dominating loop header block.
        back_edges: Sorted tuple of tail block offsets ``u`` with edge ``u -> header``.
        blocks: Sorted tuple of all block start offsets belonging to the loop.
    """

    header: int
    back_edges: Tuple[int, ...]
    blocks: Tuple[int, ...]


@dataclass(frozen=True)
class CFG:
    """Control-flow graph and natural loops for a decoded kernel.

    Attributes:
        entry: Byte offset of the entry block (``main_offset``).
        blocks: Mapping from block start offset to :class:`BasicBlock`.
        loops: Tuple of natural loops sorted by header offset.
    """

    entry: int
    blocks: Dict[int, BasicBlock]
    loops: Tuple[Loop, ...]

    @property
    def decoded_instruction_count(self) -> int:
        """Total decoded instructions across all basic blocks (excluding unknown spans)."""
        count = 0
        for block in self.blocks.values():
            count += block.decoded_instruction_count
        return count

    @property
    def unknown_span_count(self) -> int:
        """Total coalesced unknown byte spans across all basic blocks."""
        count = 0
        for block in self.blocks.values():
            count += block.unknown_span_count
        return count


def _compute_dominators(
    entry: int,
    block_starts: List[int],
    preds: Dict[int, Set[int]],
    succs: Dict[int, Set[int]],
) -> Dict[int, Set[int]]:
    """Compute dominator sets for reachable blocks via iterative intersection."""
    reachable: Set[int] = set()
    queue: deque[int] = deque()
    if entry in succs:
        reachable.add(entry)
        queue.append(entry)
    while queue:
        node = queue.popleft()
        for nxt in succs[node]:
            if nxt not in reachable:
                reachable.add(nxt)
                queue.append(nxt)

    ordered = [b for b in block_starts if b in reachable]
    dom: Dict[int, Set[int]] = {}
    for b in ordered:
        if b == entry:
            dom[b] = {entry}
        else:
            dom[b] = set(reachable)

    changed = True
    while changed:
        changed = False
        for b in ordered:
            if b == entry:
                continue
            reachable_preds = [p for p in preds[b] if p in reachable]
            if not reachable_preds:
                new_dom = {b}
            else:
                new_dom = set(dom[reachable_preds[0]])
                for p in reachable_preds[1:]:
                    new_dom &= dom[p]
                new_dom.add(b)
            if new_dom != dom[b]:
                dom[b] = new_dom
                changed = True
    return dom


def _natural_loop_blocks(
    header: int,
    tail: int,
    preds: Dict[int, Set[int]],
) -> Set[int]:
    """Collect blocks in the natural loop of back-edge ``tail -> header``."""
    body: Set[int] = {header}
    if tail == header:
        return body
    body.add(tail)
    work: deque[int] = deque([tail])
    while work:
        cur = work.popleft()
        for p in preds[cur]:
            if p not in body:
                body.add(p)
                work.append(p)
    return body


def build_cfg(result: DecodeResult) -> CFG:
    """Construct basic blocks and detect natural loops from a :class:`DecodeResult`.

    Args:
        result: Decoded instruction sequence.

    Returns:
        :class:`CFG` with blocks, edges, and natural loops.
    """
    insts = result.instructions
    if not insts:
        return CFG(entry=result.main_offset, blocks={}, loops=())

    inst_starts = {inst.offset for inst in insts}
    leaders: Set[int] = {insts[0].offset}

    for idx, inst in enumerate(insts):
        if inst.branch_target is not None and inst.branch_target in inst_starts:
            leaders.add(inst.branch_target)
        if inst.kind in ("branch", "stop") and idx + 1 < len(insts):
            leaders.add(insts[idx + 1].offset)

    grouped: List[List[Instruction]] = []
    current: List[Instruction] = []
    for inst in insts:
        if inst.offset in leaders and current:
            grouped.append(current)
            current = [inst]
        else:
            current.append(inst)
    if current:
        grouped.append(current)

    block_starts = [group[0].offset for group in grouped]
    block_set = set(block_starts)
    succs: Dict[int, Set[int]] = {b: set() for b in block_starts}
    preds: Dict[int, Set[int]] = {b: set() for b in block_starts}

    for idx, group in enumerate(grouped):
        b_start = group[0].offset
        last = group[-1]
        is_unconditional = "unconditional" in last.note.lower()

        if last.kind == "branch":
            if last.branch_target is not None and last.branch_target in block_set:
                succs[b_start].add(last.branch_target)
                preds[last.branch_target].add(b_start)
            if not is_unconditional and idx + 1 < len(grouped):
                nxt = grouped[idx + 1][0].offset
                succs[b_start].add(nxt)
                preds[nxt].add(b_start)
        elif last.kind != "stop":
            if idx + 1 < len(grouped):
                nxt = grouped[idx + 1][0].offset
                succs[b_start].add(nxt)
                preds[nxt].add(b_start)

    blocks: Dict[int, BasicBlock] = {}
    for group in grouped:
        b_start = group[0].offset
        last = group[-1]
        b_end = last.offset + len(last.raw)
        blocks[b_start] = BasicBlock(
            start=b_start,
            end=b_end,
            instructions=tuple(group),
            successors=tuple(sorted(succs[b_start])),
            predecessors=tuple(sorted(preds[b_start])),
        )

    entry = grouped[0][0].offset
    dom = _compute_dominators(entry, block_starts, preds, succs)

    loops_by_header: Dict[int, Tuple[Set[int], Set[int]]] = {}
    for u in block_starts:
        if u not in dom:
            continue
        for h in succs[u]:
            if h in dom[u]:
                if h not in loops_by_header:
                    loops_by_header[h] = (set(), set())
                tails, body = loops_by_header[h]
                tails.add(u)
                body |= _natural_loop_blocks(h, u, preds)

    loops = tuple(
        Loop(
            header=h,
            back_edges=tuple(sorted(loops_by_header[h][0])),
            blocks=tuple(sorted(loops_by_header[h][1])),
        )
        for h in sorted(loops_by_header)
    )

    return CFG(entry=entry, blocks=blocks, loops=loops)


def format_cfg(
    cfg: CFG,
    show_hex: bool = True,
    loops_only: bool = False,
    uniform_labels: Optional[Dict[int, str]] = None,
) -> str:
    """Format a :class:`CFG` and its detected natural loops as readable text."""
    lines: List[str] = []
    block_to_loops: Dict[int, List[int]] = {}
    for loop in cfg.loops:
        for b in loop.blocks:
            if b not in block_to_loops:
                block_to_loops[b] = []
            block_to_loops[b].append(loop.header)

    cfg_hdr = (
        f"; CFG blocks={len(cfg.blocks)} loops={len(cfg.loops)} "
        f"insts={cfg.decoded_instruction_count}"
    )
    if cfg.unknown_span_count > 0:
        cfg_hdr = f"{cfg_hdr} unknown_spans={cfg.unknown_span_count}"
    lines.append(cfg_hdr)
    if cfg.loops:
        lines.append("; Loops:")
        for loop in cfg.loops:
            backs = ", ".join(f"0x{b:04x}" for b in loop.back_edges)
            members = ", ".join(f"0x{b:04x}" for b in loop.blocks)
            lines.append(
                f";   header=0x{loop.header:04x} back_edges=[{backs}] blocks=[{members}]"
            )
    if loops_only:
        return "\n".join(lines)

    for b_start in sorted(cfg.blocks):
        block = cfg.blocks[b_start]
        pred_str = ", ".join(f"0x{p:04x}" for p in block.predecessors) or "-"
        succ_str = ", ".join(f"0x{s:04x}" for s in block.successors) or "-"
        loop_headers = block_to_loops[b_start] if b_start in block_to_loops else []
        loop_note = ""
        if loop_headers:
            loop_note = " loops=[" + ", ".join(f"0x{h:04x}" for h in loop_headers) + "]"
        unk_note = ""
        if block.unknown_span_count > 0:
            unk_note = f", unknown_spans={block.unknown_span_count}"
        lines.append("")
        lines.append(
            f"block_0x{b_start:04x} (0x{block.start:04x}..0x{block.end:04x}, "
            f"insts={block.decoded_instruction_count}{unk_note}, "
            f"preds=[{pred_str}], succs=[{succ_str}]{loop_note}):"
        )
        for inst in block.instructions:
            lines.append(
                "  "
                + format_instruction(
                    inst,
                    show_hex=show_hex,
                    uniform_labels=uniform_labels,
                )
            )
    return "\n".join(lines)
