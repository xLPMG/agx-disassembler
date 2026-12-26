"""Basic-block construction, dominators, and natural loop detection."""

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Union

from agx_disasm.decoder import DecodeResult, Instruction, format_instruction

_ICMP_NEGATE: Dict[str, str] = {
    "ieq": "ine",
    "ine": "ieq",
    "ult": "uge",
    "uge": "ult",
    "ugt": "ule",
    "ule": "ugt",
    "slt": "sge",
    "sge": "slt",
    "sgt": "sle",
    "sle": "sgt",
    "feq": "fne",
    "fne": "feq",
    "fle": "fnle",
    "fnle": "fle",
    "fge": "fnge",
    "fnge": "fge",
}

_ICMP_SYMBOL: Dict[str, Tuple[str, bool]] = {
    "ieq": ("==", False),
    "ine": ("!=", False),
    "ult": ("<u", False),
    "uge": (">=u", False),
    "ugt": (">u", False),
    "ule": ("<=u", False),
    "slt": ("<s", False),
    "sge": (">=s", False),
    "sgt": (">s", False),
    "sle": ("<=s", False),
    "feq": ("==", False),
    "fne": ("!=", False),
    "flt": ("<", False),
    "fgt": (">", False),
    "fle": ("<=", False),
    "fge": (">=", False),
    "fnle": ("<=", True),
    "fnge": (">=", True),
}

_FLOAT_ICMP_OPS = frozenset({"feq", "fne", "flt", "fgt", "fle", "fge", "fnle", "fnge"})


@dataclass(frozen=True)
class EdgeCondition:
    """Verified branch condition guarding a CFG edge.

    Attributes:
        lhs: Left operand text (e.g., ``"u6"`` or ``"r1"``).
        rhs: Right operand text (e.g., ``"0x0"`` or ``"u6"``).
        op: Verified comparison operator token (e.g., ``"=="``, ``"!="``, ``"<u"``).
        negated: When ``True``, the condition is rendered as ``!(lhs op rhs)``.
        lhs_uniform: Optional 32-bit uniform register index for ``lhs``.
        rhs_uniform: Optional 32-bit uniform register index for ``rhs``.
    """

    lhs: str
    rhs: str
    op: str
    negated: bool = False
    lhs_uniform: Optional[int] = None
    rhs_uniform: Optional[int] = None

    def format(self, uniform_labels: Optional[Dict[int, str]] = None) -> str:
        """Render the edge condition, substituting binding names when available.

        Args:
            uniform_labels: Optional mapping from 32-bit uniform index to MSL binding name.

        Returns:
            Human-readable condition string (e.g., ``"count == 0x0"``).
        """
        lhs_txt = self.lhs
        if (
            uniform_labels is not None
            and self.lhs_uniform is not None
            and self.lhs_uniform in uniform_labels
        ):
            lhs_txt = uniform_labels[self.lhs_uniform]
        rhs_txt = self.rhs
        if (
            uniform_labels is not None
            and self.rhs_uniform is not None
            and self.rhs_uniform in uniform_labels
        ):
            rhs_txt = uniform_labels[self.rhs_uniform]
        expr = f"{lhs_txt} {self.op} {rhs_txt}"
        if self.negated:
            return f"!({expr})"
        return expr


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
        edge_conditions: Mapping from ``(src, dst)`` block offsets to verified
            :class:`EdgeCondition` labels when known.
    """

    entry: int
    blocks: Dict[int, BasicBlock]
    loops: Tuple[Loop, ...]
    edge_conditions: Dict[Tuple[int, int], EdgeCondition] = field(default_factory=dict)

    def edge_label(
        self,
        src: int,
        dst: int,
        uniform_labels: Optional[Dict[int, str]] = None,
    ) -> str:
        """Return formatted verified condition label for ``src -> dst``, or ``""``."""
        key = (src, dst)
        if key not in self.edge_conditions:
            return ""
        return self.edge_conditions[key].format(uniform_labels=uniform_labels)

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
    reachable: Set[int],
) -> Set[int]:
    """Collect reachable blocks in the natural loop of back-edge ``tail -> header``."""
    body: Set[int] = {header}
    if tail == header:
        return body
    body.add(tail)
    work: deque[int] = deque([tail])
    while work:
        cur = work.popleft()
        for p in preds[cur]:
            if p in reachable and p not in body:
                body.add(p)
                work.append(p)
    return body


def _condition_from_op(
    op_name: str,
    want_true: bool,
    lhs: str,
    rhs: str,
    lhs_uniform: Optional[int],
    rhs_uniform: Optional[int],
) -> Optional[EdgeCondition]:
    if op_name not in _ICMP_SYMBOL:
        return None
    cur_op = op_name
    extra_not = False
    if not want_true:
        if cur_op in _ICMP_NEGATE:
            cur_op = _ICMP_NEGATE[cur_op]
        else:
            extra_not = True
    sym, base_not = _ICMP_SYMBOL[cur_op]
    negated = base_not != extra_not
    return EdgeCondition(
        lhs=lhs,
        rhs=rhs,
        op=sym,
        negated=negated,
        lhs_uniform=lhs_uniform,
        rhs_uniform=rhs_uniform,
    )


def _extract_pred_token(operands: str) -> Optional[str]:
    """Extract a ``pN`` predicate register token from an ``icmp``/``icmpsel``/``if_icmp`` operand string."""
    first = operands.split(",", 1)[0].strip()
    tokens = first.split()
    if not tokens:
        return None
    cand = tokens[-1]
    if len(cand) >= 2 and cand[0] == "p" and cand[1:].isdigit():
        return cand
    return None


def _derive_branch_conditions(
    group: List[Instruction],
) -> Tuple[Optional[EdgeCondition], Optional[EdgeCondition]]:
    """Derive ``(taken_cond, fallthrough_cond)`` for a conditional ``jmp_exec_*`` block.

    Only returns conditions when backed by verified ``icmp`` and ``if_icmp``/``while_icmp``
    instructions targeting the same predicate register in the same basic block; returns
    ``(None, None)`` otherwise.
    """
    if len(group) < 2:
        return (None, None)
    last = group[-1]
    if last.mnemonic not in ("jmp_exec_none", "jmp_exec_any"):
        return (None, None)

    exec_idx: Optional[int] = None
    for idx in range(len(group) - 2, -1, -1):
        inst = group[idx]
        if inst.mnemonic in ("if_icmp", "while_icmp"):
            exec_idx = idx
            break
        if inst.mnemonic in ("pop_exec", "else_icmp", "jmp_exec_none", "jmp_exec_any", "icmp"):
            return (None, None)
    if exec_idx is None:
        return (None, None)

    exec_inst = group[exec_idx]
    if exec_inst.subop in ("if", "while"):
        exec_invert = False
    elif exec_inst.subop in ("if.not", "while.not"):
        exec_invert = True
    else:
        return (None, None)
    exec_pred = _extract_pred_token(exec_inst.operands)

    cmp_inst: Optional[Instruction] = None
    for idx in range(exec_idx - 1, -1, -1):
        inst = group[idx]
        if inst.mnemonic == "icmp":
            cmp_pred = _extract_pred_token(inst.operands)
            if exec_pred is None or cmp_pred == exec_pred:
                cmp_inst = inst
                break
            continue
        if inst.mnemonic == "icmpsel" and not inst.writes:
            pred_written = _extract_pred_token(inst.operands)
            if exec_pred is None or pred_written == exec_pred:
                return (None, None)
            continue
        if inst.mnemonic in ("if_icmp", "while_icmp", "else_icmp", "pop_exec", "jmp_exec_none", "jmp_exec_any"):
            return (None, None)
    if cmp_inst is None or cmp_inst.subop not in _ICMP_SYMBOL:
        return (None, None)

    parts = cmp_inst.operands.split(",")
    if len(parts) != 3:
        return (None, None)
    lhs_txt = parts[1].strip()
    rhs_txt = parts[2].strip()

    lhs_u: Optional[int] = None
    rhs_u: Optional[int] = None
    if cmp_inst.reads and cmp_inst.reads[0].file == "u" and cmp_inst.reads[0].width == 32:
        lhs_u = cmp_inst.reads[0].index
    if (
        len(cmp_inst.reads) >= 2
        and cmp_inst.reads[1].file == "u"
        and cmp_inst.reads[1].width == 32
    ):
        rhs_u = cmp_inst.reads[1].index

    active_is_true = not exec_invert
    if last.mnemonic == "jmp_exec_none":
        taken_is_true = not active_is_true
        fall_is_true = active_is_true
    else:
        taken_is_true = active_is_true
        fall_is_true = not active_is_true

    taken_cond = _condition_from_op(cmp_inst.subop, taken_is_true, lhs_txt, rhs_txt, lhs_u, rhs_u)
    fall_cond = _condition_from_op(cmp_inst.subop, fall_is_true, lhs_txt, rhs_txt, lhs_u, rhs_u)
    return (taken_cond, fall_cond)


@dataclass(frozen=True)
class PredicatedRegion:
    """Intra-block predicated execution region delimited by ``if_icmp``/``else_icmp``/``pop_exec``.

    Attributes:
        then_nodes: Ordered sequence of instructions or nested :class:`PredicatedRegion` nodes
            executing under the ``if`` mask (or under an unmatched ``else_icmp`` mask when
            ``is_unmatched_else`` is True).
        else_nodes: Optional ordered sequence executing under the flipped ``else_icmp`` mask.
            When None, inactive lanes bypass ``then_nodes`` unchanged.
        is_unmatched_else: True if this region opened at an ``else_icmp`` whose matching
            ``if_icmp`` lived in an earlier basic block.
    """

    then_nodes: Tuple["BlockNode", ...]
    else_nodes: Optional[Tuple["BlockNode", ...]] = None
    is_unmatched_else: bool = False


BlockNode = Union[Instruction, PredicatedRegion]


class _OpenPredFrame:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.then_nodes: List[BlockNode] = []
        self.else_nodes: Optional[List[BlockNode]] = None


def build_predicated_block_nodes(instructions: Tuple[Instruction, ...]) -> Tuple[BlockNode, ...]:
    """Structure a basic block's instructions into nested intra-block predicated regions.

    ``if_icmp`` (excluding ``loop_push`` and instructions immediately followed by a CFG
    branch), ``else_icmp``, and ``pop_exec`` delimit SIMT execution-mask regions within a
    single basic block so dataflow and scoreboard analyses preserve inactive-lane state.

    Args:
        instructions: Ordered instructions in one :class:`BasicBlock`.

    Returns:
        Tuple of :class:`Instruction` and :class:`PredicatedRegion` nodes in program order.
    """
    root: List[BlockNode] = []
    stack: List[_OpenPredFrame] = []

    def current_list() -> List[BlockNode]:
        if not stack:
            return root
        top = stack[-1]
        if top.else_nodes is not None:
            return top.else_nodes
        return top.then_nodes

    def close_top_frame() -> None:
        frame = stack.pop()
        target = current_list()
        if frame.kind == "loop_push":
            target.extend(frame.then_nodes)
        elif frame.kind == "if":
            else_tuple = tuple(frame.else_nodes) if frame.else_nodes is not None else None
            target.append(
                PredicatedRegion(
                    then_nodes=tuple(frame.then_nodes),
                    else_nodes=else_tuple,
                    is_unmatched_else=False,
                )
            )
        else:
            target.append(
                PredicatedRegion(
                    then_nodes=tuple(frame.then_nodes),
                    else_nodes=None,
                    is_unmatched_else=True,
                )
            )

    total = len(instructions)
    for idx, inst in enumerate(instructions):
        next_is_branch = (idx + 1 < total) and (instructions[idx + 1].kind == "branch")
        if inst.mnemonic == "if_icmp" and inst.kind == "sync":
            current_list().append(inst)
            if inst.subop == "loop_push":
                stack.append(_OpenPredFrame("loop_push"))
            elif not next_is_branch:
                stack.append(_OpenPredFrame("if"))
        elif inst.mnemonic == "else_icmp" and inst.kind == "sync":
            if stack and stack[-1].kind == "if" and stack[-1].else_nodes is None:
                stack[-1].else_nodes = [inst]
            else:
                current_list().append(inst)
                if not next_is_branch:
                    stack.append(_OpenPredFrame("unmatched_else"))
        elif inst.mnemonic == "pop_exec" and inst.kind == "sync":
            pop_count = inst.immediates[0].value if inst.immediates else 1
            if pop_count < 1:
                pop_count = 1
            for _ in range(min(pop_count, len(stack))):
                close_top_frame()
            current_list().append(inst)
        else:
            current_list().append(inst)

    while stack:
        close_top_frame()

    return tuple(root)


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
    edge_conditions: Dict[Tuple[int, int], EdgeCondition] = {}

    for idx, group in enumerate(grouped):
        b_start = group[0].offset
        last = group[-1]
        is_unconditional = "unconditional" in last.note.lower()

        if last.kind == "branch":
            taken_cond: Optional[EdgeCondition] = None
            fall_cond: Optional[EdgeCondition] = None
            if not is_unconditional:
                taken_cond, fall_cond = _derive_branch_conditions(group)
            taken_target: Optional[int] = None
            fall_target: Optional[int] = None
            if last.branch_target is not None and last.branch_target in block_set:
                taken_target = last.branch_target
                succs[b_start].add(last.branch_target)
                preds[last.branch_target].add(b_start)
            if not is_unconditional and idx + 1 < len(grouped):
                nxt = grouped[idx + 1][0].offset
                fall_target = nxt
                succs[b_start].add(nxt)
                preds[nxt].add(b_start)
            if taken_target is not None and fall_target is not None and taken_target != fall_target:
                if taken_cond is not None:
                    edge_conditions[(b_start, taken_target)] = taken_cond
                if fall_cond is not None:
                    edge_conditions[(b_start, fall_target)] = fall_cond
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
    reachable = set(dom.keys())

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
                body |= _natural_loop_blocks(h, u, preds, reachable)

    loops = tuple(
        Loop(
            header=h,
            back_edges=tuple(sorted(loops_by_header[h][0])),
            blocks=tuple(sorted(loops_by_header[h][1])),
        )
        for h in sorted(loops_by_header)
    )

    return CFG(entry=entry, blocks=blocks, loops=loops, edge_conditions=edge_conditions)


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
