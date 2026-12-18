"""Pure-Python SVG renderer for AGX control-flow graphs."""

from collections import deque
from dataclasses import dataclass
from html import escape
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

if TYPE_CHECKING:
    from agx_disasm.scoreboard import LoopStallSummary, ScoreboardResult

from agx_disasm.cfg import BasicBlock, CFG, Loop
from agx_disasm.dataflow import DataflowResult, LoopSummary

_FONT_FAMILY = (
    "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Courier New', monospace"
)
_CHAR_WIDTH = 6.9
_LINE_HEIGHT = 15.0
_HEADER_HEIGHT = 24.0
_META_LINE_HEIGHT = 14.0
_NODE_PAD_X = 12.0
_NODE_PAD_Y = 8.0
_MIN_NODE_WIDTH = 160.0
_LAYER_GAP_Y = 44.0
_NODE_GAP_X = 32.0
_LANE_STEP = 18.0
_LANE_MARGIN = 22.0
_OUTER_PAD_X = 24.0
_OUTER_PAD_TOP = 24.0
_OUTER_PAD_BOTTOM = 24.0
_TITLE_HEIGHT = 26.0
_LEGEND_HEIGHT = 26.0
_CLUSTER_PAD = 12.0
_CLUSTER_LABEL_HEIGHT = 18.0
_SELF_LOOP_DROP = 12.0


@dataclass(frozen=True)
class _NodeLayout:
    block_start: int
    layer: int
    x: float
    y: float
    width: float
    height: float
    header_text: str
    meta_lines: Tuple[str, ...]
    inst_lines: Tuple[Tuple[str, str, str], ...]
    has_high_stall: bool
    is_loop_header: bool


@dataclass(frozen=True)
class _ClusterBox:
    header: int
    label: str
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class _EdgeSpec:
    src: int
    dst: int
    is_back_edge: bool
    label: str = ""


def _block_lines(
    block: BasicBlock,
    df: Optional[DataflowResult],
    sb: Optional["ScoreboardResult"],
) -> Tuple[str, Tuple[str, ...], Tuple[Tuple[str, str, str], ...], bool]:
    """Build header, metadata, instruction tuples, and stall flag for one block."""
    inst_word = "inst" if block.decoded_instruction_count == 1 else "insts"
    header = (
        f"BB_0x{block.start:04x}  "
        f"(0x{block.start:04x}..0x{block.end:04x}, "
        f"{block.decoded_instruction_count} {inst_word})"
    )

    meta_lines: List[str] = []
    if df is not None and block.start in df.blocks:
        bl = df.blocks[block.start]
        meta_lines.append(
            f"peak_half={bl.peak_half_regs} peak_regs={bl.peak_regs}"
            f" live_in={len(bl.live_in)} live_out={len(bl.live_out)}"
        )

    has_high_stall = False
    if sb is not None and block.start in sb.blocks:
        bs = sb.blocks[block.start]
        min_s = str(bs.min_distance) if bs.min_distance is not None else "none"
        meta_lines.append(
            f"async={bs.async_producers} waits={bs.wait_points}"
            f" min_dist={min_s} high_stalls={bs.high_stall_count}"
        )
        has_high_stall = bs.high_stall_count > 0

    inst_lines: List[Tuple[str, str, str]] = []
    for inst in block.instructions:
        off_text = f"0x{inst.offset:04x}:"
        mnem_text = inst.mnemonic
        op_text = inst.operands
        inst_lines.append((off_text, mnem_text, op_text))

    return (header, tuple(meta_lines), tuple(inst_lines), has_high_stall)


def _measure_block(
    header: str,
    meta_lines: Tuple[str, ...],
    inst_lines: Tuple[Tuple[str, str, str], ...],
) -> Tuple[float, float]:
    """Estimate card width and height from monospace character counts."""
    max_chars = len(header)
    for line in meta_lines:
        if len(line) > max_chars:
            max_chars = len(line)
    for off_text, mnem_text, op_text in inst_lines:
        full_len = len(off_text) + 1 + len(mnem_text)
        if op_text:
            full_len += 1 + len(op_text)
        if full_len > max_chars:
            max_chars = full_len

    width = max(_MIN_NODE_WIDTH, max_chars * _CHAR_WIDTH + _NODE_PAD_X * 2.0)
    height = _HEADER_HEIGHT + _NODE_PAD_Y
    if meta_lines:
        height += len(meta_lines) * _META_LINE_HEIGHT + 6.0
    if inst_lines:
        height += len(inst_lines) * _LINE_HEIGHT + _NODE_PAD_Y
    else:
        height += _NODE_PAD_Y
    return (width, height)


def _compute_back_edge_pairs(cfg: CFG) -> Set[Tuple[int, int]]:
    pairs: Set[Tuple[int, int]] = set()
    for loop in cfg.loops:
        for src in loop.back_edges:
            pairs.add((src, loop.header))
    return pairs


def _assign_layers(
    cfg: CFG,
    sorted_starts: List[int],
    back_edge_pairs: Set[Tuple[int, int]],
) -> Dict[int, int]:
    """Assign vertical DAG layers via longest-path topological traversal."""
    dag_succs: Dict[int, List[int]] = {}
    indegree: Dict[int, int] = {}
    for start in sorted_starts:
        dag_succs[start] = []
        indegree[start] = 0

    for start in sorted_starts:
        block = cfg.blocks[start]
        for succ in block.successors:
            if succ not in indegree:
                continue
            if (start, succ) in back_edge_pairs:
                continue
            dag_succs[start].append(succ)
            indegree[succ] += 1

    layers: Dict[int, int] = {}
    queue: deque[int] = deque()
    for start in sorted_starts:
        if indegree[start] == 0:
            layers[start] = 0
            queue.append(start)

    visited: Set[int] = set()
    while queue:
        node = queue.popleft()
        visited.add(node)
        base_layer = layers[node]
        for nxt in dag_succs[node]:
            candidate = base_layer + 1
            if nxt not in layers or candidate > layers[nxt]:
                layers[nxt] = candidate
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    # Fallback for any unreachable or irreducible cycle blocks.
    if len(visited) < len(sorted_starts):
        next_layer = 0
        for start in visited:
            if layers[start] + 1 > next_layer:
                next_layer = layers[start] + 1
        for start in sorted_starts:
            if start not in visited:
                layers[start] = next_layer
                next_layer += 1

    return layers


def _loop_cluster_label(
    loop: Loop,
    summary_by_header: Dict[int, LoopSummary],
    stall_by_header: Dict[int, "LoopStallSummary"],
) -> str:
    details: List[str] = []
    if loop.header in summary_by_header:
        sm = summary_by_header[loop.header]
        details.append(f"{sm.instruction_count} insts")
        details.append(f"peak_regs={sm.peak_regs}")
    else:
        blk_word = "block" if len(loop.blocks) == 1 else "blocks"
        details.append(f"{len(loop.blocks)} {blk_word}")
    if loop.header in stall_by_header:
        ls = stall_by_header[loop.header]
        min_s = str(ls.min_distance) if ls.min_distance is not None else "none"
        details.append(f"waits={ls.wait_points}")
        details.append(f"min_dist={min_s}")
        details.append(f"high_stalls={ls.high_stall_count}")
    return f"Loop 0x{loop.header:04x} ({', '.join(details)})"


def _fmt_num(value: float) -> str:
    return f"{value:.1f}"


def _edge_pill_width(label: str) -> float:
    return len(label) * 6.4 + 10.0


def _build_layout(
    cfg: CFG,
    df: Optional[DataflowResult],
    sb: Optional["ScoreboardResult"],
    uniform_labels: Optional[Dict[int, str]] = None,
) -> Tuple[
    Dict[int, _NodeLayout],
    List[_ClusterBox],
    List[_EdgeSpec],
    float,
    float,
    float,
    float,
]:
    """Compute node coordinates, loop clusters, edges, and lane margins."""
    sorted_starts = sorted(cfg.blocks.keys())
    back_edge_pairs = _compute_back_edge_pairs(cfg)
    loop_headers: Set[int] = set()
    for loop in cfg.loops:
        loop_headers.add(loop.header)

    layers = _assign_layers(cfg, sorted_starts, back_edge_pairs)
    by_layer: Dict[int, List[int]] = {}
    for start in sorted_starts:
        layer_idx = layers[start]
        if layer_idx not in by_layer:
            by_layer[layer_idx] = []
        by_layer[layer_idx].append(start)

    measured: Dict[int, Tuple[str, Tuple[str, ...], Tuple[Tuple[str, str, str], ...], bool, float, float]] = {}
    for start in sorted_starts:
        block = cfg.blocks[start]
        header, meta_lines, inst_lines, has_high_stall = _block_lines(block, df, sb)
        width, height = _measure_block(header, meta_lines, inst_lines)
        measured[start] = (header, meta_lines, inst_lines, has_high_stall, width, height)

    # Determine widest layer to center narrower layers around it.
    layer_widths: Dict[int, float] = {}
    layer_heights: Dict[int, float] = {}
    max_layer_width = 0.0
    for layer_idx in sorted(by_layer.keys()):
        nodes_in_layer = by_layer[layer_idx]
        total_w = 0.0
        max_h = 0.0
        for idx, start in enumerate(nodes_in_layer):
            if idx > 0:
                total_w += _NODE_GAP_X
            total_w += measured[start][4]
            if measured[start][5] > max_h:
                max_h = measured[start][5]
        layer_widths[layer_idx] = total_w
        layer_heights[layer_idx] = max_h
        if total_w > max_layer_width:
            max_layer_width = total_w

    # Collect edges and count dedicated side lanes (plus label widths).
    edges: List[_EdgeSpec] = []
    back_edge_count = 0
    skip_edge_count = 0
    max_back_label_w = 0.0
    max_skip_label_w = 0.0
    for start in sorted_starts:
        block = cfg.blocks[start]
        for succ in block.successors:
            if succ not in cfg.blocks:
                continue
            is_back = (start, succ) in back_edge_pairs
            lbl = cfg.edge_label(start, succ, uniform_labels=uniform_labels)
            edges.append(_EdgeSpec(src=start, dst=succ, is_back_edge=is_back, label=lbl))
            if is_back:
                back_edge_count += 1
                if lbl:
                    w = _edge_pill_width(lbl) + 8.0
                    if w > max_back_label_w:
                        max_back_label_w = w
            elif layers[succ] != layers[start] + 1:
                skip_edge_count += 1
                if lbl:
                    w = _edge_pill_width(lbl) + 8.0
                    if w > max_skip_label_w:
                        max_skip_label_w = w

    # Reserve horizontal space for loop cluster borders, side-routed edges, and edge labels.
    cluster_depth = _compute_max_cluster_depth(cfg.loops)
    cluster_pad_total = cluster_depth * _CLUSTER_PAD
    left_lanes_width = 0.0
    if back_edge_count > 0:
        left_lanes_width = _LANE_MARGIN + back_edge_count * _LANE_STEP + max_back_label_w
    right_lanes_width = 0.0
    if skip_edge_count > 0:
        right_lanes_width = _LANE_MARGIN + skip_edge_count * _LANE_STEP + max_skip_label_w

    origin_x = _OUTER_PAD_X + left_lanes_width + cluster_pad_total
    nodes: Dict[int, _NodeLayout] = {}
    cur_y = _OUTER_PAD_TOP + cluster_depth * (_CLUSTER_PAD + _CLUSTER_LABEL_HEIGHT)
    sorted_layer_indices = sorted(by_layer.keys())
    for l_pos, layer_idx in enumerate(sorted_layer_indices):
        nodes_in_layer = by_layer[layer_idx]
        layer_w = layer_widths[layer_idx]
        cur_x = origin_x + (max_layer_width - layer_w) / 2.0
        extra_gap = _compute_layer_gap_after(cfg.loops, layers, by_layer, layer_idx)
        for start in nodes_in_layer:
            header, meta_lines, inst_lines, has_high_stall, width, height = measured[start]
            nodes[start] = _NodeLayout(
                block_start=start,
                layer=layer_idx,
                x=cur_x,
                y=cur_y,
                width=width,
                height=height,
                header_text=header,
                meta_lines=meta_lines,
                inst_lines=inst_lines,
                has_high_stall=has_high_stall,
                is_loop_header=(start in loop_headers),
            )
            cur_x += width + _NODE_GAP_X
        cur_y += layer_heights[layer_idx]
        if l_pos < len(sorted_layer_indices) - 1:
            cur_y += _LAYER_GAP_Y + extra_gap

    summary_by_header: Dict[int, LoopSummary] = {}
    if df is not None:
        for summary in df.loop_summaries:
            summary_by_header[summary.header] = summary

    stall_by_header: Dict[int, "LoopStallSummary"] = {}
    if sb is not None:
        for ls in sb.loop_summaries:
            stall_by_header[ls.header] = ls

    clusters = _build_cluster_boxes(cfg.loops, nodes, summary_by_header, stall_by_header)

    graph_left = origin_x - cluster_pad_total
    graph_right = origin_x + max_layer_width + cluster_pad_total
    for cbox in clusters:
        if cbox.x < graph_left:
            graph_left = cbox.x
        if cbox.x + cbox.width > graph_right:
            graph_right = cbox.x + cbox.width

    content_bottom = cur_y + cluster_pad_total
    for cbox in clusters:
        if cbox.y + cbox.height > content_bottom:
            content_bottom = cbox.y + cbox.height

    total_width = graph_right + right_lanes_width + _OUTER_PAD_X
    # Ensure left edge never clips below 0.
    min_x = graph_left - left_lanes_width - _OUTER_PAD_X
    if min_x < 0.0:
        shift_x = -min_x
        shifted_nodes: Dict[int, _NodeLayout] = {}
        for start in nodes:
            n = nodes[start]
            shifted_nodes[start] = _NodeLayout(
                block_start=n.block_start,
                layer=n.layer,
                x=n.x + shift_x,
                y=n.y,
                width=n.width,
                height=n.height,
                header_text=n.header_text,
                meta_lines=n.meta_lines,
                inst_lines=n.inst_lines,
                has_high_stall=n.has_high_stall,
                is_loop_header=n.is_loop_header,
            )
        nodes = shifted_nodes
        shifted_clusters: List[_ClusterBox] = []
        for cbox in clusters:
            shifted_clusters.append(
                _ClusterBox(
                    header=cbox.header,
                    label=cbox.label,
                    x=cbox.x + shift_x,
                    y=cbox.y,
                    width=cbox.width,
                    height=cbox.height,
                )
            )
        clusters = shifted_clusters
        graph_left += shift_x
        graph_right += shift_x
        total_width += shift_x

    return (nodes, clusters, edges, graph_left, graph_right, content_bottom, total_width)


def _compute_max_cluster_depth(loops: Tuple[Loop, ...]) -> int:
    if not loops:
        return 0
    block_counts: Dict[int, int] = {}
    for loop in loops:
        for b_start in loop.blocks:
            if b_start in block_counts:
                block_counts[b_start] += 1
            else:
                block_counts[b_start] = 1
    max_depth = 0
    for count in block_counts.values():
        if count > max_depth:
            max_depth = count
    return max_depth


def _compute_layer_gap_after(
    loops: Tuple[Loop, ...],
    layers: Dict[int, int],
    by_layer: Dict[int, List[int]],
    layer_idx: int,
) -> float:
    """Add extra vertical space when a loop starts or ends between layers."""
    if not loops:
        return 0.0
    extra = 0.0
    next_layer = layer_idx + 1
    next_blocks: Set[int] = set()
    if next_layer in by_layer:
        next_blocks.update(by_layer[next_layer])
    for loop in loops:
        loop_set = set(loop.blocks)
        if loop.header in next_blocks:
            extra = max(extra, _CLUSTER_PAD + _CLUSTER_LABEL_HEIGHT)
        else:
            has_here = False
            for b_start in by_layer[layer_idx]:
                if b_start in loop_set:
                    has_here = True
            has_below = False
            for b_start in loop.blocks:
                if b_start in layers and layers[b_start] >= next_layer:
                    has_below = True
            if has_here and not has_below:
                extra = max(extra, _CLUSTER_PAD)
    return extra


def _build_cluster_boxes(
    loops: Tuple[Loop, ...],
    nodes: Dict[int, _NodeLayout],
    summary_by_header: Dict[int, LoopSummary],
    stall_by_header: Dict[int, "LoopStallSummary"],
) -> List[_ClusterBox]:
    """Compute nested bounding boxes from innermost to outermost loop."""
    if not loops:
        return []
    loops_inner_first = sorted(loops, key=lambda lp: (len(lp.blocks), lp.header))
    boxes_by_header: Dict[int, _ClusterBox] = {}
    ordered_boxes: List[_ClusterBox] = []

    for loop in loops_inner_first:
        min_x: Optional[float] = None
        min_y: Optional[float] = None
        max_x: Optional[float] = None
        max_y: Optional[float] = None
        loop_set = set(loop.blocks)

        for b_start in loop.blocks:
            if b_start not in nodes:
                continue
            n = nodes[b_start]
            if min_x is None or n.x < min_x:
                min_x = n.x
            if min_y is None or n.y < min_y:
                min_y = n.y
            if max_x is None or (n.x + n.width) > max_x:
                max_x = n.x + n.width
            if max_y is None or (n.y + n.height) > max_y:
                max_y = n.y + n.height

        # Expand to enclose any strictly inner loop cluster already computed.
        for inner_loop in loops_inner_first:
            if inner_loop.header == loop.header:
                continue
            if inner_loop.header not in boxes_by_header:
                continue
            if set(inner_loop.blocks).issubset(loop_set):
                inner_box = boxes_by_header[inner_loop.header]
                if min_x is None or inner_box.x < min_x:
                    min_x = inner_box.x
                if min_y is None or inner_box.y < min_y:
                    min_y = inner_box.y
                if max_x is None or (inner_box.x + inner_box.width) > max_x:
                    max_x = inner_box.x + inner_box.width
                if max_y is None or (inner_box.y + inner_box.height) > max_y:
                    max_y = inner_box.y + inner_box.height

        if min_x is None or min_y is None or max_x is None or max_y is None:
            continue

        label = _loop_cluster_label(loop, summary_by_header, stall_by_header)
        min_label_w = len(label) * (_CHAR_WIDTH * 0.92) + 20.0
        box_x = min_x - _CLUSTER_PAD
        box_y = min_y - _CLUSTER_PAD - _CLUSTER_LABEL_HEIGHT
        box_w = max(max_x - min_x + _CLUSTER_PAD * 2.0, min_label_w)
        box_h = max_y - min_y + _CLUSTER_PAD * 2.0 + _CLUSTER_LABEL_HEIGHT
        cbox = _ClusterBox(
            header=loop.header,
            label=label,
            x=box_x,
            y=box_y,
            width=box_w,
            height=box_h,
        )
        boxes_by_header[loop.header] = cbox
        ordered_boxes.append(cbox)

    # Render outermost first so inner dashed boxes sit cleanly inside.
    ordered_boxes.reverse()
    return ordered_boxes


def _render_edge_path(
    edge: _EdgeSpec,
    nodes: Dict[int, _NodeLayout],
    graph_left: float,
    graph_right: float,
    back_lane_idx: int,
    skip_lane_idx: int,
    port_out_offset: float,
    port_in_offset: float,
) -> Tuple[str, Optional[Tuple[float, float, str, bool]]]:
    src = nodes[edge.src]
    dst = nodes[edge.dst]
    label_info: Optional[Tuple[float, float, str, bool]] = None

    if edge.is_back_edge:
        lane_x = graph_left - _LANE_MARGIN - back_lane_idx * _LANE_STEP
        if edge.src == edge.dst:
            y_start = src.y + src.height - min(22.0, src.height * 0.25)
            y_end = src.y + min(22.0, src.height * 0.25)
            if y_start - y_end < _SELF_LOOP_DROP:
                y_start = src.y + src.height * 0.72
                y_end = src.y + src.height * 0.28
            d = (
                f"M {_fmt_num(src.x)} {_fmt_num(y_start)} "
                f"L {_fmt_num(lane_x + 6.0)} {_fmt_num(y_start)} "
                f"Q {_fmt_num(lane_x)} {_fmt_num(y_start)} {_fmt_num(lane_x)} {_fmt_num(y_start - 6.0)} "
                f"L {_fmt_num(lane_x)} {_fmt_num(y_end + 6.0)} "
                f"Q {_fmt_num(lane_x)} {_fmt_num(y_end)} {_fmt_num(lane_x + 6.0)} {_fmt_num(y_end)} "
                f"L {_fmt_num(dst.x - 2.0)} {_fmt_num(y_end)}"
            )
        else:
            y_start = src.y + src.height * 0.5
            y_end = dst.y + min(22.0, dst.height * 0.35)
            d = (
                f"M {_fmt_num(src.x)} {_fmt_num(y_start)} "
                f"L {_fmt_num(lane_x + 8.0)} {_fmt_num(y_start)} "
                f"Q {_fmt_num(lane_x)} {_fmt_num(y_start)} {_fmt_num(lane_x)} {_fmt_num(y_start - 8.0)} "
                f"L {_fmt_num(lane_x)} {_fmt_num(y_end + 8.0)} "
                f"Q {_fmt_num(lane_x)} {_fmt_num(y_end)} {_fmt_num(lane_x + 8.0)} {_fmt_num(y_end)} "
                f"L {_fmt_num(dst.x - 2.0)} {_fmt_num(y_end)}"
            )
        if edge.label:
            pill_w = _edge_pill_width(edge.label)
            label_info = (lane_x - pill_w * 0.5 - 6.0, (y_start + y_end) * 0.5, edge.label, True)
        svg_path = (
            f'  <path d="{d}" fill="none" stroke="#dc2626" stroke-width="2.2" '
            'marker-end="url(#arrow-back)"/>'
        )
        return (svg_path, label_info)

    if dst.layer == src.layer + 1:
        x1 = src.x + src.width * 0.5 + port_out_offset
        y1 = src.y + src.height
        x2 = dst.x + dst.width * 0.5 + port_in_offset
        y2 = dst.y - 2.0
        mid_y = (y1 + y2) * 0.5
        if abs(x1 - x2) < 1.5:
            d = f"M {_fmt_num(x1)} {_fmt_num(y1)} L {_fmt_num(x2)} {_fmt_num(y2)}"
        else:
            d = (
                f"M {_fmt_num(x1)} {_fmt_num(y1)} "
                f"C {_fmt_num(x1)} {_fmt_num(mid_y)}, "
                f"{_fmt_num(x2)} {_fmt_num(mid_y)}, "
                f"{_fmt_num(x2)} {_fmt_num(y2)}"
            )
        if edge.label:
            label_info = ((x1 + x2) * 0.5, mid_y, edge.label, False)
        svg_path = (
            f'  <path d="{d}" fill="none" stroke="#475569" stroke-width="1.5" '
            'marker-end="url(#arrow-normal)"/>'
        )
        return (svg_path, label_info)

    # Forward skip (or same-layer forward edge): route cleanly along the right side.
    lane_x = graph_right + _LANE_MARGIN + skip_lane_idx * _LANE_STEP
    x1 = src.x + src.width
    y1 = src.y + min(22.0, src.height * 0.45)
    x2 = dst.x + dst.width + 2.0
    y2 = dst.y + min(22.0, dst.height * 0.45)
    if y2 >= y1:
        d = (
            f"M {_fmt_num(x1)} {_fmt_num(y1)} "
            f"L {_fmt_num(lane_x - 8.0)} {_fmt_num(y1)} "
            f"Q {_fmt_num(lane_x)} {_fmt_num(y1)} {_fmt_num(lane_x)} {_fmt_num(y1 + 8.0)} "
            f"L {_fmt_num(lane_x)} {_fmt_num(y2 - 8.0)} "
            f"Q {_fmt_num(lane_x)} {_fmt_num(y2)} {_fmt_num(lane_x - 8.0)} {_fmt_num(y2)} "
            f"L {_fmt_num(x2)} {_fmt_num(y2)}"
        )
    else:
        d = (
            f"M {_fmt_num(x1)} {_fmt_num(y1)} "
            f"L {_fmt_num(lane_x - 8.0)} {_fmt_num(y1)} "
            f"Q {_fmt_num(lane_x)} {_fmt_num(y1)} {_fmt_num(lane_x)} {_fmt_num(y1 - 8.0)} "
            f"L {_fmt_num(lane_x)} {_fmt_num(y2 + 8.0)} "
            f"Q {_fmt_num(lane_x)} {_fmt_num(y2)} {_fmt_num(lane_x - 8.0)} {_fmt_num(y2)} "
            f"L {_fmt_num(x2)} {_fmt_num(y2)}"
        )
    if edge.label:
        pill_w = _edge_pill_width(edge.label)
        label_info = (lane_x + pill_w * 0.5 + 6.0, (y1 + y2) * 0.5, edge.label, False)
    svg_path = (
        f'  <path d="{d}" fill="none" stroke="#475569" stroke-width="1.5" '
        'marker-end="url(#arrow-normal)"/>'
    )
    return (svg_path, label_info)


def format_cfg_svg(
    cfg: CFG,
    df: Optional[DataflowResult] = None,
    sb: Optional["ScoreboardResult"] = None,
    title: Optional[str] = None,
    uniform_labels: Optional[Dict[int, str]] = None,
) -> str:
    """Render the CFG (and optional dataflow/scoreboard annotations) as standalone SVG.

    Uses a pure-Python layered DAG layout with zero external dependencies (no Graphviz
    required). Back-edges (including self-loops) are routed in bold red along the left
    margin, forward skip edges along the right margin, and natural loops are enclosed in
    dashed blue cluster boxes. Verified branch conditions are rendered on edges.

    Args:
        cfg: Control-flow graph to render.
        df: Optional dataflow result used to annotate block nodes and loop clusters.
        sb: Optional scoreboard result used to annotate stall metrics and highlight
            blocks with high stalls.
        title: Optional title drawn at the top of the SVG canvas.
        uniform_labels: Optional mapping from 32-bit uniform register index to binding name.

    Returns:
        Standalone valid SVG XML document string.
    """
    nodes, clusters, edges, graph_left, graph_right, content_bottom, total_width = _build_layout(
        cfg, df, sb, uniform_labels=uniform_labels
    )

    y_offset = _TITLE_HEIGHT if title else 0.0
    total_height = content_bottom + y_offset + _LEGEND_HEIGHT + _OUTER_PAD_BOTTOM
    if title:
        min_title_w = len(title) * 8.0 + _OUTER_PAD_X * 2.0
        if min_title_w > total_width:
            total_width = min_title_w

    # Ensure legend fits cleanly.
    has_loops = len(clusters) > 0
    has_back_edges = False
    for edge in edges:
        if edge.is_back_edge:
            has_back_edges = True
            break
    has_high_stall_node = False
    for node in nodes.values():
        if node.has_high_stall:
            has_high_stall_node = True
            break
    legend_min_w = 240.0
    if has_loops:
        legend_min_w += 110.0
    if has_back_edges:
        legend_min_w += 110.0
    if has_high_stall_node:
        legend_min_w += 110.0
    if legend_min_w > total_width:
        total_width = legend_min_w

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_fmt_num(total_width)}" '
        f'height="{_fmt_num(total_height)}" '
        f'viewBox="0 0 {_fmt_num(total_width)} {_fmt_num(total_height)}" '
        f'font-family="{_FONT_FAMILY}">',
        "  <defs>",
        '    <marker id="arrow-normal" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>',
        "    </marker>",
        '    <marker id="arrow-back" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>',
        "    </marker>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{_fmt_num(total_width)}" '
        f'height="{_fmt_num(total_height)}" fill="#ffffff"/>',
    ]

    if title:
        lines.append(
            f'  <text x="{_fmt_num(_OUTER_PAD_X)}" y="24.0" font-size="13" '
            f'font-weight="bold" fill="#0f172a">{escape(title)}</text>'
        )

    lines.append(f'  <g transform="translate(0, {_fmt_num(y_offset)})">')

    # 1. Loop clusters (behind edges and nodes).
    for cbox in clusters:
        lines.append(
            f'  <rect x="{_fmt_num(cbox.x)}" y="{_fmt_num(cbox.y)}" '
            f'width="{_fmt_num(cbox.width)}" height="{_fmt_num(cbox.height)}" '
            'rx="8" ry="8" fill="#eff6ff" fill-opacity="0.45" '
            'stroke="#2563eb" stroke-width="1.5" stroke-dasharray="6,4"/>'
        )
        lines.append(
            f'  <text x="{_fmt_num(cbox.x + 8.0)}" y="{_fmt_num(cbox.y + 14.0)}" '
            f'font-size="10.5" font-weight="bold" fill="#1d4ed8">{escape(cbox.label)}</text>'
        )

    # 2. Edges (compute small horizontal port spreads for adjacent-layer fanout/fanin).
    out_adj: Dict[int, List[_EdgeSpec]] = {}
    in_adj: Dict[int, List[_EdgeSpec]] = {}
    for edge in edges:
        if edge.is_back_edge:
            continue
        if nodes[edge.dst].layer == nodes[edge.src].layer + 1:
            if edge.src not in out_adj:
                out_adj[edge.src] = []
            out_adj[edge.src].append(edge)
            if edge.dst not in in_adj:
                in_adj[edge.dst] = []
            in_adj[edge.dst].append(edge)

    out_offset_map: Dict[Tuple[int, int], float] = {}
    for src_id, edge_list in out_adj.items():
        if len(edge_list) <= 1:
            continue
        edge_list.sort(key=lambda e: nodes[e.dst].x)
        span = min(40.0, nodes[src_id].width * 0.4)
        for idx, edge in enumerate(edge_list):
            frac = idx / (len(edge_list) - 1) - 0.5
            out_offset_map[(edge.src, edge.dst)] = frac * span

    in_offset_map: Dict[Tuple[int, int], float] = {}
    for dst_id, edge_list in in_adj.items():
        if len(edge_list) <= 1:
            continue
        edge_list.sort(key=lambda e: nodes[e.src].x)
        span = min(40.0, nodes[dst_id].width * 0.4)
        for idx, edge in enumerate(edge_list):
            frac = idx / (len(edge_list) - 1) - 0.5
            in_offset_map[(edge.src, edge.dst)] = frac * span

    back_lane_idx = 0
    skip_lane_idx = 0
    edge_labels: List[Tuple[float, float, str, bool]] = []
    # Draw normal edges first, then back-edges on top so red loops stay crisp.
    for edge in edges:
        if edge.is_back_edge:
            continue
        is_skip = nodes[edge.dst].layer != nodes[edge.src].layer + 1
        lane_for_edge = skip_lane_idx if is_skip else 0
        if is_skip:
            skip_lane_idx += 1
        key = (edge.src, edge.dst)
        port_out = out_offset_map[key] if key in out_offset_map else 0.0
        port_in = in_offset_map[key] if key in in_offset_map else 0.0
        svg_path, label_info = _render_edge_path(
            edge,
            nodes,
            graph_left,
            graph_right,
            0,
            lane_for_edge,
            port_out,
            port_in,
        )
        lines.append(svg_path)
        if label_info is not None:
            edge_labels.append(label_info)
    for edge in edges:
        if not edge.is_back_edge:
            continue
        svg_path, label_info = _render_edge_path(
            edge,
            nodes,
            graph_left,
            graph_right,
            back_lane_idx,
            0,
            0.0,
            0.0,
        )
        lines.append(svg_path)
        if label_info is not None:
            edge_labels.append(label_info)
        back_lane_idx += 1

    # 2b. Edge condition pill labels (drawn over edges/clusters, under block cards).
    for cx, cy, lbl_text, is_back in edge_labels:
        pill_w = _edge_pill_width(lbl_text)
        pill_h = 16.0
        stroke = "#fca5a5" if is_back else "#cbd5e1"
        text_color = "#b91c1c" if is_back else "#334155"
        bg_color = "#fef2f2" if is_back else "#f8fafc"
        lines.append(
            f'  <rect x="{_fmt_num(cx - pill_w * 0.5)}" y="{_fmt_num(cy - pill_h * 0.5)}" '
            f'width="{_fmt_num(pill_w)}" height="{_fmt_num(pill_h)}" '
            f'rx="4" ry="4" fill="{bg_color}" stroke="{stroke}" stroke-width="0.9"/>'
        )
        lines.append(
            f'  <text x="{_fmt_num(cx)}" y="{_fmt_num(cy + 3.4)}" text-anchor="middle" '
            f'font-size="9.8" font-weight="bold" fill="{text_color}">{escape(lbl_text)}</text>'
        )

    # 3. Basic block nodes.
    for start in sorted(nodes.keys()):
        node = nodes[start]
        if node.has_high_stall:
            border_color = "#ea580c"
            border_width = "2.2"
            hdr_fill = "#ffedd5"
        elif node.is_loop_header:
            border_color = "#2563eb"
            border_width = "1.6"
            hdr_fill = "#dbeafe"
        else:
            border_color = "#334155"
            border_width = "1.2"
            hdr_fill = "#f1f5f9"

        lines.append(f'  <g id="bb_0x{start:04x}">')
        lines.append(
            f'    <rect x="{_fmt_num(node.x)}" y="{_fmt_num(node.y)}" '
            f'width="{_fmt_num(node.width)}" height="{_fmt_num(node.height)}" '
            f'rx="5" ry="5" fill="#ffffff" stroke="{border_color}" stroke-width="{border_width}"/>'
        )
        # Header background strip (rounded top only via clipped overlap).
        lines.append(
            f'    <rect x="{_fmt_num(node.x + 1.0)}" y="{_fmt_num(node.y + 1.0)}" '
            f'width="{_fmt_num(node.width - 2.0)}" height="{_fmt_num(_HEADER_HEIGHT - 1.0)}" '
            f'rx="4" ry="4" fill="{hdr_fill}"/>'
        )
        lines.append(
            f'    <line x1="{_fmt_num(node.x)}" y1="{_fmt_num(node.y + _HEADER_HEIGHT)}" '
            f'x2="{_fmt_num(node.x + node.width)}" y2="{_fmt_num(node.y + _HEADER_HEIGHT)}" '
            'stroke="#cbd5e1" stroke-width="1"/>'
        )
        lines.append(
            f'    <text x="{_fmt_num(node.x + _NODE_PAD_X)}" '
            f'y="{_fmt_num(node.y + 16.0)}" font-size="11" font-weight="bold" '
            f'fill="#0f172a">{escape(node.header_text)}</text>'
        )

        text_y = node.y + _HEADER_HEIGHT + 14.0
        for meta_line in node.meta_lines:
            lines.append(
                f'    <text x="{_fmt_num(node.x + _NODE_PAD_X)}" '
                f'y="{_fmt_num(text_y)}" font-size="10.2" '
                f'fill="#475569">{escape(meta_line)}</text>'
            )
            text_y += _META_LINE_HEIGHT
        if node.meta_lines:
            lines.append(
                f'    <line x1="{_fmt_num(node.x + 6.0)}" y1="{_fmt_num(text_y - 8.0)}" '
                f'x2="{_fmt_num(node.x + node.width - 6.0)}" y2="{_fmt_num(text_y - 8.0)}" '
                'stroke="#e2e8f0" stroke-width="1"/>'
            )
            text_y += 6.0

        for off_text, mnem_text, op_text in node.inst_lines:
            op_span = f" {escape(op_text)}" if op_text else ""
            lines.append(
                f'    <text x="{_fmt_num(node.x + _NODE_PAD_X)}" '
                f'y="{_fmt_num(text_y)}" font-size="10.8" fill="#0f172a">'
                f'<tspan fill="#64748b">{escape(off_text)}</tspan> '
                f'<tspan font-weight="bold" fill="#0f766e">{escape(mnem_text)}</tspan>'
                f"{op_span}</text>"
            )
            text_y += _LINE_HEIGHT

        lines.append("  </g>")

    lines.append("  </g>")

    # 4. Compact legend along the bottom.
    legend_y = content_bottom + y_offset + 14.0
    lx = _OUTER_PAD_X
    lines.append(
        f'  <line x1="{_fmt_num(lx)}" y1="{_fmt_num(legend_y)}" '
        f'x2="{_fmt_num(lx + 24.0)}" y2="{_fmt_num(legend_y)}" '
        'stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-normal)"/>'
    )
    lines.append(
        f'  <text x="{_fmt_num(lx + 30.0)}" y="{_fmt_num(legend_y + 3.5)}" '
        'font-size="10" fill="#475569">flow / branch</text>'
    )
    lx += 126.0
    if has_back_edges:
        lines.append(
            f'  <line x1="{_fmt_num(lx)}" y1="{_fmt_num(legend_y)}" '
            f'x2="{_fmt_num(lx + 24.0)}" y2="{_fmt_num(legend_y)}" '
            'stroke="#dc2626" stroke-width="2.2" marker-end="url(#arrow-back)"/>'
        )
        lines.append(
            f'  <text x="{_fmt_num(lx + 30.0)}" y="{_fmt_num(legend_y + 3.5)}" '
            'font-size="10" fill="#dc2626">back-edge</text>'
        )
        lx += 108.0
    if has_loops:
        lines.append(
            f'  <rect x="{_fmt_num(lx)}" y="{_fmt_num(legend_y - 6.0)}" '
            'width="18" height="12" rx="2" ry="2" fill="#eff6ff" '
            'stroke="#2563eb" stroke-width="1.2" stroke-dasharray="3,2"/>'
        )
        lines.append(
            f'  <text x="{_fmt_num(lx + 24.0)}" y="{_fmt_num(legend_y + 3.5)}" '
            'font-size="10" fill="#1d4ed8">loop cluster</text>'
        )
        lx += 116.0
    if has_high_stall_node:
        lines.append(
            f'  <rect x="{_fmt_num(lx)}" y="{_fmt_num(legend_y - 6.0)}" '
            'width="18" height="12" rx="2" ry="2" fill="#ffedd5" '
            'stroke="#ea580c" stroke-width="2"/>'
        )
        lines.append(
            f'  <text x="{_fmt_num(lx + 24.0)}" y="{_fmt_num(legend_y + 3.5)}" '
            'font-size="10" fill="#c2410c">high stall</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)
