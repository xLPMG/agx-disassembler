"""Pipeline metadata and _agc.main.constant_program preamble extraction."""

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

from agx_disasm.decoder import DecodeResult, Instruction, decode, format_instruction
from agx_disasm.flatbuffers import FlatBuffer, Table
from agx_disasm.isa import IsaProfile
from agx_disasm.isa.base import Register, reg_u
from agx_disasm.macho import KernelBinary

# Provenance: probes.metadata differential suite on applegpu_g15s.
_ACCESS_MAP: Dict[int, str] = {
    1: "read",
    2: "write",
    3: "read_write",
}

_ADDR_SPACE_MAP: Dict[int, str] = {
    0: "device",
    2: "constant",
    3: "threadgroup",
}

_VERIFIED_GPU_MD_F0_FIELDS = frozenset({0, 1, 2, 3, 4, 9, 14, 18, 28, 41})
_VERIFIED_LD_MD_F0_FIELDS = frozenset({2, 6, 7, 31})
_VERIFIED_LD_MD_F3_FIELDS = frozenset({4})


@dataclass(frozen=True)
class BufferBinding:
    """Resource binding extracted from ``__reflection`` (``AIRR``).

    Attributes:
        index: Metal resource slot index (e.g. ``[[buffer(N)]]`` or ``[[threadgroup(N)]]``).
        name: Source parameter name.
        type_name: Metal source type name.
        address_space: Address space (``"device"``, ``"constant"``, ``"threadgroup"``, or ``"unknown"``).
        access: Access mode (``"read"``, ``"write"``, ``"read_write"``, or ``"unknown"``).
        element_size: Element or struct byte size when present.
        uniform_reg: Optional primary uniform register binding (inline preload if present,
            else 64-bit buffer pointer) if verified.
        pointer_uniform_reg: Optional 64-bit buffer pointer uniform pair (``gm_f0.f4[]``).
        preload_uniform_reg: Optional inline preloaded uniform register or range (``gm_f0.f2[]``).
    """

    index: int
    name: str
    type_name: str
    address_space: str
    access: str
    element_size: Optional[int] = None
    uniform_reg: Optional[str] = None
    pointer_uniform_reg: Optional[str] = None
    preload_uniform_reg: Optional[str] = None


@dataclass(frozen=True)
class ArgumentReflection:
    """Single argument or attribute record from ``__reflection`` (``AIRR``).

    Attributes:
        index: Resource slot index (or 0 for attributes).
        name: Argument or attribute name.
        type_name: Argument or attribute type name.
        kind: Category (``"buffer"``, ``"threadgroup"``, ``"attribute"``, or ``"unknown"``).
        address_space: Address space string when applicable.
        access: Access mode string when applicable.
        raw_flags: Raw ``AIRR`` tag value (``f0``).
    """

    index: int
    name: str
    type_name: str
    kind: str
    address_space: str = ""
    access: str = ""
    raw_flags: int = 0


@dataclass(frozen=True)
class CompilerStat:
    """Compiler timing/pass metric extracted from ``__GPU_STATS_MD``.

    Attributes:
        name: Stat or compiler pass name (e.g. ``"total"``, ``"backend"``).
        value: Numeric stat value from ``__GPU_STATS_MD``.
    """

    name: str
    value: int


@dataclass(frozen=True)
class PreambleSummary:
    """Decoded summary of ``_agc.main.constant_program`` preamble before ``_agc.main``.

    Attributes:
        symbol_name: Preamble symbol name (or ``"constant_program"`` fallback).
        start_offset: Start byte offset of the preamble within ``__text`` (0).
        end_offset: End byte offset of the preamble (``binary.main_offset``).
        total_bytes: Total byte span ``end_offset - start_offset`` including padding.
        active_bytes: Byte span up through the final non-``nop`` instruction.
        padding_bytes: Trailing ``nop`` (``0x0600``) alignment padding bytes.
        decode_result: Full ``DecodeResult`` across the preamble bytes.
        uniforms_written: Sorted tuple of uniform register names (``uN``) written by
            uniform-targeting instructions in the active preamble.
    """

    symbol_name: str
    start_offset: int
    end_offset: int
    total_bytes: int
    active_bytes: int
    padding_bytes: int
    decode_result: DecodeResult
    uniforms_written: Tuple[str, ...]


@dataclass(frozen=True)
class PipelineMetadata:
    """Structured pipeline metadata extracted from Mach-O/archive FlatBuffers sections.

    Attributes:
        kernel_name: Kernel function name.
        stage: Pipeline stage (for example, ``"compute"``).
        entry_symbol: Native entry symbol recorded in ``__GPU_METADATA`` (e.g. ``"agc.main"``).
        preamble_symbol: Constant-program symbol if present in ``KernelBinary.symbols``.
        gpr_count: Allocated 32-bit GPR count (``__GPU_METADATA.root.f0.f0``).
        uniform_reg_count: Allocated 32-bit uniform register count (``__GPU_METADATA.root.f0.f1``).
        threadgroup_memory_bytes: Static threadgroup memory in bytes (``__GPU_METADATA.root.f0.f28``).
        spill_bytes: Stack/local spill memory in bytes (``__GPU_METADATA.root.f0.f14``).
        max_total_threads_per_threadgroup: Optional explicit ``max_total_threads_per_threadgroup``.
        has_barrier: True if kernel uses barriers / threadgroup sync (``__GPU_METADATA.root.f0.f18``).
        uses_dynamic_threadgroup_memory: True if kernel declares dynamic threadgroup memory.
        bindings: Extracted buffer and threadgroup bindings.
        reflection_args: All reflected arguments and built-in attributes.
        stats: Compiler stats from ``__GPU_STATS_MD``.
        present_sections: Sorted tuple of metadata section names present on the binary.
        unverified_fields: Present metadata table fields without differential isolation,
            recorded with raw inline offset, maximum byte span, raw hex bytes, and kind
            (``"u8"``, ``"indirect_offset"``, or ``"inline_bytes"``).
    """

    kernel_name: str
    stage: str
    entry_symbol: str
    preamble_symbol: str
    gpr_count: Optional[int]
    uniform_reg_count: Optional[int]
    threadgroup_memory_bytes: Optional[int]
    spill_bytes: Optional[int]
    max_total_threads_per_threadgroup: Optional[int]
    has_barrier: Optional[bool]
    uses_dynamic_threadgroup_memory: Optional[bool]
    bindings: Tuple[BufferBinding, ...]
    reflection_args: Tuple[ArgumentReflection, ...]
    stats: Tuple[CompilerStat, ...]
    present_sections: Tuple[str, ...]
    unverified_fields: Dict[str, Dict[str, Dict[str, object]]]


def _field_max_span_bytes(table: Table, field_index: int) -> int:
    """Return the upper-bound byte distance from ``field_index`` to the next field or table end.

    This span may include alignment padding, so only a 1-byte span proves exact scalar width.
    """
    pos = table.field_offset(field_index)
    if pos is None:
        return 0
    next_offs: List[int] = [table.table_size]
    for fj in table.present_fields():
        other = table.field_offset(fj)
        if other is not None and other > pos:
            next_offs.append(other - table.offset)
    return (table.offset + min(next_offs)) - pos


def _indirect_offset_target(table: Table, field_index: int, rel: int, max_span: int) -> Optional[int]:
    """Return the indirect target offset if ``field_index`` holds a valid FlatBuffer uoffset."""
    if (rel % 4) != 0 or max_span < 4:
        return None
    pos = table.offset + rel
    # A FlatBuffer uoffset_t is strictly 4 bytes; non-zero trailing bytes inside the
    # field span indicate an inline multi-word value (e.g., u64) rather than alignment padding.
    if max_span > 4:
        for pad_byte in table.buf[pos + 4 : pos + max_span]:
            if pad_byte != 0:
                return None
    uoff = table.read_u32(field_index)
    if uoff is None or uoff < 4 or (uoff % 4) != 0:
        return None
    target = pos + uoff
    table_end = table.offset + table.table_size
    if target < table_end or target >= len(table.buf):
        return None
    vtable_end = table.vtable_offset + table.vtable_size
    if table.vtable_offset <= target < vtable_end:
        return None
    try:
        sub = table.read_table(field_index)
        if sub is not None and sub.table_size >= 4 and sub.vtable_size >= 4:
            return target
    except ValueError:
        pass
    try:
        vlen = table.read_vector_len(field_index)
        if vlen is not None and target + 4 + vlen <= len(table.buf):
            return target
    except ValueError:
        pass
    return None


def _collect_unverified_fields(
    table: Table,
    verified: frozenset[int],
) -> Dict[str, Dict[str, object]]:
    """Collect unverified present fields without fabricating scalar widths or dereferencing uoffsets."""
    result: Dict[str, Dict[str, object]] = {}
    for fi in table.present_fields():
        if fi in verified:
            continue
        pos = table.field_offset(fi)
        if pos is None:
            continue
        rel = pos - table.offset
        max_span = _field_max_span_bytes(table, fi)
        if max_span <= 0:
            continue
        raw_hex = table.buf[pos : pos + max_span].hex()
        if max_span == 1:
            val = table.read_u8(fi)
            if val is not None:
                result[f"f{fi}"] = {
                    "offset": rel,
                    "max_bytes": 1,
                    "raw_hex": raw_hex,
                    "kind": "u8",
                    "value": val,
                }
            continue
        target = _indirect_offset_target(table, fi, rel, max_span)
        if target is not None:
            result[f"f{fi}"] = {
                "offset": rel,
                "max_bytes": max_span,
                "raw_hex": raw_hex,
                "kind": "indirect_offset",
                "target": target,
            }
        else:
            result[f"f{fi}"] = {
                "offset": rel,
                "max_bytes": max_span,
                "raw_hex": raw_hex,
                "kind": "inline_bytes",
            }
    return result


def _extract_buffer_uniform_maps(gm_f0: Table) -> Tuple[Dict[int, str], Dict[int, str]]:
    """Extract verified Metal buffer-slot -> uniform-register mappings from ``__GPU_METADATA.f0``.

    Returns separate ``(pointer_map, preload_map)`` dictionaries so buffers present in both
    ``gm_f0.f4[]`` (64-bit device/constant pointers) and ``gm_f0.f2[]`` (inline preloaded
    constant words) do not overwrite one another.

    Provenance: probes.metadata (buf_1, buf_4, buf_with_const_u32, buf_with_const_struct,
    buf_sparse_bindings) + probes.control_flow (loop_dynamic_short) + probes.mma (sg_mma_f16_f32_acc):
    - ``gm_f0.f4[]`` entries with ``f0 == 5`` (u8) bind 64-bit buffer pointers:
      ``f1`` (u32) = buffer index (default 0), ``f2`` (u32) = starting 32-bit uniform reg (default 0).
    - ``gm_f0.f2[]`` entries with ``f0 == 5`` (u8) bind inline preloaded constant buffers:
      ``f1`` (u32) = buffer index (default 0), ``f2`` (u32) = 32-bit word count (default 1),
      ``f3`` (u32) = starting 32-bit uniform reg (default 0).
    """
    pointer_map: Dict[int, str] = {}
    preload_map: Dict[int, str] = {}
    if gm_f0.field_offset(4) is not None:
        for entry in gm_f0.read_vector_tables(4):
            kind = entry.read_u8(0, 0)
            if kind != 5:
                continue
            buf_idx = entry.read_u32(1, 0)
            u_start = entry.read_u32(2, 0)
            if buf_idx is None or u_start is None:
                continue
            pointer_map[buf_idx] = f"u{u_start}:u{u_start + 1}"

    if gm_f0.field_offset(2) is not None:
        for entry in gm_f0.read_vector_tables(2):
            kind = entry.read_u8(0, 0)
            if kind != 5:
                continue
            buf_idx = entry.read_u32(1, 0)
            words = entry.read_u32(2, 1)
            u_start = entry.read_u32(3, 0)
            if buf_idx is None or words is None or u_start is None:
                continue
            if words <= 1:
                preload_map[buf_idx] = f"u{u_start}"
            else:
                preload_map[buf_idx] = f"u{u_start}..u{u_start + words - 1}"
    return (pointer_map, preload_map)


def extract_metadata(binary: KernelBinary) -> PipelineMetadata:
    """Extract pipeline metadata from ``binary.metadata_sections`` and ``binary.symbols``.

    Field mappings verified via ``probes.metadata`` on ``applegpu_g15s``:
    - ``__GPU_METADATA``: ``root.f0.f0`` = GPR count, ``root.f0.f1`` = uniform reg count,
      ``root.f0.f9`` = dynamic TG arg bytes, ``root.f0.f14``/``f41`` = spill bytes,
      ``root.f0.f18`` = barrier flag, ``root.f0.f28`` = static threadgroup memory bytes,
      ``root.f3.f0`` = entry symbol string (``"agc.main"``).
    - ``__GPU_LD_MD``: ``root.f0.f2`` = stage (``"compute"``), ``root.f0.f7`` = kernel name,
      ``root.f0.f31`` / ``root.f3.f4`` = ``max_total_threads_per_threadgroup``.
    - ``__GPU_STATS_MD``: ``root.f0`` = total stat (u64), ``root.f2[]`` = pass stats
      (``f0`` name, ``f1`` u64 value).
    - ``__reflection`` (``AIRR``): ``root.f1[]`` items with ``f0=0x40000`` (buffer/tg args)
      and ``0x41000..`` (attributes).
    - ``__descriptor`` (``AIRP``): ``root.f3.f0`` = kernel name.

    Args:
        binary: Extracted :class:`KernelBinary`.

    Returns:
        Populated :class:`PipelineMetadata` (gracefully empty/None when sections are absent).

    Raises:
        ValueError: If a present FlatBuffers metadata section is malformed.
    """
    sections = binary.metadata_sections
    present_sections = tuple(sorted(sections.keys()))

    kernel_name = binary.name
    stage = ""
    entry_symbol = ""
    preamble_symbol = ""
    for sym_name in sorted(binary.symbols.keys()):
        if "constant_program" in sym_name:
            preamble_symbol = sym_name
            break

    gpr_count: Optional[int] = None
    uniform_reg_count: Optional[int] = None
    threadgroup_memory_bytes: Optional[int] = None
    spill_bytes: Optional[int] = None
    max_threads: Optional[int] = None
    has_barrier: Optional[bool] = None
    uses_dynamic_tg: Optional[bool] = None
    bindings: List[BufferBinding] = []
    reflection_args: List[ArgumentReflection] = []
    stats: List[CompilerStat] = []
    unverified_fields: Dict[str, Dict[str, Dict[str, object]]] = {}
    buf_pointer_map: Dict[int, str] = {}
    buf_preload_map: Dict[int, str] = {}

    if "__GPU_METADATA" in sections and sections["__GPU_METADATA"]:
        gm_root = FlatBuffer(sections["__GPU_METADATA"]).root_table()
        gm_f0 = gm_root.read_table(0)
        if gm_f0 is not None:
            gpr_count = gm_f0.read_u32(0)
            uniform_reg_count = gm_f0.read_u32(1)
            tg_bytes = gm_f0.read_u32(28)
            threadgroup_memory_bytes = tg_bytes if tg_bytes is not None else 0
            spill_f14 = gm_f0.read_u32(14)
            spill_f41 = gm_f0.read_u32(41)
            if spill_f14 is not None:
                spill_bytes = spill_f14
            elif spill_f41 is not None:
                spill_bytes = spill_f41
            else:
                spill_bytes = 0
            barrier_flag = gm_f0.read_u8(18)
            has_barrier = bool(barrier_flag) if barrier_flag is not None else False
            dyn_tg_bytes = gm_f0.read_u32(9)
            uses_dynamic_tg = dyn_tg_bytes is not None and dyn_tg_bytes > 0
            buf_pointer_map, buf_preload_map = _extract_buffer_uniform_maps(gm_f0)
            unv = _collect_unverified_fields(gm_f0, _VERIFIED_GPU_MD_F0_FIELDS)
            if unv:
                unverified_fields["__GPU_METADATA.f0"] = unv

        gm_f3 = gm_root.read_table(3)
        if gm_f3 is not None:
            entry_val = gm_f3.read_string(0)
            if entry_val is None:
                entry_val = gm_f3.read_string(1)
            if entry_val is not None:
                entry_symbol = entry_val

    if "__GPU_LD_MD" in sections and sections["__GPU_LD_MD"]:
        ld_root = FlatBuffer(sections["__GPU_LD_MD"]).root_table()
        ld_f0 = ld_root.read_table(0)
        if ld_f0 is not None:
            stage_val = ld_f0.read_string(2)
            if stage_val is not None:
                stage = stage_val
            if not kernel_name:
                kname_val = ld_f0.read_string(7)
                if kname_val is not None:
                    kernel_name = kname_val
            max_t = ld_f0.read_u32(31)
            if max_t is not None:
                max_threads = max_t
            unv_ld0 = _collect_unverified_fields(ld_f0, _VERIFIED_LD_MD_F0_FIELDS)
            if unv_ld0:
                unverified_fields["__GPU_LD_MD.f0"] = unv_ld0
        ld_f3 = ld_root.read_table(3)
        if ld_f3 is not None:
            if max_threads is None:
                max_t3 = ld_f3.read_u32(4)
                if max_t3 is not None:
                    max_threads = max_t3
            unv_ld3 = _collect_unverified_fields(ld_f3, _VERIFIED_LD_MD_F3_FIELDS)
            if unv_ld3:
                unverified_fields["__GPU_LD_MD.f3"] = unv_ld3

    if "__descriptor" in sections and sections["__descriptor"]:
        desc_fb = FlatBuffer(sections["__descriptor"])
        desc_root = desc_fb.root_table()
        desc_f3 = desc_root.read_table(3)
        if desc_f3 is not None and not kernel_name:
            kname_desc = desc_f3.read_string(0)
            if kname_desc is not None:
                kernel_name = kname_desc

    if "__reflection" in sections and sections["__reflection"]:
        refl_root = FlatBuffer(sections["__reflection"]).root_table()
        entries = refl_root.read_vector_tables(1)
        for item in entries:
            tag = item.read_u32(0, 0)
            if tag is None:
                tag = 0
            sub = item.read_table(1)
            if sub is None:
                continue
            if tag == 2:
                if not kernel_name:
                    kname_refl = sub.read_string(0)
                    if kname_refl is not None:
                        kernel_name = kname_refl
            elif tag == 0x40000:
                idx = sub.read_u32(2, 0)
                access_code = sub.read_u8(4, 0)
                addr_code = sub.read_u8(5, 0)
                elem_size = sub.read_u32(8)
                type_name = sub.read_string(10)
                arg_name = sub.read_string(11)

                idx_val = idx if idx is not None else 0
                access_str = _ACCESS_MAP[access_code] if access_code in _ACCESS_MAP else "unknown"
                addr_str = _ADDR_SPACE_MAP[addr_code] if addr_code in _ADDR_SPACE_MAP else "unknown"
                type_str = type_name if type_name is not None else ""
                name_str = arg_name if arg_name is not None else ""

                pointer_uniform_reg: Optional[str] = None
                preload_uniform_reg: Optional[str] = None
                if addr_str in ("device", "constant"):
                    if idx_val in buf_pointer_map:
                        pointer_uniform_reg = buf_pointer_map[idx_val]
                    if idx_val in buf_preload_map:
                        preload_uniform_reg = buf_preload_map[idx_val]
                uniform_reg: Optional[str] = (
                    preload_uniform_reg if preload_uniform_reg is not None else pointer_uniform_reg
                )

                bindings.append(
                    BufferBinding(
                        index=idx_val,
                        name=name_str,
                        type_name=type_str,
                        address_space=addr_str,
                        access=access_str,
                        element_size=elem_size,
                        uniform_reg=uniform_reg,
                        pointer_uniform_reg=pointer_uniform_reg,
                        preload_uniform_reg=preload_uniform_reg,
                    )
                )
                arg_kind = "threadgroup" if addr_str == "threadgroup" else "buffer"
                if addr_str == "threadgroup":
                    uses_dynamic_tg = True
                reflection_args.append(
                    ArgumentReflection(
                        index=idx_val,
                        name=name_str,
                        type_name=type_str,
                        kind=arg_kind,
                        address_space=addr_str,
                        access=access_str,
                        raw_flags=tag,
                    )
                )
            elif (tag & 0xFFFFF000) == 0x41000:
                attr_type = sub.read_string(1)
                attr_name = sub.read_string(2)
                reflection_args.append(
                    ArgumentReflection(
                        index=0,
                        name=attr_name if attr_name is not None else "",
                        type_name=attr_type if attr_type is not None else "",
                        kind="attribute",
                        raw_flags=tag,
                    )
                )
        if uses_dynamic_tg is None:
            uses_dynamic_tg = False

    if "__GPU_STATS_MD" in sections and sections["__GPU_STATS_MD"]:
        st_root = FlatBuffer(sections["__GPU_STATS_MD"]).root_table()
        total_stat = st_root.read_u64(0)
        if total_stat is not None:
            stats.append(CompilerStat(name="total", value=total_stat))
        for pass_tbl in st_root.read_vector_tables(2):
            pass_name = pass_tbl.read_string(0)
            pass_val = pass_tbl.read_u64(1)
            if pass_name is not None and pass_val is not None:
                stats.append(CompilerStat(name=pass_name, value=pass_val))

    return PipelineMetadata(
        kernel_name=kernel_name,
        stage=stage,
        entry_symbol=entry_symbol,
        preamble_symbol=preamble_symbol,
        gpr_count=gpr_count,
        uniform_reg_count=uniform_reg_count,
        threadgroup_memory_bytes=threadgroup_memory_bytes,
        spill_bytes=spill_bytes,
        max_total_threads_per_threadgroup=max_threads,
        has_barrier=has_barrier,
        uses_dynamic_threadgroup_memory=uses_dynamic_tg,
        bindings=tuple(bindings),
        reflection_args=tuple(reflection_args),
        stats=tuple(stats),
        present_sections=present_sections,
        unverified_fields=unverified_fields,
    )


_PREAMBLE_EXT_UNIFORM_MNEMONICS = frozenset(
    {
        "iadd_isub",
        "imad_imul",
        "conv",
        "asr",
        "shift_extr",
        "sfu",
        "simd_shuffle",
        "simd_reduce",
    }
)


def _preamble_inst_writes_uniform(inst: Instruction) -> bool:
    """Return True if a preamble instruction targets the uniform register file ``uN``.

    Empirically verified across ``probes.metadata`` (``buf_with_const_u32``,
    ``preamble_const_expr``, ``preamble_f32_mul_u``, ``preamble_f32_add_u``,
    ``preamble_select_u``, ``preamble_mov4_u``), ``probes.conditions`` (``u32_uni_imm_*``),
    and multi-uniform MPP preambles:
    - 4-byte ``mov`` (``b0 & 0x07 == 3``) with bit 26 (``b3 & 0x04``) set.
    - 10-byte ``bitop`` with bit 38 (``b4 & 0x40``) set.
    - Extended 3-byte-header ALU instructions with bit 33 (``b4 & 0x02``) clear.
    - Extended ``f32_alu`` / ``f16_alu`` (excluding 4-byte short and 6-byte ``ffma``) with
      bit 6 of the half-select byte (``raw[6]`` on 8/10/12-byte ``ffma``, ``raw[4]`` otherwise) set.
    """
    raw = inst.raw
    if inst.mnemonic == "mov" and len(raw) == 4 and (raw[0] & 0x07) == 3:
        return (raw[3] & 0x04) != 0
    if inst.mnemonic == "bitop" and len(raw) == 10:
        return (raw[4] & 0x40) != 0
    if inst.mnemonic in _PREAMBLE_EXT_UNIFORM_MNEMONICS and len(raw) >= 8:
        return (raw[4] & 0x02) == 0
    if inst.mnemonic in ("f32_alu", "f16_alu") and len(raw) >= 6:
        sub = raw[2] & 0x03
        if sub == 2 and len(raw) == 6:
            return False
        half_byte = raw[6] if (sub == 2 and len(raw) >= 8) else raw[4]
        return (half_byte & 0x40) != 0
    return False


def _rewrite_dst_operand_text(operands: str, old_token: str, new_token: str) -> str:
    """Replace the destination register token in ``operands`` without touching source operands."""
    if "," in operands:
        head, tail = operands.split(",", 1)
        sep = ","
    else:
        head = operands
        tail = ""
        sep = ""
    parts = head.rsplit(" ", 1)
    if len(parts) == 2 and parts[1] == old_token:
        return f"{parts[0]} {new_token}{sep}{tail}"
    if head == old_token:
        return f"{new_token}{sep}{tail}"
    return operands


def _rewrite_preamble_instruction(inst: Instruction) -> Instruction:
    """Rewrite preamble-specific uniform reads and uniform destinations on one instruction.

    In ``_agc.main.constant_program``, the ``0x0c 0x8x`` ``mov`` form reads the preamble's
    input uniform slots (``u4..u15``) rather than per-thread spill memory (``sN``), and
    uniform-targeting ALU instructions write ``uN`` rather than ``rN``.
    """
    if inst.is_unknown:
        return inst

    reads = inst.reads
    writes = inst.writes
    operands = inst.operands
    changed = False

    if inst.mnemonic == "mov" and any(reg.file == "s" for reg in reads):
        new_reads: List[Register] = []
        for reg in reads:
            if reg.file == "s":
                u_reg = reg_u(reg.index, width=reg.width, half=reg.half, count=reg.count)
                new_reads.append(u_reg)
                old_tok = reg.format()
                new_tok = u_reg.format()
                if operands.endswith(f", {old_tok}"):
                    operands = operands[: -len(old_tok)] + new_tok
                changed = True
            else:
                new_reads.append(reg)
        reads = tuple(new_reads)

    if _preamble_inst_writes_uniform(inst) and any(reg.file == "r" for reg in writes):
        new_writes: List[Register] = []
        for reg in writes:
            if reg.file == "r":
                u_reg = reg_u(reg.index, width=reg.width, half=reg.half, count=reg.count)
                new_writes.append(u_reg)
                operands = _rewrite_dst_operand_text(operands, reg.format(), u_reg.format())
                changed = True
            else:
                new_writes.append(reg)
        writes = tuple(new_writes)

    if not changed:
        return inst
    return replace(inst, operands=operands, reads=reads, writes=writes)


def _uniform_reg_sort_key(reg: Register) -> Tuple[int, int, str]:
    half_ord = 1 if reg.half == "h" else 0
    return (reg.index, half_ord, reg.format())


def decode_preamble(
    binary: KernelBinary,
    isa: Optional[IsaProfile] = None,
) -> Optional[PreambleSummary]:
    """Decode the ``_agc.main.constant_program`` preamble preceding ``binary.main_offset``.

    Args:
        binary: Extracted :class:`KernelBinary`.
        isa: Optional :class:`IsaProfile` (defaults to ``get_isa(binary.arch)``).

    Returns:
        :class:`PreambleSummary`, or None if ``binary.main_offset == 0``.
    """
    if binary.main_offset <= 0:
        return None

    pre_symbol = "constant_program"
    for sym_name in sorted(binary.symbols.keys()):
        if "constant_program" in sym_name:
            pre_symbol = sym_name
            break

    preamble_bytes = binary.text[: binary.main_offset]
    pre_binary = KernelBinary(
        arch=binary.arch,
        text=preamble_bytes,
        main_offset=0,
        symbols={pre_symbol: 0},
        sha256=binary.sha256,
        source_path=binary.source_path,
        name=binary.name,
        kernel_index=binary.kernel_index,
    )
    raw_res = decode(pre_binary, isa=isa)

    last_active = len(raw_res.instructions)
    while last_active > 0 and raw_res.instructions[last_active - 1].mnemonic == "nop":
        last_active -= 1

    rewritten_insts: List[Instruction] = []
    for idx, inst in enumerate(raw_res.instructions):
        if idx < last_active:
            rewritten_insts.append(_rewrite_preamble_instruction(inst))
        else:
            rewritten_insts.append(inst)

    res = replace(raw_res, instructions=tuple(rewritten_insts))

    active_bytes = 0
    for idx in range(last_active):
        inst = res.instructions[idx]
        end_off = inst.offset + len(inst.raw)
        if end_off > active_bytes:
            active_bytes = end_off

    padding_bytes = len(preamble_bytes) - active_bytes
    written_uniforms: Dict[str, Register] = {}
    for idx in range(last_active):
        inst = res.instructions[idx]
        for reg in inst.writes:
            if reg.file != "u":
                continue
            label = reg.format()
            if label not in written_uniforms:
                written_uniforms[label] = reg

    sorted_uniforms = tuple(
        u_reg.format()
        for u_reg in sorted(written_uniforms.values(), key=_uniform_reg_sort_key)
    )

    return PreambleSummary(
        symbol_name=pre_symbol,
        start_offset=0,
        end_offset=binary.main_offset,
        total_bytes=len(preamble_bytes),
        active_bytes=active_bytes,
        padding_bytes=padding_bytes,
        decode_result=res,
        uniforms_written=sorted_uniforms,
    )


def format_metadata(meta: PipelineMetadata) -> str:
    """Format a :class:`PipelineMetadata` summary for CLI display."""
    lines: List[str] = ["metadata:"]
    if meta.kernel_name:
        lines.append(f"  kernel_name: {meta.kernel_name}")
    if meta.stage:
        lines.append(f"  stage: {meta.stage}")
    if meta.entry_symbol:
        lines.append(f"  entry_symbol: {meta.entry_symbol}")
    if meta.preamble_symbol:
        lines.append(f"  preamble_symbol: {meta.preamble_symbol}")
    if meta.gpr_count is not None:
        lines.append(f"  gpr_count: {meta.gpr_count}")
    if meta.uniform_reg_count is not None:
        lines.append(f"  uniform_reg_count: {meta.uniform_reg_count}")
    if meta.threadgroup_memory_bytes is not None:
        lines.append(f"  threadgroup_memory_bytes: {meta.threadgroup_memory_bytes}")
    if meta.spill_bytes is not None:
        lines.append(f"  spill_bytes: {meta.spill_bytes}")
    if meta.max_total_threads_per_threadgroup is not None:
        lines.append(
            f"  max_total_threads_per_threadgroup: {meta.max_total_threads_per_threadgroup}"
        )
    if meta.has_barrier is not None:
        lines.append(f"  has_barrier: {meta.has_barrier}")
    if meta.uses_dynamic_threadgroup_memory is not None:
        lines.append(
            f"  uses_dynamic_threadgroup_memory: {meta.uses_dynamic_threadgroup_memory}"
        )
    if meta.bindings:
        lines.append("  bindings:")
        for b in meta.bindings:
            sz_str = f" size={b.element_size}" if b.element_size is not None else ""
            if (
                b.pointer_uniform_reg is not None
                and b.preload_uniform_reg is not None
                and b.pointer_uniform_reg != b.preload_uniform_reg
            ):
                u_str = f" @ {b.preload_uniform_reg} (ptr {b.pointer_uniform_reg})"
            elif b.uniform_reg is not None:
                u_str = f" @ {b.uniform_reg}"
            else:
                u_str = ""
            lines.append(
                f"    [{b.index}] {b.address_space} {b.access} {b.type_name} {b.name}{sz_str}{u_str}"
            )
    if meta.reflection_args:
        attrs = [arg for arg in meta.reflection_args if arg.kind == "attribute"]
        if attrs:
            lines.append("  attributes:")
            for attr in attrs:
                lines.append(f"    {attr.type_name} {attr.name}")
    if meta.stats:
        stat_str = ", ".join(f"{st.name}={st.value}" for st in meta.stats)
        lines.append(f"  stats: {stat_str}")
    if meta.present_sections:
        lines.append(f"  sections: {', '.join(meta.present_sections)}")
    return "\n".join(lines)


def format_preamble(preamble: PreambleSummary, show_hex: bool = True) -> str:
    """Format a decoded :class:`PreambleSummary` omitting trailing ``nop`` padding."""
    res = preamble.decode_result
    lines: List[str] = [
        f"; preamble={preamble.symbol_name} bytes={preamble.total_bytes} "
        f"active={preamble.active_bytes} padding={preamble.padding_bytes} "
        f"coverage={res.coverage_pct:.1f}%"
    ]
    for inst in res.instructions:
        if inst.offset >= preamble.active_bytes and inst.mnemonic == "nop":
            continue
        lines.append(format_instruction(inst, show_hex=show_hex))
    if preamble.padding_bytes > 0:
        lines.append(f"; ... {preamble.padding_bytes} bytes nop (0x0600) padding ...")
    return "\n".join(lines)


def metadata_to_dict(meta: PipelineMetadata) -> Dict[str, object]:
    """Serialize :class:`PipelineMetadata` into a JSON-compatible dictionary."""
    bindings_list: List[Dict[str, object]] = []
    for b in meta.bindings:
        entry: Dict[str, object] = {
            "index": b.index,
            "name": b.name,
            "type_name": b.type_name,
            "address_space": b.address_space,
            "access": b.access,
            "element_size": b.element_size,
            "uniform_reg": b.uniform_reg,
        }
        if b.pointer_uniform_reg is not None:
            entry["pointer_uniform_reg"] = b.pointer_uniform_reg
        if b.preload_uniform_reg is not None:
            entry["preload_uniform_reg"] = b.preload_uniform_reg
        bindings_list.append(entry)

    refl_list: List[Dict[str, object]] = []
    for arg in meta.reflection_args:
        refl_list.append(
            {
                "index": arg.index,
                "name": arg.name,
                "type_name": arg.type_name,
                "kind": arg.kind,
                "address_space": arg.address_space,
                "access": arg.access,
                "raw_flags": arg.raw_flags,
            }
        )

    stats_list: List[Dict[str, object]] = []
    for st in meta.stats:
        stats_list.append({"name": st.name, "value": st.value})

    return {
        "kernel_name": meta.kernel_name,
        "stage": meta.stage,
        "entry_symbol": meta.entry_symbol,
        "preamble_symbol": meta.preamble_symbol,
        "gpr_count": meta.gpr_count,
        "uniform_reg_count": meta.uniform_reg_count,
        "threadgroup_memory_bytes": meta.threadgroup_memory_bytes,
        "spill_bytes": meta.spill_bytes,
        "max_total_threads_per_threadgroup": meta.max_total_threads_per_threadgroup,
        "has_barrier": meta.has_barrier,
        "uses_dynamic_threadgroup_memory": meta.uses_dynamic_threadgroup_memory,
        "bindings": bindings_list,
        "reflection_args": refl_list,
        "stats": stats_list,
        "present_sections": list(meta.present_sections),
        "unverified_fields": meta.unverified_fields,
    }


def preamble_to_dict(preamble: PreambleSummary) -> Dict[str, object]:
    """Serialize :class:`PreambleSummary` into a JSON-compatible dictionary."""
    inst_list: List[Dict[str, object]] = []
    for inst in preamble.decode_result.instructions:
        if inst.offset >= preamble.active_bytes and inst.mnemonic == "nop":
            continue
        inst_list.append(
            {
                "offset": inst.offset,
                "raw": inst.raw.hex(),
                "mnemonic": inst.mnemonic,
                "subop": inst.subop,
                "operands": inst.operands,
                "kind": inst.kind,
                "is_unknown": inst.is_unknown,
                "reads": [r.to_dict() for r in inst.reads],
                "writes": [w.to_dict() for w in inst.writes],
                "immediates": [im.to_dict() for im in inst.immediates],
            }
        )

    return {
        "symbol_name": preamble.symbol_name,
        "start_offset": preamble.start_offset,
        "end_offset": preamble.end_offset,
        "total_bytes": preamble.total_bytes,
        "active_bytes": preamble.active_bytes,
        "padding_bytes": preamble.padding_bytes,
        "unknown_bytes": preamble.decode_result.unknown_bytes,
        "coverage_pct": preamble.decode_result.coverage_pct,
        "uniforms_written": list(preamble.uniforms_written),
        "instructions": inst_list,
    }


@dataclass(frozen=True)
class RegisterBoundsViolation:
    """Single decoded register reference exceeding hardware allocation metadata.

    Attributes:
        offset: Instruction byte offset in ``__text``.
        mnemonic: Instruction mnemonic.
        operand: Formatted register operand text.
        file: Storage file (``"r"``, ``"u"``, or ``"s"``).
        register_word: Highest 32-bit word index referenced by the operand.
        limit: Exclusive upper bound in 32-bit words (``gpr_count``, ``uniform_reg_count``,
            or ``spill_bytes // 4``).
    """

    offset: int
    mnemonic: str
    operand: str
    file: str
    register_word: int
    limit: int

    def format(self) -> str:
        """Format this violation as a concise one-line diagnostic."""
        return (
            f"0x{self.offset:04x} {self.mnemonic} {self.operand}: "
            f"{self.file}{self.register_word} >= {self.limit}"
        )


def check_register_bounds(
    result: DecodeResult,
    meta: PipelineMetadata,
) -> Tuple[RegisterBoundsViolation, ...]:
    """Validate decoded register operands against ``__GPU_METADATA`` resource counts.

    Checks that every non-unknown instruction operand stays within the kernel's
    allocated GPRs (``max_r < gpr_count``), uniform registers (``max_u < uniform_reg_count``),
    and per-thread spill slots (``(max_s + 1) * 4 <= spill_bytes``).

    Args:
        result: Decoded instruction stream for ``_agc.main``.
        meta: Extracted :class:`PipelineMetadata` for the same kernel.

    Returns:
        Tuple of :class:`RegisterBoundsViolation` entries (empty when all operands fit).
    """
    violations: List[RegisterBoundsViolation] = []
    for inst in result.instructions:
        if inst.is_unknown:
            continue
        for reg in inst.reads + inst.writes:
            slots = reg.half_slots()
            if not slots:
                continue
            max_word = max(slots) // 2
            if reg.file == "r" and meta.gpr_count is not None:
                if max_word >= meta.gpr_count:
                    violations.append(
                        RegisterBoundsViolation(
                            offset=inst.offset,
                            mnemonic=inst.mnemonic,
                            operand=reg.format(),
                            file="r",
                            register_word=max_word,
                            limit=meta.gpr_count,
                        )
                    )
            elif reg.file == "u" and meta.uniform_reg_count is not None:
                if max_word >= meta.uniform_reg_count:
                    violations.append(
                        RegisterBoundsViolation(
                            offset=inst.offset,
                            mnemonic=inst.mnemonic,
                            operand=reg.format(),
                            file="u",
                            register_word=max_word,
                            limit=meta.uniform_reg_count,
                        )
                    )
            elif reg.file == "s" and meta.spill_bytes is not None:
                if (max_word + 1) * 4 > meta.spill_bytes:
                    violations.append(
                        RegisterBoundsViolation(
                            offset=inst.offset,
                            mnemonic=inst.mnemonic,
                            operand=reg.format(),
                            file="s",
                            register_word=max_word,
                            limit=meta.spill_bytes // 4,
                        )
                    )
    return tuple(violations)


def _parse_uniform_reg_index(token: str) -> Optional[int]:
    if not token.startswith("u"):
        return None
    rest = token[1:]
    if not rest.isdigit():
        return None
    return int(rest)


def _add_uniform_spec_labels(labels: Dict[int, str], ureg: str, base_name: str) -> None:
    if ":" in ureg:
        parts = ureg.split(":", 1)
        start = _parse_uniform_reg_index(parts[0])
        end = _parse_uniform_reg_index(parts[1])
        if start is not None and end is not None and end >= start:
            for u_idx in range(start, end + 1):
                labels[u_idx] = base_name
    elif ".." in ureg:
        parts = ureg.split("..", 1)
        start = _parse_uniform_reg_index(parts[0])
        end = _parse_uniform_reg_index(parts[1])
        if start is not None and end is not None and end >= start:
            for u_idx in range(start, end + 1):
                offset = u_idx - start
                if offset == 0:
                    labels[u_idx] = base_name
                else:
                    labels[u_idx] = f"{base_name}[+{offset}]"
    else:
        start = _parse_uniform_reg_index(ureg)
        if start is not None:
            labels[start] = base_name


def uniform_binding_labels(meta: PipelineMetadata) -> Dict[int, str]:
    """Map 32-bit uniform register indices to human-readable buffer/constant parameter names.

    Includes both 64-bit pointer pairs (``pointer_uniform_reg``) and inline preloaded
    uniform words (``preload_uniform_reg``) when both exist for a binding.

    Args:
        meta: Extracted :class:`PipelineMetadata`.

    Returns:
        Mapping from 32-bit uniform register index ``uN`` to binding label
        (e.g., ``{0: "in", 1: "in", 2: "out", 3: "out", 6: "count"}``).
    """
    labels: Dict[int, str] = {}
    for binding in meta.bindings:
        base_name = binding.name if binding.name else f"buf{binding.index}"
        specs: List[str] = []
        if binding.pointer_uniform_reg is not None:
            specs.append(binding.pointer_uniform_reg)
        if binding.preload_uniform_reg is not None and binding.preload_uniform_reg not in specs:
            specs.append(binding.preload_uniform_reg)
        if not specs and binding.uniform_reg is not None:
            specs.append(binding.uniform_reg)
        for ureg in specs:
            _add_uniform_spec_labels(labels, ureg, base_name)
    return labels

