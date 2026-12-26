"""Empirically verified instruction table for applegpu_g15s (M3 Pro)."""

from dataclasses import replace
from typing import Dict, List, Optional, Tuple

from agx_disasm.isa.base import (
    AsyncDomain,
    DecodedOperands,
    HalfPart,
    Immediate,
    IsaProfile,
    OpcodeSpec,
    Operand,
    RegFile,
    Register,
    SyncInfo,
    extract_bits,
    reg_from_half,
    reg_r,
    reg_s,
    reg_sr,
    reg_u,
)

# Special register IDs read by get_sr (probes.basic sr_* kernels); other IDs print as sr0xNN.
SR_NAMES: Dict[int, str] = {
    0x82: "lane_id",
    0x85: "simdgroup_id",
    0x94: "active_thread_index_in_quad",
    0x95: "active_thread_index_in_simdgroup",
    0x97: "active_thread_count_in_simdgroup",
    0x98: "threads_per_tg.x",
    0x99: "threads_per_tg.y",
    0x9A: "threads_per_tg.z",
    0x9C: "tg_id.x",
    0x9D: "tg_id.y",
    0x9E: "tg_id.z",
    0xA0: "tid.x",
    0xA1: "tid.y",
    0xA2: "tid.z",
    0xA4: "tgit.x",
    0xA5: "tgit.y",
    0xA6: "tgit.z",
    0xA7: "tgit_linear",
    0xA8: "dispatch_tptg.x",
    0xA9: "dispatch_tptg.y",
    0xAA: "dispatch_tptg.z",
}

_DEVICE_MEM_LAYOUTS: Dict[int, Tuple[int, int]] = {
    0x21: (16, 1),  # 8-bit scalar in 16-bit half-reg
    0x01: (16, 1),  # 16-bit x1
    0x09: (16, 2),  # 16-bit x2
    0x0D: (16, 3),  # 16-bit x3
    0x07: (16, 4),  # 16-bit x4
    0x11: (32, 1),  # 32-bit x1
    0x19: (32, 2),  # 32-bit x2 / 64-bit
    0x1D: (32, 3),  # 32-bit x3
    0x17: (32, 4),  # 32-bit x4
}

_TG_MEM_LAYOUTS: Dict[int, Tuple[int, int]] = {
    0x04: (16, 1),  # 16-bit x1
    0x0C: (16, 2),  # 16-bit x2
    0x24: (16, 2),  # 16-bit x2 (simdgroup half2, probes.mma sg_load_f16_tg/sg_store_f16_tg)
    0x1C: (16, 4),  # 16-bit x4
    0x44: (32, 1),  # 32-bit x1
    0x4C: (32, 2),  # 32-bit x2
    0x64: (32, 2),  # 32-bit x2 (contiguous float2 threadgroup load)
    0x5C: (32, 4),  # 32-bit x4
}


def _ext_sync(
    raw: bytes,
    is_async_producer: bool = False,
    async_domain: AsyncDomain = "",
    slot_waits: bool = True,
) -> SyncInfo:
    """Decode the ``0x54``-class 6-bit scoreboard wait mask and async producer domain.

    Bits 12-17 wait on scoreboard slots 1-6: the first reader of a producer tagged with
    scoreboard slot ``s`` sets bit ``11 + s`` (verified across ``probes.atomics``
    ``mov_slot_*`` / ``atomic_wait_hp*``, ``probes.high_regs`` ``mov_gpr_hi``,
    ``probes.scoreboard`` ``wait_sfu_slots`` / ``wait_simd_reduce_slots`` /
    ``wait_tg_atomic_slots``, ``probes.spills``, and ``probes.mpp_large``).
    """
    if slot_waits:
        slot_mask = extract_bits(raw, 12, 6) << 1
        sync = _slot_wait_sync(
            slot_mask,
            raw_sync_bits=extract_bits(raw, 12, 12),
            unverified_bits=extract_bits(raw, 12, 12) & 0xFC0,
        )
        return replace(sync, is_async_producer=is_async_producer, async_domain=async_domain)
    return SyncInfo(
        is_async_producer=is_async_producer,
        async_domain=async_domain,
        raw_sync_bits=raw[2],
        unverified_bits=raw[2],
    )


def _float_alu_sync(raw: bytes) -> Optional[SyncInfo]:
    """Decode scoreboard-slot waits in high bits of float ALU instructions.

    6-byte non-ffma and 8-byte ``ffma`` float ALU instructions carry a 3-bit packed
    wait slot (1-6) in bits 5-7 of the last byte (verified across slots 1-6 in
    ``probes.metadata`` ``gpr_mid``, ``probes.basic`` ``mem_const_off``, and
    ``probes.spills`` ``high_pressure_loop``). 8-byte, 10-byte, and 12-byte 2-source
    float ALU instructions (e.g., ``probes.convert`` ``f32_to_bf16``, ``probes.basic``
    ``ffma_10b_12b_mods``, ``fmul32_ext12_mods``) use the 6-bit tail bitmask layout
    (bits 45-47 for slots 1-3 and bits 61-63 for slots 4-6), and 10-byte and 12-byte
    ``ffma`` instructions use the same 6-bit layout shifted by two bytes (bits 61-63 for
    slots 1-3 and bits 77-79 for slots 4-6). 6-byte ``ffma`` stores ``s2`` in byte 5
    and carries no wait field.
    """
    is_ffma = (raw[2] & 0x03) == 2
    unverified = raw[2] & 0x20
    if len(raw) in (8, 10, 12) and not is_ffma:
        slot_mask = _tail_slot_mask(raw)
        if slot_mask != 0:
            return _slot_wait_sync(
                slot_mask,
                raw_sync_bits=(raw[5] & 0xE0) | ((raw[7] & 0xE0) << 8),
                unverified_bits=unverified,
            )
        if unverified != 0:
            return SyncInfo(raw_sync_bits=unverified, unverified_bits=unverified)
        return None
    if len(raw) in (10, 12) and is_ffma:
        slot_mask = ((raw[7] >> 4) & 0x0E) | ((raw[9] >> 1) & 0x70)
        if slot_mask != 0:
            return _slot_wait_sync(
                slot_mask,
                raw_sync_bits=(raw[7] & 0xE0) | ((raw[9] & 0xE0) << 8),
                unverified_bits=unverified,
            )
        if unverified != 0:
            return SyncInfo(raw_sync_bits=unverified, unverified_bits=unverified)
        return None
    if (len(raw) == 6 and not is_ffma) or (len(raw) == 8 and is_ffma):
        wait = _packed_slot_wait_sync(raw[-1])
        if wait is not None:
            return replace(wait, unverified_bits=wait.unverified_bits | unverified)
        if unverified != 0:
            return SyncInfo(raw_sync_bits=unverified, unverified_bits=unverified)
        return None
    if unverified != 0:
        return SyncInfo(raw_sync_bits=unverified, unverified_bits=unverified)
    return None


def _bitop_sync(raw: bytes) -> SyncInfo:
    """Decode scoreboard-slot waits on 10-byte ``bitop``.

    Bits 45-47 wait on slots 1-3 and bits 61-63 on slots 4-6, the same layout as the 8-byte GPR
    ``mov`` tail (``probes.atomics`` ``mov_slot_chain_*``).
    """
    return _slot_wait_sync(
        _tail_slot_mask(raw),
        raw_sync_bits=(raw[5] & 0xE0) | ((raw[7] & 0xE0) << 8),
        unverified_bits=raw[2] & 0x20,
    )


def _barrier_sync(raw: bytes) -> SyncInfo:
    """Decode ``threadgroup_barrier`` memory flags from ``probes.scoreboard``."""
    flags = extract_bits(raw, 24, 24)
    mem_flags: List[str] = []
    if (flags & 0x184) == 0x084:
        mem_flags.append("device")
    if (flags & 0x020) != 0:
        mem_flags.append("threadgroup")
    unverified = 0 if flags in (0x885, 0x941, 0x961) else (flags & ~0x020)
    return SyncInfo(
        is_barrier=True,
        barrier_scope="threadgroup",
        barrier_mem_flags=tuple(mem_flags),
        raw_sync_bits=flags,
        unverified_bits=unverified,
    )


def _short_dst_reg(
    raw: bytes,
    is_32: bool,
    allow_hi: bool = True,
    allow_half_bit18: bool = False,
    allow_r64_bit19: bool = False,
) -> Register:
    # Bit 22 selects r16+ and bit 23 r32+ (probes.high_regs: get_sr_hi, mov_imm32_hi, mov_zero_hi).
    # On GPR mov and mov_imm32, bit 18 selects the high 16-bit half dst when is_32 is False.
    # On mov_imm32, bit 19 selects r64+ (+64, probes.high_regs: mov_imm32_b19_*).
    dst_low = extract_bits(raw, 4, 4)
    dst_hi = extract_bits(raw, 22, 1) if (allow_hi and len(raw) >= 3) else 0
    dst_hi2 = extract_bits(raw, 23, 1) if (allow_hi and len(raw) >= 3) else 0
    dst_hi3 = extract_bits(raw, 19, 1) if (allow_r64_bit19 and len(raw) >= 3) else 0
    reg = dst_low | (dst_hi << 4) | (dst_hi2 << 5) | (dst_hi3 << 6)
    if is_32:
        return reg_r(reg, width=32)
    half: HalfPart = "l"
    if allow_half_bit18 and len(raw) >= 3 and extract_bits(raw, 18, 1) != 0:
        half = "h"
    return reg_r(reg, width=16, half=half)


def _short_mov_raw_length(data: bytes, offset: int) -> Optional[int]:
    if offset + 3 > len(data):
        return None
    if (data[offset + 2] & 0x01) != 0:
        return 8
    return 4


def _get_sr_length(data: bytes, offset: int) -> Optional[int]:
    inst_len = _short_mov_raw_length(data, offset)
    if inst_len is None or offset + inst_len > len(data):
        return None
    # Result fields 6-7 never occur on get_sr (same 1..6 scoreboard slot range as GPR mov).
    if extract_bits(data[offset : offset + 4], 29, 3) > 5:
        return None
    return inst_len


# 8-byte get_sr tails carry compiler-hint bits in bits 37-40; bit 60 selects r64+ dst.
_GET_SR_HINT_BITS = 0xF << 37
_GET_SR_SYNC_BITS = (0x7 << 29) | _GET_SR_HINT_BITS


def _get_sr_sync(raw: bytes) -> SyncInfo:
    """Decode the scoreboard result slot of ``get_sr`` (bits 29-31 plus one = slots 1-6)."""
    value = int.from_bytes(raw, "little")
    return SyncInfo(
        is_async_producer=True,
        async_domain="move",
        producer_slot=extract_bits(raw, 29, 3) + 1,
        raw_sync_bits=value & _GET_SR_SYNC_BITS,
        unverified_bits=value & _GET_SR_HINT_BITS,
    )


def _decode_get_sr_operands(data: bytes, offset: int) -> DecodedOperands:
    inst_len = _get_sr_length(data, offset)
    if inst_len is None:
        return DecodedOperands(text="")
    raw = data[offset : offset + inst_len]
    is_32 = extract_bits(raw, 3, 1) != 0
    dst = _short_dst_reg(raw, is_32=is_32, allow_hi=True, allow_half_bit18=True)
    if inst_len == 8 and (raw[7] & 0x10) != 0:
        dst = reg_r(dst.index + 64, width=dst.width, half=dst.half)
    sr_idx = extract_bits(raw, 8, 8)
    sr_name = SR_NAMES[sr_idx] if sr_idx in SR_NAMES else f"sr{sr_idx:#x}"
    sr = reg_sr(sr_idx, name=sr_name, width=32 if is_32 else 16)
    return DecodedOperands(
        text=f"{dst.format()}, {sr.format()}",
        reads=(sr,),
        writes=(dst,),
        sync=_get_sr_sync(raw),
        fields=(("dst", dst), ("src", sr)),
    )


def _packed_slot_wait_sync(wait_byte: int) -> Optional[SyncInfo]:
    """Decode a 3-bit scoreboard wait slot in bits 5-7 of a control byte (0 = none, 1-6 = slot)."""
    wait_field = (wait_byte >> 5) & 0x07
    if 1 <= wait_field <= 6:
        return _slot_wait_sync(1 << wait_field, raw_sync_bits=wait_byte & 0xE0, unverified_bits=0)
    if wait_field == 7:
        return SyncInfo(raw_sync_bits=wait_byte & 0xE0, unverified_bits=wait_byte & 0xE0)
    return None


def _slot_wait_sync(slot_mask: int, raw_sync_bits: int, unverified_bits: int) -> SyncInfo:
    """Build a wait on scoreboard slots 1-6 from a mask with bit ``s`` set for slot ``s``.

    Note that ``wait_mask`` uses ``1 << slot`` (e.g. ``0x6`` for slots 1-2), which overlaps
    numerically with ``_float_alu_sync``'s raw 3-bit wait codes (``0x01``, ``0x06``); consumers
    distinguishing slot waits should inspect ``wait_slots``.
    """
    slots: List[int] = []
    for slot in range(1, 7):
        if (slot_mask & (1 << slot)) != 0:
            slots.append(slot)
    return SyncInfo(
        wait_mask=slot_mask,
        wait_slots=tuple(slots),
        raw_sync_bits=raw_sync_bits,
        unverified_bits=unverified_bits,
    )


def _tail_slot_mask(raw: bytes) -> int:
    """Return the ``1 << slot`` mask of a bits 45-47 (slots 1-3) / bits 61-63 (slots 4-6) wait field."""
    slot_mask = (raw[5] >> 4) & 0x0E
    slot_mask |= (raw[7] >> 1) & 0x70
    return slot_mask


# Spill-load mov hint bits (bit 19, bits 37-40) never change the operand or slot linkage;
# bit 60 selects r64+ dst on the 8-byte form.
_MOV_GPR_HINT_BITS = (1 << 19) | (0xF << 37)
_MOV_GPR_SYNC_BITS = _MOV_GPR_HINT_BITS | (1 << 20) | (0x3 << 25) | (0x7 << 29) | (0x7 << 45) | (0x7 << 61)
# 8-byte tail bits never set in probes or compiled kernels: bit 32, bit 41, bit 44, and bits 49-59.
_MOV_GPR_TAIL_RESERVED = (1 << 32) | (1 << 41) | (1 << 44) | (0x7FF << 49)


def _mov_gpr_release_field(raw: bytes) -> int:
    return extract_bits(raw, 20, 1) | (extract_bits(raw, 25, 2) << 1)


def _mov_gpr_length(data: bytes, offset: int) -> Optional[int]:
    inst_len = _short_mov_raw_length(data, offset)
    if inst_len is None or offset + inst_len > len(data):
        return None
    raw = data[offset : offset + inst_len]
    # Result fields 6-7 and release field 7 (the get_sr source) never occur on GPR moves.
    if extract_bits(raw, 29, 3) > 5 or _mov_gpr_release_field(raw) == 7:
        return None
    if inst_len == 8 and (int.from_bytes(raw, "little") & _MOV_GPR_TAIL_RESERVED) != 0:
        return None
    return inst_len


def _mov_gpr_sync(raw: bytes) -> SyncInfo:
    """Decode the scoreboard fields of a GPR ``mov`` (``probes.atomics`` ``mov_slot_*``).

    The copy is a ``move`` async producer: bits 29-31 plus one name the result slot that readers of
    the destination wait on, and bits 20, 25, and 26 (bit 20 lowest) plus one name the release slot
    that later writers of the source wait on, where 6 means no release slot. The 8-byte tail waits
    on slots 1-3 with bits 45-47 and on slots 4-6 with bits 61-63.
    """
    release_field = _mov_gpr_release_field(raw)
    release_slot: Optional[int] = None
    if release_field < 6:
        release_slot = release_field + 1
    slot_mask = 0
    if len(raw) >= 8:
        slot_mask = _tail_slot_mask(raw)
    value = int.from_bytes(raw, "little")
    wait = _slot_wait_sync(
        slot_mask,
        raw_sync_bits=value & _MOV_GPR_SYNC_BITS,
        unverified_bits=value & _MOV_GPR_HINT_BITS,
    )
    return replace(
        wait,
        is_async_producer=True,
        async_domain="move",
        producer_slot=extract_bits(raw, 29, 3) + 1,
        release_slot=release_slot,
    )


def _decode_mov_gpr_operands(data: bytes, offset: int) -> DecodedOperands:
    inst_len = _mov_gpr_length(data, offset)
    if inst_len is None:
        return DecodedOperands(text="")
    raw = data[offset : offset + inst_len]
    is_32 = extract_bits(raw, 3, 1) != 0
    dst = _short_dst_reg(raw, is_32=is_32, allow_hi=True, allow_half_bit18=True)
    bank_val = 0
    if inst_len == 8:
        if (raw[7] & 0x10) != 0:
            dst = reg_r(dst.index + 64, width=dst.width, half=dst.half)
        # Bits 33-36 (bank[0..3]), bits 42-43 (bank[4..5]), and bit 48 (bank[6]) select the
        # 64-word spill bank, yielding per-thread spill slot s(64 * bank + slot).
        bank_val = (
            extract_bits(raw, 33, 4)
            | (extract_bits(raw, 42, 2) << 4)
            | (extract_bits(raw, 48, 1) << 6)
        )
    # Byte 1 has bit 7 set (0x80..0xff), encoding half-slot 0..127 inside the 64-word bank.
    src_hreg = (raw[1] - 0x80) + bank_val * 128
    src = reg_from_half("s", src_hreg, width=32 if is_32 else 16)
    fields: Tuple[Tuple[str, Operand], ...] = (("dst", dst), ("src", src))
    text = f"{dst.format()}, {src.format()}"
    return DecodedOperands(
        text=text,
        reads=(src,),
        writes=(dst,),
        fields=fields,
        sync=_mov_gpr_sync(raw),
    )


def _decode_wait_operands(data: bytes, offset: int) -> DecodedOperands:
    # Byte-1 bits 2-7 select scoreboard slots 1-6.
    slot_bits = data[offset + 1] >> 2
    sync = _slot_wait_sync(slot_bits << 1, raw_sync_bits=data[offset + 1], unverified_bits=0)
    slot_texts: List[str] = []
    for slot in sync.wait_slots:
        slot_texts.append(str(slot))
    return DecodedOperands(
        text=f"slots={','.join(slot_texts)}",
        fields=(("slots", Immediate(value=slot_bits, width=6)),),
        sync=sync,
    )


def _decode_mov_imm8_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 2]
    is_32 = extract_bits(raw, 3, 1) != 0
    dst = _short_dst_reg(raw, is_32=is_32, allow_hi=False)
    imm7 = extract_bits(raw, 8, 7)
    imm = Immediate(value=imm7, width=7)
    return DecodedOperands(
        text=f"{dst.format()}, {imm.format()}",
        writes=(dst,),
        immediates=(imm,),
        fields=(("dst", dst), ("imm", imm)),
    )


def _mov_imm32_length(data: bytes, offset: int) -> Optional[int]:
    if offset + 3 > len(data):
        return None
    b2 = data[offset + 2]
    if (b2 & 0x01) != 0:
        return 10
    # Bit 20 is bank[1] on the 10-byte banked form and never occurs on the 8-byte form.
    if (b2 & 0x10) != 0:
        return None
    return 8


def _decode_mov_imm32_operands(data: bytes, offset: int) -> DecodedOperands:
    inst_len = _mov_imm32_length(data, offset)
    if inst_len is None:
        return DecodedOperands(text="")
    raw = data[offset : offset + inst_len]
    is_32 = extract_bits(raw, 3, 1) != 0
    imm_val = (
        extract_bits(raw, 8, 7)
        | (extract_bits(raw, 33, 4) << 7)
        | (extract_bits(raw, 42, 2) << 11)
        | (extract_bits(raw, 48, 3) << 13)
        | (extract_bits(raw, 51, 8) << 16)
        | (extract_bits(raw, 59, 1) << 24)
        | (extract_bits(raw, 25, 7) << 25)
    )
    imm = Immediate(value=imm_val, width=32)
    if inst_len == 10:
        # 10-byte form writes a per-thread spill slot s(64 * bank + slot); bits 19-20 hold
        # bank[0..1] and bits 65-68 hold bank[2..5] (verified across banks 1..33 in probes.high_regs).
        dst_low = extract_bits(raw, 4, 4)
        dst_hi = extract_bits(raw, 22, 1)
        dst_hi2 = extract_bits(raw, 23, 1)
        bank_val = extract_bits(raw, 19, 2) | (extract_bits(raw, 65, 4) << 2)
        slot_idx = bank_val * 64 + (dst_low | (dst_hi << 4) | (dst_hi2 << 5))
        if is_32:
            dst = reg_s(slot_idx, width=32)
        else:
            half: HalfPart = "h" if extract_bits(raw, 18, 1) != 0 else "l"
            dst = reg_s(slot_idx, width=16, half=half)
        return DecodedOperands(
            text=f"{dst.format()}, {imm.format()}",
            writes=(dst,),
            immediates=(imm,),
            fields=(("dst", dst), ("imm", imm)),
        )
    dst = _short_dst_reg(
        raw,
        is_32=is_32,
        allow_hi=True,
        allow_half_bit18=True,
        allow_r64_bit19=True,
    )
    return DecodedOperands(
        text=f"{dst.format()}, {imm.format()}",
        writes=(dst,),
        immediates=(imm,),
        fields=(("dst", dst), ("imm", imm)),
    )


def _decode_mov_short_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 4]
    is_32 = extract_bits(raw, 3, 1) != 0
    dst = _short_dst_reg(raw, is_32=is_32, allow_hi=True)
    if not is_32 and (raw[3] & 0x01) != 0:
        dst = reg_r(dst.index, width=16, half="h")
    if (raw[3] & 0x02) != 0:
        # Bit 25 redirects the destination to per-thread spill slot s0..s63 (bank 0).
        dst = reg_s(dst.index, width=dst.width, half=dst.half)
    src_raw = extract_bits(raw, 8, 8)
    ctrl = extract_bits(raw, 16, 16)
    if (raw[2] & 0x1F) == 0 and (raw[3] & 0x1C) == 0 and src_raw == 0:
        imm = Immediate(value=0, width=32 if is_32 else 16)
        # Bits 29-31 name the scoreboard slot to wait on before the write (probes.atomics mov_slot_chain_*).
        zero_sync = _packed_slot_wait_sync(raw[3])
        return DecodedOperands(
            text=f"{dst.format()}, 0x0",
            writes=(dst,),
            immediates=(imm,),
            fields=(("dst", dst), ("src", imm)),
            sync=zero_sync,
        )
    if (raw[2] & 0x01) != 0 and (raw[2] & 0x16) == 0:
        dst_is_uniform = (raw[3] & 0x04) != 0
        is_uniform = (raw[3] & 0x08) != 0
        src_hi64 = (raw[3] & 0x10) != 0
        if not (is_uniform and src_hi64) and not (dst_is_uniform and (raw[3] & 0x02) != 0):
            if dst_is_uniform:
                # Bit 26 redirects the destination to uniform register uN (constant-program preamble).
                dst = reg_u(dst.index, width=dst.width, half=dst.half)
            width = 32 if is_32 else 16
            if is_uniform:
                src = reg_from_half("u", src_raw, width=width)
            else:
                # Bit 15 (src_raw & 0x80) is a last-use hint; bit 28 (raw[3] & 0x10) adds +64 GPRs.
                src_hreg = (src_raw & 0x7F) + (128 if src_hi64 else 0)
                src = reg_from_half("r", src_hreg, width=width)
            copy_sync = _packed_slot_wait_sync(raw[3])
            return DecodedOperands(
                text=f"{dst.format()}, {src.format()}",
                reads=(src,),
                writes=(dst,),
                fields=(("dst", dst), ("src", src)),
                sync=copy_sync,
            )
    return DecodedOperands(
        text=f"{dst.format()}, src={src_raw:#x} ctrl={ctrl:#x}",
        writes=(dst,),
        fields=(
            ("dst", dst),
            ("src", Immediate(value=src_raw, width=8)),
            ("ctrl", Immediate(value=ctrl, width=16)),
        ),
    )


def _decode_mem_operands(data: bytes, offset: int, is_tg: bool, is_store: bool) -> DecodedOperands:
    raw = data[offset : offset + 14]
    data_hreg = extract_bits(raw, 24, 8)
    layout_table = _TG_MEM_LAYOUTS if is_tg else _DEVICE_MEM_LAYOUTS
    layout_key = (raw[8] & 0x7F) if is_tg else (raw[8] & 0x3F)
    known_layout = layout_key in layout_table
    if known_layout:
        elem_width, vec_count = layout_table[layout_key]
    else:
        elem_width, vec_count = (16, 1)
    data_reg = reg_from_half("r", data_hreg, width=elem_width, count=vec_count)

    reads: List[Register] = []
    writes: List[Register] = []
    imms: List[Immediate] = []
    if is_store:
        reads.append(data_reg)
    else:
        writes.append(data_reg)

    if is_tg:
        base_raw = extract_bits(raw, 32, 8)
        base_is_gpr = (raw[12] & 0x01) != 0 if is_store else (raw[12] & 0x04) != 0
        base_reg = reg_from_half("r" if base_is_gpr else "u", base_raw, width=16)
        reads.append(base_reg)
        idx_kind = ((raw[12] >> 1) & 0x03) if is_store else ((raw[12] >> 3) & 0x03)
        if idx_kind in (1, 2):
            idx_file: RegFile = "r" if idx_kind == 1 else "u"
            idx_hreg = extract_bits(raw, 41, 7)
            idx_reg = reg_from_half(idx_file, idx_hreg, width=16)
            reads.append(idx_reg)
            idx_text = idx_reg.format()
            idx_field: Operand = idx_reg
        else:
            imm_val = extract_bits(raw, 41, 7)
            imm_idx = Immediate(value=imm_val, width=7)
            imms.append(imm_idx)
            idx_text = f"imm({imm_val:#x})"
            idx_field = imm_idx
        off_val = extract_bits(raw, 75, 15) if is_store else extract_bits(raw, 77, 15)
        off_width = 15
    else:
        # Base is 7 bits (bits 32-38); bit 39 is bit 0 of the 16-bit half-GPR index or 9-bit imm.
        base_raw = extract_bits(raw, 32, 7)
        base_is_gpr = (raw[12] & 0x08) != 0 if is_store else (raw[12] & 0x20) != 0
        if base_is_gpr:
            base_reg = reg_r(base_raw, width=64)
        else:
            base_reg = reg_u(base_raw * 2, width=64)
        reads.append(base_reg)
        idx_kind = (raw[12] >> 4) & 0x03 if is_store else (raw[12] >> 6) & 0x03
        if idx_kind in (1, 2):
            idx_file = "r" if idx_kind == 1 else "u"
            if (raw[6] & 0x20) != 0:
                idx_reg = reg_from_half(idx_file, (raw[5] & 0x7F) * 2, width=32)
            else:
                idx_reg = reg_from_half(idx_file, extract_bits(raw, 39, 8), width=16)
            reads.append(idx_reg)
            idx_text = idx_reg.format()
            idx_field = idx_reg
        else:
            imm_val = extract_bits(raw, 39, 9)
            imm_idx = Immediate(value=imm_val, width=9)
            imms.append(imm_idx)
            idx_text = f"imm({imm_val:#x})"
            idx_field = imm_idx
        off_val = extract_bits(raw, 75, 11) if is_store else extract_bits(raw, 77, 11)
        off_width = 11

    field_list: List[Tuple[str, Operand]] = [("data", data_reg), ("base", base_reg), ("idx", idx_field)]
    extra_parts: List[str] = []
    off_imm = Immediate(value=off_val, width=off_width)
    field_list.append(("off", off_imm))
    if off_val != 0:
        imms.append(off_imm)
        extra_parts.append(f", off={off_val:#x}")
    if not known_layout:
        layout_imm = Immediate(value=layout_key, width=7 if is_tg else 6)
        imms.append(layout_imm)
        field_list.append(("layout", layout_imm))
        extra_parts.append(f", layout={layout_key:#x}")

    domain: AsyncDomain = "" if is_store else ("threadgroup" if is_tg else "device")
    sync = _ext_sync(raw, is_async_producer=not is_store, async_domain=domain, slot_waits=True)
    if not is_store:
        slot_bit = 72 if is_tg else 70
        slot_raw = extract_bits(raw, slot_bit, 3)
        if slot_raw < 6:
            sync = replace(sync, producer_slot=slot_raw + 1)
    return DecodedOperands(
        text=f"reg={data_reg.format()}, base={base_reg.format()}, idx={idx_text}{''.join(extra_parts)}",
        reads=tuple(reads),
        writes=tuple(writes),
        immediates=tuple(imms),
        fields=tuple(field_list),
        sync=sync,
    )


def _decode_device_load_operands(data: bytes, offset: int) -> DecodedOperands:
    return _decode_mem_operands(data, offset, is_tg=False, is_store=False)


def _decode_device_store_operands(data: bytes, offset: int) -> DecodedOperands:
    return _decode_mem_operands(data, offset, is_tg=False, is_store=True)


def _decode_tg_load_operands(data: bytes, offset: int) -> DecodedOperands:
    return _decode_mem_operands(data, offset, is_tg=True, is_store=False)


def _decode_tg_store_operands(data: bytes, offset: int) -> DecodedOperands:
    return _decode_mem_operands(data, offset, is_tg=True, is_store=True)


def _float_alu_length(data: bytes, offset: int) -> Optional[int]:
    if offset + 4 > len(data):
        return None
    b2 = data[offset + 2]
    if (b2 & 0x04) == 0:
        return 4
    sub = b2 & 0x03
    if sub == 3:
        return None
    if offset + 5 > len(data):
        return None
    ext = data[offset + 4] & 0x03
    if ext == 3:
        return 12 if sub == 2 else None
    if ext == 2 and sub == 1 and (data[offset] & 0x07) == 0x01:
        # 2-source fmul32 with ext == 2 (abs/.sat/uniform-dst) is 12 bytes (probes.basic fmul32_ext12_mods).
        return 12
    return 6 + 2 * ext


def _decode_fimm8_parts(exp: int, mant: int, neg: bool) -> Tuple[int, float]:
    """Decode an AGX E3M4 floating-point immediate from ``(exp, mant, neg)``."""
    if exp == 0:
        mag = mant / 64.0
    else:
        mag = (1.0 + mant / 16.0) * (2.0 ** (exp - 3))
    fval = -mag if neg else mag
    raw_code = (exp << 4) | mant
    if neg:
        raw_code |= 0x80
    return (raw_code, fval)


def _decode_fimm8(b1: int, b2: int, b4: int) -> Tuple[int, float]:
    """Decode AGX E3M4 float immediate with src0 negate bit.

    Provenance: probes.basic (fimm_values, fimm_f16_values) on applegpu_g15s:
    - ``exp = (b1 >> 4) & 0x7`` (3-bit exponent, bias 3; 0 = subnormal ``mant / 64``)
    - ``mant = (((b1 >> 1) & 0x7) << 1) | ((b4 >> 3) & 0x1)`` (4-bit mantissa)
    - ``neg = (b2 & 0x08) != 0`` (src0 negate bit, verified for fadd/fmul f32/f16)
    """
    exp = (b1 >> 4) & 0x07
    mant = (((b1 >> 1) & 0x07) << 1) | ((b4 >> 3) & 0x01)
    neg = (b2 & 0x08) != 0
    return _decode_fimm8_parts(exp, mant, neg)


def _decode_float_reg_src(
    raw_byte: int,
    file: str,
    is_f16_family: bool,
    hi64: bool = False,
    half_hi: bool = False,
) -> Register:
    """Decode a float ALU register source byte for ``f16_alu`` or ``f32_alu``."""
    if is_f16_family:
        hreg = (raw_byte & 0x7F) + (128 if hi64 else 0)
        return reg_from_half(file, hreg, width=16)  # type: ignore[arg-type]
    w = 32 if (raw_byte & 0x01) != 0 else 16
    half_off = 1 if (w == 16 and half_hi) else 0
    hreg = (raw_byte & 0x7E) + half_off + (128 if hi64 else 0)
    return reg_from_half(file, hreg, width=w)  # type: ignore[arg-type]


def _format_float_mod(text: str, is_abs: bool = False, is_neg: bool = False) -> str:
    if is_abs:
        text = f"|{text}|"
    if is_neg:
        text = f"-{text}"
    return text


def _decode_float_alu_operands(data: bytes, offset: int, is_f16_family: bool) -> DecodedOperands:
    inst_len = _float_alu_length(data, offset)
    if inst_len is None:
        return DecodedOperands(text="")
    raw = data[offset : offset + inst_len]
    b0 = raw[0]
    b1 = raw[1]
    b2 = raw[2]
    b3 = raw[3]
    sub = b2 & 0x03
    is_short_4b = (b2 & 0x04) == 0
    is_ffma_6 = (not is_short_4b) and inst_len == 6 and sub == 2
    is_ffma_ext = (not is_short_4b) and inst_len in (8, 10, 12) and sub == 2
    is_bin_ext = (not is_short_4b) and sub in (0, 1)

    dst_hi = (b2 >> 6) & 1
    dst_hi2 = (b2 >> 7) & 1
    hi_byte = raw[7] if is_ffma_ext else (raw[5] if is_bin_ext else 0)
    dst_hi64 = (is_bin_ext or is_ffma_ext) and (hi_byte & 0x10) != 0
    if is_f16_family:
        dst_hreg = ((b0 >> 3) & 0x1F) | (dst_hi << 5) | (dst_hi2 << 6)
        if dst_hi64:
            dst_hreg += 128
        dst = reg_from_half("r", dst_hreg, width=16)
        dst_is_32 = False
        ty = "16"
    else:
        dst_is_32 = (b0 & 0x08) != 0
        dst_idx = ((b0 >> 4) & 0x0F) | (dst_hi << 4) | (dst_hi2 << 5)
        if dst_hi64:
            dst_idx += 64
        if dst_is_32:
            dst = reg_r(dst_idx, width=32)
        else:
            dst_half: HalfPart = "h" if (inst_len >= 6 and (raw[4] & 0x04) != 0) else "l"
            dst = reg_r(dst_idx, width=16, half=dst_half)
        ty = "32" if dst_is_32 else "16"

    if is_short_4b:
        if sub == 1:
            op_name = f"fmul{ty}"
        elif sub in (2, 3):
            op_name = f"ffma{ty}"
        else:
            op_name = f"fadd{ty}"
    elif sub == 2:
        op_name = f"ffma{ty}"
    elif sub == 1:
        op_name = f"fmul{ty}"
    else:
        op_name = f"fadd{ty}"

    if is_bin_ext and (not is_f16_family) and (not dst_is_32) and inst_len == 8 and (raw[6] & 0x40) != 0:
        op_name = "f32_to_bf16"
    elif (
        (is_bin_ext and inst_len in (8, 10, 12) and (raw[7] & 0x02) != 0)
        or (is_ffma_ext and inst_len in (10, 12) and (raw[9] & 0x02) != 0)
    ):
        op_name = f"{op_name}.sat"

    reads: List[Register] = []
    imms: List[Immediate] = []
    parts: List[str] = [dst.format()]
    fields: List[Tuple[str, Operand]] = [("dst", dst)]

    if is_short_4b:
        s0 = _decode_float_reg_src(b1, "r", is_f16_family)
        if sub == 3:
            # 4-byte ffma (sub == 3): dst = dst * a + b; b3 carries s2 (even half index for 32-bit).
            s2_w = 32 if (not is_f16_family and dst_is_32) else 16
            s2_hreg = (b3 & 0x7F) if is_f16_family else (b3 & 0x7E)
            s2 = reg_from_half("r", s2_hreg, width=s2_w)
            reads.extend([dst, s0, s2])
            parts.extend([dst.format(), s0.format(), s2.format()])
            fields.extend([("a", dst), ("b", s0), ("c", s2)])
        elif sub == 2:
            # 4-byte ffma (sub == 2): dst = a * b + dst.
            s1 = _decode_float_reg_src(b3, "r", is_f16_family)
            reads.extend([s0, s1, dst])
            parts.extend([s0.format(), s1.format(), dst.format()])
            fields.extend([("a", s0), ("b", s1), ("c", dst)])
        else:
            s1 = _decode_float_reg_src(b3, "r", is_f16_family)
            reads.extend([s0, s1])
            parts.extend([s0.format(), s1.format()])
            fields.extend([("a", s0), ("b", s1)])
        return DecodedOperands(
            text=f"{op_name} " + ", ".join(parts),
            reads=tuple(reads),
            writes=(dst,),
            op=op_name,
            sync=_float_alu_sync(raw),
            fields=tuple(fields),
        )

    s0_abs = (
        (is_bin_ext and inst_len in (10, 12) and (raw[8] & 0x01) != 0)
        or (is_ffma_ext and inst_len == 12 and (raw[10] & 0x01) != 0)
    )
    s1_abs = (
        (is_bin_ext and inst_len in (10, 12) and (raw[8] & 0x02) != 0)
        or (is_ffma_ext and inst_len == 12 and (raw[10] & 0x02) != 0)
    )
    s0_neg = is_bin_ext and inst_len in (8, 10, 12) and (raw[6] & 0x02) != 0
    half_byte = raw[6] if is_ffma_ext else raw[4]
    s0_half = (half_byte & 0x08) != 0
    s1_half = (half_byte & 0x10) != 0

    # Decode s0
    if is_ffma_ext:
        s0_is_special = (raw[6] & 0x80) != 0
    elif is_ffma_6:
        s0_is_special = False
    else:
        s0_is_special = (raw[4] & 0x80) != 0

    if s0_is_special:
        if (b1 & 0x80) != 0:
            raw_code, fval = _decode_fimm8(b1, b2, half_byte)
            imm0 = Immediate(value=raw_code, width=8, is_float=True, float_value=fval)
            imms.append(imm0)
            parts.append(imm0.format())
            fields.append(("a", imm0))
            op_name = f"{op_name}.imm"
        else:
            s0 = _decode_float_reg_src(b1, "u", is_f16_family, half_hi=s0_half)
            reads.append(s0)
            parts.append(_format_float_mod(s0.format(), is_abs=s0_abs, is_neg=s0_neg))
            fields.append(("a", s0))
    else:
        s0_hi64 = (is_bin_ext or is_ffma_ext) and (hi_byte & 0x01) != 0
        s0 = _decode_float_reg_src(b1, "r", is_f16_family, hi64=s0_hi64, half_hi=s0_half)
        reads.append(s0)
        parts.append(_format_float_mod(s0.format(), is_abs=s0_abs, is_neg=s0_neg))
        fields.append(("a", s0))

    # Decode s1
    if is_ffma_6:
        s1_is_special = (raw[4] & 0x20) != 0
        s1_neg = False
    elif is_ffma_ext:
        s1_is_special = (raw[7] & 0x02) != 0
        s1_neg = (not (s1_is_special and (b3 & 0x80) != 0)) and (raw[7] & 0x08) != 0
    else:
        s1_is_special = (raw[5] & 0x02) != 0
        s1_neg = (not (s1_is_special and (b3 & 0x80) != 0)) and (raw[5] & 0x08) != 0

    if s1_is_special:
        if (b3 & 0x80) != 0:
            mant0 = 1 if s1_half else 0
            raw_code, fval = _decode_fimm8_parts(
                (b3 >> 4) & 0x07,
                (((b3 >> 1) & 0x07) << 1) | mant0,
                (b2 & 0x10) != 0,
            )
            imm1 = Immediate(value=raw_code, width=8, is_float=True, float_value=fval)
            imms.append(imm1)
            parts.append(imm1.format())
            fields.append(("b", imm1))
        else:
            s1 = _decode_float_reg_src(b3, "u", is_f16_family, half_hi=s1_half)
            reads.append(s1)
            parts.append(_format_float_mod(s1.format(), is_abs=s1_abs, is_neg=s1_neg))
            fields.append(("b", s1))
    else:
        s1_hi64 = (is_bin_ext or is_ffma_ext) and (hi_byte & 0x04) != 0
        s1 = _decode_float_reg_src(b3, "r", is_f16_family, hi64=s1_hi64, half_hi=s1_half)
        reads.append(s1)
        parts.append(_format_float_mod(s1.format(), is_abs=s1_abs, is_neg=s1_neg))
        fields.append(("b", s1))

    # Decode s2 for 6-byte, 8-byte, 10-byte, and 12-byte ffma
    if is_ffma_6:
        s2_w = 32 if (not is_f16_family and dst_is_32) else 16
        s2_hreg = (raw[5] & 0x7F) if is_f16_family else (raw[5] & 0x7E)
        s2 = reg_from_half("r", s2_hreg, width=s2_w)
        reads.append(s2)
        parts.append(s2.format())
        fields.append(("c", s2))
    elif is_ffma_ext:
        s2_is_special = (raw[4] & 0x20) != 0
        if s2_is_special:
            if (raw[5] & 0x80) != 0:
                raw_code, fval = _decode_fimm8_parts(
                    (raw[5] >> 4) & 0x07,
                    raw[5] & 0x0F,
                    (raw[4] & 0x80) != 0,
                )
                imm2 = Immediate(value=raw_code, width=8, is_float=True, float_value=fval)
                imms.append(imm2)
                parts.append(imm2.format())
                fields.append(("c", imm2))
            else:
                s2_w = 32 if (raw[6] & 0x02) != 0 else 16
                s2_hreg = (raw[5] & 0x7F) if (is_f16_family or s2_w == 16) else (raw[5] & 0x7E)
                s2_abs = (raw[4] & 0x08) != 0
                s2_neg = (raw[4] & 0x10) != 0
                s2 = reg_from_half("u", s2_hreg, width=s2_w)
                reads.append(s2)
                parts.append(_format_float_mod(s2.format(), is_abs=s2_abs, is_neg=s2_neg))
                fields.append(("c", s2))
        else:
            s2_w = 32 if (raw[6] & 0x02) != 0 else 16
            s2_hi64 = 128 if (raw[4] & 0x40) != 0 else 0
            s2_hreg = ((raw[5] & 0x7F) if (is_f16_family or s2_w == 16) else (raw[5] & 0x7E)) + s2_hi64
            s2_abs = (raw[4] & 0x08) != 0
            s2_neg = (raw[4] & 0x10) != 0
            s2 = reg_from_half("r", s2_hreg, width=s2_w)
            reads.append(s2)
            parts.append(_format_float_mod(s2.format(), is_abs=s2_abs, is_neg=s2_neg))
            fields.append(("c", s2))

    return DecodedOperands(
        text=f"{op_name} " + ", ".join(parts),
        reads=tuple(reads),
        writes=(dst,),
        immediates=tuple(imms),
        op=op_name,
        sync=_float_alu_sync(raw),
        fields=tuple(fields),
    )


def _decode_f32_alu_operands(data: bytes, offset: int) -> DecodedOperands:
    return _decode_float_alu_operands(data, offset, is_f16_family=False)


def _decode_f16_alu_operands(data: bytes, offset: int) -> DecodedOperands:
    return _decode_float_alu_operands(data, offset, is_f16_family=True)


def _decode_ext_dst(raw: bytes, dst_w: int, is_gpr: bool) -> Register:
    """Decode an extended-ALU destination as a GPR or banked spill slot ``s(64 * bank + slot)``."""
    b3 = raw[3]
    if is_gpr:
        return reg_from_half("r", b3, width=dst_w)
    bank = (b3 >> 7) | ((raw[4] & 0x3F) << 1)
    slot = (b3 >> 1) & 0x3F
    if dst_w == 16:
        half: Optional[HalfPart] = "h" if (b3 & 0x01) != 0 else "l"
    else:
        half = None
    return reg_s(bank * 64 + slot, width=dst_w, half=half)


def _decode_iadd_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 10]
    is_add = (raw[0] & 0x80) != 0
    op_name = "iadd" if is_add else "isub"
    b7 = raw[7]
    b8 = raw[8]
    b9 = raw[9]

    # Destination width is encoded in b7[4:3]: 0=16-bit, 1=32-bit, 2=64-bit.
    # b8[4] == 0 redirects dst to banked per-thread spill slot s(64 * bank + slot).
    dst_w_code = (b7 >> 3) & 0x03
    if dst_w_code == 2:
        dst_w = 64
    elif dst_w_code == 1:
        dst_w = 32
    else:
        dst_w = 16
    dst = _decode_ext_dst(raw, dst_w=dst_w, is_gpr=(b8 & 0x10) != 0)

    if dst_w == 64:
        s0_w = 64 if (b7 & 0x40) != 0 else (32 if (b7 & 0x20) != 0 else 16)
        s1_w = 32 if (b7 & 0x80) != 0 else (64 if (b8 & 0x01) != 0 else 16)
    else:
        s0_w = 32 if (b7 & 0x20) != 0 else 16
        s1_w = 32 if (b7 & 0x80) != 0 else 16

    s0_val = extract_bits(raw, 41, 8)
    s1_val = extract_bits(raw, 50, 8)
    s0_signed = (b9 & 0x02) != 0
    s1_signed = (b9 & 0x08) != 0

    reads: List[Register] = []
    imms: List[Immediate] = []

    if (b9 & 0x01) != 0:
        s0 = reg_from_half("r", s0_val, width=s0_w)
        reads.append(s0)
        s0_txt = f"sext({s0.format()})" if (s0_signed and s0_w < dst_w) else s0.format()
        a_field: Operand = s0
    elif (b8 & 0x02) != 0:
        s0 = reg_from_half("u", s0_val, width=s0_w)
        reads.append(s0)
        s0_txt = f"sext({s0.format()})" if (s0_signed and s0_w < dst_w) else s0.format()
        a_field = s0
    else:
        imm0 = Immediate(value=s0_val, width=8)
        imms.append(imm0)
        s0_txt = imm0.format()
        a_field = imm0

    if (b9 & 0x04) != 0:
        s1 = reg_from_half("r", s1_val, width=s1_w)
        reads.append(s1)
        s1_txt = f"sext({s1.format()})" if (s1_signed and s1_w < dst_w) else s1.format()
        b_field: Operand = s1
    elif (b8 & 0x04) != 0:
        s1 = reg_from_half("u", s1_val, width=s1_w)
        reads.append(s1)
        s1_txt = f"sext({s1.format()})" if (s1_signed and s1_w < dst_w) else s1.format()
        b_field = s1
    else:
        imm1 = Immediate(value=s1_val, width=8)
        imms.append(imm1)
        s1_txt = imm1.format()
        b_field = imm1

    fields: List[Tuple[str, Operand]] = [("dst", dst), ("a", a_field), ("b", b_field)]
    shift = 0
    if dst_w != 64 and (b8 & 0x01) == 0:
        shift = ((b9 >> 3) & 0x02) | ((b7 >> 6) & 0x01)
        if shift == 0:
            shift = 4
        shift_imm = Immediate(value=shift, width=3)
        imms.append(shift_imm)
        fields.append(("shift", shift_imm))
        s1_txt = f"({s1_txt} << {shift})"

    return DecodedOperands(
        text=f"{op_name} {dst.format()}, {s0_txt}, {s1_txt}",
        reads=tuple(reads),
        writes=(dst,),
        immediates=tuple(imms),
        op=op_name,
        sync=_ext_sync(raw, slot_waits=True),
        fields=tuple(fields),
    )


def _decode_imad_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 12]
    b8 = raw[8]
    b9 = raw[9]
    b10 = raw[10]

    s1_w = 32 if (b8 & 0x80) != 0 else 16
    s0_w = 32 if (b8 & 0x40) != 0 else 16
    dst_code = (b8 >> 4) & 0x03
    if dst_code == 0:
        dst_w = 16
        s2_w = 16
    elif dst_code == 1:
        dst_w = 32
        s2_w = 32 if (b9 & 0x01) != 0 else 16
    elif dst_code == 2:
        dst_w = 64
        s2_w = 32 if (b9 & 0x01) != 0 else 16
    else:
        dst_w = 64
        s2_w = 64

    dst = _decode_ext_dst(raw, dst_w=dst_w, is_gpr=(b9 & 0x20) != 0)
    s0_val = extract_bits(raw, 41, 8)
    s1_val = extract_bits(raw, 50, 8)
    s2_val = extract_bits(raw, 59, 8)
    s0_signed = (b10 & 0x04) != 0
    s1_signed = (b10 & 0x10) != 0
    s2_signed = (b10 & 0x40) != 0

    reads: List[Register] = []
    imms: List[Immediate] = []

    if (b10 & 0x02) != 0:
        s0 = reg_from_half("r", s0_val, width=s0_w)
        reads.append(s0)
        s0_txt = f"sext({s0.format()})" if (s0_signed and s0_w < dst_w) else s0.format()
        a_field: Operand = s0
    elif (b9 & 0x02) != 0:
        s0 = reg_from_half("u", s0_val, width=s0_w)
        reads.append(s0)
        s0_txt = f"sext({s0.format()})" if (s0_signed and s0_w < dst_w) else s0.format()
        a_field = s0
    else:
        imm0 = Immediate(value=s0_val, width=8)
        imms.append(imm0)
        s0_txt = imm0.format()
        a_field = imm0

    if (b10 & 0x08) != 0:
        s1 = reg_from_half("r", s1_val, width=s1_w)
        reads.append(s1)
        s1_txt = f"sext({s1.format()})" if (s1_signed and s1_w < dst_w) else s1.format()
        b_field: Operand = s1
    elif (b9 & 0x04) != 0:
        s1 = reg_from_half("u", s1_val, width=s1_w)
        reads.append(s1)
        s1_txt = f"sext({s1.format()})" if (s1_signed and s1_w < dst_w) else s1.format()
        b_field = s1
    else:
        imm1 = Immediate(value=s1_val, width=8)
        imms.append(imm1)
        s1_txt = imm1.format()
        b_field = imm1

    fields: List[Tuple[str, Operand]] = [("dst", dst), ("a", a_field), ("b", b_field)]
    has_s2_gpr = (b10 & 0x20) != 0
    has_s2_u = (not has_s2_gpr) and (b9 & 0x08) != 0
    has_s2_imm = (not has_s2_gpr) and (not has_s2_u) and dst_code != 2 and s2_val != 0

    if has_s2_gpr or has_s2_u or has_s2_imm:
        if has_s2_gpr:
            s2 = reg_from_half("r", s2_val, width=s2_w)
            reads.append(s2)
            s2_txt = f"sext({s2.format()})" if (s2_signed and s2_w < dst_w) else s2.format()
            c_field: Operand = s2
        elif has_s2_u:
            s2 = reg_from_half("u", s2_val, width=s2_w)
            reads.append(s2)
            s2_txt = f"sext({s2.format()})" if (s2_signed and s2_w < dst_w) else s2.format()
            c_field = s2
        else:
            imm2 = Immediate(value=s2_val, width=8)
            imms.append(imm2)
            s2_txt = imm2.format()
            c_field = imm2
        fields.append(("c", c_field))
        op_name = "imad"
        text = f"imad {dst.format()}, {s0_txt}, {s1_txt}, {s2_txt}"
    else:
        op_name = "imul"
        text = f"imul {dst.format()}, {s0_txt}, {s1_txt}"

    return DecodedOperands(
        text=text,
        reads=tuple(reads),
        writes=(dst,),
        immediates=tuple(imms),
        op=op_name,
        sync=_ext_sync(raw, slot_waits=True),
        fields=tuple(fields),
    )


def _decode_shift_extr_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 12]
    dst_w = 32 if (raw[8] & 0x40) != 0 else 16
    s0_w = 32 if (raw[8] & 0x20) != 0 else 16
    dst = reg_from_half("r", extract_bits(raw, 24, 8), width=dst_w)
    s0_file: RegFile = "r" if (raw[10] & 0x01) != 0 else "u"
    s0 = reg_from_half(s0_file, extract_bits(raw, 41, 8), width=s0_w)
    s1_val = extract_bits(raw, 50, 8)
    reads: List[Register] = [s0]
    imms: List[Immediate] = []
    if (raw[10] & 0x04) != 0:
        s1 = reg_from_half("r", s1_val, width=dst_w)
        reads.append(s1)
        s1_txt = s1.format()
        b_field: Operand = s1
    else:
        imm = Immediate(value=s1_val, width=8)
        imms.append(imm)
        s1_txt = imm.format()
        b_field = imm
    fields: List[Tuple[str, Operand]] = [("dst", dst), ("a", s0), ("b", b_field)]

    if (raw[10] & 0x08) != 0:
        s2 = reg_from_half("r", extract_bits(raw, 59, 8), width=dst_w)
        reads.append(s2)
        fields.append(("c", s2))
        op_name = "extr"
        text = f"extr {dst.format()}, {s0.format()}, {s2.format()}, {s1_txt}"
    elif (raw[10] & 0xF0) != 0:
        op_name = "bfe"
        w_imm = Immediate(value=(raw[10] >> 4) & 0x0F, width=4)
        imms.append(w_imm)
        fields.append(("width", w_imm))
        text = f"bfe {dst.format()}, {s0.format()}, {s1_txt}, {w_imm.format()}"
    elif (raw[0] & 0x80) == 0:
        op_name = "shl"
        text = f"shl {dst.format()}, {s0.format()}, {s1_txt}"
    elif (raw[9] & 0x01) != 0:
        op_name = "shr"
        text = f"shr {dst.format()}, {s0.format()}, {s1_txt}"
    else:
        op_name = "shl"
        text = f"shl {dst.format()}, {s0.format()}, {s1_txt}"

    return DecodedOperands(
        text=text,
        reads=tuple(reads),
        writes=(dst,),
        immediates=tuple(imms),
        op=op_name,
        sync=_ext_sync(raw, slot_waits=True),
        fields=tuple(fields),
    )


def _decode_asr_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 10]
    dst = reg_from_half("r", extract_bits(raw, 24, 8), width=32)
    s0 = reg_from_half("r", extract_bits(raw, 41, 8), width=32)
    s1_val = extract_bits(raw, 50, 8)
    reads: List[Register] = [s0]
    imms: List[Immediate] = []
    if (raw[7] & 0x80) != 0:
        s1 = reg_from_half("r", s1_val, width=32)
        reads.append(s1)
        s1_txt = s1.format()
        b_field: Operand = s1
    else:
        imm = Immediate(value=s1_val, width=8)
        imms.append(imm)
        s1_txt = imm.format()
        b_field = imm
    return DecodedOperands(
        text=f"{dst.format()}, {s0.format()}, {s1_txt}",
        reads=tuple(reads),
        writes=(dst,),
        immediates=tuple(imms),
        op="asr",
        sync=_ext_sync(raw, slot_waits=True),
        fields=(("dst", dst), ("a", s0), ("b", b_field)),
    )


def _decode_conv_27_length(data: bytes, offset: int) -> Optional[int]:
    if offset + 2 > len(data):
        return None
    if (data[offset] & 0x80) == 0:
        return 10
    return 8


def _decode_conv_27_operands(data: bytes, offset: int) -> DecodedOperands:
    inst_len = _decode_conv_27_length(data, offset)
    if inst_len is None:
        return DecodedOperands(text="")
    raw = data[offset : offset + inst_len]
    is_f2i = (raw[0] & 0x80) == 0
    dst_is_32 = (raw[6] & 0x04) != 0
    src_is_32 = ((raw[6] & 0x10) != 0) if is_f2i else ((raw[6] & 0x08) != 0)
    is_signed = (raw[7] & 0x40) != 0
    dst_w = 32 if dst_is_32 else 16
    src_w = 32 if src_is_32 else 16
    dst = reg_from_half("r", extract_bits(raw, 24, 8), width=dst_w)
    s0 = reg_from_half("r", extract_bits(raw, 41, 8), width=src_w)
    int_prefix = "i" if is_signed else "u"
    if is_f2i:
        op_name = f"f{src_w}_to_{int_prefix}{dst_w}"
    else:
        op_name = f"{int_prefix}{src_w}_to_f{dst_w}"
    return DecodedOperands(
        text=f"{op_name} {dst.format()}, {s0.format()}",
        reads=(s0,),
        writes=(dst,),
        op=op_name,
        sync=_ext_sync(raw, slot_waits=True),
        fields=(("dst", dst), ("a", s0)),
    )


def _decode_bitop_unary_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 8]
    dst_w = 32 if (raw[6] & 0x04) != 0 else 16
    s0_w = 32 if (raw[6] & 0x08) != 0 else 16
    dst = reg_from_half("r", extract_bits(raw, 24, 8), width=dst_w)
    s0 = reg_from_half("r", extract_bits(raw, 41, 8), width=s0_w)
    op_key = ((raw[0] >> 7) & 0x01, raw[1] & 0x01)
    if op_key == (0, 1):
        op_name = "popcount"
    elif op_key == (1, 0):
        op_name = "bitrev"
    elif op_key == (1, 1):
        op_name = "fls"
    else:
        op_name = f"uop{raw[6]:#x}"
    return DecodedOperands(
        text=f"{op_name} {dst.format()}, {s0.format()}",
        reads=(s0,),
        writes=(dst,),
        op=op_name,
        sync=_ext_sync(raw, slot_waits=True),
        fields=(("dst", dst), ("a", s0)),
    )


def _decode_bitop4_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 4]
    is_32 = (raw[0] & 0x08) != 0
    dst = _short_dst_reg(raw, is_32=is_32, allow_hi=True)
    w = 32 if is_32 else 16
    s0 = reg_from_half("r", raw[1] & 0x7E, width=w)
    s1 = reg_from_half("r", raw[3] & 0x7E, width=w)
    op_code = raw[2] & 0x07
    if op_code == 2:
        op_name = "and"
    elif op_code == 3:
        op_name = "xor"
    elif op_code == 4:
        op_name = "or"
    else:
        op_name = f"bitop{raw[2]:#x}"
    return DecodedOperands(
        text=f"{op_name} {dst.format()}, {s0.format()}, {s1.format()}",
        reads=(s0, s1),
        writes=(dst,),
        op=op_name,
        fields=(("dst", dst), ("a", s0), ("b", s1)),
    )


def _decode_bitop_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 10]
    is_32 = (raw[0] & 0x08) != 0
    dst = _short_dst_reg(raw, is_32=is_32, allow_hi=True)
    if not is_32 and (raw[4] & 0x04) != 0:
        dst = reg_r(dst.index, width=16, half="h")
    w = 32 if is_32 else 16

    lut = (
        ((raw[2] & 0x01) << 3)
        | ((raw[4] & 0x02) << 1)
        | ((raw[5] & 0x08) >> 2)
        | (raw[4] & 0x01)
    )
    lut_names: Dict[int, str] = {
        0x8: "and",
        0xE: "or",
        0x6: "xor",
        0x3: "not",
    }
    op_name = lut_names[lut] if lut in lut_names else f"lut{lut:#x}"
    # Byte 5 bit 1 selects a special s1 operand: byte 3 bit 7 = 1 for an 8-bit immediate
    # (with imm[0] in byte 4 bit 4, imm[1..6] in byte 3 bits 1..6, imm[7] in byte 2 bit 4)
    # and byte 3 bit 7 = 0 for a uniform register.
    is_special_s1 = (raw[5] & 0x02) != 0
    is_imm = is_special_s1 and (raw[3] & 0x80) != 0
    is_uniform = is_special_s1 and (raw[3] & 0x80) == 0
    is_spill_dst = (raw[4] & 0x20) != 0
    if is_spill_dst:
        # Bit 37 redirects dst to per-thread spill slot s(64 * bank + slot) across all LUTs.
        bank_val = (
            extract_bits(raw, 44, 1)
            | (extract_bits(raw, 50, 4) << 1)
            | (extract_bits(raw, 67, 2) << 5)
        )
        dst = reg_s(bank_val * 64 + dst.index, width=dst.width, half=dst.half)
    elif (raw[5] & 0x10) != 0:
        # Bit 44 selects r64+ GPR dst when bit 37 is clear.
        dst = reg_r(dst.index + 64, width=dst.width, half=dst.half)

    # Truth-table dependence: f(a, b) depends on a iff (lut >> 2) != (lut & 3),
    # and on b iff ((lut >> 1) & 5) != (lut & 5).
    uses_a = ((lut >> 2) & 0x3) != (lut & 0x3)
    uses_b = ((lut >> 1) & 0x5) != (lut & 0x5)

    reads: List[Register] = []
    imms: List[Immediate] = []
    parts: List[str] = [dst.format()]
    fields: List[Tuple[str, Operand]] = [("dst", dst)]

    if uses_a:
        s0_is_u = (raw[4] & 0x80) != 0
        s0_is_32 = (raw[1] & 0x01) != 0
        s0_w = 32 if s0_is_32 else 16
        # An 8-bit immediate is zero-extended to 32 bits, so when f(a, 0) is independent
        # of a (e.g. ``and rD, rS, imm8``), the upper 16 bits of rS are masked off and the
        # compiler routinely leaves rSh uninitialized (probes.metadata tg_*, probes.scoreboard).
        if is_imm and s0_w == 32 and ((lut >> 2) & 0x1) == (lut & 0x1):
            s0_w = 16
        s0_half = 1 if (not s0_is_32 and (raw[4] & 0x08) != 0) else 0
        s0_hi64 = (not s0_is_u) and (raw[5] & 0x01) != 0
        s0_hreg = (raw[1] & 0x7E) + s0_half + (128 if s0_hi64 else 0)
        s0 = reg_from_half("u" if s0_is_u else "r", s0_hreg, width=s0_w)
        reads.append(s0)
        parts.append(s0.format())
        fields.append(("a", s0))

    if uses_b:
        b_label = "b" if uses_a else "a"
        if is_imm:
            imm_val = ((raw[4] >> 4) & 0x01) | (raw[3] & 0x7E) | ((raw[2] & 0x10) << 3)
            imm = Immediate(value=imm_val, width=8)
            imms.append(imm)
            parts.append(imm.format())
            fields.append((b_label, imm))
        elif is_uniform:
            s1_half = 1 if (not is_32 and (raw[4] & 0x10) != 0) else 0
            s1 = reg_from_half("u", (raw[3] & 0x7E) + s1_half, width=w)
            reads.append(s1)
            parts.append(s1.format())
            fields.append((b_label, s1))
        else:
            s1_half = 1 if (not is_32 and (raw[4] & 0x10) != 0) else 0
            s1_hreg = (raw[3] & 0x7E) + s1_half + (128 if (raw[5] & 0x04) != 0 else 0)
            s1 = reg_from_half("r", s1_hreg, width=w)
            reads.append(s1)
            parts.append(s1.format())
            fields.append((b_label, s1))

    return DecodedOperands(
        text=f"{op_name} " + ", ".join(parts),
        reads=tuple(reads),
        writes=(dst,),
        immediates=tuple(imms),
        op=op_name,
        sync=_bitop_sync(raw),
        fields=tuple(fields),
    )


def _icmpsel_length(data: bytes, offset: int) -> Optional[int]:
    if offset + 5 > len(data):
        return None
    b2 = data[offset + 2]
    if (b2 & 0x01) == 0:
        return 6
    ext = data[offset + 4] & 0x03
    if ext in (0, 1):
        return 8
    if ext == 2:
        return 10
    return 14


_CMPSEL_6B_OPS: Dict[int, str] = {
    0: "fmax",
    1: "fmin",
    4: "umax",
    5: "umin",
    6: "smax",
    7: "smin",
}

_CMPSEL_EXT_OPS: Dict[Tuple[bool, int], str] = {
    (True, 0): "feq",
    (False, 2): "fgt",
    (True, 2): "fge",
    (False, 3): "flt",
    (True, 3): "fle",
    (False, 4): "ugt",
    (False, 5): "ult",
    (False, 6): "sgt",
    (True, 6): "tst",
    (False, 7): "slt",
    (True, 7): "ieq",
}


def _decode_cmpsel_val_operand(
    raw_byte: int,
    flag_byte: int,
    dst_w: int,
    is_float_imm: bool,
    reads: List[Register],
    imms: List[Immediate],
) -> Tuple[str, Operand]:
    """Decode ``s2`` or ``s3`` value operand for 8/10/14-byte compare-select."""
    is_special = (flag_byte & 0x20) != 0
    if is_special:
        if (raw_byte & 0x80) != 0:
            if is_float_imm:
                raw_code, fval = _decode_fimm8_parts(
                    (raw_byte >> 4) & 0x07,
                    raw_byte & 0x0F,
                    (flag_byte & 0x80) != 0,
                )
                imm = Immediate(value=raw_code, width=8, is_float=True, float_value=fval)
            else:
                imm = Immediate(value=raw_byte & 0x7F, width=7)
            imms.append(imm)
            return (imm.format(), imm)
        hreg = (raw_byte & 0x7F) if dst_w == 16 else (raw_byte & 0x7E)
        reg = reg_from_half("u", hreg, width=dst_w)
        reads.append(reg)
        is_abs = is_float_imm and (flag_byte & 0x08) != 0
        is_neg = is_float_imm and (flag_byte & 0x10) != 0
        return (_format_float_mod(reg.format(), is_abs=is_abs, is_neg=is_neg), reg)
    hi64 = 128 if (flag_byte & 0x40) != 0 else 0
    hreg = ((raw_byte & 0x7F) if dst_w == 16 else (raw_byte & 0x7E)) + hi64
    reg = reg_from_half("r", hreg, width=dst_w)
    reads.append(reg)
    is_abs = is_float_imm and (flag_byte & 0x08) != 0
    is_neg = is_float_imm and (flag_byte & 0x10) != 0
    return (_format_float_mod(reg.format(), is_abs=is_abs, is_neg=is_neg), reg)


def _decode_icmpsel_operands(data: bytes, offset: int) -> DecodedOperands:
    inst_len = _icmpsel_length(data, offset)
    if inst_len is None:
        return DecodedOperands(text="")
    raw = data[offset : offset + inst_len]
    b0 = raw[0]
    b1 = raw[1]
    b2 = raw[2]
    b3 = raw[3]

    cmp_byte = raw[4] if inst_len == 6 else raw[6]
    file_byte = raw[5] if inst_len == 6 else raw[7]
    mode_flag = (inst_len >= 8) and ((raw[4] & 0x04) != 0)
    op_code = cmp_byte & 0x07

    # Predicate-reading select (psel): (b0 & 0x0f) == 0x0a, (b2 & 0x07) == 0x07, b3 == 0,
    # cmp_byte == 0, (file_byte & 0x0f) == 0, (b1 & 0xe1) == 0x40 (probes.conditions
    # nested_if_return_psel, probes.mpp_large k0_64x32_sg4_f16): materializes predicate
    # p((b1 >> 1) & 7) into a 16-bit half-GPR with dst.half = (b1 >> 4) & 1.
    is_pred_read = (
        inst_len == 10
        and (b0 & 0x0F) == 0x0A
        and (b2 & 0x07) == 0x07
        and b3 == 0x00
        and cmp_byte == 0x00
        and (file_byte & 0x0F) == 0x00
        and (b1 & 0xE1) == 0x40
    )

    # Compound predicate-setting compare-select: (b0 & 0x0f) == 0x0a with (b2 & 0x07) == 0x03
    # (probes.conditions u32_two_preds, multi_pred_if_while, probes.mpp_large mm128x64/k0):
    # updates predicate p(b0_hi >> 1) without writing a GPR.
    is_pred_only = inst_len >= 10 and (b0 & 0x0F) == 0x0A and (b2 & 0x07) == 0x03

    dst_reg = (
        extract_bits(raw, 4, 4)
        | (extract_bits(raw, 22, 1) << 4)
        | (extract_bits(raw, 23, 1) << 5)
    )
    if (file_byte & 0x10) != 0:
        dst_reg += 64

    if is_pred_read:
        dst_half: HalfPart = "h" if (b1 & 0x10) != 0 else "l"
        dst = reg_r(dst_reg, width=16, half=dst_half)
        src_pred = (b1 >> 1) & 0x07
        reads: List[Register] = []
        imms: List[Immediate] = []
        s2_txt, s2_field = _decode_cmpsel_val_operand(
            raw[5], raw[4], 16, False, reads, imms
        )
        s3_txt, s3_field = _decode_cmpsel_val_operand(
            raw[9], raw[8], 16, False, reads, imms
        )
        pred_imm = Immediate(value=src_pred, width=3)
        return DecodedOperands(
            text=f"psel {dst.format()}, p{src_pred}, {s2_txt}, {s3_txt}",
            reads=tuple(reads),
            writes=(dst,),
            immediates=tuple(imms),
            op="psel",
            sync=_packed_slot_wait_sync(file_byte),
            fields=(("dst", dst), ("pred", pred_imm), ("a", s2_field), ("b", s3_field)),
        )

    dst_is_32 = (b2 & 0x02) != 0
    dst_w = 16 if is_pred_only else (32 if dst_is_32 else 16)
    if dst_is_32:
        dst = reg_s(dst_reg, width=32) if (cmp_byte & 0x20) != 0 else reg_r(dst_reg, width=32)
    else:
        dst_half = "h" if (b0 & 0x08) != 0 else "l"
        dst = (
            reg_s(dst_reg, width=16, half=dst_half)
            if (cmp_byte & 0x20) != 0
            else reg_r(dst_reg, width=16, half=dst_half)
        )

    reads = []
    imms = []

    s0_is_32 = (b1 & 0x01) != 0
    s0_w = 32 if s0_is_32 else 16
    s0_is_u = (cmp_byte & 0x80) != 0
    s0_half = 1 if (not s0_is_32 and (cmp_byte & 0x08) != 0) else 0
    s0_hi64 = (not s0_is_u) and (file_byte & 0x01) != 0
    s0_hreg = (b1 & 0x7E) + s0_half + (128 if s0_hi64 else 0)
    s0 = reg_from_half("u" if s0_is_u else "r", s0_hreg, width=s0_w)
    reads.append(s0)
    s0_txt = s0.format()
    fields: List[Tuple[str, Operand]] = [("a", s0)] if is_pred_only else [("dst", dst), ("a", s0)]

    unverified_uni_bool = (
        inst_len >= 8 and mode_flag and op_code == 0 and s0_is_u and b3 == 0x81
    )
    is_float_cmp = (op_code in (0, 1, 2, 3)) and (not unverified_uni_bool)

    s1_is_special = (file_byte & 0x02) != 0
    s1_lsb = (cmp_byte >> 4) & 0x01
    if s1_is_special and (b3 & 0x80) != 0:
        if is_float_cmp:
            raw_code, fval = _decode_fimm8_parts(
                (b3 >> 4) & 0x07,
                (((b3 >> 1) & 0x07) << 1) | s1_lsb,
                (b2 & 0x10) != 0,
            )
            imm1 = Immediate(value=raw_code, width=8, is_float=True, float_value=fval)
        elif unverified_uni_bool:
            imm1 = Immediate(value=b3 & 0x7F, width=7)
        else:
            imm_val = s1_lsb | (b3 & 0x7E) | ((b2 & 0x10) << 3)
            imm1 = Immediate(value=imm_val, width=8)
        imms.append(imm1)
        s1_txt = imm1.format()
        fields.append(("b", imm1))
    else:
        s1_is_32 = (b3 & 0x01) != 0
        s1_w = 32 if s1_is_32 else 16
        s1_half = 0 if s1_is_32 else s1_lsb
        if s1_is_special:
            s1 = reg_from_half("u", (b3 & 0x7E) + s1_half, width=s1_w)
        else:
            s1_hi64 = (file_byte & 0x04) != 0
            s1 = reg_from_half("r", (b3 & 0x7E) + s1_half + (128 if s1_hi64 else 0), width=s1_w)
        reads.append(s1)
        s1_txt = s1.format()
        fields.append(("b", s1))

    if inst_len == 6:
        op_name = _CMPSEL_6B_OPS[op_code] if op_code in _CMPSEL_6B_OPS else f"cmpsel.{op_code:#x}"
        return DecodedOperands(
            text=f"{op_name} {dst.format()}, {s0_txt}, {s1_txt}",
            reads=tuple(reads),
            writes=(dst,),
            immediates=tuple(imms),
            op=op_name,
            sync=_packed_slot_wait_sync(raw[5]),
            fields=tuple(fields),
        )

    is_float_sel = (not is_pred_only) and ((b2 & 0x04) == 0)
    s2_txt, s2_field = _decode_cmpsel_val_operand(
        raw[5], raw[4], dst_w, is_float_sel, reads, imms
    )
    fields.append(("c", s2_field))

    ext_key = (mode_flag, op_code)
    if (not unverified_uni_bool) and ext_key in _CMPSEL_EXT_OPS:
        cmp_name = _CMPSEL_EXT_OPS[ext_key]
        op_name = f"fcmpsel.{cmp_name}" if is_float_cmp else f"icmpsel.{cmp_name}"
    else:
        op_name = f"cmpsel.{op_code:#x}"

    if inst_len == 8:
        reads.append(dst)
        return DecodedOperands(
            text=f"{op_name} {dst.format()}, {s0_txt}, {s1_txt}, {s2_txt}, {dst.format()}",
            reads=tuple(reads),
            writes=(dst,),
            immediates=tuple(imms),
            op=op_name,
            sync=_packed_slot_wait_sync(raw[7]),
            fields=tuple(fields),
        )

    s3_txt, s3_field = _decode_cmpsel_val_operand(
        raw[9], raw[8], dst_w, is_float_sel, reads, imms
    )
    fields.append(("d", s3_field))

    if is_pred_only:
        pred_idx = extract_bits(raw, 4, 4) >> 1
        return DecodedOperands(
            text=f"{op_name} p{pred_idx}, {s0_txt}, {s1_txt}, {s2_txt}, {s3_txt}",
            reads=tuple(reads),
            writes=(),
            immediates=tuple(imms),
            op=op_name,
            sync=_packed_slot_wait_sync(raw[7]) if inst_len == 10 else None,
            fields=tuple(fields),
        )

    return DecodedOperands(
        text=f"{op_name} {dst.format()}, {s0_txt}, {s1_txt}, {s2_txt}, {s3_txt}",
        reads=tuple(reads),
        writes=(dst,),
        immediates=tuple(imms),
        op=op_name,
        sync=_packed_slot_wait_sync(raw[7]) if inst_len == 10 else None,
        fields=tuple(fields),
    )


def _icmp_length(data: bytes, offset: int) -> Optional[int]:
    # Byte 2 is 0b001x_y01z:
    #   bit 16 (z) selects the 10-byte form vs 6-byte form.
    #   bit 19 (y) is an unverified flag (seen in probes.control_flow / probes.conditions).
    #   bit 20 (x) is imm[7] for 8-bit immediate s1 (or unverified s1 flag on reg s1).
    if offset + 3 > len(data):
        return None
    b2 = data[offset + 2]
    if (b2 & 0xE6) != 0x22:
        return None
    if (b2 & 0x01) != 0:
        if offset + 5 > len(data):
            return None
        if (data[offset + 4] & 0x03) == 3:
            return 14
        return 10
    return 6


_ICMP_OP_TABLE: Dict[Tuple[bool, int, bool], str] = {
    # (mode_flag_10b, op_code, inv): empirically observed condition mnemonics.
    # Verified via probes.conditions (u32, i32, u16, i16, f32, f16, nested_if_return_psel,
    # multi_pred_if_while, icmp_u16_hi_while). Unobserved combinations stay raw.
    (False, 2, False): "fgt",
    (False, 3, False): "flt",
    (False, 4, False): "ugt",
    (False, 5, False): "ult",
    (False, 6, False): "sgt",
    (False, 7, False): "slt",
    (True, 0, False): "feq",
    (True, 0, True): "fne",
    (True, 2, True): "fnge",
    (True, 3, True): "fnle",
    (True, 4, False): "ieq",
    (True, 4, True): "ine",
    (True, 7, False): "ieq",
}


def _decode_icmp_operands(data: bytes, offset: int) -> DecodedOperands:
    inst_len = _icmp_length(data, offset)
    if inst_len is None:
        return DecodedOperands(text="")
    raw = data[offset : offset + inst_len]
    b0_hi = extract_bits(raw, 4, 4)
    pred_idx = b0_hi >> 1
    inv = (b0_hi & 0x01) != 0
    b1 = raw[1]
    b2 = raw[2]
    b3 = raw[3]
    cmp_byte = raw[4] if inst_len == 6 else raw[6]
    file_byte = raw[5] if inst_len == 6 else raw[7]
    mode_flag = (inst_len >= 10) and ((raw[4] & 0x04) != 0)

    op_code = cmp_byte & 0x07
    s0_is_u = (cmp_byte & 0x80) != 0
    s1_lsb = (cmp_byte >> 4) & 0x01
    s1_file_flag = (file_byte & 0x02) != 0
    s0_is_32 = (b1 & 0x01) != 0
    s1_is_32 = (b3 & 0x01) != 0
    is_float_op = op_code in (0, 2, 3)

    # Keep unverified encodings (e.g. cmp_byte bit 3 set on a 32-bit s0, or uniform bool test
    # 0a 0c 23 81 06 00 80 02 00 00) explicit without guessing. On 16-bit s0, cmp_byte bit 3
    # selects s0.half = h (probes.conditions icmp_u16_hi_while, nested_if_return_psel).
    unverified_uni_bool = (
        inst_len == 10 and mode_flag and op_code == 0 and s0_is_u and b3 == 0x81
    )
    op_name: Optional[str] = None
    if ((not s0_is_32) or (cmp_byte & 0x08) == 0) and not unverified_uni_bool:
        key = (mode_flag, op_code, inv)
        if key in _ICMP_OP_TABLE:
            op_name = _ICMP_OP_TABLE[key]

    reads: List[Register] = []
    imms: List[Immediate] = []

    s0_file: RegFile = "u" if s0_is_u else "r"
    s0_half = 1 if (not s0_is_32 and (cmp_byte & 0x08) != 0) else 0
    s0_hi64 = (not s0_is_u) and inst_len >= 10 and (file_byte & 0x01) != 0
    s0 = reg_from_half(s0_file, (b1 & 0x7E) + s0_half + (128 if s0_hi64 else 0), width=32 if s0_is_32 else 16)
    reads.append(s0)

    if (b3 & 0x80) != 0 and s1_file_flag:
        if unverified_uni_bool:
            imm = Immediate(value=b3 & 0x7F, width=7)
        elif is_float_op:
            raw_code, fval = _decode_fimm8_parts(
                (b3 >> 4) & 0x07,
                (((b3 >> 1) & 0x07) << 1) | s1_lsb,
                (b2 & 0x10) != 0,
            )
            imm = Immediate(value=raw_code, width=8, is_float=True, float_value=fval)
        else:
            imm_val = s1_lsb | (b3 & 0x7E) | ((b2 & 0x10) << 3)
            imm = Immediate(value=imm_val, width=8)
        imms.append(imm)
        s1_txt = imm.format()
        b_field: Operand = imm
    elif s1_file_flag:
        s1_half = (b3 & 0x7E) | (0 if s1_is_32 else s1_lsb)
        s1 = reg_from_half("u", s1_half, width=32 if s1_is_32 else 16)
        reads.append(s1)
        s1_txt = s1.format()
        b_field = s1
    else:
        s1_hi64 = inst_len >= 10 and (file_byte & 0x04) != 0
        s1_half = ((b3 & 0x7E) | (0 if s1_is_32 else s1_lsb)) + (128 if s1_hi64 else 0)
        s1 = reg_from_half("r", s1_half, width=32 if s1_is_32 else 16)
        reads.append(s1)
        s1_txt = s1.format()
        b_field = s1

    if op_name is not None:
        text = f"{op_name} p{pred_idx}, {s0.format()}, {s1_txt}"
    elif inv:
        text = f"p{pred_idx}.inv, {s0.format()}, {s1_txt}"
    else:
        text = f"p{pred_idx}, {s0.format()}, {s1_txt}"

    return DecodedOperands(
        text=text,
        reads=tuple(reads),
        writes=(),
        immediates=tuple(imms),
        op=op_name if op_name is not None else "",
        sync=_packed_slot_wait_sync(file_byte),
        fields=(("a", s0), ("b", b_field)),
    )


def _decode_jmp_exec_target(data: bytes, offset: int) -> Optional[int]:
    if offset + 10 > len(data):
        return None
    rel = extract_bits(data[offset : offset + 10], 24, 48, signed=True)
    return offset + rel


def _decode_jmp_exec_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 10]
    rel = extract_bits(raw, 24, 48, signed=True)
    imm = Immediate(value=rel, width=48)
    return DecodedOperands(
        text=f"rel={rel:+d}",
        immediates=(imm,),
        fields=(("rel", imm),),
    )


def _decode_exec_ctrl_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 10]
    return DecodedOperands(
        text=f"ctrl={raw[2]:#04x} raw={raw[3:9].hex()}",
        fields=(
            ("ctrl", Immediate(value=raw[2], width=8)),
            ("raw", Immediate(value=extract_bits(raw, 24, 48), width=48)),
        ),
    )


def _decode_pop_exec_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 6]
    n = extract_bits(raw, 24, 8)
    imm = Immediate(value=n, width=8)
    return DecodedOperands(
        text=f"n={n}",
        immediates=(imm,),
        fields=(("n", imm),),
    )


def _decode_barrier_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 6]
    flags = extract_bits(raw, 24, 24)
    imm = Immediate(value=flags, width=24)
    return DecodedOperands(
        text=f"flags={flags:#x}",
        immediates=(imm,),
        sync=_barrier_sync(raw),
        fields=(("flags", imm),),
    )


def _decode_exec_icmp_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 4]
    ctrl = extract_bits(raw, 8, 24)
    mode = raw[3]
    op_name: Optional[str] = None
    pred_idx: Optional[int] = None
    if raw[0] == 0x0F and (raw[1] & 0x0F) == 0x05:
        if mode == 0x1A:
            op_name = "loop_push"
        elif (mode & 0xC3) == 0x01:
            pred_idx = (mode >> 2) & 0x07
            op_name = "if.not" if (mode & 0x20) != 0 else "if"
    elif raw[0] == 0x8F and (raw[1] & 0x0F) == 0x04:
        if (mode & 0xC3) == 0x02:
            pred_idx = (mode >> 2) & 0x07
            op_name = "while.not" if (mode & 0x20) != 0 else "while"
    is_else = raw[0] == 0x0F and raw[1] == 0x04
    sync = None if is_else else _ext_sync(raw, slot_waits=True)
    ctrl_field: Tuple[Tuple[str, Operand], ...] = (("ctrl", Immediate(value=ctrl, width=24)),)
    if op_name is not None and pred_idx is not None:
        return DecodedOperands(
            text=f"{op_name} p{pred_idx}, ctrl={ctrl:#x}",
            op=op_name,
            sync=sync,
            fields=ctrl_field,
        )
    if op_name is not None:
        return DecodedOperands(
            text=f"{op_name} ctrl={ctrl:#x}", op=op_name, sync=sync, fields=ctrl_field
        )
    return DecodedOperands(text=f"ctrl={ctrl:#x}", sync=sync, fields=ctrl_field)


def _decode_mma_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 12]
    is_f32_out = (raw[1] & 0x02) != 0
    is_f32_in = is_f32_out and (raw[8] & 0x1C) == 0x14
    out_ty = "f32" if is_f32_out else "f16"
    in_w = 32 if is_f32_in else 16

    dst_is_spill = (raw[9] & 0x40) == 0
    if is_f32_out:
        dst_idx = extract_bits(raw, 24, 8)
        if dst_is_spill:
            bank = (dst_idx >> 6) | ((raw[4] & 0x3F) << 2)
            dst = reg_s(bank * 64 + (dst_idx & 0x3F), width=32, count=2)
        else:
            dst = reg_r(dst_idx, width=32, count=2)
        acc = (raw[11] & 0x01) != 0
    else:
        dst_file: RegFile = "s" if dst_is_spill else "r"
        dst = reg_from_half(dst_file, extract_bits(raw, 24, 8), width=16, count=2)
        acc = (raw[10] & 0x80) != 0

    src_a_reg = ((raw[5] >> 1) & 0x3F) | ((raw[5] & 0x01) << 6)
    src_b_reg = extract_bits(raw, 49, 7)
    src_a = reg_from_half("r", src_a_reg * 2, width=in_w, count=2)
    src_b = reg_from_half("r", src_b_reg * 2, width=in_w, count=2)
    reads: List[Register] = [src_a, src_b]
    fields: List[Tuple[str, Operand]] = [("dst", dst), ("a", src_a), ("b", src_b)]

    if acc:
        if is_f32_out:
            b7 = raw[7]
            # Adjacent bit pairs in byte 7 are swapped across all 8 bits (r0..r127+).
            src_c_reg = ((b7 & 0xAA) >> 1) | ((b7 & 0x55) << 1)
            src_c = reg_r(src_c_reg, width=32, count=2)
        else:
            src_c = reg_from_half("r", raw[7], width=16, count=2)
        reads.append(src_c)
        fields.append(("c", src_c))
        op_name = f"acc.{out_ty}"
        text = f"{op_name} {dst.format()}, a={src_a.format()}, b={src_b.format()}, c={src_c.format()}"
    else:
        op_name = f"mul.{out_ty}"
        text = f"{op_name} {dst.format()}, a={src_a.format()}, b={src_b.format()}"

    return DecodedOperands(
        text=text,
        reads=tuple(reads),
        writes=(dst,),
        op=op_name,
        sync=_ext_sync(raw, is_async_producer=True, async_domain="mma", slot_waits=True),
        fields=tuple(fields),
    )


def _decode_alu17_operands(data: bytes, offset: int) -> DecodedOperands:
    is_ext = (data[offset + 1] & 0x07) == 0x07
    inst_len = 10 if is_ext else 12
    raw = data[offset : offset + inst_len]
    dst_w = 32 if is_ext else 16
    dst = reg_from_half("r", extract_bits(raw, 24, 8), width=dst_w)
    src0 = reg_from_half("r", extract_bits(raw, 41, 8), width=16)
    ctrl = extract_bits(raw, 48, (inst_len - 6) * 8)
    return DecodedOperands(
        text=f"{dst.format()}, src0={src0.format()}, ctrl={ctrl:#x}",
        reads=(src0,),
        writes=(dst,),
        sync=_ext_sync(raw, slot_waits=True),
        fields=(("dst", dst), ("a", src0), ("ctrl", Immediate(value=ctrl, width=(inst_len - 6) * 8))),
    )


def _sfu_length(data: bytes, offset: int) -> Optional[int]:
    if offset + 2 > len(data):
        return None
    sub = data[offset + 1] & 0x0F
    if sub in (0, 1, 2, 3):
        return 10
    if sub == 4:
        return 12
    return None


def _decode_sfu_operands(data: bytes, offset: int) -> DecodedOperands:
    inst_len = _sfu_length(data, offset)
    if inst_len is None:
        return DecodedOperands(text="")
    raw = data[offset : offset + inst_len]
    sub = raw[1] & 0x0F
    if sub == 4:
        # 12-byte 3-source pow fixup (probes.math f32_pow/f32_powr/f16_pow):
        # dst = pow_fixup(y, exp2(y * log2(x)), x), with byte 10 bit 5 selecting 16-bit dst/s0/s2.
        is_f16 = (raw[10] & 0x20) != 0
        w = 16 if is_f16 else 32
        dst = reg_from_half("r", extract_bits(raw, 24, 8), width=w)
        s0 = reg_from_half("r", extract_bits(raw, 41, 8), width=w)
        s1 = reg_from_half("r", extract_bits(raw, 50, 8), width=32)
        s2 = reg_from_half("r", extract_bits(raw, 59, 8), width=w)
        op_name = "pow_fixup"
        return DecodedOperands(
            text=f"{op_name} {dst.format()}, {s0.format()}, {s1.format()}, {s2.format()}",
            reads=(s0, s1, s2),
            writes=(dst,),
            op=op_name,
            sync=_ext_sync(raw),
            fields=(("dst", dst), ("a", s0), ("b", s1), ("c", s2)),
        )
    is_rcp = sub == 0x00 and (raw[0] & 0x80) != 0 and (raw[8] & 0x20) != 0
    if is_rcp:
        op_name = "rcp"
        is_f16 = (raw[8] & 0x10) != 0
        dst_w = 16 if is_f16 else 32
        s0_w = dst_w
    else:
        dst_w = 16 if (raw[7] & 0x20) != 0 else 32
        s0_w = 32 if (raw[6] & 0x10) != 0 else 16
        if sub == 0x00:
            rmode = (raw[8] >> 1) & 0x03
            rmap = {0: "rint", 1: "floor", 2: "ceil", 3: "trunc"}
            op_name = rmap[rmode]
        elif sub == 0x01:
            op_name = "rsqrt"
        elif sub == 0x02:
            op_name = "exp2" if (raw[0] & 0x80) != 0 else "log2"
        elif sub == 0x03:
            op_name = "sin_pt"
        else:
            op_name = f"sfu{sub:#x}"
    dst = reg_from_half("r", extract_bits(raw, 24, 8), width=dst_w)
    s0 = reg_from_half("r", extract_bits(raw, 41, 8), width=s0_w)
    return DecodedOperands(
        text=f"{op_name} {dst.format()}, {s0.format()}",
        reads=(s0,),
        writes=(dst,),
        op=op_name,
        sync=_ext_sync(raw),
        fields=(("dst", dst), ("a", s0)),
    )


def _decode_simd_shuffle_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 10]
    dst = _decode_ext_dst(raw, dst_w=32, is_gpr=(raw[7] & 0x20) != 0)
    s0 = reg_from_half("r", extract_bits(raw, 41, 8), width=32)
    lane_raw = extract_bits(raw, 49, 8)
    lane_is_gpr = (raw[8] & 0x10) != 0
    reads: List[Register] = [s0]
    imms: List[Immediate] = []
    if lane_is_gpr:
        lane_reg = reg_from_half("r", lane_raw, width=16)
        reads.append(lane_reg)
        lane_txt = lane_reg.format()
        lane_field: Operand = lane_reg
    else:
        lane_imm = Immediate(value=lane_raw, width=8)
        imms.append(lane_imm)
        lane_txt = lane_imm.format()
        lane_field = lane_imm
    ctrl = extract_bits(raw, 57, 23)
    return DecodedOperands(
        text=f"{dst.format()}, {s0.format()}, lane={lane_txt}, ctrl={ctrl:#x}",
        reads=tuple(reads),
        writes=(dst,),
        immediates=tuple(imms),
        sync=_ext_sync(raw, slot_waits=True),
        fields=(("dst", dst), ("a", s0), ("lane", lane_field), ("ctrl", Immediate(value=ctrl, width=23))),
    )


def _decode_simd_reduce_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 8]
    dst = _decode_ext_dst(raw, dst_w=32, is_gpr=(raw[6] & 0x14) != 0x04)
    s0 = reg_from_half("r", extract_bits(raw, 41, 8), width=32)
    sub = raw[1] & 0x0F
    ctrl = extract_bits(raw, 48, 16)
    return DecodedOperands(
        text=f"{dst.format()}, {s0.format()}, sub={sub:#x}, ctrl={ctrl:#x}",
        reads=(s0,),
        writes=(dst,),
        sync=_ext_sync(raw, slot_waits=True),
        fields=(
            ("dst", dst),
            ("a", s0),
            ("sub", Immediate(value=sub, width=4)),
            ("ctrl", Immediate(value=ctrl, width=16)),
        ),
    )


_DEVICE_ATOMIC_OPS: Dict[int, str] = {
    # Bits 97-100 (probes.atomics atomic_op_*: per-thread atomics differing only in this field).
    0x0: "add",
    0x1: "and",
    0x2: "cas",
    0x3: "fadd",
    0x4: "smax",
    0x5: "smin",
    0x6: "or",
    0xB: "sub",
    0xC: "umax",
    0xD: "umin",
    0xE: "xchg",
    0xF: "xor",
}


# Bits 101-103 on device_atomic select the left-shift applied to the index/imm16 field.
_DEVICE_ATOMIC_SCALES: Dict[int, int] = {
    1: 0,  # x1 byte
    3: 2,  # x4 bytes (32-bit element)
    4: 3,  # x8 bytes
    0: 4,  # x16 bytes
}


def _decode_device_atomic_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 14]
    slot = extract_bits(raw, 73, 3)
    # Slot 0 discards the result (atomic_noret_hp96 keeps r64 live across it); slots 1-6 return
    # the old value in per-thread spill slot s(64 * bank + slot_in_bank) with a 10-bit bank in
    # bits 30-39 (verified through bank 64, slot s4097).
    ret_reg = (
        reg_s(extract_bits(raw, 30, 10) * 64 + (raw[3] & 0x3F)) if slot != 0 else None
    )
    writes: Tuple[Register, ...] = (ret_reg,) if ret_reg is not None else ()
    sync = replace(
        _ext_sync(raw, is_async_producer=True, async_domain="atomic", slot_waits=True),
        producer_slot=slot if slot != 0 else None,
    )

    base_raw = extract_bits(raw, 40, 7)
    base_is_gpr = extract_bits(raw, 104, 1) != 0
    if base_is_gpr:
        base_reg = reg_r(base_raw, width=64)
    else:
        base_reg = reg_u(base_raw * 2, width=64)

    op_code = extract_bits(raw, 97, 4)
    op_name = _DEVICE_ATOMIC_OPS[op_code] if op_code in _DEVICE_ATOMIC_OPS else f"op{op_code:#x}"
    # cas reads (desired, expected) from consecutive registers.
    val_reg = reg_r(extract_bits(raw, 47, 7), count=2 if op_code == 0x2 else 1)

    idx_kind = extract_bits(raw, 105, 2)
    scale_code = extract_bits(raw, 101, 3)
    # Bit 62 is verified only as imm16[8] when idx_kind == 0; keep bit 62 set on register-index
    # forms, unobserved scale_code values, and idx_kind == 3 explicit in raw ctrl.
    valid_addr = (
        scale_code in _DEVICE_ATOMIC_SCALES
        and idx_kind in (0, 1, 2)
        and (idx_kind == 0 or extract_bits(raw, 62, 1) == 0)
    )
    if not valid_addr:
        ctrl = extract_bits(raw, 54, 58)
        ctrl_imm = Immediate(value=ctrl, width=58)
        field_list: List[Tuple[str, Operand]] = []
        if ret_reg is not None:
            field_list.append(("dst", ret_reg))
        field_list.append(("val", val_reg))
        field_list.append(("base", base_reg))
        field_list.append(("ctrl", ctrl_imm))
        prefix = f"{op_name} {ret_reg.format()}, " if ret_reg is not None else f"{op_name} "
        text = f"{prefix}val={val_reg.format()}, base={base_reg.format()}, ctrl={ctrl:#x}"
        return DecodedOperands(
            text=text,
            reads=(val_reg, base_reg),
            writes=writes,
            op=op_name,
            sync=sync,
            fields=tuple(field_list),
        )

    shift = _DEVICE_ATOMIC_SCALES[scale_code]
    reads: List[Register] = [val_reg, base_reg]
    imms: List[Immediate] = []
    field_list = []
    if ret_reg is not None:
        field_list.append(("dst", ret_reg))
    field_list.append(("val", val_reg))
    field_list.append(("base", base_reg))

    off16 = extract_bits(raw, 80, 16)
    extra_text = ""
    if idx_kind == 0:
        imm16 = extract_bits(raw, 54, 16)
        byte_offset = Immediate(value=(imm16 << shift) + off16, width=21)
        imms.append(byte_offset)
        idx_text = f"imm({byte_offset.value:#x})"
        field_list.append(("idx", byte_offset))
    else:
        idx_half = extract_bits(raw, 54, 8)
        idx_is_32 = extract_bits(raw, 63, 1) != 0
        idx_file = "r" if idx_kind == 1 else "u"
        idx_reg = reg_from_half(idx_file, idx_half, width=32 if idx_is_32 else 16)
        reads.append(idx_reg)
        idx_text = idx_reg.format()
        field_list.append(("idx", idx_reg))
        off_imm = Immediate(value=off16, width=16)
        field_list.append(("off", off_imm))
        if off16 != 0:
            imms.append(off_imm)
            extra_text = f", off={off16:#x}"

    if ret_reg is not None:
        text = (
            f"{op_name} {ret_reg.format()}, val={val_reg.format()}, "
            f"base={base_reg.format()}, idx={idx_text}{extra_text}"
        )
    else:
        text = f"{op_name} val={val_reg.format()}, base={base_reg.format()}, idx={idx_text}{extra_text}"
    return DecodedOperands(
        text=text,
        reads=tuple(reads),
        writes=writes,
        immediates=tuple(imms),
        op=op_name,
        sync=sync,
        fields=tuple(field_list),
    )


def _decode_tg_atomic_operands(data: bytes, offset: int) -> DecodedOperands:
    raw = data[offset : offset + 12]
    val_reg = reg_from_half("r", extract_bits(raw, 24, 8), width=32)
    base_reg = reg_from_half("u", extract_bits(raw, 32, 8), width=32)
    idx_reg = reg_from_half("r", extract_bits(raw, 41, 7), width=16)
    ctrl = extract_bits(raw, 48, 48)
    return DecodedOperands(
        text=f"val={val_reg.format()}, base={base_reg.format()}, idx={idx_reg.format()}, ctrl={ctrl:#x}",
        reads=(val_reg, base_reg, idx_reg),
        writes=(val_reg,),
        sync=_ext_sync(raw, is_async_producer=True, async_domain="atomic"),
        fields=(
            ("val", val_reg),
            ("base", base_reg),
            ("idx", idx_reg),
            ("ctrl", Immediate(value=ctrl, width=48)),
        ),
    )


def _decode_local_mem_operands(data: bytes, offset: int, is_store: bool) -> DecodedOperands:
    inst_len = 10 if is_store else 12
    raw = data[offset : offset + inst_len]
    data_hreg = extract_bits(raw, 24, 8)
    layout_key = raw[6] & 0x3F
    if layout_key in _DEVICE_MEM_LAYOUTS:
        elem_width, vec_count = _DEVICE_MEM_LAYOUTS[layout_key]
    else:
        elem_width, vec_count = (32, 1)
    data_reg = reg_from_half("r", data_hreg, width=elem_width, count=vec_count)
    idx_reg = reg_from_half("r", raw[4] & 0xFE, width=32)
    if is_store:
        slot = Immediate(value=raw[8], width=8)
        reads = (data_reg, idx_reg)
        writes: Tuple[Register, ...] = ()
    else:
        # Observed local_load encodings store (slot << 2) | 1 in byte 8 (probes.spills
        # high_pressure_loop, probes.atomics atomic_ret_hp100, probes.high_regs mov_imm32_bank_*).
        slot = Immediate(value=raw[8] >> 2, width=6)
        reads = (idx_reg,)
        writes = (data_reg,)
    sync = _ext_sync(raw, is_async_producer=not is_store, async_domain="" if is_store else "local")
    if not is_store:
        slot_raw = extract_bits(raw, 54, 3)
        if slot_raw < 6:
            sync = replace(sync, producer_slot=slot_raw + 1)
    return DecodedOperands(
        text=f"reg={data_reg.format()}, idx={idx_reg.format()}, slot={slot.format()}",
        reads=reads,
        writes=writes,
        immediates=(slot,),
        sync=sync,
        fields=(("data", data_reg), ("idx", idx_reg), ("slot", slot)),
    )


def _decode_local_load_operands(data: bytes, offset: int) -> DecodedOperands:
    return _decode_local_mem_operands(data, offset, is_store=False)


def _decode_local_store_operands(data: bytes, offset: int) -> DecodedOperands:
    return _decode_local_mem_operands(data, offset, is_store=True)


_EXT_SLOT_WAITS = (
    "; bits 12-17 wait on scoreboard slots 1-6 (probes.atomics mov_slot_*, probes.high_regs mov_gpr_hi, "
    "probes.mpp_large: the first reader of a GPR mov or get_sr result with slot s sets bit 11 + s)"
)

G15S_OPCODES = (
    OpcodeSpec(
        name="stop",
        mask=b"\xff\xff\xff\xff",
        value=b"\x0e\x00\x00\x00",
        length=4,
        kind="stop",
        summary="Terminates execution of the compute kernel.",
        provenance="probes.smoke (all compiled compute kernels terminate with 0e000000)",
    ),
    OpcodeSpec(
        name="nop",
        mask=b"\xff\xff",
        value=b"\x06\x00",
        length=2,
        kind="other",
        summary="Performs no operation and appears as 2-byte alignment padding in the constant-program preamble.",
        provenance="probes.metadata (preamble_empty, tg_1024b: trailing 0600 alignment padding in the constant-program preamble)",
    ),
    OpcodeSpec(
        name="wait",
        mask=b"\xff\x03",
        value=b"\x06\x00",
        length=2,
        kind="sync",
        summary="Waits for one or more asynchronous operations tagged with scoreboard slots 1 through 6 to complete.",
        provenance="probes.atomics (atomic_ret_hp92, atomic_wait_hp90_a4, atomic_wait_hp90_a5, atomic_wait_hp92_a5, atomic_wait_hp94_a3: each 06xx follows a device_atomic whose result stays parked in spill slot sN across pop_exec, and byte 1 = 1 << (s + 1) for that atomic's producer slot s = bits 73-75: s = 1..6 give 0604, 0608, 0610, 0620, 0640, 0680, so byte-1 bits 2-7 wait on slots 1-6) + probes.mpp_large (mm128x64_sg4_f32, mm128x64_sg4_f16, mm128x64_sg4_bf16: 06f0, 060c, 064c after device_store runs before else_icmp; device_store carries no slot field, so the producers these waits drain are unverified)",
        decode_operands=_decode_wait_operands,
    ),
    OpcodeSpec(
        name="get_sr",
        mask=b"\x07\x80\x3a\x1f",
        value=b"\x04\x80\x10\x06",
        length=_get_sr_length,
        kind="alu",
        summary="Reads a hardware special register (e.g., thread ID, threadgroup ID, or lane ID) into a 16-bit or 32-bit general-purpose register, tagging the result with a scoreboard slot.",
        provenance="probes.basic (sr_tid_*, sr_tgit_*, sr_tgid_*, sr_sg_id, sr_lane_id, sr_tptg_x, sr_dispatch_tptg, sr_quad_is_first, sr_simd_is_first, sr_simd_is_first_div, sr_active_count_add1, sr_active_count_div, sr_half_pack_lo, sr_half_pack_hi, sr_slots_1_6, sr_all6_slots, sr_icmp_6b: byte 1 = 0x94/0x95/0x97 for active_thread_index_in_quad, active_thread_index_in_simdgroup, and active_thread_count_in_simdgroup; bit 18 = dst.half for 16-bit dst) + probes.control_flow (barrier_tg) + probes.metadata (tg_4096b) + probes.mma + probes.high_regs (get_sr_lo, get_sr_hi: bits 22/23 = r16+/r32+ dst, consumed as r48 by iadd) + probes.atomics (atomic_ret_hp92, atomic_noret_hp96, atomic_wait_hp90_a4, tg_atomic_u32: bit 60 on the 8-byte form selects r64+ dst, consumed as r93 by the following imad); result slot: bits 29-31 plus one name the scoreboard slot (1-6) that readers of the destination wait on (verified across slots 1-6 by iadd, device_store, 6-byte and 10-byte icmp, and icmpsel waits); result fields 6-7 never occur, so the rule rejects them; bits 37-40 of the 8-byte tail are compiler hints with unverified function",
        decode_operands=_decode_get_sr_operands,
    ),
    OpcodeSpec(
        name="mov",
        mask=b"\x0f\x81\x26\x19",
        value=b"\x0c\x80\x00\x01",
        length=_mov_gpr_length,
        kind="alu",
        summary="Asynchronously loads a 32-bit per-thread spill/local slot s(64 * bank + slot) into a general-purpose register (r0 through r95), using scoreboard slots for synchronization.",
        provenance="probes.mpp_large (mm128x64_sg4_f16: bitop lut0xc with bit 37 spills values to s3..s24 and mov reloads them into GPRs, with bit 60 on the 8-byte form selecting r64+ dst such as 4c8e090100400010/5c90090100000010 reloading s7/s8 into r68/r69 for the following mma acc.f32) + probes.high_regs (mov_gpr_hi, mov_zero_hi: mov_gpr_hi reloads spilled values from s0..s100 into GPRs while mov_zero_hi has 208 bytes of spill space with spill writes but no spill-load movs) + probes.atomics (dev_atomic_*, atomic_simple, atomic_idx_reg, atomic_ret_hp92, atomic_ret_hp96, atomic_ret_hp100, atomic_wait_hp*, mov_local_off, mov_local_on, mov_slot_chain_a2, mov_slot_chain_a3, mov_slot_chain_a4, mov_slot_chain_a5, mov_slot_chain_a6, mov_slot_chain_a7, mov_slot_icmp, atomic_bank_hp127, atomic_bank_hp254, atomic_bank_arr256, atomic_bank_arr1024, atomic_bank_arr2048, atomic_bank_arr4096: reads back device_atomic old values from spill slots across banks 0 through 64 matching spill_bytes // 4, with bit 60 loading r64+ dst) + probes.metadata (buf_with_const_u32, preamble_const_expr: constant_program uses the same encoding to read preamble input uniform slots u4..u15); byte 1 has bit 7 set and names half-slot 0..127 inside the 64-word spill bank, odd byte-1 values never occur on 32-bit loads, and byte 3 & 7 == 6 with bit 20 set is get_sr; result slot: bits 29-31 plus one name the scoreboard slot (1-6) that readers wait on; release slot: bits 20, 25, and 26 (bit 20 lowest) plus one name the scoreboard slot that the next writer of the source slot waits on, field 6 means no release slot, and field 7 is get_sr; 8-byte forms wait on scoreboard slots (bits 45-47 for slots 1-3, bits 61-63 for slots 4-6); spill bank: bits 33-36 (bank[0..3]), bits 42-43 (bank[4..5]), and bit 48 (bank[6]); bits 18, 21, 27, and 28, result fields 6-7, release field 7, and 8-byte tail bits 32, 41, 44, and 49-59 never occur, so the rule rejects them; bits 19 and 37-40 are compiler hints with unverified function",
        decode_operands=_decode_mov_gpr_operands,
    ),
    OpcodeSpec(
        name="mov",
        mask=b"\x0f\x80\x22\x19",
        value=b"\x04\x80\x00\x00",
        length=_mov_gpr_length,
        kind="alu",
        summary="Asynchronously loads a 16-bit per-thread spill/local half-slot s(64 * bank + slot)l/h into a general-purpose half-register, using scoreboard slots for synchronization.",
        provenance="probes.mpp_large (mm128x64_sg4_f16, mm128x64_sg4_bf16, mm128x64_sg4_f32, mm64x128_sg4_f32: e4a455a200000010 loads s18l into r94h via bit 60, 448e1862 r4l, s7l, 54ba4004 r21l, s29l, 04800400 r0h, s0l) + probes.atomics (atomic_old_u16_ll, atomic_old_u16_hh, atomic_old_u16_lh, atomic_old_u16_hl, atomic_old_u16_pack_hh: verify byte 3 & 7 == 6 with byte-2 bit 20 clear and the full 2x2 half-select truth table for bit 18 = dst.half and bit 8 = src.half); unified 16-bit spill-load mov (byte 3 bit 0 clear, get_sr takes precedence when (bit 20, bits 25-26) == 0b111), sharing the scoreboard, r64+ bit 60, and 7-bit spill-bank fields of the 32-bit spill-load mov; bits 21, 27, and 28, result fields 6-7, and 8-byte tail bits 32, 41, 44, and 49-59 never occur, so the rule rejects them; bits 19 and 37-40 are compiler hints with unverified function",
        decode_operands=_decode_mov_gpr_operands,
    ),
    OpcodeSpec(
        name="mov_imm32",
        mask=b"\x07\x80\x02",
        value=b"\x04\x80\x02",
        length=_mov_imm32_length,
        kind="alu",
        summary="Loads a 32-bit immediate value into a 16-bit or 32-bit general-purpose register (8-byte form) or a per-thread spill/local slot (10-byte form).",
        provenance="probes.basic (mov_imm_128..0x12345678, mov_imm_multi_regs, mov_imm_f16_multi, mov_imm32_high_regs_2, st_f32_*) + probes.scoreboard (loop_load_compute) + probes.high_regs (mov_imm32_lo vs mov_imm32_hi: bit 23 = r32+ dst, consumed as r44/r45 by iadd; mov_imm32_b18_lo vs mov_imm32_b18_hi/mov_imm32_b18_flag: bit 18 = dst.half for 16-bit dst, 0 = l, 1 = h; mov_imm32_b19_r73_r78, mov_imm32_b19_r80_r95, mov_imm32_b19_u16: bit 19 = dst[7] (+64) on the 8-byte form writing hardware GPRs r64..r95, verified by device_store and by coop_64x128_sg4_f16 with spill_bytes = 0) + probes.mpp_large (coop_64x128_sg4_f16: 9ca00a0000000000 r73, 0x20 and 84e00a000e000000 r72l, 0x3e0; mm128x64_sg4_f16: fca04a0000000000 r95, 0x20; k0_64x32_sg4_f16: 4481260000000000 r4h, 0x1); probes.high_regs mov_imm32_b19_r80_r95, mov_imm32_b19_store, and mov_imm32_bank_arr64..arr2048: bit 16 selects a 10-byte form writing per-thread spill slot s(64 * bank + slot) with a 6-bit bank in bits 19-20 (bank[0..1]) and bits 65-68 (bank[2..5]), verified across banks 1, 2, 3, 4, 5, 9, 17, and 33 against the spill-load mov that reads back the written slot; bit 20 never occurs on the 8-byte form, so the length check rejects it; the remaining 10-byte tail bits are unverified: bit 69 is always 1 (byte 8 & 0xe1 == 0x20), and bits 77-79 take values 0-5 across runs of consecutive 10-byte forms",
        decode_operands=_decode_mov_imm32_operands,
    ),
    OpcodeSpec(
        name="mov_imm8",
        mask=b"\x07\x80",
        value=b"\x04\x00",
        length=2,
        kind="alu",
        summary="Loads a 7-bit unsigned immediate value (0 through 127) into a 16-bit or 32-bit general-purpose register (r0 through r15).",
        provenance="probes.basic (mov_imm_1, mov_imm_42, mov_imm_127, mov_imm_8_regs)",
        decode_operands=_decode_mov_imm8_operands,
    ),
    OpcodeSpec(
        name="mov",
        mask=b"\x07\x00\x06",
        value=b"\x03\x00\x00",
        length=4,
        kind="alu",
        summary="Zeroes a 16-bit or 32-bit general-purpose register or per-thread spill slot (s0 through s63), or copies from a general-purpose (r0 through r127) or uniform register into a GPR, spill slot, or uniform register, optionally waiting on a scoreboard slot.",
        provenance="probes.basic (mov_imm_0, ld_f32_const0, mov_uniform_scalars) + probes.control_flow + probes.mma + probes.high_regs (mov_zero_lo vs mov_zero_hi: bit 23 = r32+ dst; mov_gpr_hi: 1b0401c2 copies r2 to spill slot s1 while waiting on slot 6; mov_imm32_b18_lo: bit 24 = dst.half for 16-bit dst, bit 15 = last-use hint on GPR src; mov_imm32_b19_store: bit 28 adds +64 to GPR src across r64..r67) + probes.mpp_large (mm128x64_sg4_f16: cb260912 spills r83 to s12; mm128x64_sg4_f32: 73080922 spills r4l to s7l, b33a4110/b33b4111 copy r93l/r93h to r27l/r27h) + probes.atomics (bit 25 redirects dst to spill slot s0..s63 on both zero and copy forms: 4b000002/5b000002 zero s4/s5 before atomics in atomic_ret_hp92, and 0b000002 zeroes s0 in atomic_self_idx while r0 stays live) + probes.metadata (preamble_mov4_u: bit 26 redirects copy dst to uniform register uN in constant-program preambles); bits 29-31 name the scoreboard slot (1-6) to wait on before the write (probes.atomics mov_slot_chain_a2: 0b000022 waits on slot 1, atomic_val_exception: 0b0000c2 waits on slot 6)",
        decode_operands=_decode_mov_short_operands,
    ),
    OpcodeSpec(
        name="bitop4_and",
        mask=b"\x07\x00\x07",
        value=b"\x03\x00\x02",
        length=4,
        kind="alu",
        summary="Computes a compact 4-byte bitwise AND on two 16-bit (low-half) or 32-bit general-purpose registers.",
        provenance="probes.int_alu (bitop4_u32_ops: byte 2 & 7 == 2 selects AND across live and dead sources, including byte 2 = 0x1a) + probes.atomics (dev_atomic_u32)",
        decode_operands=_decode_bitop4_operands,
    ),
    OpcodeSpec(
        name="bitop4_xor",
        mask=b"\x07\x00\x07",
        value=b"\x03\x00\x03",
        length=4,
        kind="alu",
        summary="Computes a compact 4-byte bitwise XOR on two 16-bit (low-half) or 32-bit general-purpose registers.",
        provenance="probes.int_alu (bitop4_u32_ops: byte 2 & 7 == 3 selects XOR across live and dead sources) + probes.atomics (atomic_bank_arr256, atomic_bank_arr1024, atomic_bank_arr2048, atomic_bank_arr4096: byte 2 = 0x03 and 0x1b)",
        decode_operands=_decode_bitop4_operands,
    ),
    OpcodeSpec(
        name="bitop4_or",
        mask=b"\x07\x00\x07",
        value=b"\x03\x00\x04",
        length=4,
        kind="alu",
        summary="Computes a compact 4-byte bitwise OR on two 16-bit (low-half) or 32-bit general-purpose registers.",
        provenance="probes.int_alu (int_reg_diff, bitop4_u32_ops, bitop4_u16_ops: byte 2 & 7 == 4 selects OR across live and dead sources, including 0x04, 0x34, and 0x3c) + probes.atomics (dev_atomic_u32) + probes.mpp_large (k0_64x32_sg4_f16)",
        decode_operands=_decode_bitop4_operands,
    ),
    OpcodeSpec(
        name="device_atomic",
        mask=b"\xff\x03",
        value=b"\x67\x01",
        length=14,
        kind="mem",
        summary="Executes an asynchronous atomic read-modify-write operation (e.g., add, exchange, compare-and-swap, or bitwise logic) in device memory, optionally returning the previous value in per-thread spill slot s(64 * bank + slot) via a scoreboard slot.",
        provenance="probes.atomics (dst = per-thread spill slot s(64 * bank + (byte3 & 0x3f)) when producer slot != 0, zeroed by the compiler first: atomic_ret_hp92/hp96/hp100 byte 3 = 0x04/0x05, 0x10, 0x65 read back from s4/s5, s16, s101; 10-bit spill bank = bits 30-39, matching the spill-load mov and bitop bit-37 bank across banks 0 through 64 in mov_local_on, atomic_bank_hp127, atomic_bank_hp254, atomic_bank_arr256, atomic_bank_arr1024, atomic_bank_arr2048, and atomic_bank_arr4096; base = bits 40-46, uniform u(2*N):u(2*N+1) when bit 104 is 0 (atomic_base_u1/u3) and GPR rN:r(N+1) when bit 104 is 1 (atomic_gpr_base_multi, where bit 77 is the GPR-base last-use hint); val = bits 47-53: atomic_val_lane_x/y/z/w use q.x..q.w = r0..r3, atomic_val_exception uses val=r0/r2 and idx=r1/r3, atomic_ret_hp92 the simd_reduce sum r94, atomic_self_idx val = idx = r5; cas reads desired, expected from val, val + 1: atomic_op_cas_u32 desired r0, expected r1; op = bits 97-100 across all addressing modes: atomic_op_* and atomic_off20000_sub/xchg differ only there, add 0, and 1, cas 2, fadd 3, smax 4, smin 5, or 6, sub 0xb, umax 0xc, umin 0xd, xchg 0xe, xor 0xf; addressing uses idx_kind = bits 105-106 and scale_code = bits 101-103 (shift 0/2/3/4 for codes 1/3/4/0): idx_kind = 0 computes byte offset (imm16 << shift) + off16 from bits 54-69 and bits 80-95 (verified across atomic_imm_off_1..131072 including 16383..16386 and 20000..20002), idx_kind = 1 selects a GPR index in bits 54-61 (32-bit when bit 63 is 1, 16-bit half-reg with bit 54 = idx.half when bit 63 is 0, bit 79 = signed, bit 64 = idx last-use hint, plus optional off16 in bits 80-95; verified by atomic_idx_reg, atomic_idx_u16/i16/i32, atomic_b64_dead vs atomic_b64_live, and atomic_gpr_base_multi), and idx_kind = 2 selects a uniform register index (atomic_u_idx and atomic_off_65537); producer slot = bits 73-75: 0 discards the result without writing dst (atomic_noret has no zeroing or read-back, and atomic_noret_hp96 keeps r64 live across a slot-0 atomic), slots 1-6 match the wait masks in atomic_wait_hp*) + probes.scoreboard (atomic_ld_use); unverified: bit 78 (compiler hint that varies without changing operands, address, or slot), bit 62 on register-index forms, unobserved scale_code values (2 and 5-7), and idx_kind = 3" + _EXT_SLOT_WAITS,
        decode_operands=_decode_device_atomic_operands,
    ),
    OpcodeSpec(
        name="threadgroup_atomic",
        mask=b"\xff\x03",
        value=b"\x67\x03",
        length=12,
        kind="mem",
        summary="Executes an asynchronous atomic operation in threadgroup memory; sub-operation selection within the 48-bit control field is unverified.",
        provenance="probes.atomics (tg_atomic_u32) + probes.scoreboard (wait_tg_atomic_slots)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_tg_atomic_operands,
    ),
    OpcodeSpec(
        name="device_load",
        mask=b"\xff\x02",
        value=b"\x67\x00",
        length=14,
        kind="mem",
        summary="Issues an asynchronous scalar or vector load (8-bit, 16-bit, or 32-bit elements, up to four components) from device memory into general-purpose registers, with optional register, uniform, or immediate indexing and constant byte offset.",
        provenance="probes.basic (ld_f32_*, ld_f16_*, ld_u16_*, ld_u32_*, ld_f32x2_*, ld_f32x4_*, mem_base_r_diff, mem_const_off) + probes.int_alu (u16_idx_load, u16_idx_load_store, u16_idx_dead, i16_idx_load_store, gpr_base_u16_idx, gpr_base_imm: base is 7 bits in bits 32-38 with bit 101 selecting GPR vs uniform base and bit 74 as the GPR-base last-use hint; bits 102-103 select immediate (0), GPR (1), or uniform (2, probes.mma coop_8 and mpp_matmul_*) index; bit 53 selects 32-bit vs 16-bit half-reg index; bits 77-87 encode an 11-bit constant byte offset verified across 0..768 bytes in mem_const_off, gpr_base_imm, and probes.mma sg_mma_diff_c; bits 70-72 plus one encode scoreboard producer slot 1-6, verified across all 6 slots against consumer waits in probes.basic mem_const_off, probes.metadata gpr_mid, and probes.high_regs mov_imm32_bank_*)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_device_load_operands,
    ),
    OpcodeSpec(
        name="threadgroup_load",
        mask=b"\xff\x02",
        value=b"\x67\x02",
        length=14,
        kind="mem",
        summary="Issues an asynchronous scalar or vector load (16-bit or 32-bit elements, up to four components) from threadgroup memory into general-purpose registers, with a 16-bit uniform or GPR base, optional immediate, GPR, or uniform index, and 15-bit constant byte offset.",
        provenance="probes.mma (tg_ld_f16, tg_ld_f32, tg_ld_f16x4, mem_tg_variants, sg_load_f16_tg, tg_store_const_off, tg_base_and_idx_modes: layout key 0x24 selects half2; bits 32-39 encode a 16-bit base offset with byte 12 bit 2 selecting GPR vs uniform base; byte 12 bits 3-4 select immediate (0), GPR (1), or uniform (2) index in bits 41-47; bits 77-91 encode a 15-bit constant byte offset verified through 16,384 bytes; bits 72-74 plus one encode scoreboard producer slot 1-6) + probes.metadata (tg_128b) + probes.basic (mem_const_off: layout key 0x64 selects float2)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_tg_load_operands,
    ),
    OpcodeSpec(
        name="device_store",
        mask=b"\xff\x02",
        value=b"\xe7\x00",
        length=14,
        kind="mem",
        summary="Stores scalar or vector data (8-bit, 16-bit, or 32-bit elements, up to four components) from general-purpose registers to device memory, with optional register, uniform, or immediate indexing and constant byte offset.",
        provenance="probes.basic (st_f32_*, st_f16_*, st_f32x4_*, mov_imm_*) + probes.int_alu (u16_idx_load_store, u16_idx_dead, i16_idx_load_store, gpr_base_u16_idx, gpr_base_imm: base is 7 bits in bits 32-38 with bit 99 selecting GPR vs uniform base; bits 100-101 select immediate (0), GPR (1), or uniform (2) index; bit 53 selects 32-bit vs 16-bit half-reg index; bits 75-85 encode an 11-bit constant byte offset verified in gpr_base_imm)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_device_store_operands,
    ),
    OpcodeSpec(
        name="threadgroup_store",
        mask=b"\xff\x02",
        value=b"\xe7\x02",
        length=14,
        kind="mem",
        summary="Stores scalar or vector data (16-bit or 32-bit elements, up to four components) from general-purpose registers to threadgroup memory, with a 16-bit uniform or GPR base, optional immediate, GPR, or uniform index, and 15-bit constant byte offset.",
        provenance="probes.mma (tg_st_f16, tg_st_f32, tg_st_f16x4, tg_ld_st_barrier, sg_store_f16_tg, tg_store_const_off, tg_base_and_idx_modes: layout key 0x24 selects half2; bits 32-39 encode a 16-bit base offset with byte 12 bit 0 selecting GPR vs uniform base; byte 12 bits 1-2 select immediate (0), GPR (1), or uniform (2) index in bits 41-47; bits 75-89 encode a 15-bit constant byte offset verified through 16,384 bytes)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_tg_store_operands,
    ),
    OpcodeSpec(
        name="local_load",
        mask=b"\xff",
        value=b"\x6f",
        length=12,
        kind="mem",
        summary="Issues an asynchronous load from dynamically indexed per-thread local (spill) memory into general-purpose registers.",
        provenance="probes.spills (high_pressure_loop: byte 8 encodes (slot << 2) | 1, matching local_store byte 8 slots 0..3) + probes.atomics (atomic_ret_hp100: byte 8 = 0x11 -> slot 4) + probes.high_regs (mov_imm32_bank_arr64..arr2048: byte 8 = 0x41 -> slot 0x10; mov_imm32_b19_u16: bits 54-56 plus one encode scoreboard producer slot 1-6, verified across all 6 slots against consumer waits)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_local_load_operands,
    ),
    OpcodeSpec(
        name="local_store",
        mask=b"\xff",
        value=b"\xef",
        length=10,
        kind="mem",
        summary="Stores general-purpose registers to per-thread local (spill) memory.",
        provenance="probes.spills (high_pressure_loop) + probes.high_regs (mov_imm32_b19_u16)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_local_store_operands,
    ),
    OpcodeSpec(
        name="f32_alu",
        mask=b"\x07",
        value=b"\x01",
        length=_float_alu_length,
        kind="alu",
        summary="Computes floating-point addition, multiplication, fused multiply-add, or precision conversion (32-bit, mixed 16-bit, or bfloat16, with float immediate, uniform, negate, abs, and saturate forms).",
        provenance="probes.basic (fadd_rr, fsub_rr, fmul_rr, ffma_rrr, fadd_imm_1, fadd_imm_2, f32_ops_diff, fimm_values, fimm_s1s2_modifiers, ffma_10b_12b_mods, f32_alu_half_hi, f32_alu_fimm_and_neg, fmul32_ext12_mods: 2-source fmul32 with ext == 2 is 12 bytes) + probes.convert (f32_to_f16, f16_to_f32, f32_to_bf16) + probes.fcmp (f32_min_max_clamp) + probes.math (f32_sfu_ops, f32_tan) + probes.conditions (early_ret_eq, u32_reg_lt, i32_reg_eq) + probes.metadata (gpr_high, gpr_mid, buf_with_const_u32, buf_with_const_struct, preamble_const_load_2, preamble_f32_mul_u, preamble_f32_add_u: byte-4/byte-6 bit 6 redirects dst to uN in constant-program preambles) + probes.mpp_large (coop_64x128_sg4_f16, mm128x64_sg4_bf16: bit 23 = +32 dst, bit 34 = dst.half, byte-5/byte-7 bits 0/2/4 = +64 s0/s1/dst, byte-4 bit 6 = +64 s2 on ffma, byte-4/byte-6 bits 3-4 = s0/s1 half-select or fimm8 mant[0], byte-6 bit 1 = s0 negate on 8/10/12-byte 2-op, byte-5/byte-7 bit 3 = s1 negate on GPR or uniform, byte-4 bits 3-4 = s2 abs/neg on GPR or uniform, byte-7/byte-9 bit 1 = .sat, byte-8/byte-10 bits 0-1 = s0/s1 abs, byte-6 bit 6 = f32_to_bf16); 6-byte non-ffma and 8-byte ffma forms pack wait slots 1-6 in high bits of the last byte, while 8-, 10-, and 12-byte 2-source forms use bits 45-47 and 61-63 and 10- and 12-byte ffma forms use bits 61-63 and 77-79",
        decode_operands=_decode_f32_alu_operands,
    ),
    OpcodeSpec(
        name="f16_alu",
        mask=b"\x07",
        value=b"\x00",
        length=_float_alu_length,
        kind="alu",
        summary="Computes 16-bit half-precision floating-point addition, multiplication, or fused multiply-add (with optional 8-bit floating-point immediate, uniform, negate, abs, or saturate modifiers).",
        provenance="probes.basic (f16_add_rr, f16_fma_rrr, f16_ops_diff, fimm_f16_values, ffma_f16_12b_mods, fmul16_ext10_mods: 12-byte ffma16 abs/neg/.sat and 10-byte fmul16 ext == 2) + probes.int_alu (gpr_base_u16_idx, u16_idx_load_store) + probes.math (f16_math_ops); register source bytes encode 7-bit half-register indices (bit 0 = l/h) with +64 GPR bits in byte-5/byte-7 bits 0/2/4 and byte-4 bit 6",
        decode_operands=_decode_f16_alu_operands,
    ),
    OpcodeSpec(
        name="iadd_isub",
        mask=b"\x7f\x01",
        value=b"\x1f\x01",
        length=10,
        kind="alu",
        summary="Computes 16-bit, 32-bit, or 64-bit integer addition or subtraction across general-purpose registers, uniform registers, or 8-bit immediates, with optional sign extension, left shift on the second source, and direct spill-slot output.",
        provenance="probes.int_alu (iadd_u32_rr, iadd_u32_imm, isub_u32_rr, iadd_shl, iadd_shl_variants, iadd_mixed_sext, iadd_u64_rr, iadd_u64_variants, iadd_high_regs, neg_i32, int_u16_diff, int_u_and_imm: bits 59-60 encode dst width 16/32/64; bits 41-48 and 50-57 encode full 8-bit s0 and s1; byte 9 bits 0 and 2 select GPR vs uniform/imm with byte 8 bits 1 and 2 selecting uniform vs imm8; byte 9 bits 1 and 3 select sign extension; byte 8 bit 0 clear enables left shift 1-4 via (byte 9 bit 4, byte 7 bit 6)) + probes.convert (i16_to_i32) + probes.high_regs (mov_gpr_hi, mov_imm32_bank_arr128..arr1024: byte 8 bit 4 clear redirects dst to banked spill slot s(64 * bank + slot))" + _EXT_SLOT_WAITS,
        decode_operands=_decode_iadd_operands,
    ),
    OpcodeSpec(
        name="imad_imul",
        mask=b"\x7f\x01",
        value=b"\x1f\x00",
        length=12,
        kind="alu",
        summary="Computes 16-bit, 32-bit, or 64-bit integer multiplication (imul) or multiply-add (imad) across general-purpose registers, uniform registers, or 8-bit immediates, with signed/unsigned widening and optional direct spill-slot output.",
        provenance="probes.int_alu (imul_u32, imad_u32, imad_u16, imad_ptr_offset, imad_u64, u32_mul_hi_add, imad_imm_and_mulhi, imad_signed_vs_unsigned, int_u_and_imm, u16_idx_load: bits 41-48, 50-57, and 59-66 encode full 8-bit s0, s1, and s2; byte 8 bits 4-7 encode dst/s2, s0, and s1 widths including 32x32->64, 32x32+32->64, and 32x16+64->64; byte 10 bits 1, 3, and 5 select GPR vs uniform/imm with byte 9 bits 1, 2, and 3 selecting uniform vs imm8; byte 10 bits 2, 4, and 6 select sign extension on s0, s1, and s2) + probes.mpp_large (mm128x64_sg4_f16: byte 9 bit 5 clear redirects dst to banked spill slot s(64 * bank + slot))" + _EXT_SLOT_WAITS,
        decode_operands=_decode_imad_operands,
    ),
    OpcodeSpec(
        name="asr",
        mask=b"\xff\x07",
        value=b"\xa7\x01",
        length=10,
        kind="alu",
        summary="Computes a 32-bit arithmetic right shift (sign-extending) by a general-purpose register or 8-bit immediate.",
        provenance="probes.int_alu (asr_i32, int_reg_diff) + probes.mma (coop_8, mpp_matmul_f16_f32, mpp_matmul_8_32_direct) + probes.mpp_large (k0_64x32_sg4_f16)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_asr_operands,
    ),
    OpcodeSpec(
        name="shift_extr",
        mask=b"\x7f\x04",
        value=b"\x27\x00",
        length=12,
        kind="alu",
        summary="Computes 16-bit or 32-bit logical left shift (shl), logical right shift (shr), bitfield extraction (bfe), or two-word funnel shift (extr) across general-purpose registers, uniform registers, or an 8-bit immediate.",
        provenance="probes.int_alu (shl_u32, shr_u32, shr_u32_imm, bfe_u32, int_reg_diff, int_u16_diff) + probes.basic (mem_base_r_diff: byte 10 bit 0 selects GPR vs uniform s0) + probes.mma (sg_mma_diff_c, mma_f16_acc_diff_c: byte 10 bit 3 selects two-word extr reading s2 from bits 59-66) + probes.mpp_large (k0_64x32_sg4_f16: 2701..f0150900 extr form)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_shift_extr_operands,
    ),
    OpcodeSpec(
        name="conv",
        mask=b"\x7f\x07",
        value=b"\x27\x07",
        length=_decode_conv_27_length,
        kind="alu",
        summary="Converts between 16-bit or 32-bit floating-point values and 16-bit or 32-bit signed or unsigned integers, including cross-width conversions.",
        provenance="probes.convert (f32_to_i32, f32_to_u32, i32_to_f32, u32_to_f32, f16_to_i16, f16_to_u16, i16_to_f16, u16_to_f16) + probes.conditions (i16_reg_lt, u16_reg_lt: byte 6 bit 2 = dst width, bit 3 = i2f src width, bit 4 = f2i src width, byte 7 bit 6 = signed) + probes.mma (coop_8, mpp_matmul_f16_f32)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_conv_27_operands,
    ),
    OpcodeSpec(
        name="bitop_unary",
        mask=b"\x7f\x04",
        value=b"\x27\x04",
        length=8,
        kind="alu",
        summary="Computes a unary bitwise operation (popcount, bitrev, or fls) on a 16-bit or 32-bit general-purpose register.",
        provenance="probes.int_alu (clz_u32, popcount_u32, int_reg_diff) + probes.atomics (atomic_bank_hp127: 0x0078 bitrev + 0x008a fls) + probes.simd_shuffle (simd_shuffles: (bit 7, bit 8) selects popcount/bitrev/fls; byte 6 bit 2 = dst width, bit 3 = src width)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_bitop_unary_operands,
    ),
    OpcodeSpec(
        name="simd_shuffle",
        mask=b"\x7f",
        value=b"\x47",
        length=10,
        kind="alu",
        summary="Exchanges 32-bit register values across lanes within a simdgroup using a register or immediate lane operand, writing a GPR or spill slot; the shuffle mode in the 23-bit control field is unverified.",
        provenance="probes.simd_shuffle (simd_shuffles, simd_int_and_quad, simd_shuf_diff: bits 49-56 carry the lane index, which is a 16-bit GPR half-reg when byte 8 bit 4 is set and an immediate when clear) + probes.atomics (atomic_wait_hp90_a4: byte 7 bit 5 clear redirects dst to spill slot sN)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_simd_shuffle_operands,
    ),
    OpcodeSpec(
        name="simd_reduce",
        mask=b"\x7f",
        value=b"\x3f",
        length=8,
        kind="alu",
        summary="Combines 32-bit register values across lanes within a simdgroup into a GPR or spill slot; the reduction operator in the 4-bit sub-operation and 16-bit control fields is unverified.",
        provenance="probes.simd_shuffle (simd_reductions, simd_int_and_quad, simd_red_diff) + probes.atomics (atomic_ret_hp92, atomic_wait_hp*: (byte 6 & 0x14) == 0x04 redirects dst to spill slot sN; byte 1 low nibble is the 4-bit sub-op while bits 12-17 wait on slots 1-6) + probes.scoreboard (wait_simd_reduce_slots)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_simd_reduce_operands,
    ),
    OpcodeSpec(
        name="sfu",
        mask=b"\x7f",
        value=b"\x2f",
        length=_sfu_length,
        kind="alu",
        summary="Evaluates a 16-bit or 32-bit special function unit operation: 10-byte reciprocal (rcp), reciprocal square root (rsqrt), base-2 exponential (exp2), base-2 logarithm (log2), sine pre-transform (sin_pt), or floating-point rounding (rint, floor, ceil, and trunc), and the 12-byte three-source power fixup (pow_fixup).",
        provenance="probes.math (f32_sfu_ops, f32_round_ops, f16_math_ops, sfu_f16_hi, f32_pow, f32_powr, f16_pow: byte 1 & 0xf selects sub-op 0-3 as 10 bytes and sub-op 4 as 12-byte 3-source pow_fixup with byte 10 bit 5 selecting 16-bit dst/s0/s2; unobserved sub-ops 5-15 are rejected; byte 8 bit 5 with byte 0 bit 7 selects rcp with byte 8 bit 4 = f16; on non-rcp 10-byte ops byte 7 bit 5 selects 16-bit dst and byte 6 bit 4 selects 32-bit src; bytes 8-11 of pow_fixup contain unverified control bits) + probes.mma (coop_8, mpp_matmul_f16_f32) + probes.scoreboard (ld_to_sfu, wait_sfu_slots)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_sfu_operands,
    ),
    OpcodeSpec(
        name="bitop",
        mask=b"\x07\x00\x06",
        value=b"\x03\x00\x06",
        length=10,
        kind="alu",
        summary="Evaluates a 10-byte bitwise 4-bit lookup-table operation (including AND, OR, XOR, NOT, copy, and constant zero) on 16-bit or 32-bit operands targeting a GPR (r0 through r95) or per-thread spill slot, with scoreboard-slot wait bits.",
        provenance="probes.int_alu (and_u32, or_u32, xor_u32, not_u32, bitop_imm_vals, int_u16_diff) + probes.mma (tg_ld_st_barrier, sg_mma_f16_f32_acc) + probes.simd_shuffle (simd_shuffles, simd_shuf_diff) + probes.metadata (tg_4096b: 16-bit dst.half in bit 34, s0.half in bit 35, s1.half in bit 36; byte 5 bit 1 + byte 3 bit 7 select 8-bit immediates with imm[0] in bit 36, imm[1..6] in bits 25-30, imm[7] in bit 20, including even immediates) + probes.high_regs (mov_zero_hi, mov_gpr_hi, mov_imm32_b19_r73_r78, mov_imm32_b19_r80_r95, mov_imm32_b19_u16, mov_imm32_b19_store, mov_imm32_bank_arr64..arr2048: bit 40 adds +64 to s0, bit 42 adds +64 to GPR s1, bit 44 adds +64 to GPR dst when bit 37 is clear, and bit 37 redirects dst to spill slot s(64 * bank + slot) across all LUTs with a 7-bit bank in bits 44, 50-53, and 67-68) + probes.mpp_large (mm128x64_sg4_f16: lut0xc unary copies omit unused s1 reads) + probes.atomics (banks 0 through 64); bits 45-47 wait on scoreboard slots 1-3 and bits 61-63 on slots 4-6",
        decode_operands=_decode_bitop_operands,
    ),
    OpcodeSpec(
        name="icmp",
        mask=b"\x0f",
        value=b"\x0a",
        length=_icmp_length,
        kind="alu",
        summary="Compares two 16-bit or 32-bit integer or floating-point operands (including E3M4 floating-point immediates) and updates predicate p0 through p7 for subsequent execution-mask instructions, with an optional scoreboard-slot wait.",
        provenance="probes.control_flow (early_return, loop_dynamic_short, loop_dynamic_long, loop_two_sequential, loop_nested) + probes.mpp_large (mm128x64_sg4_f32: byte 2 0x2a/0x2b) + probes.conditions (u32_*, i32_*, u16_*, i16_*, f32_*, f16_reg_cmp, u32_imm_hi8, icmp_half_regs, nested_if_return_psel, multi_pred_if_while, icmp_u16_hi_while: bits 5-7 select predicate p0-p7, bit 4 inverts, cmp_byte bit 3 selects 16-bit s0.half, 13 empirically observed compare ops including (mode=1, op=4) ieq/ine, imm8 with bit 20 = imm[7], s1 file bit) + probes.fcmp (while_fcmp, while_fcmp_fimm_vals: E3M4 float immediates for f32 and f16); byte-5 bits 45-47 (6-byte form) and byte-7 bits 61-63 (10-byte form) name one scoreboard slot (1-6) to wait on before the compare (probes.basic sr_icmp_6b, probes.atomics tg_atomic_u32, atomic_ret_hp92, atomic_wait_hp*, mov_slot_icmp)",
        decode_operands=_decode_icmp_operands,
    ),
    OpcodeSpec(
        name="icmpsel",
        mask=b"\x07",
        value=b"\x02",
        length=_icmpsel_length,
        kind="alu",
        summary="Computes an integer or floating-point minimum or maximum in the 6-byte form, or performs an integer or floating-point compare-and-select, predicate update, or predicate materialization (psel) across up to four operands in the 8-byte, 10-byte, and 14-byte forms, with an optional scoreboard-slot wait.",
        provenance="probes.int_alu (min_u32, max_u32, select_u32, int_u_and_imm, i32_to_u16_clamp, gpr_base_imm, gpr_base_u16_idx) + probes.fcmp (f32_cmp_ops, f32_min_max_clamp, f16_min_max_select, f32_select, cmpsel_variants, icmpsel_val_mods: cmp_byte bits 0-2 select fmax/fmin/umax/umin/smax/smin in 6-byte forms and float/int compare predicates in 8/10/14-byte forms; byte 2 bit 1 selects 32-bit vs 16-bit dst with byte 0 bit 3 = dst.half, byte 2 bits 6-7 = r16+/r32+, file_byte bits 0/2/4 = +64 on s0/s1/dst, cmp_byte bit 3 = s0.half, bit 4 = s1.half or imm[0], bit 5 = spill dst sN, bit 7 = s0 uniform; byte 2 bit 2 clear selects float s2/s3 with fimm8 and flag_byte bits 3-4 = abs/neg on GPR or uniform) + probes.conditions (u32_two_preds, multi_pred_if_while: byte 0 & 0xf == 0xa with byte 2 & 7 == 3 updates predicate p(b0_hi >> 1) without writing a GPR; nested_if_return_psel: byte 0 & 0xf == 0xa with byte 2 & 7 == 7 and b3=cmp=0 materializes predicate p((b1 >> 1) & 7) into 16-bit dst with bit 12 = dst.half) + probes.mpp_large (mm128x64_sg4_f16, mm128x64_sg4_f32, k0_64x32_sg4_f16) + probes.basic (sr_quad_is_first, sr_simd_is_first, sr_all6_slots); byte-5 bits 45-47 (6-byte form) and byte-7 bits 61-63 (8- and 10-byte forms) name one scoreboard slot (1-6) to wait on before reading operands",
        decode_operands=_decode_icmpsel_operands,
    ),
    OpcodeSpec(
        name="jmp_exec_any",
        mask=b"\xff\xff\xcf\x00\x00\x00\x00\x00\x00\xff",
        value=b"\x0f\x00\x44\x00\x00\x00\x00\x00\x00\x00",
        length=10,
        kind="branch",
        summary="Branches by a signed 48-bit relative byte offset if any lane in the execution mask is active (per-thread mask semantics unverified).",
        provenance="probes.control_flow (loop_dynamic_short vs loop_dynamic_long, loop_two_sequential, loop_nested)",
        decode_operands=_decode_jmp_exec_operands,
        decode_branch_target=_decode_jmp_exec_target,
    ),
    OpcodeSpec(
        name="jmp_exec_none",
        mask=b"\xff\xff\xcf\x00\x00\x00\x00\x00\x00\xff",
        value=b"\x0f\x01\x44\x00\x00\x00\x00\x00\x00\x00",
        length=10,
        kind="branch",
        summary="Branches by a signed 48-bit relative byte offset if no lane in the execution mask is active (per-thread mask semantics unverified).",
        provenance="probes.control_flow (loop_dynamic_short vs loop_dynamic_long, loop_two_sequential, loop_nested) + probes.mma",
        decode_operands=_decode_jmp_exec_operands,
        decode_branch_target=_decode_jmp_exec_target,
    ),
    OpcodeSpec(
        name="exec_ctrl",
        mask=b"\xff\xff\xcf\x00\x00\x00\x00\x00\x00\xff",
        value=b"\x0f\x00\x04\x00\x00\x00\x00\x00\x00\x00",
        length=10,
        kind="sync",
        summary="Encodes a 10-byte control instruction sharing the jmp_exec_any layout with byte-2 bit 6 clear; execution semantics are unverified.",
        provenance="probes.mpp_large (k0_64x32_sg4_f16: jmp_exec_any layout with byte-2 bit 6 clear and zero offset, followed by aligned pop_exec; semantics unverified, so no branch target)",
        decode_operands=_decode_exec_ctrl_operands,
    ),
    OpcodeSpec(
        name="if_icmp",
        mask=b"\x7f\x0f\xcc",
        value=b"\x0f\x05\x44",
        length=4,
        kind="sync",
        summary="Updates the structured control-flow execution mask for conditional branches (if/if.not on predicate p0 through p7) and loop entry (loop_push); per-thread mask stack semantics are unverified.",
        provenance="probes.control_flow (early_return, loop_*) + probes.mma (mpp_matmul_f16_f32:0x1048) + probes.scoreboard (loop_load_compute) + probes.mpp_large (mm128x64_sg4_f32: bit 16 set) + probes.conditions (nested_if_return_psel, multi_pred_if_while: byte 3 = 0x1a for loop_push, or (pred << 2) | (0x20 if inv else 0) | 0x01 for if/if.not p0..p7)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_exec_icmp_operands,
    ),
    OpcodeSpec(
        name="else_icmp",
        mask=b"\xff\xff",
        value=b"\x0f\x04",
        length=4,
        kind="sync",
        summary="Flips the active lanes of the structured control-flow execution mask for an else branch; per-thread mask stack semantics are unverified.",
        provenance="probes.mma (coop_8, mpp_matmul_8_32_direct) + probes.high_regs (mov_imm32_b18_lo, mov_imm32_b18_hi, mov_imm32_b18_flag)",
        decode_operands=_decode_exec_icmp_operands,
    ),
    OpcodeSpec(
        name="while_icmp",
        mask=b"\xff\x0f\xcc",
        value=b"\x8f\x04\x44",
        length=4,
        kind="sync",
        summary="Updates the structured control-flow execution mask for loop continuation (while/while.not on predicate p0 through p7); per-thread mask stack semantics are unverified.",
        provenance="probes.control_flow (loop_dynamic_short/long, loop_two_sequential, loop_nested) + probes.scoreboard (loop_load_compute) + probes.mpp_large (mm128x64_sg4_f32: bit 16 set) + probes.conditions (multi_pred_if_while: byte 3 = (pred << 2) | (0x20 if inv else 0) | 0x02 for while/while.not p0..p7)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_exec_icmp_operands,
    ),
    OpcodeSpec(
        name="pop_exec",
        mask=b"\xff\xff",
        value=b"\x0f\x06",
        length=6,
        kind="sync",
        summary="Pops the specified number of nesting levels (n) from the structured control-flow execution-mask stack; per-thread mask stack semantics are unverified.",
        provenance="probes.control_flow (early_return, loop_dynamic_short/long, loop_two_sequential, loop_nested)",
        decode_operands=_decode_pop_exec_operands,
    ),
    OpcodeSpec(
        name="threadgroup_barrier",
        mask=b"\xff\xff\xff",
        value=b"\x07\x04\x54",
        length=6,
        kind="sync",
        summary="Synchronizes execution across all threads in a threadgroup and applies optional device and threadgroup memory fences.",
        provenance="probes.control_flow (barrier_tg, barrier_dev, barrier_none)",
        decode_operands=_decode_barrier_operands,
    ),
    OpcodeSpec(
        name="mma",
        mask=b"\xff",
        value=b"\xcf",
        length=12,
        kind="mma",
        summary="Issues an asynchronous simdgroup matrix multiply-accumulate (acc.f16, acc.f32) or multiply (mul.f32) across register tiles, writing either a GPR pair or a spill-slot pair.",
        provenance="probes.mma (sg_mma_f16_f32_acc, sg_mma_f16_f16_acc, sg_mma_f32_f32_acc, sg_mma_mul_no_acc, sg_mma_2tiles_diff_d, sg_mma_diff_ab, sg_mma_diff_c, mma_footprint, mma_f16_acc_diff_c) + probes.mpp_large (coop_64x128_sg4_f16, mm128x64_sg4_f16, mm128x64_sg4_bf16, mm128x64_sg4_f32, mm64x128_sg4_f32: src_a bit 40 adds +64 GPRs, acc.f32 src_c byte 7 swaps all four adjacent bit pairs across r0..r127, and byte 9 bit 6 clear redirects dst to spill-slot pair sN..s(N+1))" + _EXT_SLOT_WAITS,
        decode_operands=_decode_mma_operands,
    ),
    OpcodeSpec(
        name="alu_17",
        mask=b"\xff\x01",
        value=b"\x17\x00",
        length=12,
        kind="alu",
        summary="Encodes a 12-byte ALU instruction with prefix 0x17 observed in matrix and cooperative-load kernels; operation semantics are unverified.",
        provenance="probes.mma (coop_8, mpp_matmul_f16_f32, mpp_matmul_8_32_direct) + probes.mpp_large (mm128x64_sg4_bf16: 8-bit dst and src0 half-reg indices)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_alu17_operands,
    ),
    OpcodeSpec(
        name="alu_17_ext",
        mask=b"\xff\x07",
        value=b"\x17\x07",
        length=10,
        kind="alu",
        summary="Encodes a 10-byte ALU instruction with prefix 0x1707 writing a 32-bit GPR (observed producing simdgroup ballot masks); operation semantics are unverified.",
        provenance="probes.simd_shuffle (simd_shuffles) + probes.atomics (dev_atomic_u32, atomic_bank_hp127: 32-bit dst consumed by bitrev and fls)" + _EXT_SLOT_WAITS,
        decode_operands=_decode_alu17_operands,
    ),
)

G15S_ISA = IsaProfile(
    arch="applegpu_g15s",
    opcodes=G15S_OPCODES,
    alignment=2,
)
