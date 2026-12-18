"""Byte-to-instruction decoder with unknown-span tracking and branch validation."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from agx_disasm.isa import DecodedOperands, Immediate, IsaProfile, Register, SyncInfo, get_isa
from agx_disasm.macho import KernelBinary


@dataclass(frozen=True)
class Instruction:
    """Single decoded instruction or coalesced unknown byte span.

    Attributes:
        offset: Byte offset relative to the start of ``__text``.
        raw: Raw instruction bytes.
        mnemonic: Instruction mnemonic (or ``"unknown"``).
        operands: Formatted operand string.
        kind: Coarse semantic category (``alu``, ``mem``, ``mma``, ``branch``, ``sync``, ``stop``, ``other``).
        branch_target: Optional resolved byte offset within ``__text`` for control-flow instructions.
        is_unknown: True if this span represents undecoded bytes.
        note: Optional annotation (e.g. ``"unconditional"`` or byte-length note).
        reads: Structured register operands read by this instruction.
        writes: Structured register operands written by this instruction.
        immediates: Structured immediate operands decoded for this instruction.
        subop: Optional sub-operation mnemonic (e.g. ``"fadd32"``, ``"iadd"``).
    """

    offset: int
    raw: bytes
    mnemonic: str
    operands: str
    kind: str
    branch_target: Optional[int] = None
    is_unknown: bool = False
    note: str = ""
    reads: Tuple[Register, ...] = ()
    writes: Tuple[Register, ...] = ()
    immediates: Tuple[Immediate, ...] = ()
    subop: str = ""
    sync: Optional[SyncInfo] = None


@dataclass(frozen=True)
class DecodeResult:
    """Result of decoding ``_agc.main`` inside a :class:`KernelBinary`.

    Attributes:
        arch: Architecture name used for decoding.
        main_offset: Start byte offset of ``_agc.main`` in ``__text``.
        instructions: Ordered tuple of decoded instructions and unknown spans.
        total_bytes: Total byte count scanned from ``main_offset`` to end of ``__text``.
        decoded_bytes: Bytes covered by matched ISA rules.
        unknown_bytes: Bytes covered by coalesced unknown spans.
        invalid_branch_targets: Pairs ``(inst_offset, target_offset)`` where ``target_offset``
            does not land on the start of a decoded (non-unknown) instruction.
    """

    arch: str
    main_offset: int
    instructions: Tuple[Instruction, ...]
    total_bytes: int
    decoded_bytes: int
    unknown_bytes: int
    invalid_branch_targets: Tuple[Tuple[int, int], ...]

    @property
    def decoded_instruction_count(self) -> int:
        """Number of decoded instructions (excluding coalesced unknown spans)."""
        count = 0
        for inst in self.instructions:
            if not inst.is_unknown:
                count += 1
        return count

    @property
    def unknown_span_count(self) -> int:
        """Number of coalesced unknown byte spans in ``instructions``."""
        count = 0
        for inst in self.instructions:
            if inst.is_unknown:
                count += 1
        return count

    @property
    def coverage_pct(self) -> float:
        """Percentage of scanned bytes covered by matched ISA rules."""
        if self.total_bytes == 0:
            return 100.0
        return (100.0 * self.decoded_bytes) / self.total_bytes


def decode(binary: KernelBinary, isa: Optional[IsaProfile] = None) -> DecodeResult:
    """Decode ``binary.text`` starting at ``binary.main_offset``.

    Unrecognized regions are stepped by ``isa.alignment`` and coalesced into
    single ``unknown`` :class:`Instruction` entries so scanning remains linear
    and never drops bytes.

    Args:
        binary: Extracted kernel binary.
        isa: Optional :class:`IsaProfile`; defaults to ``get_isa(binary.arch)``.

    Returns:
        :class:`DecodeResult` with instructions, coverage stats, and branch checks.

    Raises:
        ValueError: If ``binary.main_offset`` is invalid or not aligned to ``isa.alignment``.
    """
    profile = isa if isa is not None else get_isa(binary.arch)
    data = binary.text
    start = binary.main_offset
    if start < 0 or start > len(data):
        raise ValueError(
            f"main_offset out of range (main_offset={start}, text_len={len(data)})"
        )
    if start % profile.alignment != 0:
        raise ValueError(
            f"main_offset={start} is not aligned to {profile.alignment} bytes"
        )

    instructions: List[Instruction] = []
    unknown_start: Optional[int] = None
    unknown_buf = bytearray()
    decoded_bytes = 0
    unknown_bytes = 0

    def flush_unknown() -> None:
        nonlocal unknown_start, unknown_buf
        if unknown_start is not None and len(unknown_buf) > 0:
            raw = bytes(unknown_buf)
            instructions.append(
                Instruction(
                    offset=unknown_start,
                    raw=raw,
                    mnemonic="unknown",
                    operands="",
                    kind="other",
                    branch_target=None,
                    is_unknown=True,
                    note=f"{len(raw)} bytes",
                )
            )
            unknown_start = None
            unknown_buf = bytearray()

    pos = start
    while pos < len(data):
        matched = profile.match(data, pos)
        if matched is None:
            step = min(profile.alignment, len(data) - pos)
            if unknown_start is None:
                unknown_start = pos
            unknown_buf.extend(data[pos : pos + step])
            unknown_bytes += step
            pos += step
            continue

        flush_unknown()
        spec, inst_len = matched
        raw = data[pos : pos + inst_len]
        operands = ""
        reads: Tuple[Register, ...] = ()
        writes: Tuple[Register, ...] = ()
        immediates: Tuple[Immediate, ...] = ()
        subop = ""
        sync: Optional[SyncInfo] = None
        if spec.decode_operands is not None:
            decoded = spec.decode_operands(data, pos)
            if isinstance(decoded, DecodedOperands):
                operands = decoded.text
                reads = decoded.reads
                writes = decoded.writes
                immediates = decoded.immediates
                subop = decoded.op
                sync = decoded.sync
            else:
                operands = decoded
        branch_target: Optional[int] = None
        if spec.decode_branch_target is not None:
            branch_target = spec.decode_branch_target(data, pos)
        instructions.append(
            Instruction(
                offset=pos,
                raw=raw,
                mnemonic=spec.name,
                operands=operands,
                kind=spec.kind,
                branch_target=branch_target,
                is_unknown=False,
                note=spec.note,
                reads=reads,
                writes=writes,
                immediates=immediates,
                subop=subop,
                sync=sync,
            )
        )
        decoded_bytes += inst_len
        pos += inst_len

    flush_unknown()

    valid_starts = set()
    for inst in instructions:
        if not inst.is_unknown:
            valid_starts.add(inst.offset)

    invalid_targets: List[Tuple[int, int]] = []
    for inst in instructions:
        if inst.branch_target is not None and inst.branch_target not in valid_starts:
            invalid_targets.append((inst.offset, inst.branch_target))

    total_bytes = len(data) - start
    return DecodeResult(
        arch=profile.arch,
        main_offset=start,
        instructions=tuple(instructions),
        total_bytes=total_bytes,
        decoded_bytes=decoded_bytes,
        unknown_bytes=unknown_bytes,
        invalid_branch_targets=tuple(invalid_targets),
    )


def format_instruction(
    inst: Instruction,
    show_hex: bool = True,
    show_sync: bool = False,
    uniform_labels: Optional[Dict[int, str]] = None,
) -> str:
    """Format a single instruction line for human inspection."""
    parts = [f"{inst.offset:04x}"]
    if show_hex:
        if inst.is_unknown and len(inst.raw) > 16:
            preview = inst.raw[:8].hex() + "..." + inst.raw[-4:].hex()
            parts.append(f"{preview:<32s}")
        else:
            parts.append(f"{inst.raw.hex():<32s}")
    parts.append(f"{inst.mnemonic:<12s}")
    if inst.operands:
        parts.append(inst.operands)
    if inst.branch_target is not None:
        parts.append(f"-> 0x{inst.branch_target:04x}")
    note_parts: List[str] = []
    if inst.note:
        note_parts.append(inst.note)
    if uniform_labels:
        seen_labels = set()
        for reg in inst.reads:
            if reg.file != "u":
                continue
            if reg.index in uniform_labels:
                label = uniform_labels[reg.index]
                if label not in seen_labels:
                    seen_labels.add(label)
                    note_parts.append(label)
    if show_sync and inst.sync is not None:
        sync_text = inst.sync.format()
        if sync_text:
            note_parts.append(sync_text)
    if note_parts:
        parts.append(f"; {'; '.join(note_parts)}")
    return "  ".join(parts).rstrip()


def format_disassembly(
    result: DecodeResult,
    show_hex: bool = True,
    show_sync: bool = False,
    uniform_labels: Optional[Dict[int, str]] = None,
) -> str:
    """Format a complete :class:`DecodeResult` as an annotated listing."""
    header = (
        f"; arch={result.arch} main=0x{result.main_offset:04x} "
        f"insts={result.decoded_instruction_count} "
        f"bytes={result.total_bytes} decoded={result.decoded_bytes} "
        f"unknown={result.unknown_bytes} coverage={result.coverage_pct:.1f}%"
    )
    if result.unknown_span_count > 0:
        header = f"{header} unknown_spans={result.unknown_span_count}"
    lines = [header]
    if result.invalid_branch_targets:
        bad = ", ".join(f"0x{src:04x}->0x{dst:04x}" for src, dst in result.invalid_branch_targets)
        lines.append(f"; WARNING invalid branch targets: {bad}")
    for inst in result.instructions:
        lines.append(
            format_instruction(
                inst,
                show_hex=show_hex,
                show_sync=show_sync,
                uniform_labels=uniform_labels,
            )
        )
    return "\n".join(lines)
