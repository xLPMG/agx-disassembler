"""Base types and bitfield helpers for per-generation Apple GPU ISA tables."""

from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union


OpcodeKind = Literal["alu", "mem", "mma", "branch", "sync", "stop", "other"]
RegFile = Literal["r", "u", "s", "sr"]
HalfPart = Literal["l", "h"]
AsyncDomain = Literal["", "device", "threadgroup", "local", "atomic", "mma", "move"]
BarrierScope = Literal["", "threadgroup", "simdgroup"]


def _format_half_slot(file: str, slot: int) -> str:
    reg = slot >> 1
    suffix = "h" if (slot & 1) != 0 else "l"
    return f"{file}{reg}{suffix}"


@dataclass(frozen=True)
class Register:
    """Structured GPU register or contiguous register range operand.

    Attributes:
        file: Register file (``"r"`` GPR, ``"u"`` uniform, ``"s"`` per-thread spill/local
            slot, ``"sr"`` special register).
        index: Register index (32-bit GPR/uniform/spill word index, or special register ID).
        width: Element bit-width (multiple of 16, e.g. 16, 32, 64).
        half: Optional 16-bit lane half (``"l"`` or ``"h"``) when ``width == 16``.
        count: Number of consecutive elements of ``width`` bits (e.g. vector loads or MMA tiles).
        name: Optional symbolic name for special registers (e.g. ``"tid.x"``).
    """

    file: RegFile
    index: int
    width: int = 32
    half: Optional[HalfPart] = None
    count: int = 1
    name: str = ""

    def __post_init__(self) -> None:
        if self.file not in ("r", "u", "s", "sr"):
            raise ValueError(f"Invalid register file {self.file!r}")
        if self.index < 0:
            raise ValueError(f"Register index must be >= 0, got {self.index}")
        if self.width <= 0 or self.width % 16 != 0:
            raise ValueError(f"Register width must be a positive multiple of 16, got {self.width}")
        if self.count < 1:
            raise ValueError(f"Register count must be >= 1, got {self.count}")
        if self.half is not None:
            if self.half not in ("l", "h"):
                raise ValueError(f"Invalid register half {self.half!r}")
            if self.file not in ("r", "u", "s"):
                raise ValueError(f"Special register cannot specify half={self.half!r}")
            if self.width != 16:
                raise ValueError(
                    f"Register half={self.half!r} requires width=16, got width={self.width}"
                )

    def half_slots(self) -> Tuple[int, ...]:
        """Return the 16-bit half-register slot indices covered by this operand."""
        if self.file == "sr":
            return ()
        start = self.index * 2 + (1 if self.half == "h" else 0)
        num_slots = (self.width // 16) * self.count
        return tuple(range(start, start + num_slots))

    def format(self) -> str:
        """Format this register in human-readable assembly syntax."""
        if self.file == "sr":
            return self.name if self.name else f"sr{self.index:#x}"
        if self.half is not None:
            start_slot = self.index * 2 + (1 if self.half == "h" else 0)
            if self.count == 1:
                return f"{self.file}{self.index}{self.half}"
            end_slot = start_slot + self.count - 1
            return (
                f"{_format_half_slot(self.file, start_slot)}.."
                f"{_format_half_slot(self.file, end_slot)}"
            )
        if self.width == 64 and self.count == 1:
            return f"{self.file}{self.index}:{self.file}{self.index + 1}"
        if self.width >= 32:
            span = (self.width // 32) * self.count
            if span == 1:
                return f"{self.file}{self.index}"
            return f"{self.file}{self.index}..{self.file}{self.index + span - 1}"
        start_slot = self.index * 2
        if self.count == 1:
            return _format_half_slot(self.file, start_slot)
        end_slot = start_slot + self.count - 1
        return (
            f"{_format_half_slot(self.file, start_slot)}.."
            f"{_format_half_slot(self.file, end_slot)}"
        )

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        result: Dict[str, object] = {
            "file": self.file,
            "index": self.index,
            "width": self.width,
            "count": self.count,
            "text": self.format(),
        }
        if self.half is not None:
            result["half"] = self.half
        if self.name:
            result["name"] = self.name
        return result


@dataclass(frozen=True)
class Immediate:
    """Structured immediate operand.

    Attributes:
        value: Integer or bit-pattern value of the immediate.
        width: Bit-width of the immediate encoding.
        is_float: True if the immediate represents a floating-point constant.
        float_value: Decoded floating-point value when ``is_float`` is True and verified.
    """

    value: int
    width: int = 32
    is_float: bool = False
    float_value: Optional[float] = None

    def __post_init__(self) -> None:
        if self.width <= 0:
            raise ValueError(f"Immediate width must be positive, got {self.width}")

    def format(self) -> str:
        """Format this immediate as a concise literal string."""
        if self.is_float and self.float_value is not None:
            fval = self.float_value
            if fval == int(fval) and abs(fval) < 1_000_000.0:
                return f"{fval:.1f}"
            return f"{fval:g}"
        if self.value < 0:
            return str(self.value)
        return f"{self.value:#x}"

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        result: Dict[str, object] = {
            "value": self.value,
            "width": self.width,
            "is_float": self.is_float,
            "text": self.format(),
        }
        if self.float_value is not None:
            result["float_value"] = self.float_value
        return result


Operand = Union[Register, Immediate]


@dataclass(frozen=True)
class SyncInfo:
    """Empirically verified scoreboard, wait, and barrier annotations on an instruction.

    Attributes:
        is_async_producer: True if the instruction issues an asynchronous operation.
        async_domain: Producer domain (``"device"``, ``"threadgroup"``, ``"local"``,
            ``"atomic"``, ``"mma"``, ``"move"``, or ``""``).
        wait_mask: Verified consumer wait bitfield value (0 if no explicit wait).
        wait_slots: Explicit scoreboard slot indices if slot-encoded.
        wait_count: Optional verified pending-wait count when wait bits are set.
        producer_slot: Optional scoreboard slot tag if isolated on the producer.
        release_slot: Optional scoreboard slot that the producer signals once it has read its
            source registers; later writers of those sources wait on it (write-after-read).
        is_barrier: True if the instruction acts as an execution/memory barrier.
        barrier_scope: Barrier scope (``"threadgroup"``, ``"simdgroup"``, or ``""``).
        barrier_mem_flags: Verified memory fence domains (e.g. ``("threadgroup",)``).
        raw_sync_bits: Raw sync/control bits observed on the instruction.
        unverified_bits: Subset of ``raw_sync_bits`` not yet isolated by differential probes.
    """

    is_async_producer: bool = False
    async_domain: AsyncDomain = ""
    wait_mask: int = 0
    wait_slots: Tuple[int, ...] = ()
    wait_count: Optional[int] = None
    producer_slot: Optional[int] = None
    release_slot: Optional[int] = None
    is_barrier: bool = False
    barrier_scope: BarrierScope = ""
    barrier_mem_flags: Tuple[str, ...] = ()
    raw_sync_bits: int = 0
    unverified_bits: int = 0

    def format(self) -> str:
        """Format sync metadata as a concise human-readable annotation."""
        parts: List[str] = []
        if self.is_async_producer:
            domain = self.async_domain if self.async_domain else "async"
            parts.append(f"produce={domain}")
        if self.wait_mask != 0:
            parts.append(f"wait={self.wait_mask:#x}")
        if self.is_barrier:
            scope = self.barrier_scope if self.barrier_scope else "barrier"
            if self.barrier_mem_flags:
                parts.append(f"barrier={scope}({','.join(self.barrier_mem_flags)})")
            else:
                parts.append(f"barrier={scope}(none)")
        return " ".join(parts)

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "is_async_producer": self.is_async_producer,
            "async_domain": self.async_domain,
            "wait_mask": self.wait_mask,
            "wait_slots": list(self.wait_slots),
            "wait_count": self.wait_count,
            "producer_slot": self.producer_slot,
            "release_slot": self.release_slot,
            "is_barrier": self.is_barrier,
            "barrier_scope": self.barrier_scope,
            "barrier_mem_flags": list(self.barrier_mem_flags),
            "raw_sync_bits": self.raw_sync_bits,
            "unverified_bits": self.unverified_bits,
        }


@dataclass(frozen=True)
class DecodedOperands:
    """Structured operand decode result returned by an :class:`OpcodeSpec`.

    Attributes:
        text: Human-readable formatted operand string.
        reads: Ordered tuple of registers read by the instruction.
        writes: Ordered tuple of registers written by the instruction.
        immediates: Ordered tuple of immediate values decoded from the instruction.
        op: Optional sub-operation mnemonic (e.g. ``"fadd32"``, ``"iadd"``).
        sync: Optional structured scoreboard/barrier metadata.
        fields: Labelled decoded fields ``(label, operand)`` in assembly order (e.g.
            ``("dst", r0)``, ``("a", r1)``, ``("b", 0x7)``, ``("ctrl", 0x...)``). Sources are
            labelled ``a``/``b``/``c``/``d`` by position; raw unverified control values are
            included as :class:`Immediate`. Used to document operand bitfields.
    """

    text: str
    reads: Tuple[Register, ...] = ()
    writes: Tuple[Register, ...] = ()
    immediates: Tuple[Immediate, ...] = ()
    op: str = ""
    sync: Optional[SyncInfo] = None
    fields: Tuple[Tuple[str, Operand], ...] = ()

    def __post_init__(self) -> None:
        seen = set()
        for label, _ in self.fields:
            if not label:
                raise ValueError("DecodedOperands field labels must be non-empty")
            if label in seen:
                raise ValueError(f"Duplicate DecodedOperands field label {label!r}")
            seen.add(label)


def reg_r(
    index: int,
    width: int = 32,
    half: Optional[HalfPart] = None,
    count: int = 1,
) -> Register:
    """Construct a general-purpose register (``rN``) operand."""
    return Register(file="r", index=index, width=width, half=half, count=count)


def reg_u(
    index: int,
    width: int = 32,
    half: Optional[HalfPart] = None,
    count: int = 1,
) -> Register:
    """Construct a uniform register (``uN``) operand."""
    return Register(file="u", index=index, width=width, half=half, count=count)


def reg_s(
    index: int,
    width: int = 32,
    half: Optional[HalfPart] = None,
    count: int = 1,
) -> Register:
    """Construct a per-thread spill/local slot (``sN``) operand."""
    return Register(file="s", index=index, width=width, half=half, count=count)


def reg_sr(index: int, name: str = "", width: int = 32) -> Register:
    """Construct a special register (``sr``) operand."""
    return Register(file="sr", index=index, width=width, name=name)


def reg_from_half(
    file: Literal["r", "u", "s"],
    hreg: int,
    width: int = 16,
    count: int = 1,
) -> Register:
    """Construct a :class:`Register` from a half-register index (``2*index + half``)."""
    if hreg < 0:
        raise ValueError(f"Half-register index must be >= 0, got {hreg}")
    if width <= 0 or width % 16 != 0:
        raise ValueError(f"Register width must be a positive multiple of 16, got {width}")
    if count < 1:
        raise ValueError(f"Register count must be >= 1, got {count}")
    if width == 16:
        half: HalfPart = "h" if (hreg & 1) != 0 else "l"
        return Register(file=file, index=hreg >> 1, width=16, half=half, count=count)
    if (hreg & 1) == 0:
        return Register(file=file, index=hreg >> 1, width=width, half=None, count=count)
    slot_count = (width // 16) * count
    return Register(file=file, index=hreg >> 1, width=16, half="h", count=slot_count)


def extract_bits(raw: bytes, bit_offset: int, bit_width: int, signed: bool = False) -> int:
    """Extract a little-endian bitfield from instruction bytes.

    Args:
        raw: Instruction byte buffer.
        bit_offset: Zero-based bit offset from the start of ``raw`` (LSB of byte 0 is bit 0).
        bit_width: Positive number of bits to extract.
        signed: If True, sign-extend from ``bit_width``.

    Returns:
        Extracted integer value.

    Raises:
        ValueError: If ``bit_offset < 0``, ``bit_width <= 0``, or the bitfield exceeds ``raw``.
    """
    if bit_offset < 0 or bit_width <= 0:
        raise ValueError(f"Invalid bitfield range (bit_offset={bit_offset}, bit_width={bit_width})")
    total_bits = len(raw) * 8
    if bit_offset + bit_width > total_bits:
        raise ValueError(
            f"Bitfield exceeds buffer (bit_offset={bit_offset}, bit_width={bit_width}, total_bits={total_bits})"
        )

    integer = int.from_bytes(raw, byteorder="little", signed=False)
    mask = (1 << bit_width) - 1
    value = (integer >> bit_offset) & mask
    if signed and (value & (1 << (bit_width - 1))) != 0:
        value -= 1 << bit_width
    return value


@dataclass(frozen=True)
class OpcodeSpec:
    """Empirically verified instruction encoding rule.

    Attributes:
        name: Human-readable instruction mnemonic.
        mask: Prefix byte mask checked against candidate bytes.
        value: Expected masked prefix byte values.
        length: Fixed byte length or callable ``(data, offset) -> Optional[int]``.
        kind: Coarse semantic category used by CFG and summary passes.
        provenance: Reproducible probe or check verifying this rule.
        decode_operands: Optional callable ``(data, offset) -> str | DecodedOperands`` formatting operands.
        decode_branch_target: Optional callable ``(data, offset) -> Optional[int]`` returning target offset.
        note: Optional static annotation copied to ``Instruction.note`` (e.g., ``"unconditional"``).
        summary: Optional one-sentence description rendered in the generated ISA reference.
    """

    name: str
    mask: bytes
    value: bytes
    length: Union[int, Callable[[bytes, int], Optional[int]]]
    kind: OpcodeKind
    provenance: str
    decode_operands: Optional[Callable[[bytes, int], Union[str, DecodedOperands]]] = None
    decode_branch_target: Optional[Callable[[bytes, int], Optional[int]]] = None
    note: str = ""
    summary: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("OpcodeSpec.name must be non-empty")
        if len(self.mask) == 0 or len(self.mask) != len(self.value):
            raise ValueError(
                f"OpcodeSpec {self.name!r} mask/value lengths must match and be >= 1 "
                f"(mask_len={len(self.mask)}, value_len={len(self.value)})"
            )
        for index in range(len(self.mask)):
            if (self.value[index] & (~self.mask[index] & 0xFF)) != 0:
                raise ValueError(
                    f"OpcodeSpec {self.name!r} has value bits outside mask at byte {index} "
                    f"(mask={self.mask[index]:#04x}, value={self.value[index]:#04x})"
                )
        if isinstance(self.length, int) and self.length <= 0:
            raise ValueError(f"OpcodeSpec {self.name!r} length must be positive, got {self.length}")
        if not self.provenance:
            raise ValueError(f"OpcodeSpec {self.name!r} must specify provenance")

    def matches_prefix(self, data: bytes, offset: int) -> bool:
        """Return True if ``data`` at ``offset`` matches this spec's mask and value."""
        if offset + len(self.mask) > len(data):
            return False
        for index in range(len(self.mask)):
            if (data[offset + index] & self.mask[index]) != self.value[index]:
                return False
        return True

    def resolve_length(self, data: bytes, offset: int) -> Optional[int]:
        """Resolve instruction length in bytes at ``offset``, or None if invalid."""
        if isinstance(self.length, int):
            return self.length
        return self.length(data, offset)


@dataclass(frozen=True)
class IsaProfile:
    """Ordered collection of opcode rules for one Apple GPU architecture.

    Attributes:
        arch: Architecture name matching ``metal-lipo`` (e.g. ``applegpu_g15s``).
        opcodes: Ordered tuple of :class:`OpcodeSpec` rules (first match wins).
        alignment: Required instruction alignment in bytes (default 2).
    """

    arch: str
    opcodes: Tuple[OpcodeSpec, ...]
    alignment: int = 2

    def __post_init__(self) -> None:
        if not self.arch:
            raise ValueError("IsaProfile.arch must be non-empty")
        if self.alignment <= 0:
            raise ValueError(f"IsaProfile.alignment must be positive, got {self.alignment}")

    def match(self, data: bytes, offset: int) -> Optional[Tuple[OpcodeSpec, int]]:
        """Find the first matching opcode spec and valid byte length at ``offset``.

        Args:
            data: Raw ``__text`` buffer.
            offset: Byte offset aligned to ``self.alignment``.

        Returns:
            ``(spec, length)`` if a rule matches with valid length within ``data``, else None.
        """
        for spec in self.opcodes:
            if not spec.matches_prefix(data, offset):
                continue
            inst_len = spec.resolve_length(data, offset)
            if inst_len is None or inst_len <= 0:
                continue
            if inst_len % self.alignment != 0:
                continue
            if offset + inst_len > len(data):
                continue
            return (spec, inst_len)
        return None


def derive_profile(
    base: IsaProfile,
    arch: str,
    provenance: str,
    overrides: Sequence[OpcodeSpec] = (),
    unverified_rules: Sequence[str] = (),
    unverified_provenance: str = "",
) -> IsaProfile:
    """Layer a related architecture's ISA profile on top of a verified base profile.

    Override rules are placed ahead of the inherited base rules so they win under
    first-match-wins ordering. Every inherited rule keeps its base provenance with
    ``"; <arch>: <provenance>"`` appended (or ``"; <arch>: <unverified_provenance>"``
    for rules listed in ``unverified_rules``, e.g., MPP-only rules not covered by
    offline non-MPP cross-compilation).

    Args:
        base: Verified profile whose rules are inherited (e.g., ``applegpu_g15s``).
        arch: Derived architecture name (e.g., ``applegpu_g16s``).
        provenance: Reproducible check verifying the inherited rules on ``arch``.
        overrides: Architecture-specific rules that take precedence over ``base`` rules.
        unverified_rules: Optional rule names inherited from ``base`` without
            verification on ``arch``.
        unverified_provenance: Provenance suffix applied to ``unverified_rules``.

    Returns:
        New :class:`IsaProfile` for ``arch`` with ``base.alignment``.

    Raises:
        ValueError: If ``arch`` equals ``base.arch``, ``provenance`` is empty, or
            ``unverified_rules`` is given without ``unverified_provenance``.
    """
    if arch == base.arch:
        raise ValueError(f"Derived profile arch must differ from base arch {base.arch!r}")
    if not provenance:
        raise ValueError(f"Derived profile {arch!r} must specify provenance")
    unverified_set = set(unverified_rules)
    if unverified_set and not unverified_provenance:
        raise ValueError(
            f"Derived profile {arch!r} specifies unverified_rules without unverified_provenance"
        )
    opcodes: List[OpcodeSpec] = list(overrides)
    for spec in base.opcodes:
        suffix = unverified_provenance if spec.name in unverified_set else provenance
        opcodes.append(replace(spec, provenance=f"{spec.provenance}; {arch}: {suffix}"))
    return IsaProfile(arch=arch, opcodes=tuple(opcodes), alignment=base.alignment)
