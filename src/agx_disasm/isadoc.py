"""Generate a human-readable Markdown ISA reference from opcode rules and probe kernels.

Probe kernels are stored as ``_agc.main`` byte slices in a JSON corpus (collected once on a
Metal host) and re-decoded offline with the current :class:`IsaProfile`, so the generated
reference always reflects the decoder that ships in ``src/agx_disasm/isa/``. Operand field
layouts are inferred by flipping each bit of real encodings and comparing the labelled
:attr:`DecodedOperands.fields` of the re-decoded instruction.
"""

from dataclasses import dataclass
import json
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple, get_args

from agx_disasm.decoder import DecodeResult, Instruction, decode
from agx_disasm.isa import (
    DecodedOperands,
    Immediate,
    IsaProfile,
    OpcodeKind,
    OpcodeSpec,
    Operand,
    Register,
    SyncInfo,
    get_isa,
)
from agx_disasm.isa.g15s import SR_NAMES
from agx_disasm.macho import KernelBinary

CORPUS_FORMAT = 2
_SUPPORTED_CORPUS_FORMATS = (1, 2)
MAX_EXAMPLES = 12
MIN_EXAMPLES = 4
MAX_UNKNOWN_PREFIXES = 20
MAX_FIELD_SAMPLES = 48
MAX_FIELD_FORMS = 6
CONTEXT_PADDING = 16
FIXED_ROLE = "fixed"
IGNORED_ROLE = "—"
KIND_DESCRIPTIONS: Dict[str, str] = {
    "alu": (
        "arithmetic, logic, comparison, conversion, special-function, move, special-register read, "
        "and SIMD-lane instructions"
    ),
    "mem": "device, threadgroup, and local memory loads, stores, and atomics",
    "mma": "simdgroup matrix multiply-accumulate instructions",
    "branch": "execution-mask-conditional relative branches",
    "sync": "structured control flow, scoreboard waits, and threadgroup barriers",
    "stop": "the kernel termination instruction",
    "other": "instructions that fit none of the remaining kinds",
}


@dataclass(frozen=True)
class ProbeKernel:
    """Compiled probe kernel ``_agc.main`` bytes used as ISA reference evidence.

    Attributes:
        family: Probe family module (e.g. ``probes.basic``).
        name: Probe name inside the family's ``PROBES`` mapping.
        entry: Kernel entry point name.
        arch: GPU architecture slice the kernel was compiled for.
        sha256: SHA-256 of the source archive reported by ``extract_kernel``.
        main: Raw bytes from ``_agc.main`` to the end of ``__text``.
        gpr_count: Optional allocated 32-bit GPR count from ``__GPU_METADATA``.
        uniform_reg_count: Optional allocated 32-bit uniform register count.
        spill_bytes: Optional per-thread spill/stack allocation in bytes.
    """

    family: str
    name: str
    entry: str
    arch: str
    sha256: str
    main: bytes
    gpr_count: Optional[int] = None
    uniform_reg_count: Optional[int] = None
    spill_bytes: Optional[int] = None

    @property
    def label(self) -> str:
        """Return the ``family:name`` probe label."""
        return f"{self.family}:{self.name}"


@dataclass(frozen=True)
class ProbeHit:
    """Decoded probe instruction attributed to one opcode rule.

    Attributes:
        kernel: Probe kernel containing the instruction.
        inst: Decoded instruction.
    """

    kernel: ProbeKernel
    inst: Instruction


def dump_probe_corpus(kernels: Sequence[ProbeKernel]) -> str:
    """Serialize probe kernels to the JSON corpus format.

    Args:
        kernels: Probe kernels to serialize (written sorted by arch, family, name).

    Returns:
        Deterministic JSON text terminated by a newline.
    """
    ordered = sorted(kernels, key=lambda k: (k.arch, k.family, k.name))
    entries: List[Dict[str, object]] = []
    for kernel in ordered:
        entry: Dict[str, object] = {
            "arch": kernel.arch,
            "entry": kernel.entry,
            "family": kernel.family,
            "main_hex": kernel.main.hex(),
            "name": kernel.name,
            "sha256": kernel.sha256,
        }
        if kernel.gpr_count is not None:
            entry["gpr_count"] = kernel.gpr_count
        if kernel.uniform_reg_count is not None:
            entry["uniform_reg_count"] = kernel.uniform_reg_count
        if kernel.spill_bytes is not None:
            entry["spill_bytes"] = kernel.spill_bytes
        entries.append(entry)
    payload = {"format": CORPUS_FORMAT, "kernels": entries}
    return json.dumps(payload, indent=1, sort_keys=True) + "\n"


def load_probe_corpus(text: str) -> Tuple[ProbeKernel, ...]:
    """Parse the JSON probe corpus format (format 1 or 2).

    Args:
        text: JSON text produced by :func:`dump_probe_corpus`.

    Returns:
        Tuple of :class:`ProbeKernel` entries in file order.

    Raises:
        ValueError: If the JSON is malformed, has an unsupported format, or misses fields.
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid probe corpus JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Probe corpus must be a JSON object")
    if "format" not in payload or payload["format"] not in _SUPPORTED_CORPUS_FORMATS:
        found = payload["format"] if "format" in payload else None
        raise ValueError(
            f"Unsupported probe corpus format {found!r} (expected one of {_SUPPORTED_CORPUS_FORMATS})"
        )
    if "kernels" not in payload or not isinstance(payload["kernels"], list):
        raise ValueError("Probe corpus 'kernels' must be a list")
    entries = payload["kernels"]
    kernels: List[ProbeKernel] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Probe corpus kernel #{index} must be an object")
        fields: Dict[str, str] = {}
        for key in ("arch", "entry", "family", "main_hex", "name", "sha256"):
            if key not in entry or not isinstance(entry[key], str):
                raise ValueError(f"Probe corpus kernel #{index} missing string field {key!r}")
            fields[key] = entry[key]
        try:
            main = bytes.fromhex(fields["main_hex"])
        except ValueError as exc:
            raise ValueError(
                f"Probe corpus kernel #{index} ({fields['family']}:{fields['name']}) has invalid main_hex"
            ) from exc
        opt_ints: Dict[str, Optional[int]] = {}
        for int_key in ("gpr_count", "uniform_reg_count", "spill_bytes"):
            if int_key not in entry or entry[int_key] is None:
                opt_ints[int_key] = None
            elif isinstance(entry[int_key], int) and not isinstance(entry[int_key], bool) and entry[int_key] >= 0:
                opt_ints[int_key] = entry[int_key]
            else:
                raise ValueError(
                    f"Probe corpus kernel #{index} ({fields['family']}:{fields['name']}) has invalid {int_key!r}"
                )
        kernels.append(
            ProbeKernel(
                family=fields["family"],
                name=fields["name"],
                entry=fields["entry"],
                arch=fields["arch"],
                sha256=fields["sha256"],
                main=main,
                gpr_count=opt_ints["gpr_count"],
                uniform_reg_count=opt_ints["uniform_reg_count"],
                spill_bytes=opt_ints["spill_bytes"],
            )
        )
    return tuple(kernels)


def format_bit_pattern(mask: bytes, value: bytes) -> str:
    """Format a mask/value prefix as per-byte bit patterns (MSB first within each byte).

    Fixed bits print as ``0``/``1`` and don't-care bits as ``.``.

    Args:
        mask: Prefix byte mask.
        value: Expected masked prefix byte values.

    Returns:
        Two-line string: bit-range header and pattern line.

    Raises:
        ValueError: If ``mask`` and ``value`` lengths differ.
    """
    if len(mask) != len(value):
        raise ValueError(f"mask/value length mismatch (mask_len={len(mask)}, value_len={len(value)})")
    headers: List[str] = []
    patterns: List[str] = []
    for index in range(len(mask)):
        low = index * 8
        headers.append(f"{low + 7}..{low}".ljust(8))
        chars: List[str] = []
        for bit in range(7, -1, -1):
            if (mask[index] >> bit) & 1:
                chars.append(str((value[index] >> bit) & 1))
            else:
                chars.append(".")
        patterns.append("".join(chars))
    return "bits    " + "  ".join(headers).rstrip() + "\npattern " + "  ".join(patterns)


def join_series(items: Sequence[str]) -> str:
    """Join items as an English series with an Oxford comma (``a, b, and c``)."""
    if len(items) <= 2:
        return " and ".join(items)
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def split_provenance(provenance: str) -> List[str]:
    """Split a provenance string into top-level ``+``/``;`` separated evidence items.

    Separators inside parentheses are kept so per-probe notes stay attached to their family.

    Args:
        provenance: Raw :attr:`OpcodeSpec.provenance` text.

    Returns:
        Non-empty stripped evidence items in order.
    """
    items: List[str] = []
    depth = 0
    current: List[str] = []
    index = 0
    while index < len(provenance):
        char = provenance[index]
        if char == "(":
            depth += 1
        elif char == ")" and depth > 0:
            depth -= 1
        if depth == 0 and provenance.startswith(" + ", index):
            items.append("".join(current))
            current = []
            index += 3
            continue
        if depth == 0 and char == ";":
            items.append("".join(current))
            current = []
            index += 1
            continue
        current.append(char)
        index += 1
    items.append("".join(current))
    result: List[str] = []
    for item in items:
        stripped = item.strip()
        if stripped:
            result.append(stripped)
    return result


def _md(text: str) -> str:
    out: List[str] = []
    for char in text:
        if char in "\\*_|[]`":
            out.append("\\" + char)
        elif char == "<":
            out.append("&lt;")
        elif char == ">":
            out.append("&gt;")
        else:
            out.append(char)
    return "".join(out)


def _code(text: str, in_table: bool = False) -> str:
    escaped = text.replace("`", "'")
    if in_table:
        escaped = escaped.replace("|", "\\|")
    return "`" + escaped + "`"


def _plural(count: int, singular: str, plural: Optional[str] = None) -> str:
    if count == 1:
        return f"{count} {singular}"
    word = plural if plural is not None else f"{singular}s"
    return f"{count} {word}"


def _length_text(spec: OpcodeSpec) -> str:
    if isinstance(spec.length, int):
        return f"{spec.length} bytes"
    name = getattr(spec.length, "__name__", "callable")
    return f"variable ({_code(name)})"


def _anchor(rule_number: int) -> str:
    return f"rule-{rule_number}"


def _format_example(hit: ProbeHit) -> str:
    inst = hit.inst
    text = inst.mnemonic
    if inst.operands:
        text = f"{text} {inst.operands}"
    if inst.note:
        text = f"{text}  ; {inst.note}"
    return f"{inst.raw.hex():<24s} {text:<56s} # {hit.kernel.label}"


def _decode_kernel(
    kernel: ProbeKernel, profile: IsaProfile
) -> Tuple[DecodeResult, List[Tuple[Instruction, Optional[int]]]]:
    binary = KernelBinary(
        arch=kernel.arch,
        text=kernel.main,
        main_offset=0,
        symbols={"_agc.main": 0},
        sha256=kernel.sha256,
        source_path=kernel.label,
    )
    result = decode(binary, profile)
    rule_by_id: Dict[int, int] = {}
    for index in range(len(profile.opcodes)):
        rule_by_id[id(profile.opcodes[index])] = index
    pairs: List[Tuple[Instruction, Optional[int]]] = []
    for inst in result.instructions:
        if inst.is_unknown:
            pairs.append((inst, None))
            continue
        matched = profile.match(kernel.main, inst.offset)
        if matched is None:
            raise ValueError(f"Decoded instruction at {inst.offset:#x} in {kernel.label} no longer matches")
        pairs.append((inst, rule_by_id[id(matched[0])]))
    return result, pairs


def select_examples(hits: Sequence[ProbeHit]) -> List[ProbeHit]:
    """Pick example hits for one rule.

    Args:
        hits: Probe hits of the rule in corpus order.

    Returns:
        One hit per (sub-operation, length) form, most frequent first, filled up to
        ``MIN_EXAMPLES`` with distinct encodings from probes not yet shown.
    """
    first_by_form: Dict[Tuple[str, int], ProbeHit] = {}
    form_counts: Dict[Tuple[str, int], int] = {}
    for hit in hits:
        form = (hit.inst.subop, len(hit.inst.raw))
        if form not in first_by_form:
            first_by_form[form] = hit
            form_counts[form] = 0
        form_counts[form] += 1
    ordered_forms = sorted(first_by_form, key=lambda f: (-form_counts[f], f))
    selected: List[ProbeHit] = []
    seen_raw = set()
    seen_kernels = set()
    for form in ordered_forms:
        if len(selected) >= MAX_EXAMPLES:
            break
        hit = first_by_form[form]
        selected.append(hit)
        seen_raw.add(hit.inst.raw)
        seen_kernels.add(hit.kernel.label)
    for prefer_new_kernel in (True, False):
        for hit in hits:
            if len(selected) >= MIN_EXAMPLES:
                return selected
            if hit.inst.raw in seen_raw:
                continue
            if prefer_new_kernel and hit.kernel.label in seen_kernels:
                continue
            selected.append(hit)
            seen_raw.add(hit.inst.raw)
            seen_kernels.add(hit.kernel.label)
    return selected


@dataclass(frozen=True)
class FieldRange:
    """Contiguous instruction bit range sharing one inferred field role.

    Attributes:
        lo: First instruction bit (inclusive).
        hi: Last instruction bit (inclusive).
        role: Human-readable role (e.g., ``"dst[1..4]"``, ``"fixed"``, ``"b.kind"``, ``"—"``).
    """

    lo: int
    hi: int
    role: str


@dataclass(frozen=True)
class FieldForm:
    """Inferred bitfield layout for one decoded form of an opcode rule.

    Attributes:
        key: Form label: sub-operation, byte length, and labelled operand kinds.
        length: Instruction byte length of this form.
        encodings: Number of distinct probe encodings in this form.
        sampled: Number of encodings bit-flipped to infer roles.
        ranges: Ordered bit ranges covering the whole instruction.
    """

    key: str
    length: int
    encodings: int
    sampled: int
    ranges: Tuple[FieldRange, ...]


def _operand_kind(operand: Operand) -> str:
    if isinstance(operand, Register):
        return operand.file
    return "imm"


def _form_key(spec: OpcodeSpec, decoded: Optional[DecodedOperands], length: int) -> str:
    name = spec.name
    signature: List[str] = []
    if decoded is not None:
        if decoded.op:
            name = decoded.op
        for label, operand in decoded.fields:
            signature.append(f"{label}:{_operand_kind(operand)}")
    parts = [name, f"{length} B"]
    if signature:
        parts.append(" ".join(signature))
    return " · ".join(parts)


def _decode_structured(spec: OpcodeSpec, data: bytes) -> Optional[DecodedOperands]:
    if spec.decode_operands is None:
        return None
    decoded = spec.decode_operands(data, 0)
    if isinstance(decoded, DecodedOperands):
        return decoded
    return DecodedOperands(text=decoded)


def _operand_number(operand: Operand) -> int:
    if isinstance(operand, Immediate):
        if operand.value < 0:
            return operand.value & ((1 << operand.width) - 1)
        return operand.value
    if operand.file == "sr":
        return operand.index
    # General and uniform registers are numbered in 16-bit half-register units.
    return operand.index * 2 + (1 if operand.half == "h" else 0)


def _operand_shape(operand: Operand) -> Tuple[int, int]:
    if isinstance(operand, Immediate):
        return (operand.width, 1)
    return (operand.width, operand.count)


def _single_bit_index(value: int) -> Optional[int]:
    if value <= 0 or (value & (value - 1)) != 0:
        return None
    return value.bit_length() - 1


def _sync_semantics(sync: Optional[SyncInfo]) -> Optional[Tuple[object, ...]]:
    if sync is None:
        return None
    return (
        sync.is_async_producer,
        sync.async_domain,
        sync.wait_mask,
        sync.wait_slots,
        sync.wait_count,
        sync.producer_slot,
        sync.release_slot,
        sync.is_barrier,
        sync.barrier_scope,
        sync.barrier_mem_flags,
    )


def _compare_decodes(before: Optional[DecodedOperands], after: Optional[DecodedOperands]) -> List[str]:
    if before is None or after is None:
        return []
    roles: List[str] = []
    if before.op != after.op:
        roles.append("op")
    before_fields: Dict[str, Operand] = {}
    labels: List[str] = []
    for label, operand in before.fields:
        before_fields[label] = operand
        labels.append(label)
    after_fields: Dict[str, Operand] = {}
    for label, operand in after.fields:
        after_fields[label] = operand
        if label not in before_fields:
            labels.append(label)
    for label in labels:
        if label not in before_fields or label not in after_fields:
            roles.append(f"{label}.present")
            continue
        old = before_fields[label]
        new = after_fields[label]
        if _operand_kind(old) != _operand_kind(new):
            roles.append(f"{label}.kind")
            continue
        if _operand_shape(old) != _operand_shape(new):
            roles.append(f"{label}.width")
        delta = _operand_number(old) ^ _operand_number(new)
        if delta == 0:
            continue
        bit = _single_bit_index(delta)
        if bit is None:
            roles.append(label)
        else:
            roles.append(f"{label}[{bit}]")
    if _sync_semantics(before.sync) != _sync_semantics(after.sync):
        roles.append("sync")
    elif before.sync != after.sync:
        roles.append("sync.raw")
    if not roles and before.text != after.text:
        roles.append("text")
    return roles


def _bit_roles(spec: OpcodeSpec, profile: IsaProfile, buf: bytes, length: int) -> List[str]:
    base = _decode_structured(spec, buf)
    roles: List[str] = []
    flipped = bytearray(buf)
    for bit in range(length * 8):
        byte_index = bit // 8
        bit_mask = 1 << (bit % 8)
        if byte_index < len(spec.mask) and (spec.mask[byte_index] & bit_mask) != 0:
            roles.append(FIXED_ROLE)
            continue
        flipped[byte_index] ^= bit_mask
        variant = bytes(flipped)
        flipped[byte_index] ^= bit_mask
        matched = profile.match(variant, 0)
        if matched is None or matched[0] is not spec:
            roles.append("rule")
            continue
        if matched[1] != length:
            roles.append("length")
            continue
        changes = _compare_decodes(base, _decode_structured(spec, variant))
        if changes:
            roles.append(", ".join(changes))
        else:
            roles.append(IGNORED_ROLE)
    return roles


def _split_indexed(component: str) -> Tuple[str, Optional[int]]:
    if component.endswith("]") and "[" in component:
        start = component.rindex("[")
        index_text = component[start + 1 : -1]
        if index_text.isdigit():
            return (component[:start], int(index_text))
    return (component, None)


def _mergeable(previous: str, current: str) -> bool:
    if previous == current:
        return "[" not in current
    if " / " in previous or " / " in current:
        return False
    prev_parts = previous.split(", ")
    cur_parts = current.split(", ")
    if len(prev_parts) != len(cur_parts):
        return False
    for index in range(len(prev_parts)):
        prev_name, prev_idx = _split_indexed(prev_parts[index])
        cur_name, cur_idx = _split_indexed(cur_parts[index])
        if prev_name != cur_name:
            return False
        if prev_idx is None and cur_idx is None:
            continue
        if prev_idx is None or cur_idx is None or cur_idx != prev_idx + 1:
            return False
    return True


def _range_role(first: str, last: str) -> str:
    if first == last:
        return first
    first_parts = first.split(", ")
    last_parts = last.split(", ")
    out: List[str] = []
    for index in range(len(first_parts)):
        name, lo = _split_indexed(first_parts[index])
        _, hi = _split_indexed(last_parts[index])
        if lo is None or hi is None:
            out.append(name)
        else:
            out.append(f"{name}[{lo}..{hi}]")
    return ", ".join(out)


def _merge_bit_roles(bit_roles: List[str]) -> Tuple[FieldRange, ...]:
    ranges: List[FieldRange] = []
    start = 0
    for bit in range(1, len(bit_roles) + 1):
        if bit < len(bit_roles) and _mergeable(bit_roles[bit - 1], bit_roles[bit]):
            continue
        ranges.append(
            FieldRange(lo=start, hi=bit - 1, role=_range_role(bit_roles[start], bit_roles[bit - 1]))
        )
        start = bit
    return tuple(ranges)


def infer_field_forms(
    spec: OpcodeSpec,
    profile: IsaProfile,
    encodings: Sequence[bytes],
) -> Tuple[FieldForm, ...]:
    """Infer per-form bitfield layouts by flipping every bit of real encodings and re-decoding.

    Each encoding is grouped into a form by sub-operation, byte length, and labelled operand
    kinds. Every unmasked bit is flipped and the re-decoded fields are compared with the
    original: a single-bit change in a field value yields ``label[k]``; register file or
    register/immediate switches yield ``label.kind``; width changes ``label.width``; added or
    removed fields ``label.present``; plus ``op``, ``sync``, ``sync.raw``, ``text``,
    ``length``, ``rule`` (another rule matches or the encoding becomes invalid), and ``—``
    (the decoded instruction is unchanged). Roles that differ between encodings of a form are joined with
    ``" / "``.

    Args:
        spec: Opcode rule to analyze (must belong to ``profile``).
        profile: ISA profile used for first-match-wins re-matching.
        encodings: Instruction encodings with trailing context bytes, each matching ``spec``.

    Returns:
        Forms ordered by descending encoding count, then key.

    Raises:
        ValueError: If an encoding does not match ``spec`` under ``profile``.
    """
    form_samples: Dict[str, List[bytes]] = {}
    form_lengths: Dict[str, int] = {}
    seen = set()
    for encoding in encodings:
        matched = profile.match(encoding + bytes(CONTEXT_PADDING), 0)
        if matched is None or matched[0] is not spec:
            raise ValueError(f"Encoding {encoding.hex()} does not match rule {spec.name!r}")
        length = matched[1]
        raw = encoding[:length]
        if raw in seen:
            continue
        seen.add(raw)
        buf = raw + bytes(CONTEXT_PADDING)
        key = _form_key(spec, _decode_structured(spec, buf), length)
        if key not in form_samples:
            form_samples[key] = []
            form_lengths[key] = length
        form_samples[key].append(buf)
    forms: List[FieldForm] = []
    for key in form_samples:
        samples = form_samples[key]
        length = form_lengths[key]
        sampled = samples[:MAX_FIELD_SAMPLES]
        per_bit: List[Dict[str, int]] = []
        for _ in range(length * 8):
            per_bit.append({})
        for buf in sampled:
            roles = _bit_roles(spec, profile, buf, length)
            for bit in range(len(roles)):
                counts = per_bit[bit]
                if roles[bit] not in counts:
                    counts[roles[bit]] = 0
                counts[roles[bit]] += 1
        bit_roles: List[str] = []
        for counts in per_bit:
            ordered = sorted(counts, key=lambda r: (-counts[r], r))
            bit_roles.append(" / ".join(ordered))
        forms.append(
            FieldForm(
                key=key,
                length=length,
                encodings=len(samples),
                sampled=len(sampled),
                ranges=_merge_bit_roles(bit_roles),
            )
        )
    forms.sort(key=lambda f: (-f.encodings, f.key))
    return tuple(forms)


def _derived_overrides(profile: IsaProfile, base: IsaProfile) -> List[OpcodeSpec]:
    extra = len(profile.opcodes) - len(base.opcodes)
    if extra < 0:
        raise ValueError(f"Profile {profile.arch!r} has fewer rules than base {base.arch!r}")
    for index in range(len(base.opcodes)):
        if profile.opcodes[extra + index].name != base.opcodes[index].name:
            raise ValueError(f"Profile {profile.arch!r} is not derived from {base.arch!r} by prepended overrides")
    return list(profile.opcodes[:extra])


_EXT_SLOT_WAIT_RULES = (
    "device_atomic",
    "threadgroup_atomic",
    "device_load",
    "threadgroup_load",
    "device_store",
    "threadgroup_store",
    "local_load",
    "local_store",
    "iadd_isub",
    "imad_imul",
    "asr",
    "shift_extr",
    "conv",
    "bitop_unary",
    "simd_shuffle",
    "simd_reduce",
    "sfu",
    "if_icmp",
    "while_icmp",
    "mma",
    "alu_17",
    "alu_17_ext",
)


def _rule_link(base: IsaProfile, name: str, in_table: bool = False) -> str:
    for index in range(len(base.opcodes)):
        if base.opcodes[index].name == name:
            return f"[{_code(name, in_table=in_table)}](#{_anchor(index + 1)})"
    return _code(name, in_table=in_table)


def _join_ints(values: set) -> str:
    parts: List[str] = []
    for value in sorted(values):
        parts.append(str(value))
    return ", ".join(parts)


def _special_register_kernels(base: IsaProfile, hits_by_rule: Sequence[Sequence[ProbeHit]]) -> Dict[int, Dict[str, int]]:
    """Map each special-register ID read by ``get_sr`` probe hits to ``{kernel label: code size}``."""
    sr_kernels: Dict[int, Dict[str, int]] = {}
    for index in range(len(base.opcodes)):
        if base.opcodes[index].name != "get_sr":
            continue
        for hit in hits_by_rule[index]:
            for reg in hit.inst.reads:
                if reg.file != "sr":
                    continue
                if reg.index not in sr_kernels:
                    sr_kernels[reg.index] = {}
                sr_kernels[reg.index][hit.kernel.label] = len(hit.kernel.main)
    return sr_kernels


def _smallest_kernel(kernels_by_label: Dict[str, int]) -> str:
    ordered = sorted(kernels_by_label, key=lambda label: (kernels_by_label[label], label))
    return ordered[0]


def _render_overview(
    base: IsaProfile,
    hits_by_rule: Sequence[Sequence[ProbeHit]],
) -> List[str]:
    """Render the architecture overview: registers, control flow, sync, and metadata.

    Args:
        base: Fully documented base profile.
        hits_by_rule: Base-architecture probe hits per rule index of ``base``.

    Returns:
        Markdown lines for the ``## Architecture overview`` section.
    """
    rule_count = len(base.opcodes)
    lines: List[str] = []
    lines.append("## Architecture overview")
    lines.append("")
    lines.append(
        "This section summarizes the machine model that the decoder assumes. The tables are "
        "generated from the ISA profiles and probe hits, and the prose links to the rules whose "
        "provenance supports each statement. Anything marked *unverified* is not established by "
        "this repository's probes."
    )
    lines.append("")

    lines.append("### Register files")
    lines.append("")
    lines.append("| file | syntax | contents |")
    lines.append("|---|---|---|")
    lines.append(
        "| `r` | `rN` 32-bit, `rNl`/`rNh` 16-bit halves, `rN:rN+1` 64-bit pair, `rA..rB` range | "
        "general-purpose registers (GPRs) |"
    )
    lines.append("| `u` | as `r`, with prefix `u` | uniform registers |")
    lines.append(
        "| `s` | `sN` 32-bit, `sNl`/`sNh` 16-bit halves | "
        "statically addressed per-thread spill/local slots (disjoint from GPRs) |"
    )
    lines.append(
        "| `sr` | symbolic name or `sr0xNN` | special registers, read by "
        f"{_rule_link(base, 'get_sr', in_table=True)}; no 16-bit halves |"
    )
    lines.append("")
    lines.append(
        "- The `r` and `u` registers are 32 bits wide and are addressed in 16-bit half slots "
        "(`rNl` = slot 2N, `rNh` = slot 2N+1). Liveness and register-pressure analyses track "
        "each GPR half slot; reaching-definition chains track `r` and `s` half slots in "
        "disjoint namespaces."
    )
    lines.append(
        "- Kernel metadata reports the hardware GPR allocation (`gpr_count`), uniform register "
        "allocation (`uniform_reg_count`), and per-thread spill allocation (`spill_bytes`; see "
        "[Per-kernel metadata](#per-kernel-metadata)). Architectural upper bounds are *unverified*; "
        "each rule's field table shows which register or slot numbers its encoding can address."
    )
    lines.append(
        "- Statically addressed per-thread spill/local slots (`s0`, `s1`, ...) occupy a storage "
        "space disjoint from hardware GPRs (`r0..r95`, bounded by `gpr_count`), sized in 32-bit "
        "words by `spill_bytes // 4`. In `probes.atomics:atomic_ret_hp92` (`gpr_count=96`, "
        "`spill_bytes=32`), real GPRs `r64..r92` remain live across spills and "
        f"{_rule_link(base, 'device_atomic')} return writes to `s0..s5`, while "
        "`probes.atomics:atomic_bank_arr4096` (`gpr_count=23`, `spill_bytes=16400`) addresses "
        "slots up to `s4097` using 64-word banks: "
        f"{_rule_link(base, 'mov')} (rules 5 and 6) reads `s(64 * bank + slot)` asynchronously "
        "into a GPR with a 7-bit bank in bits 33-36, 42-43, and 48; 4-byte "
        f"{_rule_link(base, 'mov')} writes `s0..s63` when bit 25 is set; 10-byte "
        f"{_rule_link(base, 'mov_imm32')} writes `s(64 * bank + slot)` with a 6-bit bank in "
        f"bits 19-20 and 65-68; 10-byte {_rule_link(base, 'bitop')} writes `s(64 * bank + slot)` "
        "when bit 37 is set with a 7-bit bank in bits 44, 50-53, and 67-68; and "
        f"{_rule_link(base, 'device_atomic')} returns the previous value into "
        "`s(64 * bank + slot)` with a 10-bit bank in bits 30-39 (zeroed beforehand by the compiler)."
    )
    lines.append("")

    lines.append("### Special registers")
    lines.append("")
    sr_kernels = _special_register_kernels(base, hits_by_rule)
    sr_ids = set(SR_NAMES)
    for sr_id in sr_kernels:
        sr_ids.add(sr_id)
    lines.append(
        "The table lists the special-register IDs that probe kernels read. The example probe is the "
        "smallest probe kernel that reads the register, and its Metal source in "
        "[`probes/`](../probes) shows the matching attribute or operation."
    )
    lines.append("")
    lines.append("| ID | name | probe kernels | example probe |")
    lines.append("|---|---|---:|---|")
    for sr_id in sorted(sr_ids):
        if sr_id in SR_NAMES:
            name = _code(SR_NAMES[sr_id], in_table=True)
        else:
            name = f"unnamed ({_code(f'sr{sr_id:#x}', in_table=True)})"
        count = 0
        example = ""
        if sr_id in sr_kernels:
            count = len(sr_kernels[sr_id])
            example = _code(_smallest_kernel(sr_kernels[sr_id]), in_table=True)
        lines.append(f"| `{sr_id:#04x}` | {name} | {count} | {example} |")
    lines.append("")

    lines.append("### Control flow")
    lines.append("")
    lines.append(
        "Structured control flow compiles to execution-mask instructions and mask-conditional "
        "branches. The probes verify the encodings, sub-operations, and branch targets of these "
        "instructions. The per-thread mask semantics that the names imply (prior art: "
        "`dougallj/applegpu`) remain *unverified* here."
    )
    lines.append("")
    lines.append(
        f"- {_rule_link(base, 'if_icmp')}: byte 3 selects `loop_push` (0x1a) or `if`/`if.not` on "
        "predicate `p0` through `p7` (`(pred << 2) | (0x20 if inv else 0) | 0x01`)."
    )
    lines.append(
        f"- {_rule_link(base, 'while_icmp')}: byte 3 selects `while`/`while.not` on predicate "
        "`p0` through `p7` (`(pred << 2) | (0x20 if inv else 0) | 0x02`)."
    )
    lines.append(f"- {_rule_link(base, 'else_icmp')} and {_rule_link(base, 'pop_exec')} (count `n` in byte 3).")
    lines.append(
        f"- {_rule_link(base, 'jmp_exec_any')} / {_rule_link(base, 'jmp_exec_none')}: signed 48-bit "
        "byte offset in bits 24-71, relative to the instruction start."
    )
    lines.append(
        f"- {_rule_link(base, 'exec_ctrl')}: `jmp_exec_any` layout with byte-2 bit 6 clear; "
        "semantics *unverified*, so no branch target."
    )
    lines.append("")

    sync_rows: List[str] = []
    slot_mov_links: List[str] = []
    zero_mov_links: List[str] = []
    for index in range(rule_count):
        spec = base.opcodes[index]
        domains = set()
        producer_slots = set()
        release_slots = set()
        wait_slots = set()
        other_waits = 0
        barriers = set()
        for hit in hits_by_rule[index]:
            sync = hit.inst.sync
            if sync is None:
                continue
            if sync.is_async_producer:
                if sync.async_domain:
                    domains.add(sync.async_domain)
                else:
                    domains.add("async")
            if sync.producer_slot is not None:
                producer_slots.add(sync.producer_slot)
            if sync.release_slot is not None:
                release_slots.add(sync.release_slot)
            if sync.wait_slots:
                for slot in sync.wait_slots:
                    wait_slots.add(slot)
            elif sync.wait_mask != 0:
                other_waits += 1
            if sync.is_barrier:
                barrier = sync.barrier_scope if sync.barrier_scope else "barrier"
                if sync.barrier_mem_flags:
                    barrier = f"{barrier} ({', '.join(sync.barrier_mem_flags)})"
                barriers.add(barrier)
        if (
            not domains
            and not producer_slots
            and not release_slots
            and not wait_slots
            and other_waits == 0
            and not barriers
        ):
            continue
        link = f"[{_code(spec.name, in_table=True)}](#{_anchor(index + 1)})"
        if spec.name == "mov" and producer_slots:
            slot_mov_links.append(f"[rule {index + 1}](#{_anchor(index + 1)})")
        if spec.name == "mov" and not producer_slots and wait_slots:
            zero_mov_links.append(f"[rule {index + 1}](#{_anchor(index + 1)})")
        other_text = ""
        if other_waits > 0:
            other_text = str(other_waits)
        sync_rows.append(
            f"| {link} | {', '.join(sorted(domains))} | {_join_ints(producer_slots)} | "
            f"{_join_ints(release_slots)} | {_join_ints(wait_slots)} | {other_text} | "
            f"{'; '.join(sorted(barriers))} |"
        )

    lines.append("### Scoreboard and waits")
    lines.append("")
    lines.append(
        "Async producers tag their results with scoreboard slots, and later instructions wait on "
        "those slots before reading the results."
    )
    lines.append("")
    lines.append(
        f"- Producer slots: {_rule_link(base, 'device_atomic')} bits 73-75 select a producer "
        "scoreboard slot (0 discards the result, 1-6 tag the scoreboard slot); "
        f"{_rule_link(base, 'device_load')} bits 70-72, {_rule_link(base, 'threadgroup_load')} "
        f"bits 72-74, and {_rule_link(base, 'local_load')} bits 54-56 plus one tag slots 1-6."
    )
    mov_text = "spill-load `mov`"
    if slot_mov_links:
        mov_text = f"spill-load `mov` ({', '.join(slot_mov_links)})"
    zero_text = "short `mov`"
    if zero_mov_links:
        zero_text = f"short `mov` ({', '.join(zero_mov_links)})"
    lines.append(
        f"- The {mov_text} that loads per-thread spill slot `s(64 * bank + slot)` into a GPR is a "
        "`move` producer with two slots: bits 29-31 plus one name the result slot that readers of "
        "the destination wait on, and bits 20, 25, and 26 (bit 20 lowest) plus one name the "
        "release slot that the next writer of the source slot waits on. Release field 6 means no "
        f"release slot, and field 7 selects {_rule_link(base, 'get_sr')}, which shares the bits "
        "29-31 result slot as a `move` producer."
    )
    consumer_links: List[str] = []
    for name in _EXT_SLOT_WAIT_RULES:
        consumer_links.append(_rule_link(base, name))
    consumer_text = ", ".join(consumer_links[:-1]) + ", and " + consumer_links[-1]
    lines.append(
        f"- Slot waits: {_rule_link(base, 'wait')} byte-1 bits 2-7 wait on slots 1-6; 8-byte "
        f"{mov_text} and {_rule_link(base, 'bitop')} bits 45-47 wait on slots 1-3 and bits 61-63 "
        f"on slots 4-6; {_rule_link(base, 'f32_alu')} and {_rule_link(base, 'f16_alu')} wait in "
        "bits 5-7 of the last byte on 6-byte 2-source and 8-byte `ffma` forms, in bits 45-47 and "
        "61-63 on 8-, 10-, and 12-byte 2-source forms, and in bits 61-63 and 77-79 on 10- and "
        f"12-byte `ffma` forms; bits 12-17 of {consumer_text} wait on slots 1-6; and bits "
        f"29-31 of the {zero_text}, byte-5 bits 45-47 of 6-byte {_rule_link(base, 'icmp')} and "
        f"{_rule_link(base, 'icmpsel')}, and byte-7 bits 61-63 of 10-byte "
        f"{_rule_link(base, 'icmp')} and 8- and 10-byte {_rule_link(base, 'icmpsel')} each name "
        "one slot (1-6) to wait on. `SyncInfo.wait_mask` sets bit `s` for slot `s`."
    )
    lines.append(
        f"- {_rule_link(base, 'mma')} and {_rule_link(base, 'threadgroup_atomic')} carry no "
        "decoded producer slot field. Every verified wait field decodes directly to scoreboard "
        "slots 1 through 6, as summarized in the table below."
    )
    lines.append("")
    lines.append("The following table summarizes the sync behaviour decoded in probe hits:")
    lines.append("")
    lines.append(
        "| rule | async domains | producer slots | release slots | slot waits | hits with other waits | barriers |"
    )
    lines.append("|---|---|---|---|---|---:|---|")
    if sync_rows:
        lines.extend(sync_rows)
    else:
        lines.append("|  |  |  |  |  |  |  |")
    lines.append("")

    lines.append("### Per-kernel metadata")
    lines.append("")
    lines.append(
        "Resource counts come from the `__GPU_METADATA` FlatBuffer (`agx-disasm info`) rather than "
        "from the instruction stream:"
    )
    lines.append("")
    lines.append("| field | source | meaning |")
    lines.append("|---|---|---|")
    lines.append("| `gpr_count` | `root.f0.f0` | allocated 32-bit GPRs |")
    lines.append("| `uniform_reg_count` | `root.f0.f1` | allocated 32-bit uniform registers |")
    lines.append("| `threadgroup_memory_bytes` | `root.f0.f28` | static threadgroup memory |")
    lines.append("| `spill_bytes` | `root.f0.f14` (else `f41`) | stack/spill memory |")
    lines.append("")
    lines.append(
        "Buffer bindings map each `[[buffer(N)]]` to the uniform registers holding its 64-bit "
        "pointer (`root.f0.f4[]` entries with `f0 == 5`), its preloaded constant words "
        "(`root.f0.f2[]` entries with `f0 == 5`), or both; see `src/agx_disasm/metadata.py`."
    )
    lines.append("")
    return lines


@dataclass(frozen=True)
class CoverageRow:
    """Decode coverage of the probe kernels of one architecture and probe family.

    Attributes:
        arch: GPU architecture slice.
        family: Probe family module (e.g. ``probes.basic``).
        kernels: Number of probe kernels.
        instructions: Number of decoded instructions.
        total_bytes: Total ``_agc.main`` bytes.
        decoded_bytes: Bytes covered by decoded instructions.
        unknown_spans: Number of undecoded byte spans.
    """

    arch: str
    family: str
    kernels: int
    instructions: int
    total_bytes: int
    decoded_bytes: int
    unknown_spans: int


@dataclass(frozen=True)
class UnknownPrefix:
    """Undecoded byte spans grouped by architecture and first two bytes.

    Attributes:
        arch: GPU architecture slice.
        prefix: Hex string of the first two span bytes.
        spans: Number of spans with this prefix.
        byte_count: Total bytes in these spans.
        example: ``family:name`` label of the first probe kernel containing such a span.
    """

    arch: str
    prefix: str
    spans: int
    byte_count: int
    example: str


@dataclass(frozen=True)
class IsaReference:
    """Probe corpus re-decoded with the current ISA profiles, shared by the reference renderers.

    Attributes:
        base_arch: Architecture whose rules are documented in full.
        base: ISA profile of ``base_arch``.
        derived: ``(arch, override rules)`` for each derived architecture, in input order.
        kernels: Probe kernels sorted by arch, family, and name.
        hits_by_rule: Base-architecture probe hits per rule index of ``base``.
        probes_by_rule: Labels of base-architecture probe kernels per rule index of ``base``.
        coverage: Decode coverage rows sorted by arch and family.
        unknown_prefixes: Undecoded span groups sorted by descending span count, then key.
        total_instructions: Decoded instructions over all kernels.
        total_bytes: ``_agc.main`` bytes over all kernels.
        decoded_bytes: Decoded bytes over all kernels.
        unknown_spans: Undecoded spans over all kernels.
        invalid_branch_targets: Branch targets that do not land on an instruction boundary.
    """

    base_arch: str
    base: IsaProfile
    derived: Tuple[Tuple[str, Tuple[OpcodeSpec, ...]], ...]
    kernels: Tuple[ProbeKernel, ...]
    hits_by_rule: Tuple[Tuple[ProbeHit, ...], ...]
    probes_by_rule: Tuple[FrozenSet[str], ...]
    coverage: Tuple[CoverageRow, ...]
    unknown_prefixes: Tuple[UnknownPrefix, ...]
    total_instructions: int
    total_bytes: int
    decoded_bytes: int
    unknown_spans: int
    invalid_branch_targets: int

    @property
    def arches(self) -> Tuple[str, ...]:
        """Return the base architecture followed by the derived architectures."""
        names: List[str] = [self.base_arch]
        for arch, _ in self.derived:
            names.append(arch)
        return tuple(names)


def analyze_probe_corpus(
    kernels: Sequence[ProbeKernel],
    base_arch: str = "applegpu_g15s",
    derived_arches: Sequence[str] = ("applegpu_g15g", "applegpu_g15d", "applegpu_g16g", "applegpu_g16s"),
) -> IsaReference:
    """Re-decode probe kernels and attribute every instruction to its opcode rule.

    Args:
        kernels: Probe kernels re-decoded for examples and coverage.
        base_arch: Architecture whose rules are documented in full.
        derived_arches: Architectures documented as layered on ``base_arch``.

    Returns:
        The analyzed :class:`IsaReference`.

    Raises:
        ValueError: If an architecture is unknown or a derived profile does not layer on the base.
    """
    base = get_isa(base_arch)
    rule_count = len(base.opcodes)
    hits_by_rule: List[List[ProbeHit]] = []
    for _ in range(rule_count):
        hits_by_rule.append([])
    probes_by_rule: List[set] = []
    for _ in range(rule_count):
        probes_by_rule.append(set())

    coverage_rows: Dict[Tuple[str, str], List[int]] = {}
    unknown_span_counts: Dict[Tuple[str, str], int] = {}
    unknown_byte_counts: Dict[Tuple[str, str], int] = {}
    unknown_examples: Dict[Tuple[str, str], str] = {}
    total_insts = 0
    total_bytes = 0
    total_decoded = 0
    total_unknown_spans = 0
    total_bad_branches = 0

    ordered_kernels = sorted(kernels, key=lambda k: (k.arch, k.family, k.name))
    for kernel in ordered_kernels:
        profile = get_isa(kernel.arch)
        result, pairs = _decode_kernel(kernel, profile)
        key = (kernel.arch, kernel.family)
        if key not in coverage_rows:
            coverage_rows[key] = [0, 0, 0, 0, 0]
        row = coverage_rows[key]
        row[0] += 1
        row[1] += result.decoded_instruction_count
        row[2] += result.total_bytes
        row[3] += result.decoded_bytes
        row[4] += result.unknown_span_count
        total_insts += result.decoded_instruction_count
        total_bytes += result.total_bytes
        total_decoded += result.decoded_bytes
        total_unknown_spans += result.unknown_span_count
        total_bad_branches += len(result.invalid_branch_targets)
        for inst, rule_index in pairs:
            if rule_index is None:
                unknown_key = (kernel.arch, inst.raw[:2].hex())
                if unknown_key not in unknown_span_counts:
                    unknown_span_counts[unknown_key] = 0
                    unknown_byte_counts[unknown_key] = 0
                    unknown_examples[unknown_key] = kernel.label
                unknown_span_counts[unknown_key] += 1
                unknown_byte_counts[unknown_key] += len(inst.raw)
                continue
            if kernel.arch == base_arch:
                hits_by_rule[rule_index].append(ProbeHit(kernel=kernel, inst=inst))
                probes_by_rule[rule_index].add(kernel.label)

    derived: List[Tuple[str, Tuple[OpcodeSpec, ...]]] = []
    for arch in derived_arches:
        derived.append((arch, tuple(_derived_overrides(get_isa(arch), base))))

    coverage: List[CoverageRow] = []
    for key in sorted(coverage_rows):
        row = coverage_rows[key]
        coverage.append(
            CoverageRow(
                arch=key[0],
                family=key[1],
                kernels=row[0],
                instructions=row[1],
                total_bytes=row[2],
                decoded_bytes=row[3],
                unknown_spans=row[4],
            )
        )
    unknown_prefixes: List[UnknownPrefix] = []
    for unknown_key in sorted(unknown_span_counts, key=lambda k: (-unknown_span_counts[k], k)):
        unknown_prefixes.append(
            UnknownPrefix(
                arch=unknown_key[0],
                prefix=unknown_key[1],
                spans=unknown_span_counts[unknown_key],
                byte_count=unknown_byte_counts[unknown_key],
                example=unknown_examples[unknown_key],
            )
        )
    frozen_hits: List[Tuple[ProbeHit, ...]] = []
    frozen_probes: List[FrozenSet[str]] = []
    for index in range(rule_count):
        frozen_hits.append(tuple(hits_by_rule[index]))
        frozen_probes.append(frozenset(probes_by_rule[index]))
    return IsaReference(
        base_arch=base_arch,
        base=base,
        derived=tuple(derived),
        kernels=tuple(ordered_kernels),
        hits_by_rule=tuple(frozen_hits),
        probes_by_rule=tuple(frozen_probes),
        coverage=tuple(coverage),
        unknown_prefixes=tuple(unknown_prefixes),
        total_instructions=total_insts,
        total_bytes=total_bytes,
        decoded_bytes=total_decoded,
        unknown_spans=total_unknown_spans,
        invalid_branch_targets=total_bad_branches,
    )


def rule_has_unverified_bits(spec: OpcodeSpec) -> bool:
    """Return True if the rule's summary or provenance records unverified bits or semantics."""
    return ("unverified" in spec.provenance) or ("unverified" in spec.summary)


def rule_subop_counts(hits: Sequence[ProbeHit]) -> Dict[str, int]:
    """Count observed sub-operations of probe hits.

    Args:
        hits: Probe hits of one rule.

    Returns:
        ``{subop: count}`` for hits with a non-empty sub-operation, in first-seen order.
    """
    counts: Dict[str, int] = {}
    for hit in hits:
        if not hit.inst.subop:
            continue
        if hit.inst.subop not in counts:
            counts[hit.inst.subop] = 0
        counts[hit.inst.subop] += 1
    return counts


def rule_length_counts(hits: Sequence[ProbeHit]) -> Dict[int, int]:
    """Count observed byte lengths of probe hits.

    Args:
        hits: Probe hits of one rule.

    Returns:
        ``{length: count}`` in first-seen order.
    """
    counts: Dict[int, int] = {}
    for hit in hits:
        size = len(hit.inst.raw)
        if size not in counts:
            counts[size] = 0
        counts[size] += 1
    return counts


def rule_field_forms(reference: IsaReference, index: int) -> Tuple[FieldForm, ...]:
    """Infer the field forms of one base rule from its probe hits.

    Args:
        reference: Analyzed probe corpus.
        index: Rule index in ``reference.base.opcodes``.

    Returns:
        Inferred forms (empty if the rule has no probe hits).
    """
    hits = reference.hits_by_rule[index]
    if not hits:
        return ()
    encodings: List[bytes] = []
    for hit in hits:
        encodings.append(hit.inst.raw)
    return infer_field_forms(reference.base.opcodes[index], reference.base, encodings)


def derived_provenance(reference: IsaReference, arch: str, override_count: int) -> str:
    """Return the provenance text that a derived profile appends to every inherited rule.

    Args:
        reference: Analyzed probe corpus.
        arch: Derived architecture name.
        override_count: Number of override rules prepended by the derived profile.

    Returns:
        Stripped provenance suffix, or an empty string if the base profile has no rules.

    Raises:
        ValueError: If the inherited provenance does not extend the base provenance.
    """
    if not reference.base.opcodes:
        return ""
    profile = get_isa(arch)
    inherited = profile.opcodes[override_count].provenance
    base_provenance = reference.base.opcodes[0].provenance
    expected_prefix = f"{base_provenance}; {arch}: "
    if not inherited.startswith(expected_prefix):
        raise ValueError(f"Derived profile {arch!r} rule 0 provenance does not extend {reference.base_arch!r}")
    return inherited[len(expected_prefix) :].strip()


def _md_intro(reference: IsaReference, generator: str, corpus_path: str, edit_notice: bool) -> List[str]:
    lines: List[str] = []
    lines.append(f"# Apple GPU compute ISA reference ({', '.join(reference.arches)})")
    lines.append("")
    banner = f"> Generated by {_code(generator)} from `src/agx_disasm/isa/` and {_code(corpus_path)}."
    if edit_notice:
        banner += " Do not edit by hand; regenerate after changing ISA rules or probes."
    lines.append(banner)
    lines.append("")
    lines.append(
        "This reference is not a complete Apple GPU instruction set specification. It documents "
        "only the compute and matrix (MPP) opcode rules encountered in tested compute kernels "
        "and verified through compiled differential probes. Graphics, raster, texture, "
        "raytracing, and other unencountered compute instructions or encoding forms are omitted "
        "and remain undecoded."
    )
    lines.append("")
    lines.append(
        "Each rule entry gives the prefix bit pattern, length rule, observed sub-operations, "
        "inferred operand field layouts, real encodings from the probe corpus, and the probe "
        "evidence (`provenance`) that supports the rule. Anything marked *unverified* in "
        "provenance is a known gap."
    )
    lines.append("")
    if reference.derived:
        override_total = 0
        derived_names: List[str] = []
        for arch, overrides in reference.derived:
            override_total += len(overrides)
            derived_names.append(_code(arch))
        if override_total == 0:
            relation = "inherit every rule unchanged"
        else:
            relation = (
                f"inherit every rule and add {_plural(override_total, 'architecture-specific override')} "
                "(see [Derived architectures](#derived-architectures))"
            )
        lines.append(
            f"Rules are documented for the base profile {_code(reference.base_arch)}; "
            f"{join_series(derived_names)} {relation}."
        )
        lines.append("")
    return lines


def _md_conventions(reference: IsaReference) -> List[str]:
    lines: List[str] = []
    lines.append("## Encoding conventions")
    lines.append("")
    lines.append("The rule entries use the following bit numbering and matching conventions:")
    lines.append("")
    lines.append(
        f"- Instructions are variable length, aligned to {reference.base.alignment} bytes, and little-endian."
    )
    lines.append("- Bit `n` is bit `n % 8` of byte `n // 8` (bit 0 = LSB of byte 0), matching `extract_bits`.")
    lines.append(
        "- Rules are tried in the order of the rule index, and the **first match wins**; narrower masks precede broader ones."
    )
    lines.append("- In prefix patterns, `0`/`1` are fixed bits and `.` bits are operands or unknown.")
    lines.append(
        "- Examples are re-decoded from probe `_agc.main` bytes and name their probe kernel as "
        "`family:name`; the Metal sources are in [`probes/`](../probes)."
    )
    lines.append("")
    lines.append("### Field tables")
    lines.append("")
    lines.append(
        "Each rule's field tables are inferred automatically per *form*, which groups encodings by "
        "sub-operation, byte length, and operand kinds (`r` GPR, `u` uniform, `sr` special "
        "register, and `imm` immediate or raw control value). For each form, the generator flips "
        f"every unmasked bit of up to {MAX_FIELD_SAMPLES} distinct probe encodings, re-decodes "
        "the instruction, and compares the labelled operand fields. Operands are labelled `dst`, "
        "then sources `a`, `b`, `c`, and `d` in assembly order. Single-source moves use `src`, "
        "memory instructions use `data`/`base`/`idx`, and atomics use `val`/`base`/`idx`."
    )
    lines.append("")
    lines.append("| role | meaning |")
    lines.append("|---|---|")
    lines.append(
        f"| `{FIXED_ROLE}` | matched by the rule's prefix mask (includes opcode bits, "
        "form-selecting bits, and bits observed with only one value) |"
    )
    lines.append(
        "| `x[i..j]` | bits `i..j` of field `x`'s value; `r`/`u` registers count 16-bit halves "
        "(`rNl` = 2N, `rNh` = 2N+1), so `[1..]` fields encode 32-bit register numbers |"
    )
    lines.append("| `x.kind` | switches `x` between register files or register and immediate |")
    lines.append("| `x.width` | changes `x`'s bit width or vector count |")
    lines.append("| `x.present` | adds or removes field `x` |")
    lines.append("| `op` | changes the sub-operation |")
    lines.append("| `sync` / `sync.raw` | changes decoded wait/scoreboard info / only raw unverified sync bits |")
    lines.append("| `text` | changes only the printed text (an unlabelled flag) |")
    lines.append("| `length` | changes the instruction length |")
    lines.append("| `rule` | another rule matches first, or the encoding becomes invalid |")
    lines.append(
        f"| {IGNORED_ROLE} | leaves the decoded instruction unchanged: the bit is unused, not yet "
        "understood, or an unmasked opcode or flag bit (not proven unused) |"
    )
    lines.append("| `p / q` | role differs between encodings of the form (most frequent first) |")
    lines.append("")
    lines.append(
        "These tables describe the decoder's probe-verified model rather than independent "
        "hardware ground truth. Each rule's provenance lists the supporting evidence."
    )
    lines.append("")
    return lines


def _md_corpus(reference: IsaReference) -> List[str]:
    lines: List[str] = []
    lines.append("## Probe corpus")
    lines.append("")
    coverage_pct = 100.0
    if reference.total_bytes > 0:
        coverage_pct = 100.0 * reference.decoded_bytes / reference.total_bytes
    lines.append(
        f"The probe corpus contains {_plural(len(reference.kernels), 'probe kernel')} with "
        f"{_plural(reference.total_instructions, 'decoded instruction')}. The decoder covers "
        f"{reference.decoded_bytes}/{reference.total_bytes} bytes ({coverage_pct:.2f}%) and reports "
        f"{_plural(reference.unknown_spans, 'unknown span')} and "
        f"{_plural(reference.invalid_branch_targets, 'invalid branch target')}."
    )
    lines.append("")
    lines.append("| arch | family | kernels | instructions | bytes | coverage | unknown spans |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for row in reference.coverage:
        pct = 100.0
        if row.total_bytes > 0:
            pct = 100.0 * row.decoded_bytes / row.total_bytes
        lines.append(
            f"| {_code(row.arch, in_table=True)} | "
            f"[{_code(row.family, in_table=True)}](../probes/{row.family.split('.')[-1]}.py) | "
            f"{row.kernels} | {row.instructions} | {row.total_bytes} | {pct:.2f}% | {row.unknown_spans} |"
        )
    lines.append("")
    return lines


def _md_rule_index(reference: IsaReference) -> List[str]:
    base = reference.base
    lines: List[str] = []
    lines.append("## Rule index")
    lines.append("")
    lines.append(
        "The index lists every rule in matching order with its kind, length, prefix mask and "
        "value, probe hit counts, and observed sub-operations."
    )
    lines.append("")
    lines.append("| # | rule | kind | length | prefix mask / value | hits | probes | sub-operations |")
    lines.append("|---:|---|---|---|---|---:|---:|---|")
    for index in range(len(base.opcodes)):
        spec = base.opcodes[index]
        number = index + 1
        subops: List[str] = []
        for hit in reference.hits_by_rule[index]:
            if hit.inst.subop and hit.inst.subop not in subops:
                subops.append(hit.inst.subop)
        subop_text = ", ".join(sorted(subops))
        if subop_text:
            subop_text = _md(subop_text)
        length = str(spec.length) if isinstance(spec.length, int) else "var"
        flag = ""
        if rule_has_unverified_bits(spec):
            flag = " ⚠"
        lines.append(
            f"| {number} | [{_code(spec.name, in_table=True)}](#{_anchor(number)}){flag} | {spec.kind} | {length} | "
            f"{_code(spec.mask.hex(), in_table=True)} / {_code(spec.value.hex(), in_table=True)} | "
            f"{len(reference.hits_by_rule[index])} | {len(reference.probes_by_rule[index])} | {subop_text} |"
        )
    lines.append("")
    lines.append("⚠ = rule summary or provenance records unverified bits or semantics.")
    lines.append("")
    return lines


def _md_rules_by_kind(reference: IsaReference) -> List[str]:
    base = reference.base
    lines: List[str] = []
    lines.append("## Rules by kind")
    lines.append("")
    lines.append(
        "This section groups the rules by instruction kind and keeps the matching order within "
        "each kind. Each rule entry lists its length rule, probe hits, prefix bit pattern, "
        "inferred field tables, example encodings, and provenance."
    )
    lines.append("")
    for kind in get_args(OpcodeKind):
        indices: List[int] = []
        for index in range(len(base.opcodes)):
            if base.opcodes[index].kind == kind:
                indices.append(index)
        if not indices:
            continue
        lines.append(f"### {kind}")
        lines.append("")
        lines.append(f"The `{kind}` rules decode {KIND_DESCRIPTIONS[kind]}.")
        lines.append("")
        for index in indices:
            lines.extend(_md_rule_entry(reference, index))
    return lines


def _md_rule_entry(reference: IsaReference, index: int) -> List[str]:
    spec = reference.base.opcodes[index]
    number = index + 1
    hits = reference.hits_by_rule[index]
    lines: List[str] = []
    lines.append(f'<a id="{_anchor(number)}"></a>')
    lines.append("")
    lines.append(f"#### {number}. {_code(spec.name)}")
    lines.append("")
    if spec.summary:
        lines.append(_md(spec.summary))
        lines.append("")
    lines.append(f"- **Kind:** {spec.kind}")
    lines.append(f"- **Length:** {_length_text(spec)}")
    if spec.note:
        lines.append(f"- **Note:** {_md(spec.note)}")
    flags: List[str] = []
    if spec.decode_operands is not None:
        flags.append("operands")
    if spec.decode_branch_target is not None:
        flags.append("branch target")
    if flags:
        lines.append(f"- **Decodes:** {', '.join(flags)}")
    lines.append(
        f"- **Probe hits:** {_plural(len(hits), 'instruction')} in "
        f"{_plural(len(reference.probes_by_rule[index]), 'kernel')}"
    )
    if hits:
        length_counts = rule_length_counts(hits)
        parts: List[str] = []
        for size in sorted(length_counts):
            parts.append(f"{size} B × {length_counts[size]}")
        lines.append(f"- **Observed lengths:** {', '.join(parts)}")
        subop_counts = rule_subop_counts(hits)
        if subop_counts:
            ordered = sorted(subop_counts, key=lambda s: (-subop_counts[s], s))
            parts = []
            for subop in ordered:
                parts.append(f"{_code(subop)} × {subop_counts[subop]}")
            lines.append(f"- **Sub-operations:** {', '.join(parts)}")
    lines.append("")
    lines.append("```text")
    lines.append(format_bit_pattern(spec.mask, spec.value))
    lines.append("```")
    lines.append("")
    if hits:
        forms = rule_field_forms(reference, index)
        lines.append("Fields:")
        lines.append("")
        for form in forms[:MAX_FIELD_FORMS]:
            sample_text = _plural(form.encodings, "encoding")
            if form.sampled != form.encodings:
                sample_text = f"{sample_text}, {form.sampled} flipped"
            lines.append(f"- {_code(form.key)} ({sample_text})")
            lines.append("")
            lines.append("  | bits | field |")
            lines.append("  |---|---|")
            for field_range in form.ranges:
                bits = str(field_range.lo)
                if field_range.hi != field_range.lo:
                    bits = f"{field_range.lo}..{field_range.hi}"
                role = field_range.role
                if role != IGNORED_ROLE:
                    role = _code(role, in_table=True)
                lines.append(f"  | {bits} | {role} |")
            lines.append("")
        if len(forms) > MAX_FIELD_FORMS:
            omitted: List[str] = []
            for form in forms[MAX_FIELD_FORMS:]:
                omitted.append(f"{_code(form.key)} ({form.encodings})")
            lines.append(f"Other forms: {', '.join(omitted)}.")
            lines.append("")
        lines.append("Examples:")
        lines.append("")
        lines.append("```text")
        for hit in select_examples(hits):
            lines.append(_format_example(hit).rstrip())
        lines.append("```")
        lines.append("")
    lines.append("Provenance:")
    lines.append("")
    for item in split_provenance(spec.provenance):
        lines.append(f"- {_md(item)}")
    lines.append("")
    return lines


def _md_known_unknowns(reference: IsaReference) -> List[str]:
    base = reference.base
    rule_count = len(base.opcodes)
    lines: List[str] = []
    lines.append("## Known unknowns")
    lines.append("")
    lines.append(
        "The following lists collect the gaps in the decoder's model: rule bits without probe "
        "evidence, rules that no probe exercises, special registers without names, and "
        "undecoded bytes."
    )
    lines.append("")
    lines.append("### Rules with unverified bits")
    lines.append("")
    lines.append(
        "Each entry quotes the provenance item or rule summary that marks bits or semantics as "
        "*unverified*."
    )
    lines.append("")
    any_unverified = False
    for index in range(rule_count):
        spec = base.opcodes[index]
        matched_prov = False
        for item in split_provenance(spec.provenance):
            if "unverified" not in item:
                continue
            any_unverified = True
            matched_prov = True
            lines.append(f"- [{_code(spec.name)} (rule {index + 1})](#{_anchor(index + 1)}): {_md(item)}")
        if not matched_prov and "unverified" in spec.summary:
            any_unverified = True
            lines.append(f"- [{_code(spec.name)} (rule {index + 1})](#{_anchor(index + 1)}): {_md(spec.summary)}")
    if not any_unverified:
        lines.append("None.")
    lines.append("")
    lines.append("### Rules without probe hits")
    lines.append("")
    lines.append(
        "These rules never match inside probe `_agc.main` code. Their evidence lies elsewhere "
        "(e.g., preamble padding or external corpora), or earlier rules shadow them."
    )
    lines.append("")
    any_unhit = False
    for index in range(rule_count):
        if reference.hits_by_rule[index]:
            continue
        any_unhit = True
        spec = base.opcodes[index]
        lines.append(f"- [{_code(spec.name)} (rule {index + 1})](#{_anchor(index + 1)})")
    if not any_unhit:
        lines.append("None.")
    lines.append("")
    lines.append("### Unnamed special registers")
    lines.append("")
    lines.append(
        "Probe kernels read the following special-register IDs with `get_sr`, but the IDs have no "
        "verified name and print as `sr0xNN`."
    )
    lines.append("")
    sr_kernels = _special_register_kernels(base, reference.hits_by_rule)
    unnamed_ids: List[int] = []
    for sr_id in sorted(sr_kernels):
        if sr_id not in SR_NAMES:
            unnamed_ids.append(sr_id)
    if not unnamed_ids:
        lines.append("None.")
    else:
        lines.append("| ID | probe kernels | example probe |")
        lines.append("|---|---:|---|")
        for sr_id in unnamed_ids:
            lines.append(
                f"| `{sr_id:#04x}` | {len(sr_kernels[sr_id])} | "
                f"{_code(_smallest_kernel(sr_kernels[sr_id]), in_table=True)} |"
            )
    lines.append("")
    lines.append("### Undecoded byte spans")
    lines.append("")
    if not reference.unknown_prefixes:
        lines.append("None: every probe kernel decodes completely.")
    else:
        lines.append("| arch | first 2 bytes | spans | bytes | example probe |")
        lines.append("|---|---|---:|---:|---|")
        for unknown in reference.unknown_prefixes[:MAX_UNKNOWN_PREFIXES]:
            lines.append(
                f"| {_code(unknown.arch, in_table=True)} | {_code(unknown.prefix, in_table=True)} | "
                f"{unknown.spans} | {unknown.byte_count} | {_code(unknown.example, in_table=True)} |"
            )
    lines.append("")
    return lines


def _md_derived(reference: IsaReference) -> List[str]:
    rule_count = len(reference.base.opcodes)
    lines: List[str] = []
    lines.append("## Derived architectures")
    lines.append("")
    lines.append(
        "Each derived profile layers on the base profile through `derive_profile(...)`, "
        "matching any architecture-specific override rules before the inherited rules."
    )
    lines.append("")
    for arch, overrides in reference.derived:
        lines.append(f"### {arch}")
        lines.append("")
        if overrides:
            override_text = f"{_plural(len(overrides), 'architecture-specific override rule')} (matched first)"
        else:
            override_text = "no architecture-specific overrides"
        lines.append(
            f"This profile inherits all {_plural(rule_count, f'{reference.base_arch} rule')} unchanged and "
            f"adds {override_text}."
        )
        lines.append("")
        for spec in overrides:
            lines.append(
                f"- {_code(spec.name)}: {_code(spec.mask.hex())} / {_code(spec.value.hex())}, "
                f"{_length_text(spec)}; {_md(spec.provenance)}"
            )
        if overrides:
            lines.append("")
        if rule_count > 0:
            main_prov = derived_provenance(reference, arch, len(overrides))
            lines.append(f"Provenance: {_md(main_prov)}")
            profile = get_isa(arch)
            special_rules: List[Tuple[str, str]] = []
            for idx, base_spec in enumerate(reference.base.opcodes):
                inherited = profile.opcodes[len(overrides) + idx].provenance
                prefix = f"{base_spec.provenance}; {arch}: "
                if not inherited.startswith(prefix):
                    raise ValueError(
                        f"Derived profile {arch!r} rule {base_spec.name!r} does not extend base provenance"
                    )
                suffix = inherited[len(prefix) :]
                if suffix != main_prov:
                    special_rules.append((base_spec.name, suffix))
            if special_rules:
                lines.append("")
                for rule_name, suffix in special_rules:
                    lines.append(f"- {_rule_link(reference.base, rule_name)}: {_md(suffix)}")
            lines.append("")
    return lines


def render_markdown_sections(
    reference: IsaReference,
    generator: str = "scripts/gen_isa_docs.py",
    corpus_path: str = "docs/data/isa_probes.json",
    edit_notice: bool = True,
) -> Tuple[Tuple[str, str], ...]:
    """Render the Markdown ISA reference as named top-level sections.

    Section keys are ``intro``, ``overview``, ``conventions``, ``corpus``, ``index``,
    ``rules``, ``unknowns``, and ``derived`` (only with derived architectures).

    Args:
        reference: Analyzed probe corpus.
        generator: Command shown in the generated-file banner.
        corpus_path: Repository-relative corpus path shown in the banner.
        edit_notice: Append the maintainer notice against hand edits to the banner.

    Returns:
        ``(key, markdown)`` pairs in document order; each text ends with one newline.

    Raises:
        ValueError: If a derived profile's provenance does not extend the base profile.
    """
    sections: List[Tuple[str, List[str]]] = [
        ("intro", _md_intro(reference, generator, corpus_path, edit_notice)),
        ("overview", _render_overview(reference.base, reference.hits_by_rule)),
        ("conventions", _md_conventions(reference)),
        ("corpus", _md_corpus(reference)),
        ("index", _md_rule_index(reference)),
        ("rules", _md_rules_by_kind(reference)),
        ("unknowns", _md_known_unknowns(reference)),
    ]
    if reference.derived:
        sections.append(("derived", _md_derived(reference)))
    rendered: List[Tuple[str, str]] = []
    for key, lines in sections:
        while lines and lines[-1] == "":
            lines.pop()
        rendered.append((key, "\n".join(lines) + "\n"))
    return tuple(rendered)


def render_isa_markdown(
    kernels: Sequence[ProbeKernel],
    base_arch: str = "applegpu_g15s",
    derived_arches: Sequence[str] = ("applegpu_g15g", "applegpu_g15d", "applegpu_g16g", "applegpu_g16s"),
    generator: str = "scripts/gen_isa_docs.py",
    corpus_path: str = "docs/data/isa_probes.json",
) -> str:
    """Render the Markdown ISA reference.

    Args:
        kernels: Probe kernels re-decoded for examples and coverage.
        base_arch: Architecture whose rules are documented in full.
        derived_arches: Architectures documented as layered on ``base_arch``.
        generator: Command shown in the generated-file banner.
        corpus_path: Repository-relative corpus path shown in the banner.

    Returns:
        Markdown document text terminated by a newline.

    Raises:
        ValueError: If an architecture is unknown or a derived profile does not layer on the base.
    """
    reference = analyze_probe_corpus(kernels, base_arch=base_arch, derived_arches=derived_arches)
    texts: List[str] = []
    for _, text in render_markdown_sections(reference, generator=generator, corpus_path=corpus_path):
        texts.append(text)
    return "\n".join(texts)
