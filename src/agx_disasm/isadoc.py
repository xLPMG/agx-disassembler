"""Generate a human-readable Markdown ISA reference from opcode rules and probe kernels.

Probe kernels are stored as ``_agc.main`` byte slices in a JSON corpus (collected once on a
Metal host) and re-decoded offline with the current :class:`IsaProfile`, so the generated
reference always reflects the decoder that ships in ``src/agx_disasm/isa/``. Operand field
layouts are inferred by flipping each bit of real encodings and comparing the labelled
:attr:`DecodedOperands.fields` of the re-decoded instruction.
"""

from dataclasses import dataclass
import json
from typing import Dict, List, Optional, Sequence, Tuple, get_args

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
from agx_disasm.macho import KernelBinary

CORPUS_FORMAT = 1
MAX_EXAMPLES = 12
MIN_EXAMPLES = 4
MAX_UNKNOWN_PREFIXES = 20
MAX_FIELD_SAMPLES = 48
MAX_FIELD_FORMS = 6
CONTEXT_PADDING = 16
IGNORED_ROLE = "—"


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
    """

    family: str
    name: str
    entry: str
    arch: str
    sha256: str
    main: bytes

    @property
    def label(self) -> str:
        """Return the ``family:name`` probe label."""
        return f"{self.family}:{self.name}"


@dataclass(frozen=True)
class _Hit:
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
    entries: List[Dict[str, str]] = []
    for kernel in ordered:
        entries.append(
            {
                "arch": kernel.arch,
                "entry": kernel.entry,
                "family": kernel.family,
                "main_hex": kernel.main.hex(),
                "name": kernel.name,
                "sha256": kernel.sha256,
            }
        )
    payload = {"format": CORPUS_FORMAT, "kernels": entries}
    return json.dumps(payload, indent=1, sort_keys=True) + "\n"


def load_probe_corpus(text: str) -> Tuple[ProbeKernel, ...]:
    """Parse the JSON probe corpus format.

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
    if "format" not in payload or payload["format"] != CORPUS_FORMAT:
        found = payload["format"] if "format" in payload else None
        raise ValueError(f"Unsupported probe corpus format {found!r} (expected {CORPUS_FORMAT})")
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
        kernels.append(
            ProbeKernel(
                family=fields["family"],
                name=fields["name"],
                entry=fields["entry"],
                arch=fields["arch"],
                sha256=fields["sha256"],
                main=main,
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


def _format_example(hit: _Hit) -> str:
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


def _select_examples(hits: List[_Hit]) -> List[_Hit]:
    """Pick one hit per (subop, length) form, then fill with encodings from unused probes."""
    first_by_form: Dict[Tuple[str, int], _Hit] = {}
    form_counts: Dict[Tuple[str, int], int] = {}
    for hit in hits:
        form = (hit.inst.subop, len(hit.inst.raw))
        if form not in first_by_form:
            first_by_form[form] = hit
            form_counts[form] = 0
        form_counts[form] += 1
    ordered_forms = sorted(first_by_form, key=lambda f: (-form_counts[f], f))
    selected: List[_Hit] = []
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
        role: Human-readable role (e.g. ``"dst[1..4]"``, ``"opcode"``, ``"b.kind"``, ``"—"``).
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
            roles.append("opcode")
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
    kinds. Every non-opcode bit is flipped and the re-decoded fields are compared with the
    original: a single-bit change in a field value yields ``label[k]``; register file or
    register/immediate switches yield ``label.kind``; width changes ``label.width``; added or
    removed fields ``label.present``; plus ``op``, ``sync``, ``sync.raw``, ``text``,
    ``length``, ``rule`` (another rule matches or the encoding becomes invalid), and ``—``
    (ignored by the decoder). Roles that differ between encodings of a form are joined with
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
    base = get_isa(base_arch)
    rule_count = len(base.opcodes)
    hits_by_rule: List[List[_Hit]] = []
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
                hits_by_rule[rule_index].append(_Hit(kernel=kernel, inst=inst))
                probes_by_rule[rule_index].add(kernel.label)

    lines: List[str] = []
    lines.append(f"# Apple GPU compute ISA reference ({base_arch})")
    lines.append("")
    lines.append(
        f"> Generated by {_code(generator)} from `src/agx_disasm/isa/` and {_code(corpus_path)}. "
        "Do not edit by hand; regenerate after changing ISA rules or probes."
    )
    lines.append("")
    lines.append(
        "This reference lists every empirically verified opcode rule in the decoder, with its prefix "
        "bit pattern, length rule, observed sub-operations, inferred operand field layouts, real "
        "encodings taken from compiled differential probes, and the probe evidence (`provenance`) "
        "backing it. Anything not listed "
        "here is undecoded; anything marked *unverified* in provenance is a known gap."
    )
    lines.append("")
    lines.append("## Encoding conventions")
    lines.append("")
    lines.append(f"- Instructions are variable length, aligned to {base.alignment} bytes, and little-endian.")
    lines.append("- Bit `n` is bit `n % 8` of byte `n // 8` (bit 0 = LSB of byte 0), matching `extract_bits`.")
    lines.append(
        "- Rules are tried in the order below and the **first match wins**; narrower masks precede broader ones."
    )
    lines.append("- In prefix patterns, `0`/`1` are fixed bits and `.` bits are operands or unknown.")
    lines.append(
        "- Examples are re-decoded from probe `_agc.main` bytes; `# family:name` names the probe in "
        "[`probes/`](../probes)."
    )
    lines.append("")
    lines.append("### Field tables")
    lines.append("")
    lines.append(
        "Field tables are inferred automatically: every non-opcode bit of up to "
        f"{MAX_FIELD_SAMPLES} distinct probe encodings per form is flipped and the instruction is "
        "re-decoded, comparing the labelled operand fields. A *form* groups encodings by "
        "sub-operation, byte length, and operand kinds (`r` GPR, `u` uniform, `sr` special "
        "register, `imm` immediate or raw control value). Operands are labelled `dst`, then "
        "sources `a`, `b`, `c`, `d` in assembly order (single-source moves use `src`; memory ops "
        "use `data`/`base`/`idx` and atomics use `val`/`base`/`idx`)."
    )
    lines.append("")
    lines.append("| role | meaning |")
    lines.append("|---|---|")
    lines.append("| `opcode` | fixed by the rule's prefix mask |")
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
        f"| {IGNORED_ROLE} | ignored by the decoder: unused or not yet understood (not proven unused) |"
    )
    lines.append("| `p / q` | role differs between encodings of the form (most frequent first) |")
    lines.append("")
    lines.append(
        "These tables describe the decoder's probe-verified model, not independent hardware "
        "ground truth; see each rule's provenance for the evidence."
    )
    lines.append("")

    lines.append("## Probe corpus")
    lines.append("")
    coverage_pct = 100.0
    if total_bytes > 0:
        coverage_pct = 100.0 * total_decoded / total_bytes
    lines.append(
        f"{_plural(len(ordered_kernels), 'probe kernel')}, "
        f"{_plural(total_insts, 'decoded instruction')}, "
        f"{total_decoded}/{total_bytes} bytes decoded ({coverage_pct:.2f}%), "
        f"{_plural(total_unknown_spans, 'unknown span')}, "
        f"{_plural(total_bad_branches, 'invalid branch target')}."
    )
    lines.append("")
    lines.append("| arch | family | kernels | instructions | bytes | coverage | unknown spans |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for key in sorted(coverage_rows):
        row = coverage_rows[key]
        pct = 100.0
        if row[2] > 0:
            pct = 100.0 * row[3] / row[2]
        lines.append(
            f"| {_code(key[0], in_table=True)} | [{_code(key[1], in_table=True)}](../probes/{key[1].split('.')[-1]}.py) | "
            f"{row[0]} | {row[1]} | {row[2]} | {pct:.2f}% | {row[4]} |"
        )
    lines.append("")

    lines.append("## Rule index")
    lines.append("")
    lines.append("| # | rule | kind | length | prefix mask / value | hits | probes | sub-operations |")
    lines.append("|---:|---|---|---|---|---:|---:|---|")
    for index in range(rule_count):
        spec = base.opcodes[index]
        number = index + 1
        subops: List[str] = []
        for hit in hits_by_rule[index]:
            if hit.inst.subop and hit.inst.subop not in subops:
                subops.append(hit.inst.subop)
        subop_text = ", ".join(sorted(subops))
        if subop_text:
            subop_text = _md(subop_text)
        length = str(spec.length) if isinstance(spec.length, int) else "var"
        flag = ""
        if "unverified" in spec.provenance:
            flag = " ⚠"
        lines.append(
            f"| {number} | [{_code(spec.name, in_table=True)}](#{_anchor(number)}){flag} | {spec.kind} | {length} | "
            f"{_code(spec.mask.hex(), in_table=True)} / {_code(spec.value.hex(), in_table=True)} | {len(hits_by_rule[index])} | "
            f"{len(probes_by_rule[index])} | {subop_text} |"
        )
    lines.append("")
    lines.append("⚠ = provenance records unverified bits.")
    lines.append("")

    lines.append("## Rules by kind")
    lines.append("")
    for kind in get_args(OpcodeKind):
        indices: List[int] = []
        for index in range(rule_count):
            if base.opcodes[index].kind == kind:
                indices.append(index)
        if not indices:
            continue
        lines.append(f"### {kind}")
        lines.append("")
        for index in indices:
            spec = base.opcodes[index]
            number = index + 1
            hits = hits_by_rule[index]
            lines.append(f'<a id="{_anchor(number)}"></a>')
            lines.append("")
            lines.append(f"#### {number}. {_code(spec.name)}")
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
                f"- **Probe hits:** {_plural(len(hits), 'instruction')} in {_plural(len(probes_by_rule[index]), 'kernel')}"
            )
            if hits:
                length_counts: Dict[int, int] = {}
                for hit in hits:
                    size = len(hit.inst.raw)
                    if size not in length_counts:
                        length_counts[size] = 0
                    length_counts[size] += 1
                parts: List[str] = []
                for size in sorted(length_counts):
                    parts.append(f"{size} B × {length_counts[size]}")
                lines.append(f"- **Observed lengths:** {', '.join(parts)}")
                subop_counts: Dict[str, int] = {}
                for hit in hits:
                    if not hit.inst.subop:
                        continue
                    if hit.inst.subop not in subop_counts:
                        subop_counts[hit.inst.subop] = 0
                    subop_counts[hit.inst.subop] += 1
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
                encodings: List[bytes] = []
                for hit in hits:
                    encodings.append(hit.inst.raw)
                forms = infer_field_forms(spec, base, encodings)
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
            if hits:
                lines.append("Examples:")
                lines.append("")
                lines.append("```text")
                for hit in _select_examples(hits):
                    lines.append(_format_example(hit).rstrip())
                lines.append("```")
                lines.append("")
            lines.append("Provenance:")
            lines.append("")
            for item in split_provenance(spec.provenance):
                lines.append(f"- {_md(item)}")
            lines.append("")

    lines.append("## Known unknowns")
    lines.append("")
    lines.append("### Rules with unverified bits")
    lines.append("")
    any_unverified = False
    for index in range(rule_count):
        spec = base.opcodes[index]
        for item in split_provenance(spec.provenance):
            if "unverified" not in item:
                continue
            any_unverified = True
            lines.append(f"- [{_code(spec.name)} (rule {index + 1})](#{_anchor(index + 1)}): {_md(item)}")
    if not any_unverified:
        lines.append("None.")
    lines.append("")
    lines.append("### Rules without probe hits")
    lines.append("")
    lines.append(
        "These rules never match inside probe `_agc.main` code: their evidence lies elsewhere "
        "(e.g. preamble padding, external corpora) or they are shadowed by earlier rules."
    )
    lines.append("")
    any_unhit = False
    for index in range(rule_count):
        if hits_by_rule[index]:
            continue
        any_unhit = True
        spec = base.opcodes[index]
        lines.append(f"- [{_code(spec.name)} (rule {index + 1})](#{_anchor(index + 1)})")
    if not any_unhit:
        lines.append("None.")
    lines.append("")
    lines.append("### Undecoded byte spans")
    lines.append("")
    if not unknown_span_counts:
        lines.append("None: every probe kernel decodes completely.")
    else:
        lines.append("| arch | first 2 bytes | spans | bytes | example probe |")
        lines.append("|---|---|---:|---:|---|")
        ordered_keys = sorted(unknown_span_counts, key=lambda k: (-unknown_span_counts[k], k))
        for unknown_key in ordered_keys[:MAX_UNKNOWN_PREFIXES]:
            lines.append(
                f"| {_code(unknown_key[0], in_table=True)} | {_code(unknown_key[1], in_table=True)} | "
                f"{unknown_span_counts[unknown_key]} | {unknown_byte_counts[unknown_key]} | "
                f"{_code(unknown_examples[unknown_key], in_table=True)} |"
            )
    lines.append("")

    if derived_arches:
        lines.append("## Derived architectures")
        lines.append("")
        for arch in derived_arches:
            profile = get_isa(arch)
            overrides = _derived_overrides(profile, base)
            lines.append(f"### {arch}")
            lines.append("")
            if overrides:
                override_text = f"{_plural(len(overrides), 'architecture-specific override rule')} (matched first)"
            else:
                override_text = "no architecture-specific overrides"
            lines.append(f"Inherits all {_plural(rule_count, f'{base_arch} rule')} unchanged, with {override_text}.")
            lines.append("")
            for spec in overrides:
                lines.append(
                    f"- {_code(spec.name)}: {_code(spec.mask.hex())} / {_code(spec.value.hex())}, "
                    f"{_length_text(spec)}; {_md(spec.provenance)}"
                )
            if overrides:
                lines.append("")
            if rule_count > 0:
                inherited = profile.opcodes[len(overrides)].provenance
                base_provenance = base.opcodes[0].provenance
                expected_prefix = f"{base_provenance}; {arch}: "
                if not inherited.startswith(expected_prefix):
                    raise ValueError(
                        f"Derived profile {arch!r} rule 0 provenance does not extend {base_arch!r}"
                    )
                suffix = inherited[len(expected_prefix) :]
                lines.append(f"Provenance: {_md(suffix.strip())}")
                lines.append("")

    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"
