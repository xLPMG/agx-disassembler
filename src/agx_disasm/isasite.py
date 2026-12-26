"""Render the static HTML reference in the style of an architecture reference manual.

The static HTML reference shares its data model and prose with the Markdown reference
(:mod:`agx_disasm.isadoc`). Its overview, conventions, corpus, known unknowns, and derived
architecture pages are converted from the generated Markdown sections. Every opcode rule gets its
own page with a bit-box encoding diagram and field table per inferred form, example encodings,
and provenance.
"""

from dataclasses import dataclass
import html
from importlib import resources
import posixpath
import re
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from agx_disasm import __version__
from agx_disasm.isa import IsaProfile, OpcodeSpec
from agx_disasm.isadoc import (
    FIXED_ROLE,
    IGNORED_ROLE,
    KIND_DESCRIPTIONS,
    MAX_FIELD_FORMS,
    FieldForm,
    FieldRange,
    IsaReference,
    ProbeHit,
    ProbeKernel,
    analyze_probe_corpus,
    join_series,
    render_markdown_sections,
    rule_field_forms,
    rule_has_unverified_bits,
    rule_length_counts,
    rule_subop_counts,
    select_examples,
    split_provenance,
)

REPO_URL = "https://github.com/xLPMG/agx-disassembler"
SITE_TITLE = "AGX compute ISA reference"
# Keep in sync with LICENSE and CITATION.cff.
AUTHOR = "Luca-Philipp Grumbach"
COPYRIGHT_YEAR = "2026"
DOI = "10.5281/zenodo.25418150"
# U+FE0E requests the text glyph, so Windows and Android do not swap in a color emoji that ignores CSS color.
TEXT_WARNING_SIGN = "\u26a0\ufe0e"
ASSET_NAMES = ("style.css", "site.js")
ROW_BITS = 16
CONTROL_ROLES = ("op", "sync", "sync.raw", "text", "length", "rule")

LinkResolver = Callable[[str], str]


def _swatch(css_class: str) -> str:
    return f'<span class="swatch {css_class}"></span>'


DIAGRAM_LAYOUT = (
    "The diagram shows one 16-bit halfword per row, starting with bits 15..0, with the highest bit on the "
    "left and a narrow gap between the two bytes of each row."
)
FORM_CAPTION = (
    f"{DIAGRAM_LAYOUT} Fixed prefix bits print their value, and every other cell names its field. A "
    "<code>+N</code> marker counts further fields that the same bits affect. The bar under each cell marks "
    f"the role: {_swatch('f-fixed')}fixed prefix bits (opcode and constant bits matched by the rule), "
    f"{_swatch('f-operand')}operand fields, "
    f"{_swatch('f-control')}control bits (sub-operation, sync, printed text, length, or rule selection), "
    f"{_swatch('f-mixed')}bits whose role differs between encodings, and {_swatch('f-ignored')}bits that "
    "leave the decoded instruction unchanged. The table below the diagram lists the bit range and role of "
    "each field."
)
PREFIX_CAPTION = (
    f"{DIAGRAM_LAYOUT} {_swatch('f-fixed')}Cells with a value are fixed prefix bits, and "
    f"{_swatch('f-free')}blank cells are operands or unknown bits."
)


@dataclass(frozen=True)
class _ProsePage:
    path: str
    nav_label: str
    sections: Tuple[Tuple[str, int], ...]


def slugify(text: str) -> str:
    """Return a GitHub-style heading anchor for ``text``.

    Args:
        text: Heading text, possibly containing inline Markdown.

    Returns:
        Lowercase anchor with punctuation removed and spaces replaced by hyphens.
    """
    plain = re.sub(r"[^\w\- ]", "", text.lower())
    return plain.replace(" ", "-")


def rule_slugs(profile: IsaProfile) -> Tuple[str, ...]:
    """Return one page slug per rule of ``profile``.

    Unique rule names map to themselves; repeated names get ``-2``, ``-3``, ... suffixes in
    matching order (e.g. ``mov``, ``mov-2``).

    Args:
        profile: ISA profile whose rules get pages.

    Returns:
        Slugs in rule order.
    """
    seen: Dict[str, int] = {}
    slugs: List[str] = []
    for spec in profile.opcodes:
        base = re.sub(r"[^a-z0-9_\-]", "-", spec.name.lower())
        if base not in seen:
            seen[base] = 0
        seen[base] += 1
        if seen[base] == 1:
            slugs.append(base)
        else:
            slugs.append(f"{base}-{seen[base]}")
    return tuple(slugs)


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _find_link_end(text: str, start: int) -> Optional[Tuple[int, int]]:
    """Return ``(label_end, href_end)`` indices for a ``[label](href)`` link starting at ``start``."""
    depth = 0
    index = start
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "`":
            close = text.find("`", index + 1)
            if close == -1:
                return None
            index = close + 1
            continue
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                if index + 1 < len(text) and text[index + 1] == "(":
                    href_end = text.find(")", index + 2)
                    if href_end == -1:
                        return None
                    return (index, href_end)
                return None
        index += 1
    return None


def inline_markdown_to_html(text: str, resolve_link: LinkResolver) -> str:
    """Convert the inline Markdown subset emitted by :mod:`agx_disasm.isadoc` to HTML.

    Supports backslash escapes, code spans, ``**strong**``, ``*emphasis*``, ``[label](href)``
    links, and the ``&lt;``/``&gt;`` entities produced by the Markdown escaper.

    Args:
        text: Inline Markdown text.
        resolve_link: Maps a Markdown link target to an HTML ``href``.

    Returns:
        HTML fragment.
    """
    out: List[str] = []
    strong = False
    emphasis = False
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            out.append(_esc(text[index + 1]))
            index += 2
            continue
        if char == "`":
            close = text.find("`", index + 1)
            if close != -1:
                out.append(f"<code>{_esc(text[index + 1 : close])}</code>")
                index = close + 1
                continue
        if char == "[":
            ends = _find_link_end(text, index)
            if ends is not None:
                label = inline_markdown_to_html(text[index + 1 : ends[0]], resolve_link)
                href = resolve_link(text[ends[0] + 2 : ends[1]])
                out.append(f'<a href="{_esc(href)}">{label}</a>')
                index = ends[1] + 1
                continue
        if text.startswith("**", index):
            out.append("</strong>" if strong else "<strong>")
            strong = not strong
            index += 2
            continue
        if char == "*":
            out.append("</em>" if emphasis else "<em>")
            emphasis = not emphasis
            index += 1
            continue
        if char == "&":
            entity = re.match(r"&(lt|gt|amp|quot);", text[index:])
            if entity is not None:
                out.append(entity.group(0))
                index += len(entity.group(0))
                continue
        out.append(_esc(char))
        index += 1
    if emphasis:
        out.append("</em>")
    if strong:
        out.append("</strong>")
    return "".join(out)


def _split_table_row(line: str) -> List[str]:
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    cells: List[str] = []
    current: List[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body) and body[index + 1] == "|":
            current.append("|")
            index += 2
            continue
        if char == "|":
            cells.append("".join(current).strip())
            current = []
            index += 1
            continue
        current.append(char)
        index += 1
    cells.append("".join(current).strip())
    return cells


def _is_block_start(line: str) -> bool:
    if line.startswith("```") or line.startswith("> ") or line.startswith("- ") or line.startswith("|"):
        return True
    if line.startswith("<a id="):
        return True
    return re.match(r"#{1,6} ", line) is not None


def markdown_to_html(text: str, resolve_link: LinkResolver, heading_shift: int = 0) -> str:
    """Convert the block Markdown subset emitted by :mod:`agx_disasm.isadoc` to HTML.

    Supports ATX headings (with GitHub-style ``id`` anchors), paragraphs, block quotes, flat
    bullet lists, pipe tables with column alignment, fenced code blocks, and raw ``<a id>`` lines.

    Args:
        text: Markdown document or section.
        resolve_link: Maps a Markdown link target to an HTML ``href``.
        heading_shift: Number of levels to promote headings by (``##`` becomes ``h1`` with 1).

    Returns:
        HTML fragment.
    """
    lines = text.split("\n")
    out: List[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue
        if line.startswith("```"):
            code: List[str] = []
            index += 1
            while index < len(lines) and not lines[index].startswith("```"):
                code.append(lines[index])
                index += 1
            index += 1
            out.append(f"<pre><code>{_esc(chr(10).join(code))}</code></pre>")
            continue
        heading = re.match(r"(#{1,6}) (.*)$", line)
        if heading is not None:
            level = max(1, len(heading.group(1)) - heading_shift)
            content = heading.group(2)
            out.append(
                f'<h{level} id="{slugify(content)}">{inline_markdown_to_html(content, resolve_link)}</h{level}>'
            )
            index += 1
            continue
        if line.startswith("<a id="):
            out.append(line)
            index += 1
            continue
        if line.startswith("> "):
            quoted: List[str] = []
            while index < len(lines) and lines[index].startswith("> "):
                quoted.append(lines[index][2:])
                index += 1
            out.append(f"<blockquote><p>{inline_markdown_to_html(' '.join(quoted), resolve_link)}</p></blockquote>")
            continue
        if line.startswith("- "):
            out.append("<ul>")
            while index < len(lines) and lines[index].startswith("- "):
                out.append(f"<li>{inline_markdown_to_html(lines[index][2:], resolve_link)}</li>")
                index += 1
            out.append("</ul>")
            continue
        if line.startswith("|"):
            rows: List[str] = []
            while index < len(lines) and lines[index].startswith("|"):
                rows.append(lines[index])
                index += 1
            out.append(_table_to_html(rows, resolve_link))
            continue
        paragraph: List[str] = []
        while index < len(lines) and lines[index].strip() and not _is_block_start(lines[index]):
            paragraph.append(lines[index])
            index += 1
        out.append(f"<p>{inline_markdown_to_html(' '.join(paragraph), resolve_link)}</p>")
    return "\n".join(out)


def _table_to_html(rows: List[str], resolve_link: LinkResolver) -> str:
    header = _split_table_row(rows[0])
    aligns: List[str] = []
    body_rows = rows[1:]
    if body_rows and re.match(r"^\|?\s*:?-{3,}", body_rows[0]):
        for cell in _split_table_row(body_rows[0]):
            if cell.endswith(":"):
                aligns.append("num")
            else:
                aligns.append("")
        body_rows = body_rows[1:]
    out: List[str] = ['<div class="table-wrap"><table>', "<thead><tr>"]
    for column in range(len(header)):
        out.append(f"<th{_align_attr(aligns, column)}>{inline_markdown_to_html(header[column], resolve_link)}</th>")
    out.append("</tr></thead>")
    out.append("<tbody>")
    for row in body_rows:
        cells = _split_table_row(row)
        out.append("<tr>")
        for column in range(len(cells)):
            out.append(f"<td{_align_attr(aligns, column)}>{inline_markdown_to_html(cells[column], resolve_link)}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def _align_attr(aligns: List[str], column: int) -> str:
    if column < len(aligns) and aligns[column]:
        return f' class="{aligns[column]}"'
    return ""


def _heading_anchors(markdown: str) -> List[str]:
    anchors: List[str] = []
    in_code = False
    for line in markdown.split("\n"):
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        heading = re.match(r"(#{1,6}) (.*)$", line)
        if heading is not None:
            anchors.append(slugify(heading.group(2)))
    return anchors


def _relative(from_path: str, to_target: str) -> str:
    if "#" in to_target:
        target_path, fragment = to_target.split("#", 1)
        fragment = "#" + fragment
    else:
        target_path = to_target
        fragment = ""
    if target_path == from_path:
        if fragment:
            return fragment
        return posixpath.basename(from_path)
    return posixpath.relpath(target_path, posixpath.dirname(from_path) or ".") + fragment


def _repo_link(repo_url: str, path: str) -> str:
    if posixpath.splitext(path)[1]:
        return f"{repo_url}/blob/main/{path}"
    return f"{repo_url}/tree/main/{path}"


def _role_class(role: str) -> str:
    if role == FIXED_ROLE:
        return "f-fixed"
    if role == IGNORED_ROLE:
        return "f-ignored"
    if " / " in role:
        return "f-mixed"
    for part in role.split(", "):
        if part not in CONTROL_ROLES:
            return "f-operand"
    return "f-control"


def _describe_role_part(part: str) -> str:
    controls = {
        "op": "changes the sub-operation",
        "sync": "changes decoded wait or scoreboard info",
        "sync.raw": "changes only raw unverified sync bits",
        "text": "changes only the printed text (an unlabelled flag)",
        "length": "changes the instruction length",
        "rule": "another rule matches first, or the encoding becomes invalid",
    }
    if part in controls:
        return controls[part]
    indexed = re.match(r"^(.+)\[(\d+)(?:\.\.(\d+))?\]$", part)
    if indexed is not None:
        if indexed.group(3) is None:
            return f"bit {indexed.group(2)} of {indexed.group(1)}"
        return f"bits {indexed.group(2)}..{indexed.group(3)} of {indexed.group(1)}"
    if part.endswith(".kind"):
        return f"switches {part[:-5]} between register files or register and immediate"
    if part.endswith(".width"):
        return f"changes the bit width or vector count of {part[:-6]}"
    if part.endswith(".present"):
        return f"adds or removes {part[:-8]}"
    return f"changes several bits of {part}"


def describe_role(role: str) -> str:
    """Describe an inferred field role in words.

    Args:
        role: :attr:`FieldRange.role` text (e.g. ``"dst[1..4]"`` or ``"a.kind, b[0]"``).

    Returns:
        Plain-text description.
    """
    if role == FIXED_ROLE:
        return "matched by the rule's prefix mask (includes opcode bits and bits observed with only one value)"
    if role == IGNORED_ROLE:
        return "leaves the decoded instruction unchanged (unused, not yet understood, or an unmasked opcode or flag bit)"
    if " / " in role:
        return "role differs between encodings of the form (most frequent first)"
    parts: List[str] = []
    for part in role.split(", "):
        parts.append(_describe_role_part(part))
    return "; ".join(parts)


def _fixed_bits(spec: OpcodeSpec, lo: int, hi: int) -> Optional[str]:
    """Return fixed prefix bit values for ``lo..hi`` MSB first, or None if any bit is not fixed."""
    chars: List[str] = []
    for bit in range(hi, lo - 1, -1):
        byte_index = bit // 8
        if byte_index >= len(spec.mask) or not (spec.mask[byte_index] >> (bit % 8)) & 1:
            return None
        chars.append(str((spec.value[byte_index] >> (bit % 8)) & 1))
    return "".join(chars)


def _prefix_ranges(spec: OpcodeSpec) -> Tuple[FieldRange, ...]:
    fixed: List[bool] = []
    for bit in range(len(spec.mask) * 8):
        fixed.append(((spec.mask[bit // 8] >> (bit % 8)) & 1) == 1)
    ranges: List[FieldRange] = []
    start = 0
    for bit in range(1, len(fixed) + 1):
        if bit < len(fixed) and fixed[bit] == fixed[start]:
            continue
        role = FIXED_ROLE if fixed[start] else ""
        ranges.append(FieldRange(lo=start, hi=bit - 1, role=role))
        start = bit
    return tuple(ranges)


def _cell_label_html(role: str) -> str:
    """Return the diagram label of a role: field names without bit indices, at most two lines."""
    if role == IGNORED_ROLE or not role:
        return _esc(role)
    names: List[str] = []
    for alternative in role.split(" / "):
        for part in alternative.split(", "):
            name = re.sub(r"\[[0-9.]+\]$", "", part)
            if name not in names:
                names.append(name)
    lines: List[str] = [_esc(names[0])]
    if len(names) == 2:
        lines.append(_esc(names[1]))
    elif len(names) > 2:
        lines.append(f'<span class="more">+{len(names) - 1}</span>')
    return "<br>".join(lines)


def _diagram_cell(css_class: str, span: int, title: str, label_html: str) -> str:
    span_attr = f' colspan="{span}"' if span > 1 else ""
    return f'<td class="{css_class}"{span_attr} title="{_esc(title)}">{label_html}</td>'


def encoding_diagram(spec: OpcodeSpec, bit_count: int, ranges: Sequence[FieldRange]) -> str:
    """Render an encoding diagram, 16 bits per row with the highest bit on the left.

    Each row is one little-endian halfword, starting with bits 15..0, so the first row holds the
    leading prefix bits. A narrow gap column separates the two bytes of a row. Fixed prefix bits print
    their value in individual cells; every other range spans one cell labelled with its field
    names and marked with a role bar.

    Args:
        spec: Opcode rule supplying fixed bit values.
        bit_count: Number of instruction bits to draw.
        ranges: Ordered bit ranges covering ``0..bit_count-1``.

    Returns:
        HTML ``<table>`` wrapped in a scroll container.
    """
    out: List[str] = ['<div class="encoding-wrap"><table class="encoding">']
    row_count = (bit_count + ROW_BITS - 1) // ROW_BITS
    for row in range(row_count):
        row_lo = row * ROW_BITS
        row_hi = min(bit_count, row_lo + ROW_BITS) - 1
        split = row_lo + 8
        has_gap = row_hi >= split
        out.append('<tr class="bitnum">')
        pad = row_lo + ROW_BITS - 1 - row_hi
        if pad > 0:
            out.append(f'<td class="pad" colspan="{pad + 1}"></td>')
        for bit in range(row_hi, row_lo - 1, -1):
            out.append(f"<td>{bit}</td>")
            if has_gap and bit == split:
                out.append('<td class="byte-gap"></td>')
        out.append("</tr>")
        out.append('<tr class="cells">')
        if pad > 0:
            out.append(f'<td class="pad" colspan="{pad + 1}"></td>')
        gap_done = not has_gap
        for field_range in reversed(ranges):
            lo = max(field_range.lo, row_lo)
            hi = min(field_range.hi, row_hi)
            if lo > hi:
                continue
            if not gap_done and hi < split:
                out.append('<td class="byte-gap"></td>')
                gap_done = True
            fixed = None
            if field_range.role == FIXED_ROLE:
                fixed = _fixed_bits(spec, lo, hi)
            if fixed is not None:
                for offset in range(len(fixed)):
                    bit = hi - offset
                    if not gap_done and bit < split:
                        out.append('<td class="byte-gap"></td>')
                        gap_done = True
                    out.append(_diagram_cell("f-fixed", 1, f"bit {bit}: fixed {fixed[offset]}", fixed[offset]))
                continue
            span = hi - lo + 1
            if not gap_done and lo < split:
                span += 1
                gap_done = True
            bits = f"bit {lo}" if lo == hi else f"bits {hi}..{lo}"
            if field_range.role:
                css_class = _role_class(field_range.role)
                title = f"{bits}: {field_range.role}"
            else:
                css_class = "f-free"
                title = f"{bits}: operand or unknown"
            out.append(_diagram_cell(css_class, span, title, _cell_label_html(field_range.role)))
        out.append("</tr>")
    out.append("</table></div>")
    return "".join(out)


def _field_table(spec: OpcodeSpec, ranges: Sequence[FieldRange]) -> str:
    out: List[str] = [
        '<div class="table-wrap"><table class="fields">',
        "<thead><tr><th>bits</th><th>field</th><th>meaning</th></tr></thead><tbody>",
    ]
    for field_range in ranges:
        bits = str(field_range.lo) if field_range.lo == field_range.hi else f"{field_range.lo}..{field_range.hi}"
        meaning = describe_role(field_range.role)
        if field_range.role == FIXED_ROLE:
            fixed = _fixed_bits(spec, field_range.lo, field_range.hi)
            if fixed is not None:
                meaning = f"matched prefix: <code>{fixed}</code> (MSB first)"
            out.append(
                f'<tr class="fixed-row"><td>{bits}</td><td><code>{FIXED_ROLE}</code></td><td>{meaning}</td></tr>'
            )
            continue
        role_html = _esc(field_range.role)
        if field_range.role != IGNORED_ROLE:
            role_html = f"<code>{role_html}</code>"
        out.append(
            f'<tr><td>{bits}</td><td><span class="swatch {_role_class(field_range.role)}"></span>{role_html}</td>'
            f"<td>{_esc(meaning)}</td></tr>"
        )
    out.append("</tbody></table></div>")
    return "".join(out)


class _SiteBuilder:
    def __init__(
        self,
        reference: IsaReference,
        generator: str,
        corpus_path: str,
        repo_url: str,
    ) -> None:
        self.reference = reference
        self.generator = generator
        self.repo_url = repo_url
        self.sections: Dict[str, str] = {}
        for key, text in render_markdown_sections(
            reference, generator=generator, corpus_path=corpus_path, edit_notice=False
        ):
            self.sections[key] = text
        self.slugs = rule_slugs(reference.base)
        self.families: Set[str] = set()
        for row in reference.coverage:
            self.families.add(row.family)
        prose: List[_ProsePage] = [
            _ProsePage("index.html", "Introduction", (("intro", 0), ("index", 0))),
            _ProsePage("overview.html", "Architecture overview", (("overview", 1),)),
            _ProsePage("conventions.html", "Encoding conventions", (("conventions", 1),)),
            _ProsePage("corpus.html", "Probe corpus", (("corpus", 1),)),
            _ProsePage("unknowns.html", "Known unknowns", (("unknowns", 1),)),
        ]
        if "derived" in self.sections:
            prose.append(_ProsePage("derived.html", "Derived architectures", (("derived", 1),)))
        self.prose = tuple(prose)
        self.anchors: Dict[str, str] = {}
        for page in self.prose:
            for key, _ in page.sections:
                for anchor in _heading_anchors(self.sections[key]):
                    self.anchors[anchor] = f"{page.path}#{anchor}"
        for index in range(len(self.slugs)):
            self.anchors[f"rule-{index + 1}"] = self.rule_path(index)

    def rule_path(self, index: int) -> str:
        return f"rules/{self.slugs[index]}.html"

    def resolver(self, page_path: str) -> LinkResolver:
        def resolve(href: str) -> str:
            if href.startswith("#"):
                anchor = href[1:]
                if anchor in self.anchors:
                    return _relative(page_path, self.anchors[anchor])
                return href
            if href.startswith("../"):
                return _repo_link(self.repo_url, href[3:])
            return href

        return resolve

    def link_probes(self, escaped: str) -> str:
        def replace(match: "re.Match[str]") -> str:
            family = match.group(0)
            if family not in self.families:
                return family
            url = _repo_link(self.repo_url, f"probes/{family.split('.')[-1]}.py")
            return f'<a href="{_esc(url)}">{family}</a>'

        return re.sub(r"\bprobes\.[a-z0-9_]+", replace, escaped)

    def sidebar(self, page_path: str) -> str:
        base = self.reference.base
        out: List[str] = ['<nav class="sidebar" aria-label="Reference contents">']
        out.append('<div class="sidebar-group"><h2>Reference</h2><ul>')
        for page in self.prose:
            current = ' aria-current="page"' if page.path == page_path else ""
            out.append(f'<li><a href="{_esc(_relative(page_path, page.path))}"{current}>{_esc(page.nav_label)}</a></li>')
        out.append("</ul></div>")
        out.append(
            '<input type="search" id="rule-filter" placeholder="Filter rules (press /)" '
            'aria-label="Filter rules" autocomplete="off">'
        )
        for kind in KIND_DESCRIPTIONS:
            indices: List[int] = []
            for index in range(len(base.opcodes)):
                if base.opcodes[index].kind == kind:
                    indices.append(index)
            if not indices:
                continue
            out.append(f'<div class="sidebar-group rule-group"><h2>{_esc(kind)}</h2><ul class="rule-list">')
            for index in indices:
                spec = base.opcodes[index]
                path = self.rule_path(index)
                current = ' aria-current="page"' if path == page_path else ""
                search = [spec.name, spec.kind, str(index + 1)]
                for subop in rule_subop_counts(self.reference.hits_by_rule[index]):
                    search.append(subop)
                flag = ""
                if rule_has_unverified_bits(spec):
                    flag = '<span class="flag" title="rule summary or provenance records unverified bits or semantics">⚠</span>'
                out.append(
                    f'<li data-search="{_esc(" ".join(search).lower())}"><a href="{_esc(_relative(page_path, path))}"{current}>'
                    f'<span class="num">{index + 1}</span><code>{_esc(spec.name)}</code>{flag}</a></li>'
                )
            out.append("</ul></div>")
        out.append("</nav>")
        return "".join(out)

    def page(self, page_path: str, title: str, body: str) -> str:
        root = _relative(page_path, "index.html")
        root_dir = posixpath.dirname(root)
        prefix = f"{root_dir}/" if root_dir else ""
        arches = ", ".join(self.reference.arches)
        return (
            "<!DOCTYPE html>\n"
            '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f'<meta name="author" content="{AUTHOR}">\n'
            f"<title>{_esc(title)} · {SITE_TITLE}</title>\n"
            f'<meta name="description" content="{_esc(f"Probe-verified Apple GPU compute ISA reference ({arches})")}">\n'
            f'<link rel="stylesheet" href="{prefix}style.css">\n'
            f'<script src="{prefix}site.js" defer></script>\n'
            "</head>\n<body>\n"
            '<header class="topbar">'
            f'<a class="brand" href="{_esc(root)}">{SITE_TITLE}</a>'
            f'<span class="arches">{_esc(arches)}</span>'
            f'<a class="repo" href="{_esc(self.repo_url)}">GitHub</a>'
            "</header>\n"
            '<div class="layout">\n'
            f"{self.sidebar(page_path)}\n"
            f'<main class="content">\n{body}\n'
            '<footer class="footer">'
            f"<p>Generated by <code>{_esc(self.generator)}</code> from agx-disassembler {_esc(__version__)}. "
            "Every rule, field, and example comes from compiled differential probes. "
            f'<a href="{_esc(_relative(page_path, "conventions.html"))}">Encoding conventions</a> describes the '
            "bit numbering and the field inference.</p>"
            f"<p>© {COPYRIGHT_YEAR} {AUTHOR}. Released under the "
            f'<a href="{_esc(self.repo_url + "/blob/main/LICENSE")}">MIT License</a>. '
            f'Cite as <a href="https://doi.org/{DOI}">doi:{DOI}</a>.</p>'
            "<p>Apple, Apple silicon, and Metal are trademarks of Apple Inc. This project is not affiliated with "
            "or endorsed by Apple.</p>"
            "</footer>\n"
            "</main>\n</div>\n</body>\n</html>\n"
        ).replace("⚠", TEXT_WARNING_SIGN)

    def prose_page(self, page: _ProsePage) -> str:
        parts: List[str] = []
        for key, shift in page.sections:
            parts.append(markdown_to_html(self.sections[key], self.resolver(page.path), heading_shift=shift))
        return self.page(page.path, page.nav_label, "\n".join(parts))

    def rule_page(self, index: int) -> str:
        reference = self.reference
        base = reference.base
        spec = base.opcodes[index]
        number = index + 1
        path = self.rule_path(index)
        hits = reference.hits_by_rule[index]
        forms = rule_field_forms(reference, index)
        out: List[str] = []
        out.append(
            f'<nav class="breadcrumbs"><a href="{_esc(_relative(path, "index.html"))}#rule-index">Rule index</a>'
            f" / {_esc(spec.kind)} / rule {number}</nav>"
        )
        flag = ""
        if rule_has_unverified_bits(spec):
            flag = ' <span class="flag" title="rule summary or provenance records unverified bits or semantics">⚠</span>'
        out.append(f"<h1><code>{_esc(spec.name)}</code>{flag}</h1>")
        if isinstance(spec.length, int):
            length_text = f"{spec.length}-byte"
        else:
            length_text = "variable-length"
        if spec.summary:
            out.append(f'<p class="lead">{_esc(spec.summary)}</p>')
            out.append(
                f"<p>The decoder tries this {length_text} <code>{_esc(spec.kind)}</code> rule at "
                f"position {number} of {len(base.opcodes)} in matching order. "
                f"The <code>{_esc(spec.kind)}</code> rules decode {_esc(KIND_DESCRIPTIONS[spec.kind])}.</p>"
            )
        else:
            out.append(
                f'<p class="lead">The decoder tries this {length_text} <code>{_esc(spec.kind)}</code> rule at '
                f"position {number} of {len(base.opcodes)} in matching order.</p>"
            )
            out.append(f"<p>The <code>{_esc(spec.kind)}</code> rules decode {_esc(KIND_DESCRIPTIONS[spec.kind])}.</p>")
        if spec.note:
            out.append(f"<p>{_esc(spec.note)}</p>")
        if forms:
            form_links: List[str] = []
            for form_index in range(len(forms)):
                form_links.append(f'<a href="#form-{form_index + 1}"><code>{_esc(forms[form_index].key)}</code></a>')
            conventions = _esc(_relative(path, "conventions.html#field-tables"))
            if len(forms) == 1:
                out.append(f'<p>All probe encodings of this rule share one <a href="{conventions}">form</a>: {form_links[0]}.</p>')
            elif len(forms) <= MAX_FIELD_FORMS:
                out.append(
                    f'<p>The probe encodings of this rule fall into {len(forms)} <a href="{conventions}">forms</a>, '
                    f"which group encodings by sub-operation, byte length, and operand kinds: "
                    f"{join_series(form_links)}.</p>"
                )
            else:
                out.append(
                    f'<p>The probe encodings of this rule fall into {len(forms)} <a href="{conventions}">forms</a>, '
                    "which group encodings by sub-operation, byte length, and operand kinds. The page shows the "
                    f"{MAX_FIELD_FORMS} most frequent forms in full and collapses the remaining "
                    f"{len(forms) - MAX_FIELD_FORMS}.</p>"
                )
        out.append(self.facts(index, hits))
        for arch, overrides in reference.derived:
            for override in overrides:
                if override.name == spec.name:
                    out.append(
                        f'<aside class="callout"><strong>Override on <code>{_esc(arch)}</code>:</strong> the rule '
                        f"<code>{_esc(override.mask.hex())}</code> / <code>{_esc(override.value.hex())}</code> "
                        f"matches before this rule. {self.link_probes(_esc(override.provenance))}</aside>"
                    )
        if forms:
            for form_index in range(len(forms)):
                if form_index == MAX_FIELD_FORMS:
                    remaining = len(forms) - MAX_FIELD_FORMS
                    out.append(f'<details class="more-forms"><summary>Remaining forms ({remaining})</summary>')
                out.append(self.form_section(spec, forms[form_index], form_index + 1))
            if len(forms) > MAX_FIELD_FORMS:
                out.append("</details>")
        else:
            out.append('<h2 id="prefix-pattern">Prefix pattern</h2>')
            out.append(
                "<p>The generator infers no field layout for this rule because no probe kernel exercises the "
                "rule. The diagram shows the fixed prefix bits that select the rule.</p>"
            )
            out.append(
                f"<figure>{encoding_diagram(spec, len(spec.mask) * 8, _prefix_ranges(spec))}"
                f"<figcaption>{PREFIX_CAPTION}</figcaption></figure>"
            )
        if hits:
            out.append('<h2 id="examples">Examples</h2>')
            out.append(
                "<p>Each example re-decodes a real encoding from the <code>_agc.main</code> code of a probe "
                "kernel. The probe column links to the Metal source of the probe family.</p>"
            )
            out.append(self.examples_table(select_examples(hits)))
        out.append('<h2 id="provenance">Provenance</h2>')
        out.append(
            "<p>Each item names the probe family, script, or check that verifies this rule. "
            "Items that record unverified bits are highlighted.</p>"
        )
        out.append("<ul class=\"provenance\">")
        for item in split_provenance(spec.provenance):
            css = ' class="unverified"' if "unverified" in item else ""
            out.append(f"<li{css}>{self.link_probes(_esc(item))}</li>")
        out.append("</ul>")
        out.append(self.pager(index))
        return self.page(path, spec.name, "\n".join(out))

    def facts(self, index: int, hits: Sequence[ProbeHit]) -> str:
        spec = self.reference.base.opcodes[index]
        rows: List[Tuple[str, str]] = []
        rows.append(("Kind", f"<code>{_esc(spec.kind)}</code>"))
        if isinstance(spec.length, int):
            rows.append(("Length", f"{spec.length} bytes"))
        else:
            name = getattr(spec.length, "__name__", "callable")
            rows.append(("Length", f"variable, computed by <code>{_esc(name)}</code>"))
        rows.append(
            (
                "Prefix mask / value",
                f"<code>{_esc(spec.mask.hex())}</code> / <code>{_esc(spec.value.hex())}</code>",
            )
        )
        decodes: List[str] = []
        if spec.decode_operands is not None:
            decodes.append("operands")
        if spec.decode_branch_target is not None:
            decodes.append("branch target")
        if decodes:
            rows.append(("Decodes", ", ".join(decodes)))
        kernel_count = len(self.reference.probes_by_rule[index])
        rows.append(
            (
                "Probe hits",
                f"{len(hits)} instruction{'' if len(hits) == 1 else 's'} in "
                f"{kernel_count} kernel{'' if kernel_count == 1 else 's'}",
            )
        )
        if hits:
            length_counts = rule_length_counts(hits)
            parts: List[str] = []
            for size in sorted(length_counts):
                parts.append(f"{size} B × {length_counts[size]}")
            rows.append(("Observed lengths", ", ".join(parts)))
            subop_counts = rule_subop_counts(hits)
            if subop_counts:
                ordered = sorted(subop_counts, key=lambda s: (-subop_counts[s], s))
                parts = []
                for subop in ordered:
                    parts.append(f"<code>{_esc(subop)}</code> × {subop_counts[subop]}")
                rows.append(("Sub-operations", ", ".join(parts)))
        out: List[str] = ['<dl class="facts">']
        for label, value in rows:
            out.append(f"<dt>{label}</dt><dd>{value}</dd>")
        out.append("</dl>")
        return "".join(out)

    def form_section(self, spec: OpcodeSpec, form: FieldForm, number: int) -> str:
        if form.encodings == 1:
            sample_text = "the single probe encoding"
        elif form.encodings == 2:
            sample_text = "both probe encodings"
        elif form.sampled != form.encodings:
            sample_text = f"{form.sampled} of the {form.encodings} probe encodings"
        else:
            sample_text = f"all {form.encodings} probe encodings"
        return (
            f'<section class="form"><h2 id="form-{number}"><code>{_esc(form.key)}</code></h2>'
            f'<p class="form-meta">The generator infers the field roles by flipping the bits of {sample_text} '
            "in this form.</p>"
            f"<figure>{encoding_diagram(spec, form.length * 8, form.ranges)}"
            f"<figcaption>{FORM_CAPTION}</figcaption></figure>"
            f"{_field_table(spec, form.ranges)}</section>"
        )

    def examples_table(self, hits: Sequence[ProbeHit]) -> str:
        out: List[str] = [
            '<div class="table-wrap"><table class="examples">',
            "<thead><tr><th>encoding</th><th>assembly</th><th>probe</th></tr></thead><tbody>",
        ]
        for hit in hits:
            inst = hit.inst
            text = inst.mnemonic
            if inst.operands:
                text = f"{text} {inst.operands}"
            note = ""
            if inst.note:
                note = f' <span class="comment">; {_esc(inst.note)}</span>'
            probe = _esc(hit.kernel.label)
            if hit.kernel.family in self.families:
                url = _repo_link(self.repo_url, f"probes/{hit.kernel.family.split('.')[-1]}.py")
                probe = f'<a href="{_esc(url)}">{probe}</a>'
            out.append(
                f"<tr><td><code>{_esc(inst.raw.hex())}</code></td><td><code>{_esc(text)}</code>{note}</td>"
                f"<td>{probe}</td></tr>"
            )
        out.append("</tbody></table></div>")
        return "".join(out)

    def pager(self, index: int) -> str:
        base = self.reference.base
        path = self.rule_path(index)
        out: List[str] = ['<nav class="pager" aria-label="Adjacent rules">']
        if index > 0:
            href = _relative(path, self.rule_path(index - 1))
            out.append(f'<a class="prev" href="{_esc(href)}">← <code>{_esc(base.opcodes[index - 1].name)}</code></a>')
        else:
            out.append("<span></span>")
        if index + 1 < len(base.opcodes):
            href = _relative(path, self.rule_path(index + 1))
            out.append(f'<a class="next" href="{_esc(href)}"><code>{_esc(base.opcodes[index + 1].name)}</code> →</a>')
        out.append("</nav>")
        return "".join(out)


def read_site_asset(name: str) -> str:
    """Return the text of a bundled site asset.

    Args:
        name: Asset file name from :data:`ASSET_NAMES`.

    Returns:
        Asset text.

    Raises:
        ValueError: If ``name`` is not a bundled asset.
    """
    if name not in ASSET_NAMES:
        raise ValueError(f"Unknown site asset {name!r} (expected one of {', '.join(ASSET_NAMES)})")
    return resources.files("agx_disasm").joinpath("site_assets").joinpath(name).read_text(encoding="utf-8")


def render_isa_site(
    kernels: Sequence[ProbeKernel],
    base_arch: str = "applegpu_g15s",
    derived_arches: Sequence[str] = ("applegpu_g15g", "applegpu_g15d", "applegpu_g16g", "applegpu_g16s"),
    generator: str = "scripts/gen_isa_docs.py --site",
    corpus_path: str = "docs/data/isa_probes.json",
    repo_url: str = REPO_URL,
) -> Dict[str, str]:
    """Render the static HTML reference.

    Args:
        kernels: Probe kernels re-decoded for examples and coverage.
        base_arch: Architecture whose rules are documented in full.
        derived_arches: Architectures documented as layered on ``base_arch``.
        generator: Command shown in the banner and page footers.
        corpus_path: Repository-relative corpus path shown in the banner.
        repo_url: Repository URL used for probe source and repository file links.

    Returns:
        ``{relative path: file text}`` for every page and asset, using ``/`` separators.

    Raises:
        ValueError: If an architecture is unknown or a derived profile does not layer on the base.
    """
    reference = analyze_probe_corpus(kernels, base_arch=base_arch, derived_arches=derived_arches)
    builder = _SiteBuilder(reference, generator=generator, corpus_path=corpus_path, repo_url=repo_url)
    files: Dict[str, str] = {}
    for page in builder.prose:
        files[page.path] = builder.prose_page(page)
    for index in range(len(reference.base.opcodes)):
        files[builder.rule_path(index)] = builder.rule_page(index)
    for name in ASSET_NAMES:
        files[name] = read_site_asset(name)
    return files
