"""Unit tests for the static HTML ISA reference site."""

from html.parser import HTMLParser
from pathlib import Path
import posixpath
import unittest
from typing import Dict, List, Set, Tuple

from agx_disasm.isa import G15S_ISA
from agx_disasm.isadoc import ProbeKernel, infer_field_forms, load_probe_corpus
from agx_disasm.isasite import encoding_diagram, markdown_to_html, render_isa_site, rule_slugs

REPO_ROOT = Path(__file__).resolve().parent.parent
VOID_TAGS = {"meta", "link", "input", "br", "img", "hr"}


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: Set[str] = set()
        self.hrefs: List[str] = []
        self.stack: List[str] = []
        self.errors: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, object]]) -> None:
        for name, value in attrs:
            if name == "id" and isinstance(value, str):
                if value in self.ids:
                    self.errors.append(f"duplicate id {value!r}")
                self.ids.add(value)
            if name in ("href", "src") and isinstance(value, str):
                self.hrefs.append(value)
        if tag not in VOID_TAGS:
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}> (open: {self.stack[-3:]})")
            return
        self.stack.pop()


class IsaSiteTests(unittest.TestCase):
    def test_markdown_tables_links_and_escapes(self) -> None:
        markdown = (
            "## Probe corpus\n\n"
            "| rule | ops | hits |\n|---|---|---:|\n"
            "| [`stop`](#rule-1) ⚠ | f16\\_to\\_i16, `a\\|b` | 3 |\n\n"
            "Text with *unverified* and **first match** &lt;x&gt; in [`probes/`](../probes).\n"
        )
        resolved = {"#rule-1": "rules/stop.html", "../probes": "https://example.test/probes"}
        text = markdown_to_html(markdown, lambda href: resolved[href], heading_shift=1)
        self.assertIn('<h1 id="probe-corpus">Probe corpus</h1>', text)
        self.assertIn('<th class="num">hits</th>', text)
        self.assertIn('<td><a href="rules/stop.html"><code>stop</code></a> ⚠</td>', text)
        self.assertIn("<td>f16_to_i16, <code>a|b</code></td>", text)
        self.assertIn('<td class="num">3</td>', text)
        self.assertIn("<em>unverified</em> and <strong>first match</strong> &lt;x&gt;", text)
        self.assertIn('<a href="https://example.test/probes"><code>probes/</code></a>', text)

    def test_rule_slugs_disambiguate_repeated_names(self) -> None:
        slugs = rule_slugs(G15S_ISA)
        self.assertEqual(len(set(slugs)), len(slugs))
        mov_slugs = [slugs[i] for i in range(len(slugs)) if G15S_ISA.opcodes[i].name == "mov"]
        self.assertEqual(mov_slugs, ["mov", "mov-2", "mov-3"])

    def test_encoding_diagram_draws_fixed_bits_and_field_spans(self) -> None:
        spec = [s for s in G15S_ISA.opcodes if s.name == "mov_imm8"][0]
        form = infer_field_forms(spec, G15S_ISA, [bytes.fromhex("1c2a")])[0]
        text = encoding_diagram(spec, form.length * 8, form.ranges)
        # One 16-bit row: bit numbers 15..0 with a byte gap after bit 8, then the field cells.
        self.assertEqual(text.count('<tr class="cells">'), 1)
        self.assertIn("<td>8</td><td class=\"byte-gap\"></td><td>7</td>", text)
        cells = [
            '<td class="f-fixed" title="bit 15: fixed 0">0</td>',
            '<td class="f-operand" colspan="7" title="bits 14..8: imm[0..6]">imm</td>',
            '<td class="byte-gap"></td>',
            '<td class="f-operand" colspan="4" title="bits 7..4: dst[1..4]">dst</td>',
            '<td class="f-operand" title="bit 3: dst.width">dst.width</td>',
            '<td class="f-fixed" title="bit 2: fixed 1">1</td>',
            '<td class="f-fixed" title="bit 1: fixed 0">0</td>',
            '<td class="f-fixed" title="bit 0: fixed 0">0</td>',
        ]
        self.assertIn("".join(cells), text)

    def test_synthetic_site_without_hits_shows_prefix_pattern(self) -> None:
        kernel = ProbeKernel(
            family="probes.synthetic", name="k", entry="probe", arch="applegpu_g15s", sha256="x", main=bytes.fromhex("0e000000")
        )
        files = render_isa_site([kernel], repo_url="https://example.test/repo")
        self.assertIn('id="form-1"', files["rules/stop.html"])
        self.assertIn('<p class="lead">Terminates execution of the compute kernel.</p>', files["rules/stop.html"])
        self.assertIn("<td><code>fixed</code></td><td>matched prefix:", files["rules/stop.html"])
        self.assertIn('id="prefix-pattern"', files["rules/nop.html"])
        self.assertIn("probes.synthetic:k", files["rules/stop.html"])

    def test_committed_corpus_site_links_resolve_and_tags_balance(self) -> None:
        corpus = load_probe_corpus((REPO_ROOT / "docs" / "data" / "isa_probes.json").read_text(encoding="utf-8"))
        files = render_isa_site(corpus)
        parsed: Dict[str, _PageParser] = {}
        for path in files:
            if not path.endswith(".html"):
                continue
            parser = _PageParser()
            parser.feed(files[path])
            parser.close()
            self.assertEqual(parser.errors, [], path)
            self.assertEqual(parser.stack, [], path)
            parsed[path] = parser
        self.assertIn("index.html", parsed)
        self.assertEqual(len([p for p in parsed if p.startswith("rules/")]), len(G15S_ISA.opcodes))
        for path in parsed:
            for href in parsed[path].hrefs:
                if href.startswith("https://"):
                    continue
                target, _, fragment = href.partition("#")
                if target:
                    target = posixpath.normpath(posixpath.join(posixpath.dirname(path), target))
                else:
                    target = path
                self.assertIn(target, files, f"{path} links to missing {href}")
                if fragment:
                    self.assertIn(fragment, parsed[target].ids, f"{path} links to missing anchor {href}")


if __name__ == "__main__":
    unittest.main()
