"""Offline unit tests for pure-Python SVG CFG rendering."""

import unittest
import xml.etree.ElementTree as ET

from agx_disasm.cfg import build_cfg
from agx_disasm.dataflow import analyze_dataflow
from agx_disasm.decoder import DecodeResult, Instruction
from agx_disasm.isa.base import reg_r, reg_u
from agx_disasm.scoreboard import analyze_scoreboard
from agx_disasm.svg import format_cfg_svg


def _inst(
    offset: int,
    mnemonic: str,
    kind: str,
    size: int = 4,
    operands: str = "",
    target: int | None = None,
    reads=(),
    writes=(),
    note: str = "",
) -> Instruction:
    return Instruction(
        offset=offset,
        raw=b"\x00" * size,
        mnemonic=mnemonic,
        operands=operands,
        kind=kind,
        branch_target=target,
        is_unknown=False,
        note=note,
        reads=reads,
        writes=writes,
    )


class SvgRendererTests(unittest.TestCase):
    def _parse_svg(self, svg_text: str) -> ET.Element:
        root = ET.fromstring(svg_text)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertIn("viewBox", root.attrib)
        return root

    def test_single_block_and_xml_escaping(self) -> None:
        insts = (
            _inst(0x00, "icmp", "alu", operands="p0, r0 < u1 & u2 > \"0\"", writes=(reg_r(0),)),
            _inst(0x04, "stop", "stop"),
        )
        res = DecodeResult("applegpu_g15s", 0x00, insts, 8, 8, 0, ())
        cfg = build_cfg(res)
        svg = format_cfg_svg(cfg, title="escape <test> & \"demo\"")
        root = self._parse_svg(svg)
        self.assertIn("escape &lt;test&gt; &amp;", svg)
        self.assertIn("bb_0x0000", svg)
        self.assertIn("flow / branch", svg)
        self.assertNotIn("back-edge", svg)
        self.assertIsNotNone(root.find(".//{http://www.w3.org/2000/svg}g[@id='bb_0x0000']"))

    def test_diamond_branch_valid_svg(self) -> None:
        insts = (
            _inst(0x00, "mov", "alu", writes=(reg_r(1),)),
            _inst(0x04, "if_icmp", "branch", reads=(reg_r(1),), target=0x0C),
            _inst(0x08, "mov", "alu", size=2, writes=(reg_r(0),)),
            _inst(0x0A, "jmp", "branch", size=2, target=0x10, note="unconditional"),
            _inst(0x0C, "mov", "alu", writes=(reg_r(0),)),
            _inst(0x10, "device_store", "mem", reads=(reg_r(0),)),
            _inst(0x14, "stop", "stop"),
        )
        res = DecodeResult("applegpu_g15s", 0x00, insts, 24, 24, 0, ())
        cfg = build_cfg(res)
        df = analyze_dataflow(cfg)
        svg = format_cfg_svg(cfg, df=df)
        self._parse_svg(svg)
        for blk_start in (0x00, 0x08, 0x0C, 0x10):
            self.assertIn(f'id="bb_0x{blk_start:04x}"', svg)
        self.assertIn("peak_half=", svg)
        self.assertIn("live_out=", svg)

    def test_self_loop_and_forward_skip_edge(self) -> None:
        # Mirrors examples/02_loop_sum: entry skips to exit, middle block self-loops.
        insts = (
            _inst(0x00, "if_icmp", "branch", target=0x14),
            _inst(0x04, "mov", "alu", writes=(reg_r(1),)),
            _inst(0x08, "iadd_isub", "alu", reads=(reg_r(1),), writes=(reg_r(1),)),
            _inst(0x0C, "jmp_exec_any", "branch", target=0x08),
            _inst(0x10, "pop_exec", "sync"),
            _inst(0x14, "stop", "stop"),
        )
        res = DecodeResult("applegpu_g15s", 0x00, insts, 24, 24, 0, ())
        cfg = build_cfg(res)
        df = analyze_dataflow(cfg)
        sb = analyze_scoreboard(cfg, df)
        svg = format_cfg_svg(cfg, df=df, sb=sb, title="loop_sum (applegpu_g15s)")
        self._parse_svg(svg)
        self.assertIn("Loop 0x0008 (2 insts, peak_regs=", svg)
        self.assertIn("waits=", svg)
        self.assertIn('marker-end="url(#arrow-back)"', svg)
        self.assertIn('stroke-dasharray="6,4"', svg)
        self.assertIn("back-edge", svg)
        self.assertIn("loop cluster", svg)

    def test_nested_multi_block_loops(self) -> None:
        # Outer loop: 0x04 -> 0x08 -> 0x0c -> 0x08 (inner) -> 0x10 -> 0x04, exit -> 0x14
        insts = (
            _inst(0x00, "mov", "alu", writes=(reg_r(0),)),
            _inst(0x04, "mov", "alu", writes=(reg_r(1),)),
            _inst(0x08, "iadd", "alu", reads=(reg_r(1), reg_u(0)), writes=(reg_r(1),)),
            _inst(0x0C, "jmp_exec_any", "branch", target=0x08),
            _inst(0x10, "jmp_exec_any", "branch", target=0x04),
            _inst(0x14, "stop", "stop"),
        )
        res = DecodeResult("applegpu_g15s", 0x00, insts, 24, 24, 0, ())
        cfg = build_cfg(res)
        self.assertEqual(len(cfg.loops), 2)
        svg = format_cfg_svg(cfg)
        self._parse_svg(svg)
        self.assertIn("Loop 0x0004", svg)
        self.assertIn("Loop 0x0008", svg)
        # 2 red back-edge paths in the graph (legend uses <line>).
        back_paths = [
            line for line in svg.splitlines()
            if line.strip().startswith("<path ") and 'marker-end="url(#arrow-back)"' in line
        ]
        self.assertEqual(len(back_paths), 2)


if __name__ == "__main__":
    unittest.main()
