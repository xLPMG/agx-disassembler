"""Unit tests for basic-block construction and natural loop detection."""

from typing import Optional
import unittest

from agx_disasm.cfg import build_cfg, format_cfg
from agx_disasm.decoder import DecodeResult, Instruction


def _inst(offset: int, mnemonic: str, kind: str, target: Optional[int] = None, note: str = "") -> Instruction:
    return Instruction(
        offset=offset,
        raw=b"\x00\x00",
        mnemonic=mnemonic,
        operands="",
        kind=kind,
        branch_target=target,
        is_unknown=False,
        note=note,
    )


class CfgTests(unittest.TestCase):
    def test_diamond_branch(self) -> None:
        # 0x00: alu
        # 0x02: branch -> 0x08 (conditional)
        # 0x04: alu
        # 0x06: branch -> 0x0a (unconditional)
        # 0x08: alu
        # 0x0a: stop
        insts = (
            _inst(0x00, "mov", "alu"),
            _inst(0x02, "b.cond", "branch", target=0x08),
            _inst(0x04, "add", "alu"),
            _inst(0x06, "b", "branch", target=0x0A, note="unconditional"),
            _inst(0x08, "sub", "alu"),
            _inst(0x0A, "stop", "stop"),
        )
        res = DecodeResult("test", 0x00, insts, 12, 12, 0, ())
        cfg = build_cfg(res)

        self.assertEqual(sorted(cfg.blocks), [0x00, 0x04, 0x08, 0x0A])
        self.assertEqual(cfg.blocks[0x00].successors, (0x04, 0x08))
        self.assertEqual(cfg.blocks[0x04].successors, (0x0A,))
        self.assertEqual(cfg.blocks[0x08].successors, (0x0A,))
        self.assertEqual(cfg.blocks[0x0A].predecessors, (0x04, 0x08))
        self.assertEqual(cfg.loops, ())

    def test_nested_loops(self) -> None:
        # Outer loop header 0x02, inner loop header 0x04 -> backedge 0x06 -> 0x04,
        # outer backedge 0x08 -> 0x02, exit 0x0a stop.
        insts = (
            _inst(0x00, "init", "alu"),
            _inst(0x02, "outer_hdr", "alu"),
            _inst(0x04, "inner_body", "alu"),
            _inst(0x06, "b.inner", "branch", target=0x04),
            _inst(0x08, "b.outer", "branch", target=0x02),
            _inst(0x0A, "stop", "stop"),
        )
        res = DecodeResult("test", 0x00, insts, 12, 12, 0, ())
        cfg = build_cfg(res)

        self.assertEqual(len(cfg.loops), 2)
        outer, inner = cfg.loops
        self.assertEqual(outer.header, 0x02)
        self.assertEqual(outer.back_edges, (0x08,))
        self.assertEqual(outer.blocks, (0x02, 0x04, 0x08))

        self.assertEqual(inner.header, 0x04)
        self.assertEqual(inner.back_edges, (0x04,))
        self.assertEqual(inner.blocks, (0x04,))

        rendered = format_cfg(cfg)
        self.assertIn("loops=2", rendered)
        self.assertIn("insts=6", rendered)
        self.assertIn("header=0x0002", rendered)
        self.assertIn("block_0x0004 (0x0004..0x0008, insts=2,", rendered)

    def test_unknown_spans_counted_separately_in_cfg(self) -> None:
        insts = (
            _inst(0x00, "mov", "alu"),
            Instruction(
                offset=0x02,
                raw=b"\xaa\xaa\xbb\xbb",
                mnemonic="unknown",
                operands="",
                kind="other",
                is_unknown=True,
                note="4 bytes",
            ),
            _inst(0x06, "stop", "stop"),
        )
        res = DecodeResult("test", 0x00, insts, 8, 4, 4, ())
        cfg = build_cfg(res)

        self.assertEqual(cfg.decoded_instruction_count, 2)
        self.assertEqual(cfg.unknown_span_count, 1)
        blk = cfg.blocks[0x00]
        self.assertEqual(blk.decoded_instruction_count, 2)
        self.assertEqual(blk.unknown_span_count, 1)

        rendered = format_cfg(cfg)
        self.assertIn("; CFG blocks=1 loops=0 insts=2 unknown_spans=1", rendered)
        self.assertIn("insts=2, unknown_spans=1, preds=[-]", rendered)


if __name__ == "__main__":
    unittest.main()
