"""Unit tests for basic-block construction and natural loop detection."""

from typing import Optional
import unittest

from agx_disasm.cfg import build_cfg, format_cfg
from agx_disasm.decoder import DecodeResult, Instruction, decode
from agx_disasm.macho import KernelBinary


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

    def test_edge_conditions_from_verified_icmp_and_exec_modes(self) -> None:
        # 0x00: icmp ieq p0, u6, 0x0 (10B)
        # 0x0a: if_icmp if.not (4B)
        # 0x0e: jmp_exec_none rel=+28 -> 0x2a (10B)
        # 0x18: icmp fnle p0, r1, r2 (10B)
        # 0x22: while_icmp while.not (4B)
        # 0x26: jmp_exec_any rel=-14 -> 0x18 (10B)
        # 0x30: stop (4B)
        stream = bytes.fromhex(
            "0a0d2380060087020000"  # 0x00: icmp ieq p0, u6, 0x0
            "0f055421"              # 0x0a: if_icmp if.not
            "0f015422000000000000"  # 0x0e: jmp_exec_none +34 -> 0x30
            "1a832385060003c00000"  # 0x18: icmp fnle p0, r1, r2
            "8f045422"              # 0x22: while_icmp while.not
            "0f0054f2ffffffffff00"  # 0x26: jmp_exec_any -14 -> 0x18
            "0e000000"              # 0x30: stop
        )
        binary = KernelBinary(
            arch="applegpu_g15s",
            text=stream,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="cond123",
            source_path="cond.archive",
        )
        cfg = build_cfg(decode(binary))
        self.assertEqual(cfg.edge_label(0x00, 0x18), "u6 != 0x0")
        self.assertEqual(cfg.edge_label(0x00, 0x30), "u6 == 0x0")
        self.assertEqual(cfg.edge_label(0x00, 0x30, uniform_labels={6: "count"}), "count == 0x0")
        self.assertEqual(cfg.edge_label(0x18, 0x18), "r1 <= r2")
        self.assertEqual(cfg.edge_label(0x18, 0x30), "!(r1 <= r2)")

        # Unverified uniform bool icmp must not emit a guessed edge label.
        unverified_stream = bytes.fromhex(
            "0a0c2381060080020000"  # 0x00: unverified icmp
            "0f055421"              # 0x0a: if_icmp if.not
            "0f01540a000000000000"  # 0x0e: jmp_exec_none +10 -> 0x18
            "0e000000"              # 0x18: stop
        )
        unverified_bin = KernelBinary(
            arch="applegpu_g15s",
            text=unverified_stream,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="unv123",
            source_path="unv.archive",
        )
        unv_cfg = build_cfg(decode(unverified_bin))
        self.assertEqual(unv_cfg.edge_conditions, {})

    def test_edge_conditions_match_predicate_index_and_stop_on_compound_icmpsel(self) -> None:
        # 0x00: icmp ieq p1, u14, 0x0 (10B)
        # 0x0a: icmp ieq p0, r3, u12 (10B)  -- different predicate p0, must be skipped!
        # 0x14: if_icmp if.not p1 (4B)
        # 0x18: jmp_exec_none +14 -> 0x26 (10B)
        # 0x22: stop (4B)
        # 0x26: stop (4B)
        stream = bytes.fromhex(
            "2a1d2380060087020000"  # 0x00: ieq p1, u14, 0x0
            "0a072319060007020000"  # 0x0a: ieq p0, r3, u12
            "0f055425"              # 0x14: if.not p1
            "0f01540e000000000000"  # 0x18: jmp_exec_none -> 0x26
            "0e000000"              # 0x22: stop
            "0e000000"              # 0x26: stop
        )
        cfg = build_cfg(
            decode(
                KernelBinary(
                    arch="applegpu_g15s",
                    text=stream,
                    main_offset=0,
                    symbols={"_agc.main": 0},
                    sha256="mpred",
                    source_path="mpred.archive",
                )
            )
        )
        # Must attach p1's condition (u14 == 0x0), not p0's (r3 == u12).
        self.assertEqual(cfg.edge_label(0x00, 0x22), "u14 != 0x0")
        self.assertEqual(cfg.edge_label(0x00, 0x26), "u14 == 0x0")

        # Predicate-writing icmpsel overwriting p0 must prevent attaching a stale earlier icmp p0.
        compound = bytes.fromhex(
            "0a0d2380060087020000"  # 0x00: ieq p0, u6, 0x0
            "1a870385820805202080"  # 0x0a: icmpsel.ult p0, r3, r2, r4l, 0x0
            "0f055401"              # 0x14: if p0
            "0f01540e000000000000"  # 0x18: jmp_exec_none -> 0x26
            "0e000000"              # 0x22: stop
            "0e000000"              # 0x26: stop
        )
        comp_cfg = build_cfg(
            decode(
                KernelBinary(
                    arch="applegpu_g15s",
                    text=compound,
                    main_offset=0,
                    symbols={"_agc.main": 0},
                    sha256="comp",
                    source_path="comp.archive",
                )
            )
        )
        self.assertEqual(comp_cfg.edge_conditions, {})

        # Float immediate icmp now emits exact float condition label (e.g., r1 > 0.0).
        fimm_stream = bytes.fromhex(
            "0a83228102c2"          # 0x00: fgt p0, r1, 0.0
            "0f055401"              # 0x06: if p0
            "0f01540e000000000000"  # 0x0a: jmp_exec_none -> 0x18
            "0e000000"              # 0x14: stop
            "0e000000"              # 0x18: stop
        )
        fimm_cfg = build_cfg(
            decode(
                KernelBinary(
                    arch="applegpu_g15s",
                    text=fimm_stream,
                    main_offset=0,
                    symbols={"_agc.main": 0},
                    sha256="fimm",
                    source_path="fimm.archive",
                )
            )
        )
        self.assertEqual(fimm_cfg.edge_label(0x00, 0x14), "r1 > 0.0")
        self.assertEqual(fimm_cfg.edge_label(0x00, 0x18), "!(r1 > 0.0)")

    def test_natural_loop_ignores_unreachable_predecessor(self) -> None:
        # Reachable loop: 0x00 -> 0x02 (header) -> 0x04 (body/tail) -> 0x02, exits to 0x08 (stop).
        # Unreachable dead block at 0x0a jumps into loop body 0x04; it must NOT join loop.blocks.
        insts = (
            _inst(0x00, "init", "alu"),
            _inst(0x02, "hdr", "alu"),
            _inst(0x04, "body", "alu"),
            _inst(0x06, "b.loop", "branch", target=0x02),
            _inst(0x08, "stop", "stop"),
            _inst(0x0A, "dead_jump", "branch", target=0x04, note="unconditional"),
        )
        res = DecodeResult("test", 0x00, insts, 12, 12, 0, ())
        cfg = build_cfg(res)

        self.assertIn(0x0A, cfg.blocks)
        self.assertEqual(len(cfg.loops), 1)
        self.assertEqual(cfg.loops[0].header, 0x02)
        self.assertEqual(cfg.loops[0].blocks, (0x02, 0x04))
        self.assertNotIn(0x0A, cfg.loops[0].blocks)


if __name__ == "__main__":
    unittest.main()
