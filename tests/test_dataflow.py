"""Unit and integration tests for dataflow, liveness, register pressure, DOT, and JSON."""

import json
from pathlib import Path
import sys
from typing import Optional, Tuple
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from agx_disasm.cfg import build_cfg
from agx_disasm.dataflow import (
    DefUseEdge,
    analyze_dataflow,
    format_cfg_dot,
    format_dataflow,
    to_json_dict,
)
from agx_disasm.decoder import DecodeResult, Instruction, decode
from agx_disasm.isa.base import Register, reg_r, reg_sr, reg_u
from agx_disasm.macho import KernelBinary
from compile_cache import ARCHIVE_BIN, compile_msl
from probes.control_flow import PROBES as CF_PROBES
from probes.mma import PROBES as MMA_PROBES


def _inst(
    offset: int,
    mnemonic: str,
    kind: str,
    reads: Tuple[Register, ...] = (),
    writes: Tuple[Register, ...] = (),
    target: Optional[int] = None,
    note: str = "",
) -> Instruction:
    return Instruction(
        offset=offset,
        raw=b"\x00\x00\x00\x00",
        mnemonic=mnemonic,
        operands="",
        kind=kind,
        branch_target=target,
        is_unknown=False,
        note=note,
        reads=reads,
        writes=writes,
    )


class DataflowTests(unittest.TestCase):
    def test_straight_line_def_use_liveness_and_specials(self) -> None:
        # 0x00: r0 = get_sr(tid.x)
        # 0x04: r1 = u0..u1 (64-bit uniform)
        # 0x08: r2 = r0 + r1   (r1 dies at 0x08; r0 and r2 live after -> 4 half-regs)
        # 0x0c: r0 = r2 + r0
        # 0x10: stop
        insts = (
            _inst(0x00, "get_sr", "other", reads=(reg_sr(0x50, "tid.x"),), writes=(reg_r(0),)),
            _inst(0x04, "mov", "alu", reads=(reg_u(0, width=64),), writes=(reg_r(1),)),
            _inst(0x08, "iadd", "alu", reads=(reg_r(0), reg_r(1)), writes=(reg_r(2),)),
            _inst(0x0C, "iadd", "alu", reads=(reg_r(2), reg_r(0)), writes=(reg_r(0),)),
            _inst(0x10, "stop", "stop"),
        )
        res = DecodeResult("applegpu_g15s", 0x00, insts, 20, 20, 0, ())
        cfg = build_cfg(res)
        df = analyze_dataflow(cfg)

        self.assertEqual(df.max_gpr_index, 2)
        self.assertEqual(df.uniform_regs_read, (0, 1))
        self.assertEqual(df.sr_names_read, ("tid.x",))
        self.assertEqual(df.peak_half_regs, 4)
        self.assertEqual(df.peak_regs, 2)

        bl = df.blocks[0x00]
        self.assertEqual(bl.live_in, ())
        self.assertEqual(bl.live_out, ())
        self.assertEqual(bl.def_slots, (0, 1, 2, 3, 4, 5))

        self.assertEqual(
            df.uses_of(0x00),
            (
                DefUseEdge(def_offset=0x00, use_offset=0x08, half_slot=0),
                DefUseEdge(def_offset=0x00, use_offset=0x08, half_slot=1),
                DefUseEdge(def_offset=0x00, use_offset=0x0C, half_slot=0),
                DefUseEdge(def_offset=0x00, use_offset=0x0C, half_slot=1),
            ),
        )
        self.assertEqual(
            df.defs_for(0x0C),
            (
                DefUseEdge(def_offset=0x00, use_offset=0x0C, half_slot=0),
                DefUseEdge(def_offset=0x00, use_offset=0x0C, half_slot=1),
                DefUseEdge(def_offset=0x08, use_offset=0x0C, half_slot=4),
                DefUseEdge(def_offset=0x08, use_offset=0x0C, half_slot=5),
            ),
        )

    def test_half_register_aliasing_and_partial_kill(self) -> None:
        # 0x00: write r0 (slots 0, 1)
        # 0x04: write r0h (kills slot 1 only, preserves slot 0 from 0x00)
        # 0x08: read r0 (consumes slot 0 from 0x00, slot 1 from 0x04)
        # 0x0c: write r0l (kills slot 0 only, preserves slot 1 from 0x04)
        # 0x10: read r0 (consumes slot 0 from 0x0c, slot 1 from 0x04)
        insts = (
            _inst(0x00, "mov_imm", "alu", writes=(reg_r(0),)),
            _inst(0x04, "f16_add", "alu", writes=(reg_r(0, width=16, half="h"),)),
            _inst(0x08, "device_store", "mem", reads=(reg_r(0),)),
            _inst(0x0C, "f16_add", "alu", writes=(reg_r(0, width=16, half="l"),)),
            _inst(0x10, "device_store", "mem", reads=(reg_r(0),)),
            _inst(0x14, "stop", "stop"),
        )
        res = DecodeResult("applegpu_g15s", 0x00, insts, 24, 24, 0, ())
        cfg = build_cfg(res)
        df = analyze_dataflow(cfg)

        self.assertEqual(
            df.defs_for(0x08),
            (
                DefUseEdge(def_offset=0x00, use_offset=0x08, half_slot=0),
                DefUseEdge(def_offset=0x04, use_offset=0x08, half_slot=1),
            ),
        )
        self.assertEqual(
            df.defs_for(0x10),
            (
                DefUseEdge(def_offset=0x04, use_offset=0x10, half_slot=1),
                DefUseEdge(def_offset=0x0C, use_offset=0x10, half_slot=0),
            ),
        )
        self.assertEqual(df.peak_half_regs, 2)
        self.assertEqual(df.peak_regs, 1)

    def test_diamond_branch_multiple_reaching_defs(self) -> None:
        # 0x00: write r1; if_cmp r1 -> 0x0c
        # 0x08: write r0; b -> 0x10
        # 0x0c: write r0
        # 0x10: read r0; stop
        insts = (
            _inst(0x00, "mov_imm", "alu", writes=(reg_r(1),)),
            _inst(0x04, "if_icmp", "branch", reads=(reg_r(1),), target=0x0C),
            _inst(0x08, "mov_imm", "alu", writes=(reg_r(0),)),
            _inst(0x0A, "jmp", "branch", target=0x10, note="unconditional"),
            _inst(0x0C, "mov_imm", "alu", writes=(reg_r(0),)),
            _inst(0x10, "device_store", "mem", reads=(reg_r(0),)),
            _inst(0x14, "stop", "stop"),
        )
        raw_insts = []
        for idx, inst in enumerate(insts):
            size = 2 if inst.offset == 0x0A or inst.offset == 0x08 else 4
            raw_insts.append(
                Instruction(
                    offset=inst.offset,
                    raw=b"\x00" * size,
                    mnemonic=inst.mnemonic,
                    operands=inst.operands,
                    kind=inst.kind,
                    branch_target=inst.branch_target,
                    is_unknown=False,
                    note=inst.note,
                    reads=inst.reads,
                    writes=inst.writes,
                )
            )
        res = DecodeResult("applegpu_g15s", 0x00, tuple(raw_insts), 24, 24, 0, ())
        cfg = build_cfg(res)
        df = analyze_dataflow(cfg)

        self.assertEqual(
            df.defs_for(0x10),
            (
                DefUseEdge(def_offset=0x08, use_offset=0x10, half_slot=0),
                DefUseEdge(def_offset=0x08, use_offset=0x10, half_slot=1),
                DefUseEdge(def_offset=0x0C, use_offset=0x10, half_slot=0),
                DefUseEdge(def_offset=0x0C, use_offset=0x10, half_slot=1),
            ),
        )
        self.assertEqual(df.blocks[0x10].live_in, (0, 1))
        self.assertEqual(df.blocks[0x08].live_out, (0, 1))
        self.assertEqual(df.blocks[0x0C].live_out, (0, 1))

    def test_loop_summary_formatters_and_json_round_trip(self) -> None:
        # Preheader BB_0x00 -> Header BB_0x04 -> Back-edge BB_0x08 -> BB_0x04, Exit BB_0x0c
        insts = (
            _inst(0x00, "mov_imm", "alu", writes=(reg_r(0),)),
            _inst(0x04, "if_icmp", "branch", reads=(reg_r(0), reg_u(2)), target=0x0C),
            _inst(0x08, "iadd", "alu", reads=(reg_r(0), reg_u(4)), writes=(reg_r(0),)),
            _inst(0x0A, "jmp", "branch", target=0x04, note="unconditional"),
            _inst(0x0C, "stop", "stop"),
        )
        sized = (
            Instruction(0x00, b"\x00" * 4, "mov_imm", "", "alu", None, False, "", writes=(reg_r(0),)),
            Instruction(0x04, b"\x00" * 4, "if_icmp", "", "branch", 0x0C, False, "", reads=(reg_r(0), reg_u(2))),
            Instruction(0x08, b"\x00" * 2, "iadd_isub", "", "alu", None, False, "", reads=(reg_r(0), reg_u(4)), writes=(reg_r(0),), subop="iadd"),
            Instruction(0x0A, b"\x00" * 2, "jmp", "", "branch", 0x04, False, "unconditional"),
            Instruction(0x0C, b"\x00" * 4, "stop", "", "stop", None, False, ""),
        )
        res = DecodeResult("applegpu_g15s", 0x00, sized, 16, 16, 0, ())
        cfg = build_cfg(res)
        df = analyze_dataflow(cfg)

        self.assertEqual(len(df.loop_summaries), 1)
        loop_sum = df.loop_summaries[0]
        self.assertEqual(loop_sum.header, 0x04)
        self.assertEqual(loop_sum.blocks, (0x04, 0x08))
        self.assertEqual(loop_sum.back_edges, (0x08,))
        self.assertEqual(loop_sum.instruction_count, 3)
        self.assertEqual(loop_sum.total_bytes, 8)
        self.assertEqual(loop_sum.kind_counts, {"alu": 1, "branch": 2})
        self.assertEqual(loop_sum.mnemonic_counts, {"iadd_isub": 1, "if_icmp": 1, "jmp": 1})
        self.assertEqual(loop_sum.subop_counts, {"iadd_isub/iadd": 1, "if_icmp": 1, "jmp": 1})
        self.assertEqual(loop_sum.peak_half_regs, 2)
        self.assertEqual(loop_sum.peak_regs, 1)
        self.assertEqual(loop_sum.live_in_half_regs, 2)
        self.assertEqual(loop_sum.uniform_regs_read, (2, 4))

        # Both preheader def (0x00) and loop-body update (0x08) reach header read (0x04)
        self.assertEqual(
            df.defs_for(0x04),
            (
                DefUseEdge(def_offset=0x00, use_offset=0x04, half_slot=0),
                DefUseEdge(def_offset=0x00, use_offset=0x04, half_slot=1),
                DefUseEdge(def_offset=0x08, use_offset=0x04, half_slot=0),
                DefUseEdge(def_offset=0x08, use_offset=0x04, half_slot=1),
            ),
        )

        text = format_dataflow(cfg, df)
        self.assertIn("DATAFLOW SUMMARY:", text)
        self.assertIn("LOOP SUMMARIES:", text)
        self.assertIn("subops={iadd_isub/iadd=1, if_icmp=1, jmp=1}", text)
        self.assertIn("uniforms_read=u2, u4", text)

        dot_plain = format_cfg_dot(cfg)
        self.assertIn("digraph cfg {", dot_plain)
        self.assertIn("subgraph cluster_loop_0x0004 {", dot_plain)
        self.assertIn('bb_0x0008 -> bb_0x0004 [color="red", style="bold"];', dot_plain)

        dot_df = format_cfg_dot(cfg, df=df)
        self.assertIn("peak_half=", dot_df)
        self.assertIn("Loop 0x0004 (3 insts, peak_regs=1)", dot_df)

        binary = KernelBinary(
            arch="applegpu_g15s",
            text=b"\x00" * 16,
            main_offset=0x00,
            symbols={"_agc.main": 0x00},
            sha256="deadbeef",
            source_path="synthetic.archive",
        )
        payload = json.loads(json.dumps(to_json_dict(binary, res, cfg, df)))
        self.assertEqual(payload["binary"]["arch"], "applegpu_g15s")
        self.assertEqual(payload["decode"]["unknown_bytes"], 0)
        self.assertEqual(payload["decode"]["instruction_count"], 5)
        self.assertEqual(payload["decode"]["unknown_span_count"], 0)
        self.assertEqual(payload["decode"]["kind_counts"], {"alu": 2, "branch": 2, "stop": 1})
        self.assertEqual(payload["decode"]["mnemonic_counts"]["iadd_isub"], 1)
        self.assertEqual(payload["decode"]["subop_counts"]["iadd_isub/iadd"], 1)
        self.assertEqual(payload["dataflow"]["peak_regs"], 1)
        self.assertEqual(len(payload["dataflow"]["loop_summaries"]), 1)
        self.assertEqual(payload["dataflow"]["loop_summaries"][0]["total_bytes"], 8)
        self.assertEqual(payload["dataflow"]["loop_summaries"][0]["unknown_span_count"], 0)
        self.assertEqual(
            payload["dataflow"]["loop_summaries"][0]["subop_counts"],
            {"iadd_isub/iadd": 1, "if_icmp": 1, "jmp": 1},
        )

    def test_loop_summary_excludes_unknown_spans_from_counts(self) -> None:
        sized = (
            Instruction(0x00, b"\x00" * 4, "iadd", "", "alu", None, False, "", writes=(reg_r(0),)),
            Instruction(0x04, b"\xaa" * 6, "unknown", "", "other", None, True, "6 bytes"),
            Instruction(0x0A, b"\x00" * 2, "jmp", "", "branch", 0x00, False, "unconditional"),
        )
        res = DecodeResult("applegpu_g15s", 0x00, sized, 12, 6, 6, ())
        cfg = build_cfg(res)
        df = analyze_dataflow(cfg)

        self.assertEqual(len(df.loop_summaries), 1)
        loop_sum = df.loop_summaries[0]
        self.assertEqual(loop_sum.instruction_count, 2)
        self.assertEqual(loop_sum.unknown_span_count, 1)
        self.assertEqual(loop_sum.total_bytes, 12)
        self.assertEqual(loop_sum.kind_counts, {"alu": 1, "branch": 1})
        self.assertEqual(loop_sum.mnemonic_counts, {"iadd": 1, "jmp": 1})

    @unittest.skipUnless(
        ARCHIVE_BIN.is_file(),
        "Native archive compiler not built (run ./scripts/build_tools.sh)",
    )
    def test_compiled_loop_and_mma_probes_dataflow(self) -> None:
        for probe_table, name, expect_mma, expect_loop in (
            (CF_PROBES, "loop_dynamic_short", False, True),
            (MMA_PROBES, "sg_mma_f16_f32_acc", True, False),
            (MMA_PROBES, "mpp_matmul_f16_f32", True, True),
        ):
            entry, source = probe_table[name]
            binary = compile_msl(source, entry=entry, msl="4.0", name=name)
            res = decode(binary)
            self.assertEqual(res.unknown_bytes, 0, f"{name} had unknown bytes")
            self.assertEqual(res.invalid_branch_targets, (), f"{name} had invalid branches")
            cfg = build_cfg(res)
            df = analyze_dataflow(cfg)

            self.assertGreater(len(df.def_use_edges), 0, f"{name} should have def-use edges")
            self.assertGreater(df.peak_regs, 0, f"{name} should report peak_regs > 0")
            if expect_loop:
                self.assertGreater(len(df.loop_summaries), 0, f"{name} should have loop summaries")
            if expect_mma:
                self.assertTrue(
                    any(inst.kind == "mma" for inst in res.instructions),
                    f"{name} expected decoded mma instructions",
                )
            if expect_mma and expect_loop:
                has_mma_in_loop = any("mma" in lp.kind_counts for lp in df.loop_summaries)
                self.assertTrue(has_mma_in_loop, f"{name} expected mma instructions inside a loop")
            payload = json.loads(json.dumps(to_json_dict(binary, res, cfg, df)))
            self.assertEqual(payload["decode"]["coverage_pct"], 100.0)

    def test_spill_slots_disjoint_from_gprs_and_banks_do_not_alias(self) -> None:
        # Real GPR r64 stays disjoint from spill slot s0, and spill banks s257 / s4097 stay
        # disjoint from s1 without inflating GPR pressure or max_gpr_index.
        stream = (
            "0c910a1004088808"              # 0x00: mov_imm32 r64, 0x11111111 (real GPR r64)
            "0b000002"                      # 0x08: mov s0, 0x0 (spill slot s0, bank 0)
            "1cb30b320c0899092260"          # 0x0c: mov_imm32 s321, 0x33333333 (bank 5, slot 1)
            "1cb30b320c0899093060"          # 0x16: mov_imm32 s2113, 0x33333333 (bank 33, slot 1)
            "0c8010a5"                      # 0x20: mov r0, s0
            "1c8209a100200100"              # 0x24: mov r1, s4097 (bank 64, slot 1; distinct from s321/s2113)
            "cb80c110"                      # 0x2c: mov r60, r64 (reads real GPR r64 untouched by s0 write)
            "0e000000"                      # 0x30: stop
        )
        binary = KernelBinary(
            arch="applegpu_g15s",
            text=bytes.fromhex(stream),
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="spill-disjoint",
            source_path="synthetic",
        )
        res = decode(binary)
        cfg = build_cfg(res)
        df = analyze_dataflow(cfg)
        self.assertEqual(df.max_gpr_index, 64)
        self.assertEqual(df.blocks[cfg.entry].live_in, ())
        # r60 at 0x2c is fed by r64 at 0x00 (NOT s0 at 0x08).
        defs_0x2c = {(e.def_offset, e.file, e.half_slot) for e in df.defs_for(0x2C)}
        self.assertEqual(defs_0x2c, {(0x00, "r", 128), (0x00, "r", 129)})
        # r0 at 0x20 is fed by s0 at 0x08 (NOT r64 at 0x00).
        defs_0x20 = {(e.def_offset, e.file, e.half_slot) for e in df.defs_for(0x20)}
        self.assertEqual(defs_0x20, {(0x08, "s", 0), (0x08, "s", 1)})
        # s4097 at 0x24 does NOT alias s321 at 0x0c or s2113 at 0x16.
        self.assertEqual(df.defs_for(0x24), ())
        payload = to_json_dict(binary, res, cfg, df)
        edge_regs = [e["reg"] for e in payload["dataflow"]["def_use_edges"]]
        self.assertIn("s0l", edge_regs)
        self.assertIn("r64l", edge_regs)

    def test_predicated_if_and_if_else_preserve_inactive_lane_defs_and_liveness(self) -> None:
        # Predicated `if` without `jmp_exec_none`:
        # 0x00: mov r0, 0x0
        # 0x04: if_icmp if p0
        # 0x08:   mov r1, 0x1       (r0 must stay live for inactive lanes -> peak_regs == 2, not 1!)
        # 0x0c:   store r1
        # 0x10:   mov r0, 0x2       (predicated MAY-def: must NOT kill 0x00 for inactive lanes)
        # 0x14:   add r2, r0, r0    (active lanes read 0x10, NOT 0x00)
        # 0x18:   store r2
        # 0x1c: pop_exec n=1
        # 0x20: store r0            (must see BOTH 0x00 and 0x10!)
        # 0x24: stop
        insts_if = (
            _inst(0x00, "mov", "alu", writes=(reg_r(0),)),
            Instruction(0x04, b"\x0f\x05\x54\x01", "if_icmp", "if p0, ctrl=0x15405", "sync", subop="if"),
            _inst(0x08, "mov", "alu", writes=(reg_r(1),)),
            _inst(0x0C, "device_store", "mem", reads=(reg_r(1),)),
            _inst(0x10, "mov", "alu", writes=(reg_r(0),)),
            _inst(0x14, "iadd", "alu", reads=(reg_r(0),), writes=(reg_r(2),)),
            _inst(0x18, "device_store", "mem", reads=(reg_r(2),)),
            Instruction(0x1C, b"\x0f\x06\x04\x01\x00\x00", "pop_exec", "n=1", "sync"),
            _inst(0x20, "device_store", "mem", reads=(reg_r(0),)),
            _inst(0x24, "stop", "stop"),
        )
        cfg_if = build_cfg(DecodeResult("applegpu_g15s", 0x00, insts_if, 40, 40, 0, ()))
        df_if = analyze_dataflow(cfg_if)
        self.assertEqual(df_if.blocks[0x00].live_in, ())
        # Inside the if-body, 0x14 reads r0 from 0x10 (active lanes), not 0x00.
        r0_defs_at_0x14 = {e.def_offset for e in df_if.defs_for(0x14) if e.half_slot in (0, 1)}
        self.assertEqual(r0_defs_at_0x14, {0x10})
        # After pop_exec, 0x20 reads r0 from BOTH 0x00 (inactive lanes) and 0x10 (active lanes).
        r0_defs_at_0x20 = {e.def_offset for e in df_if.defs_for(0x20) if e.half_slot in (0, 1)}
        self.assertEqual(r0_defs_at_0x20, {0x00, 0x10})
        # r0 stays live for inactive lanes across 0x08 (mov r1), so peak_regs is 2 (not 1).
        self.assertEqual(df_if.peak_regs, 2)

        # Predicated `if`/`else` without `jmp_exec_none` (mirrors probes.mma:coop_8):
        # 0x00: mov r0, 0x0
        # 0x04: if_icmp if p0
        # 0x08:   device_load r0 (reads r0 from 0x00, writes r0)
        # 0x0c: else_icmp
        # 0x10:   device_load r0 (reads r0 from 0x00 -- NOT 0x08! -- writes r0)
        # 0x14: pop_exec n=1
        # 0x18: device_store r0  (reads r0 from BOTH 0x08 and 0x10, NOT 0x00!)
        # 0x1c: stop
        insts_ie = (
            _inst(0x00, "mov", "alu", writes=(reg_r(0),)),
            Instruction(0x04, b"\x0f\x05\x54\x01", "if_icmp", "if p0, ctrl=0x15405", "sync", subop="if"),
            _inst(0x08, "device_load", "mem", reads=(reg_r(0),), writes=(reg_r(0),)),
            Instruction(0x0C, b"\x0f\x04\x04\x19", "else_icmp", "ctrl=0x190404", "sync"),
            _inst(0x10, "device_load", "mem", reads=(reg_r(0),), writes=(reg_r(0),)),
            Instruction(0x14, b"\x0f\x06\x04\x01\x00\x00", "pop_exec", "n=1", "sync"),
            _inst(0x18, "device_store", "mem", reads=(reg_r(0),)),
            _inst(0x1C, "stop", "stop"),
        )
        cfg_ie = build_cfg(DecodeResult("applegpu_g15s", 0x00, insts_ie, 32, 32, 0, ()))
        df_ie = analyze_dataflow(cfg_ie)
        self.assertEqual(df_ie.blocks[0x00].live_in, ())
        self.assertEqual({e.def_offset for e in df_ie.defs_for(0x08)}, {0x00})
        self.assertEqual({e.def_offset for e in df_ie.defs_for(0x10)}, {0x00})
        self.assertEqual({e.def_offset for e in df_ie.defs_for(0x18)}, {0x08, 0x10})

        # Predicated lane-0 write followed by simd_shuffle broadcast (mirrors probes.atomics):
        # r1 has NO pre-if definition, so it must NOT leak into entry live_in as an
        # uninitialized kernel input.
        insts_lane0 = (
            Instruction(0x00, b"\x0f\x05\x54\x01", "if_icmp", "if p0, ctrl=0x15405", "sync", subop="if"),
            _inst(0x04, "mov", "alu", writes=(reg_r(1),)),
            Instruction(0x08, b"\x0f\x06\x04\x01\x00\x00", "pop_exec", "n=1", "sync"),
            _inst(0x0E, "simd_shuffle", "alu", reads=(reg_r(1),), writes=(reg_r(0),)),
            _inst(0x12, "device_store", "mem", reads=(reg_r(0),)),
            _inst(0x16, "stop", "stop"),
        )
        cfg_l0 = build_cfg(DecodeResult("applegpu_g15s", 0x00, insts_lane0, 26, 26, 0, ()))
        df_l0 = analyze_dataflow(cfg_l0)
        self.assertEqual(df_l0.blocks[0x00].live_in, ())
        self.assertEqual({e.def_offset for e in df_l0.defs_for(0x0E)}, {0x04})


if __name__ == "__main__":
    unittest.main()
