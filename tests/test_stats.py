"""Offline unit tests for instruction counting, histograms, and mix ratios."""

import csv
import io
import json
from typing import Optional
import unittest

from agx_disasm.cfg import build_cfg
from agx_disasm.decoder import DecodeResult, Instruction
from agx_disasm.macho import KernelBinary
from agx_disasm.stats import (
    aggregate_scope_stats,
    analyze_kernel_stats,
    corpus_stats_to_dict,
    count_instructions,
    format_kernel_stats,
    format_scope_stats,
    format_stats_csv,
    format_stats_table,
    kernel_stats_to_dict,
    subop_label,
)


def _inst(
    offset: int,
    nbytes: int,
    mnemonic: str,
    kind: str,
    subop: str = "",
    branch_target: Optional[int] = None,
    is_unknown: bool = False,
    note: str = "",
) -> Instruction:
    return Instruction(
        offset=offset,
        raw=b"\x00" * nbytes,
        mnemonic=mnemonic,
        operands="",
        kind=kind,
        branch_target=branch_target,
        is_unknown=is_unknown,
        note=note,
        subop=subop,
    )


class StatsTests(unittest.TestCase):
    def test_subop_label_and_count_instructions_with_unknown_spans(self) -> None:
        i0 = _inst(0x00, 4, "get_sr", "alu")
        i1 = _inst(0x04, 14, "device_load", "mem")
        i2 = _inst(0x12, 6, "f32_alu", "alu", subop="fadd32")
        i3 = _inst(0x18, 6, "f32_alu", "alu", subop="fmul32")
        i4 = _inst(0x1E, 12, "mma", "mma", subop="acc.f32")
        i5 = _inst(0x2A, 10, "iadd_isub", "alu", subop="iadd")
        i6 = _inst(0x34, 8, "unknown", "other", is_unknown=True, note="8 bytes")
        i7 = _inst(0x3C, 14, "device_store", "mem")
        i8 = _inst(0x4A, 4, "stop", "stop")

        self.assertEqual(subop_label(i0), "get_sr")
        self.assertEqual(subop_label(i2), "f32_alu/fadd32")

        scope = count_instructions((i0, i1, i2, i3, i4, i5, i6, i7, i8), label="kernel")
        self.assertEqual(scope.decoded_instructions, 8)
        self.assertEqual(scope.unknown_spans, 1)
        self.assertEqual(scope.decoded_bytes, 70)
        self.assertEqual(scope.unknown_bytes, 8)
        self.assertEqual(scope.total_bytes, 78)

        self.assertEqual(scope.kind_counts(), {"alu": 4, "mem": 2, "mma": 1, "stop": 1})
        self.assertEqual(
            scope.mnemonic_counts(),
            {
                "device_load": 1,
                "device_store": 1,
                "f32_alu": 2,
                "get_sr": 1,
                "iadd_isub": 1,
                "mma": 1,
                "stop": 1,
            },
        )
        self.assertEqual(
            scope.subop_counts(),
            {
                "device_load": 1,
                "device_store": 1,
                "f32_alu/fadd32": 1,
                "f32_alu/fmul32": 1,
                "get_sr": 1,
                "iadd_isub/iadd": 1,
                "mma/acc.f32": 1,
                "stop": 1,
            },
        )

        # Sorting: count desc, then bytes desc, then name asc
        self.assertEqual([r.name for r in scope.by_kind], ["alu", "mem", "mma", "stop"])
        self.assertEqual(scope.by_mnemonic[0].name, "f32_alu")
        self.assertEqual(scope.by_mnemonic[0].count, 2)
        self.assertEqual(scope.by_mnemonic[0].bytes, 12)
        self.assertAlmostEqual(scope.by_mnemonic[0].inst_pct, 25.0)

        # Mix breakdown & ratios
        self.assertEqual(scope.mix.mma, 1)
        self.assertEqual(scope.mix.fp_alu, 2)
        self.assertEqual(scope.mix.int_alu, 1)
        self.assertEqual(scope.mix.mov_sr, 1)
        self.assertEqual(scope.mix.mem, 2)
        self.assertEqual(scope.mix.ctrl, 1)
        self.assertEqual(scope.mix.other, 0)
        self.assertAlmostEqual(scope.mix.alu_mma_to_mem or 0.0, 2.0)
        self.assertAlmostEqual(scope.mix.fp_mma_to_mem or 0.0, 1.5)

    def test_float_icmp_and_icmpsel_count_under_fp_alu(self) -> None:
        insts = (
            _inst(0x00, 14, "device_load", "mem"),
            _inst(0x0E, 6, "icmpsel", "alu", subop="fmin"),
            _inst(0x14, 6, "icmpsel", "alu", subop="fmax"),
            _inst(0x1A, 10, "icmpsel", "alu", subop="fcmpsel.flt"),
            _inst(0x24, 6, "icmp", "alu", subop="fgt"),
            _inst(0x2A, 6, "icmpsel", "alu", subop="umin"),
            _inst(0x30, 10, "icmpsel", "alu", subop="icmpsel.slt"),
            _inst(0x3A, 6, "icmp", "alu", subop="ieq"),
            _inst(0x40, 14, "device_store", "mem"),
            _inst(0x4E, 4, "stop", "stop"),
        )
        scope = count_instructions(insts, label="kernel")
        self.assertEqual(scope.mix.fp_alu, 4)
        self.assertEqual(scope.mix.int_alu, 3)
        self.assertAlmostEqual(scope.mix.fp_mma_to_mem or 0.0, 2.0)
        self.assertAlmostEqual(scope.mix.alu_mma_to_mem or 0.0, 3.5)

    def test_count_instructions_empty_and_no_mem_ratios(self) -> None:
        empty = count_instructions(())
        self.assertEqual(empty.decoded_instructions, 0)
        self.assertEqual(empty.total_bytes, 0)
        self.assertEqual(empty.by_kind, ())
        self.assertIsNone(empty.mix.alu_mma_to_mem)
        self.assertIsNone(empty.mix.fp_mma_to_mem)

        only_stop = count_instructions((_inst(0x00, 4, "stop", "stop"),))
        self.assertEqual(only_stop.mix.ctrl, 1)
        self.assertIsNone(only_stop.mix.alu_mma_to_mem)
        rendered = format_scope_stats(only_stop, group="kind")
        self.assertIn("alu+mma/mem=n/a", rendered)
        self.assertIn("BY KIND:", rendered)
        self.assertNotIn("BY MNEMONIC:", rendered)

    def test_analyze_kernel_stats_with_loop_formatting_and_json(self) -> None:
        # 0x00: mov_imm8 (2B) -> header 0x02
        # 0x02: device_load (14B)
        # 0x10: f32_alu/fadd32 (6B)
        # 0x16: jmp_exec_any -> 0x02 (10B)
        # 0x20: stop (4B)
        insts = (
            _inst(0x00, 2, "mov_imm8", "alu"),
            _inst(0x02, 14, "device_load", "mem"),
            _inst(0x10, 6, "f32_alu", "alu", subop="fadd32"),
            _inst(0x16, 10, "jmp_exec_any", "branch", branch_target=0x02),
            _inst(0x20, 4, "stop", "stop"),
        )
        res = DecodeResult("applegpu_g15s", 0x00, insts, 36, 36, 0, ())
        cfg = build_cfg(res)
        binary = KernelBinary(
            arch="applegpu_g15s",
            text=b"\x00" * 36,
            main_offset=0x00,
            symbols={"_agc.main": 0x00},
            sha256="deadbeef",
            source_path="loop_test.metal",
            name="loop_kernel",
        )

        kstats = analyze_kernel_stats(binary, result=res, cfg=cfg)
        self.assertEqual(kstats.label, "loop_kernel")
        self.assertEqual(kstats.kernel.decoded_instructions, 5)
        self.assertEqual(len(kstats.loops), 1)
        lp = kstats.loops[0]
        self.assertEqual(lp.header, 0x02)
        self.assertEqual(lp.stats.decoded_instructions, 3)
        self.assertEqual(lp.stats.total_bytes, 30)
        self.assertEqual(lp.stats.subop_counts(), {"device_load": 1, "f32_alu/fadd32": 1, "jmp_exec_any": 1})

        txt_all = format_kernel_stats(kstats, group="all")
        self.assertIn("INSTRUCTION COUNTS: loop_kernel (applegpu_g15s)", txt_all)
        self.assertIn("BY KIND:", txt_all)
        self.assertIn("BY MNEMONIC:", txt_all)
        self.assertIn("BY SUBOP:", txt_all)
        self.assertIn("f32_alu/fadd32", txt_all)
        self.assertIn("LOOP INSTRUCTION COUNTS (1):", txt_all)
        self.assertIn("LOOP BB_0x0002", txt_all)

        txt_top = format_kernel_stats(kstats, group="subop", top=2)
        self.assertNotIn("BY KIND:", txt_top)
        self.assertNotIn("BY MNEMONIC:", txt_top)
        self.assertIn("BY SUBOP:", txt_top)
        self.assertIn("... (3 more omitted)", txt_top)

        txt_loops = format_kernel_stats(kstats, group="mnemonic", loops_only=True)
        self.assertNotIn("totals: 5 insts", txt_loops)
        self.assertIn("totals: 3 insts", txt_loops)

        payload = json.loads(json.dumps(kernel_stats_to_dict(kstats)))
        self.assertEqual(payload["label"], "loop_kernel")
        self.assertEqual(payload["kernel"]["decoded_instructions"], 5)
        self.assertEqual(payload["loops"][0]["stats"]["decoded_instructions"], 3)
        self.assertEqual(payload["loops"][0]["stats"]["subop_counts"]["f32_alu/fadd32"], 1)

        with self.assertRaises(ValueError):
            format_kernel_stats(kstats, group="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            format_kernel_stats(kstats, top=0)

    def test_aggregate_table_csv_and_corpus_dict(self) -> None:
        insts_a = (
            _inst(0x00, 4, "get_sr", "alu"),
            _inst(0x04, 14, "device_load", "mem"),
            _inst(0x12, 6, "f32_alu", "alu", subop="fadd32"),
            _inst(0x18, 4, "stop", "stop"),
        )
        res_a = DecodeResult("applegpu_g15s", 0x00, insts_a, 28, 28, 0, ())
        bin_a = KernelBinary(
            arch="applegpu_g15s",
            text=b"\x00" * 28,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="aaa",
            source_path="a.archive",
            name="kern_a",
        )
        ks_a = analyze_kernel_stats(bin_a, result=res_a, cfg=build_cfg(res_a))

        insts_b = (
            _inst(0x00, 12, "mma", "mma", subop="acc.f32"),
            _inst(0x0C, 6, "f32_alu", "alu", subop="fadd32"),
            _inst(0x12, 4, "unknown", "other", is_unknown=True),
            _inst(0x16, 4, "stop", "stop"),
        )
        res_b = DecodeResult("applegpu_g16s", 0x00, insts_b, 26, 22, 4, ())
        bin_b = KernelBinary(
            arch="applegpu_g16s",
            text=b"\x00" * 26,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="bbb",
            source_path="b.archive",
            name="kern_b",
        )
        ks_b = analyze_kernel_stats(bin_b, result=res_b, cfg=build_cfg(res_b))

        agg = aggregate_scope_stats([ks_a.kernel, ks_b.kernel], label="corpus")
        self.assertEqual(agg.decoded_instructions, 7)
        self.assertEqual(agg.unknown_spans, 1)
        self.assertEqual(agg.decoded_bytes, 50)
        self.assertEqual(agg.unknown_bytes, 4)
        self.assertEqual(agg.total_bytes, 54)
        self.assertEqual(agg.subop_counts()["f32_alu/fadd32"], 2)
        self.assertEqual(agg.mix.mma, 1)
        self.assertEqual(agg.mix.fp_alu, 2)

        table = format_stats_table([ks_a, ks_b], group="subop", top=3)
        self.assertIn("KERNEL INSTRUCTION TABLE (2 kernels):", table)
        self.assertIn("a.archive:kern_a", table)
        self.assertIn("b.archive:kern_b", table)
        self.assertIn("TOTAL", table)
        self.assertIn("AGGREGATE INSTRUCTION COUNTS (2 kernels):", table)
        self.assertIn("BY SUBOP:", table)

        table_no_agg = format_stats_table([ks_a, ks_b], include_aggregate=False)
        self.assertNotIn("AGGREGATE INSTRUCTION COUNTS", table_no_agg)

        empty_table = format_stats_table([])
        self.assertIn("0 kernels", empty_table)

        csv_text = format_stats_csv([ks_a, ks_b])
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["label"], "kern_a")
        self.assertEqual(rows[0]["insts"], "4")
        self.assertEqual(rows[0]["mem"], "1")
        self.assertEqual(rows[1]["label"], "kern_b")
        self.assertEqual(rows[1]["unknown_spans"], "1")
        self.assertEqual(rows[1]["mma"], "1")

        corpus_dict = json.loads(json.dumps(corpus_stats_to_dict([ks_a, ks_b])))
        self.assertEqual(corpus_dict["kernel_count"], 2)
        self.assertEqual(corpus_dict["aggregate"]["decoded_instructions"], 7)
        self.assertEqual(len(corpus_dict["kernels"]), 2)


if __name__ == "__main__":
    unittest.main()
