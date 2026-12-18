"""Offline unit tests for side-by-side kernel metric comparison (agx_disasm.diff)."""

import json
import unittest

from agx_disasm.diff import (
    KernelMetrics,
    LoopMetrics,
    compare_kernels,
    diff_to_dict,
    extract_kernel_metrics,
    format_kernel_diff,
)
from agx_disasm.macho import KernelBinary
from tests.test_metadata import _CONST_U32_PREAMBLE, _TG_1024B_GPU_MD, _TG_1024B_LD_MD


def _make_simple_binary(name: str, with_metadata: bool = False) -> KernelBinary:
    code = bytes.fromhex(
        "1ca01006"  # get_sr r1, tid.x
        "0c2a"      # mov_imm8 r0, 0x2a
        "0e000000"  # stop
    )
    if with_metadata:
        return KernelBinary(
            arch="applegpu_g15s",
            text=_CONST_U32_PREAMBLE + code,
            main_offset=64,
            symbols={"_agc.main.constant_program": 0, "_agc.main": 64},
            sha256="aaaa1111",
            source_path=f"{name}.archive",
            name=name,
            metadata_sections={
                "__GPU_METADATA": _TG_1024B_GPU_MD,
                "__GPU_LD_MD": _TG_1024B_LD_MD,
            },
        )
    return KernelBinary(
        arch="applegpu_g15s",
        text=code,
        main_offset=0,
        symbols={"_agc.main": 0},
        sha256="bbbb2222",
        source_path=f"{name}.archive",
        name=name,
    )


def _make_load_store_binary(name: str) -> KernelBinary:
    code = bytes.fromhex(
        "1ca01006"                      # get_sr r1, tid.x
        "6710440000012000510100404600"  # device_load reg=r0
        "09b9150180c0"                  # fmul32.imm r0 (wait)
        "e700540001012100110000901100"  # device_store reg=r0
        "0e000000"                      # stop
    )
    return KernelBinary(
        arch="applegpu_g15s",
        text=code,
        main_offset=0,
        symbols={"_agc.main": 0},
        sha256="cccc3333",
        source_path=f"{name}.archive",
        name=name,
    )


class DiffTests(unittest.TestCase):
    def test_extract_and_compare_synthetic_binaries(self) -> None:
        bin_a = _make_simple_binary("baseline", with_metadata=True)
        bin_b = _make_load_store_binary("candidate")

        ma = extract_kernel_metrics(bin_a)
        self.assertEqual(ma.label, "baseline")
        self.assertEqual(ma.gpr_count, 3)
        self.assertEqual(ma.threadgroup_memory_bytes, 1024)
        self.assertEqual(ma.preamble_active_bytes, 38)
        self.assertEqual(ma.instruction_count, 3)

        diff = compare_kernels(bin_a, bin_b)
        by_name = {}
        for row in diff.deltas:
            by_name[row.name] = row

        self.assertEqual(by_name["instructions"].a, 3)
        self.assertEqual(by_name["instructions"].b, 5)
        self.assertEqual(by_name["instructions"].delta, 2)
        self.assertEqual(by_name["mem"].a, 0)
        self.assertEqual(by_name["mem"].b, 2)
        self.assertEqual(by_name["mem"].delta, 2)
        self.assertEqual(by_name["high_stalls"].a, 0)
        self.assertEqual(by_name["high_stalls"].b, 1)
        # Metadata present only on A -> delta is None
        self.assertEqual(by_name["gpr_count"].a, 3)
        self.assertIsNone(by_name["gpr_count"].b)
        self.assertIsNone(by_name["gpr_count"].delta)

        rendered = format_kernel_diff(diff)
        self.assertIn("KERNEL DIFF:", rendered)
        self.assertIn("A: baseline (applegpu_g15s)", rendered)
        self.assertIn("B: candidate (applegpu_g15s)", rendered)
        self.assertIn("[metadata]", rendered)
        self.assertIn("[code]", rendered)
        self.assertIn("[kinds]", rendered)
        self.assertIn("[dataflow]", rendered)
        self.assertIn("[stalls]", rendered)
        self.assertIn("+2", rendered)

        payload = diff_to_dict(diff)
        encoded = json.dumps(payload)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["a"]["label"], "baseline")
        self.assertEqual(decoded["b"]["label"], "candidate")
        self.assertEqual(decoded["loops"], [])

    def test_compare_metrics_booleans_zero_base_and_asymmetric_loops(self) -> None:
        loop_a0 = LoopMetrics(
            header=0x100,
            block_count=1,
            instruction_count=40,
            total_bytes=400,
            kind_counts={"alu": 10, "mem": 14, "mma": 16},
            peak_regs=40,
            peak_half_regs=78,
            live_in_half_regs=32,
            async_producers=14,
            wait_points=2,
            barrier_count=0,
            max_in_flight=12,
            min_distance=1,
            avg_distance=4.5,
            high_stall_count=4,
            loop_carried_deps=2,
        )
        loop_a1 = LoopMetrics(
            header=0x400,
            block_count=2,
            instruction_count=20,
            total_bytes=180,
            kind_counts={"alu": 12, "mem": 8},
            peak_regs=20,
            peak_half_regs=40,
            live_in_half_regs=16,
            async_producers=4,
            wait_points=1,
            barrier_count=1,
            max_in_flight=4,
            min_distance=None,
            avg_distance=None,
            high_stall_count=0,
            loop_carried_deps=0,
        )
        loop_b0 = LoopMetrics(
            header=0x120,
            block_count=1,
            instruction_count=68,
            total_bytes=720,
            kind_counts={"alu": 12, "mem": 24, "mma": 32},
            peak_regs=56,
            peak_half_regs=110,
            live_in_half_regs=48,
            async_producers=24,
            wait_points=2,
            barrier_count=1,
            max_in_flight=24,
            min_distance=0,
            avg_distance=6.0,
            high_stall_count=8,
            loop_carried_deps=6,
        )

        ma = KernelMetrics(
            label="direct",
            source_path="direct.metal",
            arch="applegpu_g15s",
            sha256="111",
            gpr_count=48,
            uniform_reg_count=40,
            threadgroup_memory_bytes=0,
            uses_dynamic_threadgroup_memory=False,
            spill_bytes=0,
            has_barrier=False,
            max_total_threads_per_threadgroup=256,
            binding_count=4,
            preamble_active_bytes=100,
            preamble_total_bytes=128,
            instruction_count=120,
            code_bytes=1000,
            unknown_bytes=0,
            coverage_pct=100.0,
            invalid_branch_count=0,
            block_count=6,
            loop_count=2,
            kind_counts={"alu": 50, "mem": 30, "mma": 32, "stop": 1, "sync": 7},
            peak_regs=40,
            peak_half_regs=78,
            max_gpr_index=47,
            def_use_edge_count=300,
            uniforms_read_count=20,
            async_producers=30,
            wait_points=4,
            barriers=0,
            max_in_flight=12,
            high_stalls=6,
            loops=(loop_a0, loop_a1),
        )
        mb = KernelMetrics(
            label="coop",
            source_path="coop.metal",
            arch="applegpu_g15s",
            sha256="222",
            gpr_count=64,
            uniform_reg_count=48,
            threadgroup_memory_bytes=16384,
            uses_dynamic_threadgroup_memory=False,
            spill_bytes=128,
            has_barrier=True,
            max_total_threads_per_threadgroup=256,
            binding_count=5,
            preamble_active_bytes=120,
            preamble_total_bytes=128,
            instruction_count=100,
            code_bytes=920,
            unknown_bytes=0,
            coverage_pct=100.0,
            invalid_branch_count=0,
            block_count=4,
            loop_count=1,
            kind_counts={"alu": 32, "mem": 28, "mma": 32, "stop": 1, "sync": 7},
            peak_regs=56,
            peak_half_regs=110,
            max_gpr_index=63,
            def_use_edge_count=280,
            uniforms_read_count=24,
            async_producers=28,
            wait_points=3,
            barriers=1,
            max_in_flight=24,
            high_stalls=8,
            loops=(loop_b0,),
        )

        diff = compare_kernels(ma, mb)
        self.assertEqual(len(diff.loop_comparisons), 2)
        self.assertIsNotNone(diff.loop_comparisons[0].loop_a)
        self.assertIsNotNone(diff.loop_comparisons[0].loop_b)
        self.assertIsNotNone(diff.loop_comparisons[1].loop_a)
        self.assertIsNone(diff.loop_comparisons[1].loop_b)

        text = format_kernel_diff(diff, label_a="v1", label_b="v2")
        self.assertIn("A: v1 (applegpu_g15s)", text)
        self.assertIn("B: v2 (applegpu_g15s)", text)
        # Zero-base delta must not attempt percentage division
        self.assertIn("+16384B", text)
        self.assertIn("+128B", text)
        # Boolean transition formatting
        self.assertIn("no -> yes", text)
        # Loop comparisons including loop present only in A
        self.assertIn("LOOP COMPARISON:", text)
        self.assertIn("Loop #0  A=BB_0x0100 (1 blk)  vs  B=BB_0x0120 (1 blk):", text)
        self.assertIn("mma 16->32 (+16)", text)
        self.assertIn("Loop #1  (only in A):", text)

        payload = diff_to_dict(diff)
        self.assertEqual(len(payload["loops"]), 2)
        self.assertIsNone(payload["loops"][1]["b"])


if __name__ == "__main__":
    unittest.main()
