"""Integration tests using the native archive compiler and verified probe families."""

import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from agx_disasm import cli
from agx_disasm.cfg import build_cfg
from agx_disasm.decoder import decode
from agx_disasm.macho import extract_kernel, extract_kernels, list_kernels
from agx_disasm.metadata import decode_preamble, extract_metadata
from agx_disasm.scoreboard import analyze_scoreboard
from compile_cache import ARCHIVE_BIN, compile_msl
from probes.atomics import PROBES as ATOMICS_PROBES
from probes.basic import PROBES as BASIC_PROBES
from probes.control_flow import PROBES as CF_PROBES
from probes.convert import PROBES as CONVERT_PROBES
from probes.fcmp import PROBES as FCMP_PROBES
from probes.high_regs import PROBES as HIGH_REGS_PROBES
from probes.int_alu import PROBES as INT_ALU_PROBES
from probes.math import PROBES as MATH_PROBES
from probes.metadata import PROBES as METADATA_PROBES
from probes.mma import PROBES as MMA_PROBES
from probes.mpp_large import PROBES as MPP_LARGE_PROBES
from probes.scoreboard import PROBES as SCOREBOARD_PROBES
from probes.simd_shuffle import PROBES as SIMD_SHUFFLE_PROBES
from probes.smoke import PROBES as SMOKE_PROBES
from probes.spills import PROBES as SPILLS_PROBES


@unittest.skipUnless(ARCHIVE_BIN.is_file(), "Native archive compiler not built (run ./scripts/build_tools.sh)")
class IntegrationTests(unittest.TestCase):
    def test_smoke_probes_compile_and_decode_stop(self) -> None:
        compiled = {}
        for name, (entry, source) in SMOKE_PROBES.items():
            binary = compile_msl(source, entry=entry, msl="4.0", name=name)
            self.assertTrue(binary.arch.startswith("applegpu_"))
            self.assertTrue(binary.text.endswith(b"\x0e\x00\x00\x00"))
            result = decode(binary)
            self.assertEqual(result.unknown_bytes, 0, msg=f"Unexpected unknown bytes in {name}")
            self.assertEqual(result.instructions[-1].mnemonic, "stop")
            self.assertEqual(result.invalid_branch_targets, ())
            compiled[name] = binary

        c1 = compiled["add_const_1"]
        c2 = compiled["add_const_2"]
        b1 = c1.text[c1.main_offset :]
        b2 = c2.text[c2.main_offset :]
        self.assertEqual(len(b1), len(b2))
        self.assertNotEqual(b1, b2)

    def test_verified_probe_families_decode_100_percent(self) -> None:
        selected = [
            ("basic", BASIC_PROBES, ("sr_tid_x", "sr_tgit_linear", "sr_dispatch_tptg", "mov_imm32_high_regs_2", "fadd_rr", "ffma_rrr", "fimm_values", "fimm_f16_values")),
            ("int_alu", INT_ALU_PROBES, ("iadd_u32_rr", "imad_u32", "shl_u32", "asr_i32", "and_u32")),
            ("control_flow", CF_PROBES, ("loop_dynamic_short", "loop_dynamic_long", "loop_nested", "barrier_tg")),
            ("mma", MMA_PROBES, ("tg_ld_f16", "sg_mma_f16_f32_acc", "sg_mma_diff_c", "coop_8", "mpp_matmul_f16_f32", "mpp_matmul_8_32_direct")),
            ("convert", CONVERT_PROBES, ("f32_to_f16", "f32_to_i32", "u16_to_f16", "bf16_to_f32", "f32_to_bf16")),
            ("fcmp", FCMP_PROBES, ("f32_cmp_ops", "f32_min_max_clamp", "if_fcmp", "while_fcmp")),
            ("math", MATH_PROBES, ("f32_sfu_ops", "f32_round_ops", "f16_math_ops")),
            ("simd_shuffle", SIMD_SHUFFLE_PROBES, ("simd_shuffles", "simd_reductions", "simd_int_and_quad")),
            ("atomics", ATOMICS_PROBES, ("dev_atomic_u32", "dev_atomic_cas_i32", "tg_atomic_u32", "dev_atomic_f32")),
            ("spills", SPILLS_PROBES, ("high_pressure_loop", "dynamic_local_array")),
            ("metadata", METADATA_PROBES, tuple(METADATA_PROBES.keys())),
            ("scoreboard", SCOREBOARD_PROBES, tuple(SCOREBOARD_PROBES.keys())),
            ("high_regs", HIGH_REGS_PROBES, tuple(HIGH_REGS_PROBES.keys())),
            ("mpp_large", MPP_LARGE_PROBES, tuple(MPP_LARGE_PROBES.keys())),
        ]
        for family_name, table, names in selected:
            for name in names:
                entry, source = table[name]
                binary = compile_msl(source, entry=entry, msl="4.0", name=name)
                result = decode(binary)
                self.assertEqual(
                    result.unknown_bytes,
                    0,
                    msg=f"{family_name}.{name} had {result.unknown_bytes} unknown bytes",
                )
                self.assertEqual(
                    result.invalid_branch_targets,
                    (),
                    msg=f"{family_name}.{name} had invalid branch targets",
                )
                self.assertEqual(result.instructions[-1].mnemonic, "stop")

    def test_control_flow_loop_detection(self) -> None:
        expected_loops = {
            "loop_dynamic_short": 1,
            "loop_dynamic_long": 1,
            "loop_two_sequential": 2,
            "loop_nested": 2,
        }
        for name, expected_count in expected_loops.items():
            entry, source = CF_PROBES[name]
            binary = compile_msl(source, entry=entry, msl="4.0", name=name)
            result = decode(binary)
            cfg = build_cfg(result)
            self.assertEqual(
                len(cfg.loops),
                expected_count,
                msg=f"{name} expected {expected_count} loops, got {len(cfg.loops)}",
            )

    def test_multi_kernel_archive_and_air_only_metallib(self) -> None:
        source = """#include <metal_stdlib>
using namespace metal;

kernel void kernel_alpha(
    device float *out [[buffer(0)]],
    constant uint &scale [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    out[tid] = float(tid * scale) + 1.0f;
}

kernel void kernel_beta(
    device const float *in [[buffer(0)]],
    device float *out [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    out[tid] = in[tid] * 2.0f + 3.0f;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            metal_path = tmp_dir / "multi.metal"
            archive_path = tmp_dir / "multi.archive"
            metal_path.write_text(source, encoding="utf-8")

            proc = subprocess.run(
                [
                    str(ARCHIVE_BIN),
                    "--entry",
                    "kernel_alpha",
                    "--entry",
                    "kernel_beta",
                    "--msl",
                    "4.0",
                    "--out",
                    str(archive_path),
                    str(metal_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            entries = list_kernels(archive_path)
            self.assertEqual([entry.name for entry in entries], ["kernel_alpha", "kernel_beta"])

            kernels = extract_kernels(archive_path)
            self.assertEqual(len(kernels), 2)
            for kernel in kernels:
                res = decode(kernel)
                self.assertEqual(res.unknown_bytes, 0)
                self.assertEqual(res.invalid_branch_targets, ())

            beta = extract_kernel(archive_path, kernel="kernel_beta")
            self.assertEqual(beta.name, "kernel_beta")
            self.assertEqual(beta.kernel_index, 1)

            alpha_by_idx = extract_kernel(archive_path, kernel=0)
            self.assertEqual(alpha_by_idx.name, "kernel_alpha")

            self.assertIn("__metallib", alpha_by_idx.metadata_sections)
            air_only_path = tmp_dir / "air_only.metallib"
            air_only_path.write_bytes(alpha_by_idx.metadata_sections["__metallib"])
            with self.assertRaises(ValueError) as ctx:
                extract_kernels(air_only_path)
            self.assertIn("AIR-only", str(ctx.exception))
            self.assertIn("kernel_alpha", str(ctx.exception))
            self.assertIn("kernel_beta", str(ctx.exception))

    def test_metadata_and_preamble_differential_invariants(self) -> None:
        metas = {}
        preambles = {}
        for name in (
            "gpr_low",
            "gpr_high",
            "buf_1",
            "buf_4",
            "buf_with_const_u32",
            "tg_none",
            "tg_1024b",
            "tg_4096b",
            "tg_dynamic",
            "spill_none",
            "spill_large",
            "custom_entry_name",
            "max_threads_256",
            "preamble_const_expr",
            "buf_sparse_bindings",
        ):
            entry, source = METADATA_PROBES[name]
            kb = compile_msl(source, entry=entry, msl="4.0", name=name)
            metas[name] = extract_metadata(kb)
            preambles[name] = decode_preamble(kb)

        self.assertGreater(metas["gpr_high"].gpr_count or 0, metas["gpr_low"].gpr_count or 0)
        self.assertEqual(len(metas["buf_1"].bindings), 1)
        self.assertEqual(len(metas["buf_4"].bindings), 4)
        self.assertEqual(metas["buf_with_const_u32"].bindings[2].address_space, "constant")
        self.assertEqual(metas["tg_none"].threadgroup_memory_bytes, 0)
        self.assertEqual(metas["tg_1024b"].threadgroup_memory_bytes, 1024)
        self.assertEqual(metas["tg_4096b"].threadgroup_memory_bytes, 4096)
        self.assertTrue(metas["tg_dynamic"].uses_dynamic_threadgroup_memory)
        self.assertEqual(metas["spill_none"].spill_bytes, 0)
        self.assertGreater(metas["spill_large"].spill_bytes or 0, 0)
        self.assertEqual(metas["custom_entry_name"].kernel_name, "my_custom_kernel")
        self.assertEqual(metas["max_threads_256"].max_total_threads_per_threadgroup, 256)
        sparse_map = {b.name: b.uniform_reg for b in metas["buf_sparse_bindings"].bindings}
        self.assertEqual(
            sparse_map,
            {"a": "u0:u1", "b": "u2:u3", "out": "u4:u5", "alpha": "u8"},
        )

        for pname in ("buf_with_const_u32", "preamble_const_expr"):
            pre = preambles[pname]
            assert pre is not None
            self.assertEqual(pre.decode_result.unknown_bytes, 0)
            self.assertGreater(pre.active_bytes, 4)

    def test_scoreboard_differential_probes(self) -> None:
        sb_d0 = analyze_scoreboard(
            build_cfg(decode(compile_msl(SCOREBOARD_PROBES["ld_use_dist_0"][1], entry="probe", name="ld_use_dist_0")))
        )
        sb_d4 = analyze_scoreboard(
            build_cfg(decode(compile_msl(SCOREBOARD_PROBES["ld_use_dist_4"][1], entry="probe", name="ld_use_dist_4")))
        )
        d0_alu = max(dep.alu_between for dep in sb_d0.dependencies)
        d4_alu = max(dep.alu_between for dep in sb_d4.dependencies)
        self.assertGreater(d4_alu, d0_alu)

        sb_bar_tg = analyze_scoreboard(
            build_cfg(decode(compile_msl(SCOREBOARD_PROBES["barrier_tg"][1], entry="probe", name="barrier_tg")))
        )
        sb_bar_dev = analyze_scoreboard(
            build_cfg(decode(compile_msl(SCOREBOARD_PROBES["barrier_dev"][1], entry="probe", name="barrier_dev")))
        )
        self.assertEqual(sb_bar_tg.barriers[0].mem_flags, ("threadgroup",))
        self.assertEqual(sb_bar_dev.barriers[0].mem_flags, ("device",))

        sb_loop = analyze_scoreboard(
            build_cfg(decode(compile_msl(SCOREBOARD_PROBES["loop_load_compute"][1], entry="probe", name="loop_load_compute")))
        )
        self.assertGreaterEqual(sb_loop.total_async_producers, 2)
        self.assertGreaterEqual(sb_loop.total_wait_points, 2)
        self.assertEqual(len(sb_loop.loop_summaries), 1)

    def test_cli_direct_metal_input_and_summary(self) -> None:
        source = """#include <metal_stdlib>
using namespace metal;

kernel void vec_scale(
    device const float *in [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant float &alpha [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    out[tid] = in[tid] * alpha + 1.0f;
}

kernel void loop_accum(
    device const float *in [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    float acc = 0.0f;
    for (uint i = 0; i < n; ++i) {
        acc += in[tid + i];
    }
    out[tid] = acc;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            metal_path = Path(tmp) / "direct_cli.metal"
            metal_path.write_text(source, encoding="utf-8")

            list_buf = io.StringIO()
            with contextlib.redirect_stdout(list_buf):
                rc = cli.main(["list", str(metal_path)])
            self.assertEqual(rc, 0)
            list_out = list_buf.getvalue()
            self.assertIn("loop_accum", list_out)
            self.assertIn("vec_scale", list_out)

            info_buf = io.StringIO()
            with contextlib.redirect_stdout(info_buf):
                rc = cli.main(["info", "--entry", "vec_scale", str(metal_path)])
            self.assertEqual(rc, 0)
            info_out = info_buf.getvalue()
            self.assertIn(f"source: {metal_path}", info_out)
            self.assertIn("name: vec_scale", info_out)

            sum_buf = io.StringIO()
            with contextlib.redirect_stdout(sum_buf):
                rc = cli.main(["disasm", "--summary", "--all-kernels", str(metal_path)])
            self.assertEqual(rc, 0)
            sum_out = sum_buf.getvalue()
            self.assertIn("KERNEL: loop_accum", sum_out)
            self.assertIn("KERNEL: vec_scale", sum_out)
            self.assertIn("METADATA:", sum_out)
            self.assertIn("DATAFLOW:", sum_out)
            self.assertIn("SCOREBOARD / STALLS:", sum_out)
            self.assertIn("LOOPS (1):", sum_out)

            diff_buf = io.StringIO()
            with contextlib.redirect_stdout(diff_buf):
                rc = cli.main(
                    [
                        "diff",
                        "--entry-a",
                        "vec_scale",
                        "--entry-b",
                        "loop_accum",
                        str(metal_path),
                        str(metal_path),
                    ]
                )
            self.assertEqual(rc, 0)
            diff_out = diff_buf.getvalue()
            self.assertIn("KERNEL DIFF:", diff_out)
            self.assertIn("A: vec_scale", diff_out)
            self.assertIn("B: loop_accum", diff_out)
            self.assertIn("LOOP COMPARISON:", diff_out)
            self.assertIn("Loop #0  (only in B):", diff_out)


if __name__ == "__main__":
    unittest.main()
