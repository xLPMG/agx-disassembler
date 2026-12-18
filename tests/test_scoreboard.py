"""Unit tests for scoreboard, wait, barrier drain, and stall analysis."""

import struct
import unittest

from agx_disasm.cfg import build_cfg
from agx_disasm.dataflow import analyze_dataflow, format_cfg_dot
from agx_disasm.decoder import decode
from agx_disasm.isa.g15s import G15S_ISA
from agx_disasm.macho import KernelBinary
from agx_disasm.scoreboard import (
    analyze_scoreboard,
    format_scoreboard,
    scoreboard_to_dict,
)


def _decode_cfg(hex_str: str):
    binary = KernelBinary(
        arch="applegpu_g15s",
        text=bytes.fromhex(hex_str),
        main_offset=0,
        symbols={"_agc.main": 0},
        sha256="sb-unit",
        source_path="synthetic.archive",
    )
    res = decode(binary, isa=G15S_ISA)
    assert res.unknown_bytes == 0, f"Unexpected unknown bytes: {res.unknown_bytes}"
    assert res.invalid_branch_targets == (), f"Invalid branch targets: {res.invalid_branch_targets}"
    return build_cfg(res)


class ScoreboardTests(unittest.TestCase):
    def test_immediate_load_to_use_is_high_stall(self) -> None:
        stream = (
            "1ca01006"                      # get_sr r1, tid.x
            "6710440000012000510100404600"  # device_load reg=r0, base=u0:u1, idx=r1
            "09b9150180c0"                  # fmul32.imm r0, fimm(0x5c), r0 (wait=0x6)
            "e700540001012100110000901100"  # device_store reg=r0, base=u2:u3, idx=r1
            "0e000000"
        )
        cfg = _decode_cfg(stream)
        sb = analyze_scoreboard(cfg)
        self.assertEqual(sb.total_async_producers, 1)
        self.assertEqual(sb.total_wait_points, 1)
        self.assertEqual(sb.max_in_flight, 1)
        self.assertEqual(sb.high_stall_count, 1)

        dep = sb.dependencies[0]
        self.assertEqual(dep.async_domain, "device")
        self.assertEqual(dep.inst_distance, 0)
        self.assertEqual(dep.alu_between, 0)
        self.assertTrue(dep.has_explicit_wait)
        self.assertEqual(dep.severity, "high")

    def test_four_independent_alu_ops_hide_latency_to_low_stall(self) -> None:
        indep_conv = "a707540403048c20"       # conv u32_to_f32 r2, r1 (no wait)
        indep_fma = "29050e1121b00202"        # ffma32 r2, r2, r8, r24 (no wait)
        stream = (
            "1ca01006"                        # get_sr r1, tid.x
            "6710440000012000510100404600"    # device_load reg=r0
            + indep_conv
            + indep_fma
            + indep_fma
            + indep_fma
            + "09b9150180c0"                  # fmul32.imm r0, fimm(0x5c), r0 (wait)
            + "0e000000"
        )
        cfg = _decode_cfg(stream)
        sb = analyze_scoreboard(cfg)
        self.assertEqual(sb.high_stall_count, 0)
        self.assertEqual(len(sb.dependencies), 1)
        dep = sb.dependencies[0]
        self.assertEqual(dep.inst_distance, 4)
        self.assertEqual(dep.alu_between, 4)
        self.assertTrue(dep.has_explicit_wait)
        self.assertEqual(dep.severity, "low")

    def test_atomic_results_link_through_return_register_moves(self) -> None:
        # probes.atomics atomic_idx_reg (byte 2 = 0x09) and atomic_ret_hp96 (byte 3 = 0x10 -> r80).
        stream = (
            "6711540000800100004200002000"  # 0x00: device_atomic r64, val=r0, base=u0:u1
            "0c8009a700200000"              # 0x0e: mov r0, r64
            "6711541000802f00004204002000"  # 0x16: device_atomic r80, val=r16, base=u0:u1
            "3ca0090100200000"              # 0x24: mov r3, r80
            "0e000000"
        )
        sb = analyze_scoreboard(_decode_cfg(stream))
        pairs = []
        for dep in sb.dependencies:
            pairs.append((dep.producer_offset, dep.consumer_offset, dep.registers, dep.has_explicit_wait))
        # The mov's wait encoding is not isolated, so the read-back is not reported as an explicit wait.
        self.assertEqual(
            pairs,
            [(0x00, 0x0E, ("r64l", "r64h"), False), (0x16, 0x24, ("r80l", "r80h"), False)],
        )

    def test_multiple_in_flight_loads_and_barrier_drain(self) -> None:
        stream = (
            "1ca01006"                      # get_sr r1, tid.x
            "6710540400012000510100404600"  # device_load reg=r2
            "6700440001012000110000404600"  # device_load reg=r0
            "070454610900"                  # threadgroup_barrier flags=0x961 (tg)
            "09051c010020"                  # fadd32 r0, r2, r0
            "0e000000"
        )
        cfg = _decode_cfg(stream)
        sb = analyze_scoreboard(cfg)
        self.assertEqual(sb.total_async_producers, 2)
        self.assertEqual(sb.total_barriers, 1)
        self.assertEqual(sb.max_in_flight, 2)
        self.assertEqual(len(sb.barriers), 1)
        self.assertEqual(sb.barriers[0].pending_async_count, 2)
        self.assertEqual(sb.barriers[0].mem_flags, ("threadgroup",))
        self.assertEqual(sb.high_stall_count, 0)
        for dep in sb.dependencies:
            self.assertTrue(dep.barrier_between)
            self.assertEqual(dep.severity, "none")

    def test_loop_carried_async_dependency_and_formatting(self) -> None:
        # 0x00: get_sr r0 (4B) + device_load r1 (14B) -> 0x12
        # 0x12 (loop header): fadd32 r1, r1, r2 (4B) + device_load r1 (14B)
        #       + while_icmp (wait, 4B) + jmp_exec_any -22 -> 0x12 (10B) -> 0x32
        # 0x32: device_store r1 (14B) + stop (4B)
        rel_bytes = struct.pack("<q", -22)[:6].hex()
        stream = (
            "0ca01006"                      # 0x00: get_sr r0
            "6710540200002000510100404600"  # 0x04: device_load r1
            "19031805"                      # 0x12: fadd32 r1, r1, r2
            "6700440200832000510100404600"  # 0x16: device_load r1 (loop-carried to 0x12)
            "8f045622"                      # 0x24: while_icmp (wait)
            f"0f0054{rel_bytes}00"          # 0x28: jmp_exec_any -> 0x12
            "e700540201002100110000901100"  # 0x32: device_store r1
            "0e000000"                      # 0x40: stop
        )
        cfg = _decode_cfg(stream)
        self.assertEqual(len(cfg.loops), 1)
        df = analyze_dataflow(cfg)
        sb = analyze_scoreboard(cfg, df)

        self.assertEqual(len(sb.loop_summaries), 1)
        ls = sb.loop_summaries[0]
        self.assertGreaterEqual(ls.loop_carried_deps, 1)
        self.assertTrue(any(dep.loop_carried for dep in sb.dependencies))

        report = format_scoreboard(cfg, sb)
        self.assertIn("SCOREBOARD / STALL SUMMARY:", report)
        self.assertIn("LOOP STALLS:", report)
        self.assertIn("loop_carried", report)

        dot = format_cfg_dot(cfg, df=df, sb=sb)
        self.assertIn("waits=", dot)
        self.assertIn("min_dist=", dot)

        sb_dict = scoreboard_to_dict(sb)
        self.assertEqual(sb_dict["total_async_producers"], sb.total_async_producers)
        self.assertIn("dependencies", sb_dict)


if __name__ == "__main__":
    unittest.main()
