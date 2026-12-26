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
        # Both get_sr (move slot 1) and device_load (device) are async producers.
        self.assertEqual(sb.total_async_producers, 2)
        # device_load byte-1 bit 4 (bit 12) waits on get_sr slot 1; fmul32.imm waits on device_load.
        self.assertEqual(sb.total_wait_points, 2)
        self.assertEqual(sb.max_in_flight, 1)
        self.assertEqual(sb.high_stall_count, 2)

        dev_deps = [d for d in sb.dependencies if d.async_domain == "device"]
        self.assertEqual(len(dev_deps), 1)
        dep = dev_deps[0]
        self.assertEqual(dep.async_domain, "device")
        self.assertEqual(dep.producer_slot, 6)
        self.assertEqual(dep.inst_distance, 0)
        self.assertEqual(dep.alu_between, 0)
        self.assertTrue(dep.has_explicit_wait)
        self.assertEqual(dep.severity, "high")

        # The second read of r1 (at device_store 0x18) was already drained at 0x04
        # and must not be re-scored as a fresh high stall.
        by_pair = {(d.producer_offset, d.consumer_offset): d for d in sb.dependencies}
        self.assertEqual(by_pair[(0x00, 0x04)].severity, "high")
        self.assertEqual(by_pair[(0x00, 0x18)].wait_offset, 0x04)
        self.assertEqual(by_pair[(0x00, 0x18)].severity, "none")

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
        dev_deps = [d for d in sb.dependencies if d.async_domain == "device"]
        self.assertEqual(len(dev_deps), 1)
        dep = dev_deps[0]
        self.assertEqual(dep.inst_distance, 4)
        self.assertEqual(dep.alu_between, 4)
        self.assertTrue(dep.has_explicit_wait)
        self.assertEqual(dep.severity, "low")

    def test_atomic_results_link_through_return_register_moves(self) -> None:
        # Real vectors from probes.atomics atomic_simple (slot 1) and atomic_ret_hp96 (slot 4).
        stream = (
            "6711540000800100004200002000"  # 0x00: device_atomic add s0, val=r3, idx=imm(0x0) (slot 1)
            "0c8009a700200000"              # 0x0e: mov r0, s0 (wait slot 1)
            "6781541000802f00004800002000"  # 0x16: device_atomic add s16, val=r95, idx=imm(0x0) (slot 4)
            "eca059a500000030"              # 0x24: mov r94, s16 (wait slot 4)
            "0e000000"
        )
        sb = analyze_scoreboard(_decode_cfg(stream))
        pairs = []
        for dep in sb.dependencies:
            pairs.append((dep.producer_offset, dep.consumer_offset, dep.registers, dep.has_explicit_wait, dep.producer_slot))
        self.assertEqual(
            pairs,
            [
                (0x00, 0x0E, ("s0l", "s0h"), True, 1),
                (0x16, 0x24, ("s16l", "s16h"), True, 4),
            ],
        )

    def test_per_slot_wait_drains_only_matching_slot(self) -> None:
        # Interleaved atomics on slots 1, 2, 5: waiting on slot 1 must leave slot 2 in flight.
        # The atomics clear bit 12 (their own slot-1 wait) so only the wait instruction drains.
        stream = (
            "6701540000800100004200002000"  # 0x00: device_atomic add r64 (slot 1)
            "6701541000802f00004404002000"  # 0x0e: device_atomic add r80 (slot 2)
            "0604"                          # 0x1c: wait slots=1 (drains slot 1 only)
            "6701540400800100004a08002000"  # 0x1e: device_atomic add r68 (slot 5)
            "670154010080010000420c002000"  # 0x2c: device_atomic add r65 (slot 1) -> slots 2,5,1 active
            "0c8010a5"                      # 0x3a: mov r0, r64 (no wait; drained at 0x1c)
            "3ca0090100400000"              # 0x3e: mov r3, r80 (wait slot 2)
            "1c880801"                      # 0x46: mov r1, r68 (no wait; slot 5 still un-drained)
            "0e000000"                      # 0x4a: stop
        )
        cfg = _decode_cfg(stream)
        sb = analyze_scoreboard(cfg)
        # Atomics 0x1e and 0x2c plus the three r64+ copies, which are move producers.
        self.assertEqual(sb.max_in_flight, 5)

        by_prod = {}
        for dep in sb.dependencies:
            by_prod[dep.producer_offset] = dep

        dep_s1 = by_prod[0x00]
        self.assertEqual(dep_s1.producer_slot, 1)
        self.assertTrue(dep_s1.has_explicit_wait)
        self.assertEqual(dep_s1.wait_offset, 0x1C)

        dep_s2 = by_prod[0x0E]
        self.assertEqual(dep_s2.producer_slot, 2)
        self.assertTrue(dep_s2.has_explicit_wait)
        self.assertEqual(dep_s2.wait_offset, 0x3E)

        dep_s5 = by_prod[0x1E]
        self.assertEqual(dep_s5.producer_slot, 5)
        self.assertFalse(dep_s5.has_explicit_wait)
        self.assertIsNone(dep_s5.wait_offset)

        report = format_scoreboard(cfg, sb)
        self.assertIn("slot=1", report)
        self.assertIn("slot=2", report)
        self.assertIn("slot=5", report)

        sb_dict = scoreboard_to_dict(sb)
        dep_slots = [d["producer_slot"] for d in sb_dict["dependencies"]]
        self.assertEqual(dep_slots, [1, 2, 5])

    def test_mismatched_slot_wait_on_consumer_does_not_drain_other_slot(self) -> None:
        stream = (
            "6711541000802f00004404002000"  # 0x00: device_atomic add r80 (slot 2)
            "3ca0090100200000"              # 0x0e: mov r3, r80 (wait slot 1 — wrong slot)
            "3ca0090100400000"              # 0x16: mov r3, r80 (wait slot 2 — matching slot)
            "0e000000"                      # 0x1e: stop
        )
        sb = analyze_scoreboard(_decode_cfg(stream))
        self.assertEqual(len(sb.dependencies), 2)

        first, second = sb.dependencies
        self.assertEqual(first.consumer_offset, 0x0E)
        self.assertFalse(first.has_explicit_wait)
        self.assertIsNone(first.wait_offset)
        self.assertEqual(first.severity, "medium")

        self.assertEqual(second.consumer_offset, 0x16)
        self.assertTrue(second.has_explicit_wait)
        self.assertEqual(second.wait_offset, 0x16)

    def test_already_drained_slot_retains_first_wait_offset(self) -> None:
        # Mirrors probes.atomics atomic_wait_hp90_a6 (slot 5 drained, later read carries slot 4 wait).
        stream = (
            "6711540400800100004a08002000"  # 0x00: device_atomic add r68 (slot 5)
            "1c88090100000040"              # 0x0e: mov r1, r68 (wait slot 5)
            "2c88090100000020"              # 0x16: mov r2, r68 (wait slot 4)
            "0e000000"                      # 0x1e: stop
        )
        sb = analyze_scoreboard(_decode_cfg(stream))
        self.assertEqual(len(sb.dependencies), 2)
        self.assertEqual(sb.dependencies[0].wait_offset, 0x0E)
        self.assertEqual(sb.dependencies[0].severity, "high")
        self.assertEqual(sb.dependencies[1].wait_offset, 0x0E)
        self.assertEqual(sb.dependencies[1].severity, "none")
        self.assertEqual(sb.high_stall_count, 1)

    def test_multi_slot_wait_drains_only_matching_slots(self) -> None:
        # Bit 12 (a slot-1 wait) is cleared on every producer so only the wait instruction drains.
        # 0x00 device_load uses slot 6 (bits 70-72 = 5), so wait slots=1,2 must NOT drain it.
        stream = (
            "6700440000012000510100404600"  # 0x00: device_load reg=r0 (slot 6)
            "6701540000800100004200002000"  # 0x0e: device_atomic add s0 (slot 1)
            "6701541000802f00004404002000"  # 0x1c: device_atomic add s16 (slot 2)
            "6701540400800100004a08002000"  # 0x2a: device_atomic add s4 (slot 5)
            "060c"                          # 0x38: wait slots=1,2
            "09051c010000"                  # 0x3a: fadd32 r0, r2, r0 (consumes r0, no wait)
            "0c8010a5"                      # 0x40: mov r0, s0 (no wait)
            "2ca00801"                      # 0x44: mov r2, s16 (no wait)
            "1c880801"                      # 0x48: mov r1, s4 (no wait)
            "0e000000"                      # 0x4c: stop
        )
        sb = analyze_scoreboard(_decode_cfg(stream))
        by_prod = {}
        for dep in sb.dependencies:
            by_prod[dep.producer_offset] = dep

        self.assertEqual(by_prod[0x00].producer_slot, 6)
        self.assertIsNone(by_prod[0x00].wait_offset)
        self.assertFalse(by_prod[0x00].has_explicit_wait)
        self.assertEqual(by_prod[0x0E].wait_offset, 0x38)
        self.assertEqual(by_prod[0x1C].wait_offset, 0x38)
        self.assertIsNone(by_prod[0x2A].wait_offset)
        self.assertFalse(by_prod[0x2A].has_explicit_wait)

    def test_slot_specific_wait_does_not_drain_unrelated_load_or_untagged_mma(self) -> None:
        # Mirrors examples/03_threadgroup_barrier: 0x0016 waits on slot 1 (for 0x0012 get_sr)
        # and must not falsely drain 0x0004 device_load (slot 6), which is drained at 0x002a.
        tg_stream = (
            "1ca01006"                      # 0x00: get_sr r1, tid.x (slot 1)
            "6710440000012000510100404600"  # 0x04: device_load r0 (wait 1, prod slot 6)
            "24a71006"                      # 0x12: get_sr r2l, tgit_linear (slot 1)
            "2b050fbf102200000000"          # 0x16: bitop and r2, r2, 0x3f (wait slot 1)
            "23040681160a00000000"          # 0x20: bitop xor r2h, r2l, 0x1
            "e702560008088000440200300200"  # 0x2a: threadgroup_store r0, idx=r2l (wait slot 6)
            "070454610900"                  # 0x38: threadgroup_barrier
            "67025400080a8000440d00c00800"  # 0x3e: threadgroup_load r0, idx=r2h (prod slot 6)
            "e700560001012100110000901100"  # 0x4c: device_store r0, idx=r1 (wait slot 6)
            "0e000000"                      # 0x5a: stop
        )
        sb = analyze_scoreboard(_decode_cfg(tg_stream))
        by_pair = {(d.producer_offset, d.consumer_offset): d for d in sb.dependencies}
        self.assertEqual(by_pair[(0x04, 0x2A)].producer_slot, 6)
        self.assertEqual(by_pair[(0x04, 0x2A)].wait_offset, 0x2A)
        self.assertEqual(by_pair[(0x3E, 0x4C)].producer_slot, 6)
        self.assertEqual(by_pair[(0x3E, 0x4C)].wait_offset, 0x4C)
        # All prior loads/get_sr were drained before 0x38, leaving only 0x2a threadgroup_store pending.
        self.assertEqual(len(sb.barriers), 1)
        self.assertEqual(sb.barriers[0].pending_async_count, 1)
        self.assertEqual(sb.barriers[0].pending_domains, ("threadgroup",))

        # An untagged producer (mma, producer_slot=None) must not be drained by a slot-1 wait.
        mma_stream = (
            "cf025400018407004a402400"      # 0x00: mma mul.f32 r0..r1 (producer_slot=None)
            "0604"                          # 0x0c: wait slots=1 (unrelated slot)
            "e700540000000000190100900800"  # 0x0e: device_store r0..r1 (no wait)
            "0e000000"
        )
        mma_sb = analyze_scoreboard(_decode_cfg(mma_stream))
        mma_deps = [d for d in mma_sb.dependencies if d.producer_offset == 0x00]
        self.assertEqual(len(mma_deps), 1)
        self.assertIsNone(mma_deps[0].producer_slot)
        self.assertIsNone(mma_deps[0].wait_offset)
        self.assertFalse(mma_deps[0].has_explicit_wait)

    def test_mov_copy_result_slot_links_to_reader_wait(self) -> None:
        # probes.atomics mov_slot_chain_*: the copy's result slot (bits 29-31 + 1) matches the
        # reader's bits 12-17 wait; an unrelated slot wait does not drain it.
        matched = _decode_cfg(
            "2c8019a500200000"  # 0x00: mov r2, r64 (result slot 6)
            "9f015604030810e81605"  # 0x08: iadd r2, r2, r2 (bit 17, slot 6)
            "0e000000"
        )
        dep = analyze_scoreboard(matched).dependencies[0]
        self.assertEqual((dep.producer_mnemonic, dep.async_domain, dep.producer_slot), ("mov", "move", 6))
        self.assertTrue(dep.has_explicit_wait)
        self.assertEqual(dep.wait_offset, 0x08)

        mismatched = _decode_cfg(
            "2c80192500400000"  # 0x00: mov r2, r64 (result slot 2)
            "9f015604030810e81605"  # 0x08: iadd r2, r2, r2 (bit 17, slot 6)
            "0e000000"
        )
        dep = analyze_scoreboard(mismatched).dependencies[0]
        self.assertEqual(dep.producer_slot, 2)
        self.assertFalse(dep.has_explicit_wait)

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
        # get_sr (drained at first device_load) plus the two in-flight device_load producers.
        self.assertEqual(sb.total_async_producers, 3)
        self.assertEqual(sb.total_barriers, 1)
        self.assertEqual(sb.max_in_flight, 2)
        self.assertEqual(len(sb.barriers), 1)
        # get_sr was already drained at the first device_load, leaving only the 2 device loads pending.
        self.assertEqual(sb.barriers[0].pending_async_count, 2)
        self.assertEqual(sb.barriers[0].pending_domains, ("device",))
        self.assertEqual(sb.barriers[0].mem_flags, ("threadgroup",))
        dev_deps = [d for d in sb.dependencies if d.async_domain == "device"]
        self.assertEqual(len(dev_deps), 2)
        for dep in dev_deps:
            self.assertTrue(dep.barrier_between)
            self.assertEqual(dep.severity, "none")

    def test_get_sr_result_slot_links_to_consumer_and_icmp_icmpsel_waits(self) -> None:
        stream = (
            "24951486"              # 0x00: get_sr r2h, active_thread_index_in_simdgroup (slot 5)
            "249410a6"              # 0x04: get_sr r2l, active_thread_index_in_quad (slot 6)
            "04a41006"              # 0x08: get_sr r0l, tgit.x (slot 1)
            "0a0022900522"          # 0x0c: icmp 6B ult p0, r0l, 0x10 (wait slot 1)
            "32046d8026810fa22280"  # 0x12: icmpsel 10B (reads r2, wait slot 5)
            "32040d80268107c22280"  # 0x1c: icmpsel 10B (reads r2, wait slot 6)
            "0e000000"
        )
        sb = analyze_scoreboard(_decode_cfg(stream))
        by_pair = {(d.producer_offset, d.consumer_offset): d for d in sb.dependencies}
        self.assertEqual(by_pair[(0x08, 0x0C)].producer_slot, 1)
        self.assertEqual(by_pair[(0x08, 0x0C)].wait_offset, 0x0C)
        self.assertEqual(by_pair[(0x00, 0x12)].producer_slot, 5)
        self.assertEqual(by_pair[(0x00, 0x12)].wait_offset, 0x12)
        # 0x12 reads only r2h (from 0x00, slot 5), not r2l (from 0x04, slot 6).
        self.assertNotIn((0x04, 0x12), by_pair)
        self.assertEqual(by_pair[(0x04, 0x1C)].producer_slot, 6)
        self.assertEqual(by_pair[(0x04, 0x1C)].wait_offset, 0x1C)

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

        # Must-wait join semantics: 0x04 enters the loop header 0x12 un-waited, so 0x04 -> 0x12
        # must NOT inherit a causally impossible wait at 0x24 from the back-edge; by contrast,
        # loop-carried 0x16 -> 0x12 only arrives via the back-edge after waiting at 0x24.
        by_pair = {(d.producer_offset, d.consumer_offset): d for d in sb.dependencies}
        self.assertIsNone(by_pair[(0x04, 0x12)].wait_offset)
        self.assertFalse(by_pair[(0x04, 0x12)].has_explicit_wait)
        self.assertEqual(by_pair[(0x16, 0x12)].wait_offset, 0x24)
        self.assertTrue(by_pair[(0x16, 0x12)].loop_carried)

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

    def test_diamond_join_uses_must_wait_semantics(self) -> None:
        # 0x00: device_load r0 (slot 6, 14B) + jmp_exec_none -> 0x1a (10B, skips wait at 0x18)
        # 0x18: wait slots=6 (2B) -> falls through to 0x1a
        # 0x1a: device_store r0 (14B, no wait) + stop (4B)
        # Because the taken path 0x00 -> 0x1a did not wait, 0x00 is NOT guaranteed drained at 0x1a.
        rel_skip = struct.pack("<q", 12)[:6].hex()  # 0x0e + 12 = 0x1a
        stream = (
            "6700440000012000510100404600"  # 0x00: device_load reg=r0 (slot 6)
            f"0f0154{rel_skip}00"           # 0x0e: jmp_exec_none -> 0x1a
            "0680"                          # 0x18: wait slots=6 (only on fallthrough arm)
            "e700540001012100110000901100"  # 0x1a: device_store reg=r0 (no wait)
            "0e000000"                      # 0x28: stop
        )
        sb = analyze_scoreboard(_decode_cfg(stream))
        by_pair = {(d.producer_offset, d.consumer_offset): d for d in sb.dependencies}
        self.assertIsNone(by_pair[(0x00, 0x1A)].wait_offset)
        self.assertFalse(by_pair[(0x00, 0x1A)].has_explicit_wait)

    def test_predicated_if_wait_does_not_drain_inactive_lanes(self) -> None:
        # 0x00: device_load r0 (slot 6, 14B)
        # 0x0e: if_icmp if p0 (4B, predicated without jmp_exec_none)
        # 0x12:   wait slots=6 (2B, executes only on active lanes)
        # 0x14: pop_exec n=1 (6B)
        # 0x1a: device_store r0 (14B, no wait) -> inactive lanes never waited!
        # 0x28: stop (4B)
        stream_if = (
            "6700440000012000510100404600"  # 0x00: device_load r0 (slot 6)
            "0f055401"                      # 0x0e: if_icmp if p0
            "0680"                          # 0x12: wait slots=6
            "0f0604010000"                  # 0x14: pop_exec n=1
            "e700540001012100110000901100"  # 0x1a: device_store r0 (no wait)
            "0e000000"                      # 0x28: stop
        )
        sb_if = analyze_scoreboard(_decode_cfg(stream_if))
        by_pair_if = {(d.producer_offset, d.consumer_offset): d for d in sb_if.dependencies}
        self.assertIsNone(by_pair_if[(0x00, 0x1A)].wait_offset)
        self.assertFalse(by_pair_if[(0x00, 0x1A)].has_explicit_wait)

        # When BOTH `if` and `else` arms wait on slot 6, all lanes drained before 0x20.
        stream_ie = (
            "6700440000012000510100404600"  # 0x00: device_load r0 (slot 6)
            "0f055401"                      # 0x0e: if_icmp if p0
            "0680"                          # 0x12: wait slots=6
            "0f040419"                      # 0x14: else_icmp
            "0680"                          # 0x18: wait slots=6
            "0f0604010000"                  # 0x1a: pop_exec n=1
            "e700540001012100110000901100"  # 0x20: device_store r0 (no wait)
            "0e000000"                      # 0x2e: stop
        )
        sb_ie = analyze_scoreboard(_decode_cfg(stream_ie))
        by_pair_ie = {(d.producer_offset, d.consumer_offset): d for d in sb_ie.dependencies}
        self.assertEqual(by_pair_ie[(0x00, 0x20)].wait_offset, 0x12)
        self.assertTrue(by_pair_ie[(0x00, 0x20)].has_explicit_wait)
        self.assertEqual(by_pair_ie[(0x00, 0x20)].severity, "high")

    def test_standalone_wait_freezes_distance_and_charges_first_consumer_once(self) -> None:
        # 0x00: device_load r0 (slot 6)
        # 0x0e: wait slots=6           (0 ALU between producer and wait -> high stall)
        # 0x10..0x20: 4x nop           (must NOT inflate distance past wait_offset)
        # 0x18: device_store r0        (first consumer -> charged "high", dist=0, alu=0)
        # 0x26: device_store r0        (second consumer -> already charged -> "none")
        stream = (
            "6700440000012000510100404600"  # 0x00: device_load r0 (slot 6)
            "0680"                          # 0x0e: wait slots=6
            "0600060006000600"              # 0x10..0x18: 4x nop
            "e700540001012100110000901100"  # 0x18: device_store r0
            "e700540001012100110000901100"  # 0x26: device_store r0
            "0e000000"                      # 0x34: stop
        )
        sb = analyze_scoreboard(_decode_cfg(stream))
        by_pair = {(d.producer_offset, d.consumer_offset): d for d in sb.dependencies}
        first = by_pair[(0x00, 0x18)]
        second = by_pair[(0x00, 0x26)]
        self.assertEqual((first.inst_distance, first.alu_between, first.wait_offset, first.severity), (0, 0, 0x0E, "high"))
        self.assertEqual((second.inst_distance, second.alu_between, second.wait_offset, second.severity), (0, 0, 0x0E, "none"))
        self.assertEqual(sb.high_stall_count, 1)

    def test_untagged_mma_does_not_inflate_max_in_flight(self) -> None:
        mma = "cf025400018407004a402400"  # mma mul.f32 r0..r1 (producer_slot=None)
        stream = mma * 6 + "e700540000000000190100900800" + "0e000000"
        sb = analyze_scoreboard(_decode_cfg(stream))
        self.assertEqual(sb.total_async_producers, 6)
        self.assertEqual(sb.max_in_flight, 0)

    def test_merge_entry_does_not_mix_same_iteration_distance_with_back_edge(self) -> None:
        # Loop header 0x00 has a producer 0x00 feeding consumer 0x0e directly in the same
        # iteration (dist=0) AND via back-edge 0x20 -> 0x00 (longer path).
        # The merged witness at 0x0e must report dist=0 with loop_carried=False, not a hybrid.
        rel_back = struct.pack("<q", -36)[:6].hex()  # 0x24 - 36 = 0x00
        stream = (
            "6700440000012000510100404600"  # 0x00: device_load r0 (slot 6)
            "e700560001012100110000901100"  # 0x0e: device_store r0 (wait slot 6)
            "09051c010000"                  # 0x1c: fadd32 r0, r2, r0
            "0600"                          # 0x22: nop
            f"0f0054{rel_back}00"           # 0x24: jmp_exec_any -> 0x00
            "0e000000"                      # 0x2e: stop
        )
        sb = analyze_scoreboard(_decode_cfg(stream))
        by_pair = {(d.producer_offset, d.consumer_offset): d for d in sb.dependencies}
        dep = by_pair[(0x00, 0x0E)]
        self.assertEqual(dep.inst_distance, 0)
        self.assertFalse(dep.loop_carried)


if __name__ == "__main__":
    unittest.main()
