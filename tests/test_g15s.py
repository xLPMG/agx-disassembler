"""Unit tests for the empirically verified applegpu_g15s ISA table."""

import unittest

from agx_disasm.decoder import DecodeResult, decode
from agx_disasm.isa.base import Immediate, reg_r, reg_s, reg_sr, reg_u
from agx_disasm.isa.g15s import G15S_ISA
from agx_disasm.macho import KernelBinary


def _decode_hex(hex_str: str, main_offset: int = 0) -> DecodeResult:
    raw = bytes.fromhex(hex_str)
    binary = KernelBinary(
        arch="applegpu_g15s",
        text=raw,
        main_offset=main_offset,
        symbols={"_agc.main": main_offset},
        sha256="unit-test",
        source_path="synthetic-from-probes",
    )
    return decode(binary, isa=G15S_ISA)


class G15sIsaTests(unittest.TestCase):
    def test_basic_scalar_and_memory_instructions(self) -> None:
        # Byte sequences taken directly from probes.smoke and probes.basic.
        stream = (
            "1ca01006"  # get_sr r1, tid.x (4B)
            "44821006"  # get_sr r4l, lane_id (4B)
            "2ca01106a0000000"  # get_sr r2, tid.x (8B)
            "0c2a"  # mov_imm8 r0, 0x2a
            "0cf802121808a201"  # mov_imm32 r0, 0x12345678
            "0c80023e0000000c"  # mov_imm32 r0, 0x3f800000 (1.0f)
            "0ca0420000000000"  # mov_imm32 r16, 0x20
            "1ce042001e040000"  # mov_imm32 r17, 0xfe0
            "0b000000"  # mov r0, 0x0
            "0b080108"  # mov r0, src=0x8 ctrl=0x801
            "2b020900"  # mov r2, src=0x2 ctrl=0x9
            "13000001"  # mov r1h, 0x0 (zeroes high half without reading r1l)
            "6710440000012000510100404600"  # device_load 14B
            "e710540000012100110000901100"  # device_store 14B
            "0e000000"  # stop
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        self.assertEqual(res.invalid_branch_targets, ())
        mnemonics = [inst.mnemonic for inst in res.instructions]
        self.assertEqual(
            mnemonics,
            [
                "get_sr",
                "get_sr",
                "get_sr",
                "mov_imm8",
                "mov_imm32",
                "mov_imm32",
                "mov_imm32",
                "mov_imm32",
                "mov",
                "mov",
                "mov",
                "mov",
                "device_load",
                "device_store",
                "stop",
            ],
        )
        self.assertEqual(res.instructions[0].operands, "r1, tid.x")
        self.assertEqual(res.instructions[0].writes, (reg_r(1),))
        self.assertEqual(res.instructions[0].reads, (reg_sr(0xA0, name="tid.x"),))
        self.assertEqual(res.instructions[1].operands, "r4l, lane_id")
        self.assertEqual(res.instructions[1].writes, (reg_r(4, width=16, half="l"),))
        self.assertEqual(res.instructions[2].operands, "r2, tid.x")
        self.assertEqual(res.instructions[3].operands, "r0, 0x2a")
        self.assertEqual(res.instructions[3].immediates, (Immediate(value=42, width=7),))
        self.assertEqual(res.instructions[4].operands, "r0, 0x12345678")
        self.assertEqual(res.instructions[4].writes, (reg_r(0),))
        self.assertEqual(res.instructions[5].operands, "r0, 0x3f800000")
        self.assertEqual(res.instructions[6].operands, "r16, 0x20")
        self.assertEqual(res.instructions[6].writes, (reg_r(16),))
        self.assertEqual(res.instructions[7].operands, "r17, 0xfe0")
        self.assertEqual(res.instructions[8].operands, "r0, 0x0")
        self.assertEqual(res.instructions[9].operands, "r0, u4")
        self.assertEqual(res.instructions[9].reads, (reg_u(4),))
        self.assertEqual(res.instructions[9].writes, (reg_r(0),))
        self.assertEqual(res.instructions[10].operands, "r2, r1")
        self.assertEqual(res.instructions[10].reads, (reg_r(1),))
        self.assertEqual(res.instructions[10].writes, (reg_r(2),))
        self.assertEqual(res.instructions[11].operands, "r1h, 0x0")
        self.assertEqual(res.instructions[11].reads, ())
        self.assertEqual(res.instructions[11].writes, (reg_r(1, width=16, half="h"),))
        self.assertEqual(res.instructions[11].immediates, (Immediate(value=0, width=16),))
        self.assertEqual(res.instructions[12].operands, "reg=r0, base=u0:u1, idx=r1")
        self.assertEqual(res.instructions[12].reads, (reg_u(0, width=64), reg_r(1)))
        self.assertEqual(res.instructions[12].writes, (reg_r(0),))
        self.assertEqual(res.instructions[13].operands, "reg=r0, base=u0:u1, idx=r1")
        self.assertEqual(res.instructions[13].reads, (reg_r(0), reg_u(0, width=64), reg_r(1)))
        self.assertEqual(res.instructions[13].writes, ())

    def test_float_and_int_alu_instructions(self) -> None:
        # Byte sequences taken from probes.basic and probes.int_alu.
        stream = (
            "09051801"  # f32_alu 4B
            "09051c0100c0"  # f32_alu fadd32 6B
            "09b1140180c0"  # f32_alu fadd32.imm 6B
            "09011e05810802c0"  # f32_alu ffma32 8B
            "10031802"  # synthetic 4B f16_alu fadd16 r1l, r1h, r1l
            "10031c0200c0"  # f16_alu fadd16 6B
            "10021e03810400c0"  # f16_alu ffma16 8B
            "9f015600020800a81705"  # iadd 10B
            "1f015600020010a81705"  # isub 10B
            "9f00560002080040d02f2a00"  # imad/imul 12B
            "2710540002001000f0130500"  # shift_extr 12B
            "a7115400020010d8e200"  # asr 10B
            "2705560002005c04"  # bitop_unary 8B
            "0b051f01000000800000"  # bitop 10B
            "0a03220d0502"  # icmp 6B
            "0a0d2380060087020000"  # icmp 10B
            "02011e0505c0"  # icmpsel 6B
            "02090f8a810404c2"  # icmpsel 8B
            "32013503228105002080"  # icmpsel 10B
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        self.assertEqual(
            [inst.mnemonic for inst in res.instructions],
            [
                "f32_alu",
                "f32_alu",
                "f32_alu",
                "f32_alu",
                "f16_alu",
                "f16_alu",
                "f16_alu",
                "iadd_isub",
                "iadd_isub",
                "imad_imul",
                "shift_extr",
                "asr",
                "bitop_unary",
                "bitop",
                "icmp",
                "icmp",
                "icmpsel",
                "icmpsel",
                "icmpsel",
                "stop",
            ],
        )
        self.assertEqual(res.instructions[4].operands, "fadd16 r1l, r1h, r1l")
        self.assertEqual(res.instructions[4].writes, (reg_r(1, width=16, half="l"),))
        self.assertEqual(
            res.instructions[4].reads,
            (reg_r(1, width=16, half="h"), reg_r(1, width=16, half="l")),
        )
        self.assertEqual(res.instructions[5].operands, "fadd16 r1l, r1h, r1l")
        self.assertEqual(res.instructions[5].writes, (reg_r(1, width=16, half="l"),))
        self.assertEqual(
            res.instructions[5].reads,
            (reg_r(1, width=16, half="h"), reg_r(1, width=16, half="l")),
        )
        self.assertEqual(res.instructions[6].operands, "ffma16 r1l, r1l, r1h, r2l")
        self.assertEqual(res.instructions[6].writes, (reg_r(1, width=16, half="l"),))
        self.assertEqual(
            res.instructions[6].reads,
            (
                reg_r(1, width=16, half="l"),
                reg_r(1, width=16, half="h"),
                reg_r(2, width=16, half="l"),
            ),
        )
        self.assertEqual(res.instructions[5].operands, "fadd16 r1l, r1h, r1l")
        self.assertEqual(res.instructions[6].operands, "ffma16 r1l, r1l, r1h, r2l")
        self.assertEqual(
            res.instructions[6].reads,
            (
                reg_r(1, width=16, half="l"),
                reg_r(1, width=16, half="h"),
                reg_r(2, width=16, half="l"),
            ),
        )

    def test_control_flow_and_sync_targets(self) -> None:
        # Forward branch from 0x00 (+22 -> 0x16 pop_exec), loop body at 0x0a,
        # backward branch from 0x0c (-2 -> 0x0a) -> test valid loop target.
        # Build exact offsets:
        # 0x00: jmp_exec_none rel=+28 (0x1c) -> 0x1c (pop_exec)
        # 0x0a: if_icmp (4B)
        # 0x0e: while_icmp (4B)
        # 0x12: jmp_exec_any rel=-8 (0xfffffff8) -> 0x0a (if_icmp)
        # 0x1c: pop_exec (6B)
        # 0x22: else_icmp (4B)
        # 0x26: threadgroup_barrier (6B)
        # 0x2c: stop (4B)
        stream = (
            "0f01541c000000000000"  # 0x00: jmp_exec_none -> 0x1c
            "0f05541a"  # 0x0a: if_icmp
            "8f045422"  # 0x0e: while_icmp
            "0f0054f8ffffffffff00"  # 0x12: jmp_exec_any -> 0x0a
            "0f0604010000"  # 0x1c: pop_exec
            "0f042419"  # 0x22: else_icmp
            "070454610900"  # 0x26: threadgroup_barrier
            "0e000000"  # 0x2c: stop
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        self.assertEqual(res.invalid_branch_targets, ())
        self.assertEqual(res.instructions[0].branch_target, 0x1C)
        self.assertEqual(res.instructions[3].branch_target, 0x0A)
        self.assertEqual(res.instructions[4].operands, "n=1")
        self.assertEqual(res.instructions[6].kind, "sync")

    def test_mma_and_alu17_operands(self) -> None:
        # Vectors from probes.mma (sg_mma_f16_f32_acc, sg_mma_mul_no_acc,
        # sg_mma_f16_f16_acc, sg_mma_diff_c, and coop_8).
        stream = (
            "cf02560200080a01ca432401"  # acc.f32 r2, a=r4l, b=r5l, c=r2
            "cf02560200040000ca412400"  # mul.f32 r2, a=r2l, b=r0l
            "cf0056040208040610628c00"  # mul.f16 r4, a=r4l, b=r2l (raw[11]=0)
            "cf02560b009423044a422401"  # acc.f32 r11, a=r10l, b=r17l, c=r8
            "cf125408009423094a422401"  # acc.f32 r8, a=r10l, b=r17l, c=r6
            "cf225405009423084a422401"  # acc.f32 r5, a=r10l, b=r17l, c=r4
            "cf42540200142201ca432401"  # acc.f32 r2, a=r10l, b=r17l, c=r2
            "17005402031002c040010500"  # alu_17 r1l, src0=r8l
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        self.assertEqual(res.instructions[0].kind, "mma")
        self.assertEqual(res.instructions[0].operands, "acc.f32 r2..r3, a=r4l..r4h, b=r5l..r5h, c=r2..r3")
        self.assertEqual(
            res.instructions[0].reads,
            (
                reg_r(4, width=16, half="l", count=2),
                reg_r(5, width=16, half="l", count=2),
                reg_r(2, width=32, count=2),
            ),
        )
        self.assertEqual(res.instructions[0].writes, (reg_r(2, width=32, count=2),))
        self.assertEqual(res.instructions[1].operands, "mul.f32 r2..r3, a=r2l..r2h, b=r0l..r0h")
        self.assertEqual(res.instructions[2].operands, "acc.f16 r2l..r2h, a=r4l..r4h, b=r2l..r2h, c=r3l..r3h")
        self.assertEqual(res.instructions[2].writes, (reg_r(2, width=16, half="l", count=2),))
        self.assertEqual(res.instructions[3].operands, "acc.f32 r11..r12, a=r10l..r10h, b=r17l..r17h, c=r8..r9")
        self.assertEqual(res.instructions[4].operands, "acc.f32 r8..r9, a=r10l..r10h, b=r17l..r17h, c=r6..r7")
        self.assertEqual(res.instructions[5].operands, "acc.f32 r5..r6, a=r10l..r10h, b=r17l..r17h, c=r4..r5")
        self.assertEqual(res.instructions[6].operands, "acc.f32 r2..r3, a=r10l..r10h, b=r17l..r17h, c=r2..r3")
        self.assertEqual(res.instructions[7].mnemonic, "alu_17")
        self.assertEqual(res.instructions[7].operands, "r1l, src0=r4l, ctrl=0x50140c002")
        self.assertEqual(res.instructions[7].reads, (reg_r(4, width=16, half="l"),))
        self.assertEqual(res.instructions[7].writes, (reg_r(1, width=16, half="l"),))

    def test_stage2_new_rules_and_structured_operands(self) -> None:
        # Vectors from Stage 2 differential probes (threadgroup, bitop4, sfu, conv,
        # high-reg f32_alu/icmpsel, 10B/14B icmpsel, and ffma_rrr).
        stream = (
            "6712540204000000040d00800800"  # threadgroup_load r1l, u2, r0l
            "e702560104008000040200200200"  # threadgroup_store r0h, u2, r0l
            "cb890281"                      # bitop4_and r12, r4, r0
            "4b830481"                      # bitop4_or r4, r1, r0
            "eb3d7b3f"                      # bitop4_and/xor r30, r30, r31
            "0b010ed5120a00000000"          # bitop xor r0, r0, 0x55
            "af005406031802482000"          # sfu rcp r3, r6
            "af015404020092400000"          # sfu rsqrt r2, r0
            "27075616020096080200"          # conv f2i r11, r0
            "a707540403048c20"              # conv i2f r2, r2
            "39277c290020"                  # f32_alu fadd32 r19, r19, r20
            "09011e05810802c0"              # f32_alu ffma32 r0, r0, r2, r4
            "a2b345ab03d50500208000006000"  # icmpsel 14B r26
            "32070d1f820807022080"          # icmpsel 10B r3
            "0f05641a"                      # if_icmp
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        self.assertEqual(res.invalid_branch_targets, ())
        self.assertEqual(res.instructions[0].mnemonic, "threadgroup_load")
        self.assertEqual(
            res.instructions[0].reads,
            (reg_u(2, width=16, half="l"), reg_r(0, width=16, half="l")),
        )
        self.assertEqual(res.instructions[0].writes, (reg_r(1, width=16, half="l"),))
        self.assertEqual(res.instructions[1].mnemonic, "threadgroup_store")
        self.assertEqual(
            res.instructions[1].reads,
            (
                reg_r(0, width=16, half="h"),
                reg_u(2, width=16, half="l"),
                reg_r(0, width=16, half="l"),
            ),
        )
        self.assertEqual(res.instructions[1].writes, ())
        self.assertEqual(res.instructions[2].mnemonic, "bitop4_and")
        self.assertEqual(res.instructions[2].subop, "and")
        self.assertEqual(res.instructions[2].writes, (reg_r(12),))
        self.assertEqual(res.instructions[2].reads, (reg_r(4), reg_r(0)))
        self.assertEqual(res.instructions[3].mnemonic, "bitop4_or")
        self.assertEqual(res.instructions[3].subop, "or")
        self.assertEqual(res.instructions[4].mnemonic, "bitop4_xor")
        self.assertEqual(res.instructions[4].subop, "xor")
        self.assertEqual(res.instructions[4].writes, (reg_r(30),))
        self.assertEqual(res.instructions[5].subop, "xor")
        self.assertEqual(res.instructions[5].immediates, (Immediate(value=0x55, width=8),))
        self.assertEqual(res.instructions[6].subop, "rcp")
        self.assertEqual(res.instructions[6].writes, (reg_r(3),))
        self.assertEqual(res.instructions[6].reads, (reg_r(6),))
        self.assertEqual(res.instructions[7].subop, "rsqrt")
        self.assertEqual(res.instructions[8].subop, "f32_to_u32")
        self.assertEqual(res.instructions[9].subop, "u32_to_f32")
        self.assertEqual(res.instructions[10].writes, (reg_r(19),))
        self.assertEqual(res.instructions[10].reads, (reg_r(19), reg_r(20)))
        self.assertEqual(res.instructions[11].subop, "ffma32")
        self.assertEqual(res.instructions[11].reads, (reg_r(0), reg_r(2), reg_r(4)))
        self.assertEqual(res.instructions[12].writes, (reg_r(26, width=16, half="l"),))
        self.assertEqual(len(res.instructions[12].raw), 14)
        self.assertEqual(res.instructions[13].writes, (reg_r(3, width=16, half="l"),))
        self.assertEqual(len(res.instructions[13].raw), 10)
        self.assertEqual(res.instructions[14].mnemonic, "if_icmp")

    def test_stage3_ml_compute_opcodes(self) -> None:
        # Vectors from probes.{convert,math,simd_shuffle,atomics,spills}.
        stream = (
            "270756000200b4480300"          # conv f32_to_i32 r0, r0
            "a70756020204a020"              # conv u16_to_f16 r1l, r1l
            "af02540c020092400000"          # sfu exp2 r6, r0
            "2f025408020092400000"          # sfu log2 r4, r0
            "2f00560c030492400200"          # sfu floor r6, r1
            "470456020300042c1a00"          # simd_shuffle r1, r0
            "bf11540403081403"              # simd_reduce r2, r2
            "6711540000800100004200002000"  # device_atomic add s0, val=r3, base=u0:u1, idx=imm(0x0)
            "2c8019a500200000"              # mov r2, s0 (atomic result read-back)
            "67035602040200001c00004c"      # threadgroup_atomic val=r1, base=u2, idx=r0h
            "17175404030c00482202"          # alu_17_ext r2l, src0=r3l
            "ef0056260402d7420060"          # local_store reg=r19..r22, idx=r2, slot=0x0
            "6f0054120402970009000300"      # local_load reg=r9..r12, idx=r2, slot=0x2 (byte 8 = (2<<2)|1)
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        self.assertEqual(res.invalid_branch_targets, ())
        self.assertEqual(res.instructions[0].subop, "f32_to_i32")
        self.assertEqual(res.instructions[0].reads, (reg_r(0),))
        self.assertEqual(res.instructions[0].writes, (reg_r(0),))
        self.assertEqual(res.instructions[1].subop, "u16_to_f16")
        self.assertEqual(res.instructions[1].reads, (reg_r(1, width=16, half="l"),))
        self.assertEqual(res.instructions[1].writes, (reg_r(1, width=16, half="l"),))
        self.assertEqual(res.instructions[2].subop, "exp2")
        self.assertEqual(res.instructions[2].writes, (reg_r(6),))
        self.assertEqual(res.instructions[3].subop, "log2")
        self.assertEqual(res.instructions[4].subop, "floor")
        self.assertEqual(res.instructions[5].mnemonic, "simd_shuffle")
        self.assertEqual(res.instructions[5].reads, (reg_r(0), reg_r(1, width=16, half="l")))
        self.assertEqual(res.instructions[5].writes, (reg_r(1),))
        self.assertEqual(res.instructions[6].mnemonic, "simd_reduce")
        self.assertEqual(res.instructions[6].reads, (reg_r(2),))
        self.assertEqual(res.instructions[6].writes, (reg_r(2),))
        self.assertEqual(res.instructions[7].mnemonic, "device_atomic")
        self.assertEqual(res.instructions[7].subop, "add")
        self.assertEqual(res.instructions[7].reads, (reg_r(3), reg_u(0, width=64)))
        self.assertEqual(res.instructions[7].writes, (reg_s(0),))
        self.assertEqual(res.instructions[8].mnemonic, "mov")
        self.assertEqual(res.instructions[8].reads, (reg_s(0),))
        self.assertEqual(res.instructions[8].writes, (reg_r(2),))
        self.assertEqual(res.instructions[9].mnemonic, "threadgroup_atomic")
        self.assertEqual(
            res.instructions[9].reads,
            (reg_r(1), reg_u(2), reg_r(0, width=16, half="h")),
        )
        self.assertEqual(res.instructions[10].mnemonic, "alu_17_ext")
        self.assertEqual(res.instructions[10].writes, (reg_r(2),))
        self.assertEqual(res.instructions[11].mnemonic, "local_store")
        self.assertEqual(res.instructions[11].reads, (reg_r(19, count=4), reg_r(2)))
        self.assertEqual(res.instructions[11].writes, ())
        self.assertEqual(res.instructions[11].immediates, (Immediate(value=0, width=8),))
        self.assertEqual(res.instructions[12].mnemonic, "local_load")
        self.assertEqual(res.instructions[12].reads, (reg_r(2),))
        self.assertEqual(res.instructions[12].writes, (reg_r(9, count=4),))
        self.assertEqual(res.instructions[12].immediates, (Immediate(value=2, width=6),))

    def test_truncated_instruction_coalesced_as_unknown(self) -> None:
        # 4 bytes of a 14-byte device_load cannot match device_load;
        # decoder must step safely without raising.
        res = _decode_hex("6710ffff")
        self.assertEqual(res.decoded_bytes, 0)
        self.assertEqual(res.unknown_bytes, 4)
        self.assertTrue(res.instructions[0].is_unknown)

    def test_sync_info_annotations(self) -> None:
        # Real probe vectors from probes.scoreboard verifying SyncInfo bitfields.
        stream = (
            "6710440000012000510100404600"  # 0: device_load (async producer, bit 12 slot-1 wait)
            "9f015600020008a81305"          # 1: iadd with bit 17 (slot 6) wait
            "9f115400021008a81304"          # 2: iadd with bit 12 (slot 1) wait
            "09c1140180c0"                  # 3: fadd32.imm 6B with 0xc0 wait
            "09010e0921c00202"              # 4: ffma32 8B with 0x02 no wait
            "09010e0d21c002c2"              # 5: ffma32 8B with 0xc2 wait
            "0b010ed5120a00800000"          # 6: bitop 10B with bit 63 (slot 6) wait
            "0b010ed5120a00000000"          # 7: bitop 10B without wait
            "cf02560200040000ca412400"      # 8: mma async producer + bit 17 (slot 6) wait
            "070454410900"                  # 9: threadgroup_barrier none (0x941)
            "070454610900"                  # 10: threadgroup_barrier tg (0x961)
            "070454850800"                  # 11: threadgroup_barrier dev (0x885)
            "0e000000"                      # 12: stop
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions

        assert insts[0].sync is not None
        self.assertTrue(insts[0].sync.is_async_producer)
        self.assertEqual(insts[0].sync.async_domain, "device")
        self.assertEqual(insts[0].sync.wait_slots, (1,))

        assert insts[1].sync is not None
        self.assertEqual(insts[1].sync.wait_slots, (6,))
        self.assertEqual(insts[1].sync.wait_mask, 1 << 6)
        assert insts[2].sync is not None
        self.assertEqual(insts[2].sync.wait_slots, (1,))

        assert insts[3].sync is not None
        self.assertEqual(insts[3].sync.wait_slots, (6,))
        self.assertEqual(insts[3].sync.wait_mask, 1 << 6)
        self.assertIsNone(insts[4].sync)
        assert insts[5].sync is not None
        self.assertEqual(insts[5].sync.wait_slots, (6,))
        self.assertEqual(insts[5].sync.wait_mask, 1 << 6)

        assert insts[6].sync is not None
        self.assertEqual(insts[6].sync.wait_slots, (6,))
        assert insts[7].sync is not None
        self.assertEqual(insts[7].sync.wait_mask, 0)

        assert insts[8].sync is not None
        self.assertTrue(insts[8].sync.is_async_producer)
        self.assertEqual(insts[8].sync.async_domain, "mma")
        self.assertEqual(insts[8].sync.wait_slots, (6,))

        assert insts[9].sync is not None
        self.assertTrue(insts[9].sync.is_barrier)
        self.assertEqual(insts[9].sync.barrier_mem_flags, ())

        assert insts[10].sync is not None
        self.assertEqual(insts[10].sync.barrier_mem_flags, ("threadgroup",))

        assert insts[11].sync is not None
        self.assertEqual(insts[11].sync.barrier_mem_flags, ("device",))

    def test_high_register_and_mpp_large_forms(self) -> None:
        # Byte sequences taken directly from probes.high_regs and probes.mpp_large.
        stream = (
            "0ca0d006"  # get_sr r48, tid.x (get_sr_hi)
            "cc88a200080cd202"  # mov_imm32 r44, 0x5a5a08 (mov_imm32_hi)
            "0b00c000"  # mov r48, 0x0 (mov_zero_hi)
            "fca04a0000000000"  # mov_imm32 r95, 0x20 (bit 19 = +64, mm128x64_sg4_f16)
            "e4a455a200000010"  # mov r30h, r82l, 8B 16-bit GPR source form (bit 18 = dst.half, mm128x64_sg4_f16)
            "54ba4004"  # mov r21l, r93l, 4B 16-bit GPR source form (mm128x64_sg4_f32)
            "0a292aa08702"  # icmp, byte 2 0x2a -> 6B (mm128x64_sg4_f32)
            "0a1c2b81060080020000"  # icmp, byte 2 0x2b -> 10B (mm128x64_sg4_f32)
            "0ff55721"  # if_icmp with bit 16 (mm128x64_sg4_f32)
            "8f845722"  # while_icmp with bit 16 (mm128x64_sg4_f32)
            "06f0"  # wait on scoreboard slots 3-6 (mm128x64_sg4_f32)
            "2701540c031c1430f0150900"  # extr r6, r7, r3, 0x5, 12B funnel shift (mm128x64_sg4_f32 preamble)
            "4481260000000000"  # mov_imm32 r4h, 0x1 (bit 18 = dst.half, k0_64x32_sg4_f16)
            "0f000400000000000000"  # exec_ctrl, no branch target (k0_64x32_sg4_f16)
            "0e000000"  # stop
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        self.assertEqual(
            [(inst.mnemonic, len(inst.raw)) for inst in insts],
            [
                ("get_sr", 4),
                ("mov_imm32", 8),
                ("mov", 4),
                ("mov_imm32", 8),
                ("mov", 8),
                ("mov", 4),
                ("icmp", 6),
                ("icmp", 10),
                ("if_icmp", 4),
                ("while_icmp", 4),
                ("wait", 2),
                ("shift_extr", 12),
                ("mov_imm32", 8),
                ("exec_ctrl", 10),
                ("stop", 4),
            ],
        )
        self.assertEqual(insts[0].operands, "r48, tid.x")
        self.assertEqual(insts[0].writes, (reg_r(48),))
        self.assertEqual(insts[1].operands, "r44, 0x5a5a08")
        self.assertEqual(insts[1].writes, (reg_r(44),))
        self.assertEqual(insts[2].operands, "r48, 0x0")
        self.assertEqual(insts[2].writes, (reg_r(48),))
        self.assertEqual(insts[3].operands, "r95, 0x20")
        self.assertEqual(insts[3].writes, (reg_r(95),))
        self.assertEqual(insts[4].operands, "r94h, s18l")
        self.assertEqual(insts[4].writes, (reg_r(94, width=16, half="h"),))
        self.assertEqual(insts[5].operands, "r21l, s29l")
        self.assertEqual(insts[10].operands, "slots=3,4,5,6")
        self.assertEqual(insts[11].operands, "extr r6, r7, r3, 0x5")
        self.assertEqual(insts[12].operands, "r4h, 0x1")
        self.assertEqual(insts[12].writes, (reg_r(4, width=16, half="h"),))
        self.assertIsNone(insts[13].branch_target)

    def test_gpr_mov_reads_spill_slots_and_bit60_dst(self) -> None:
        stream = (
            "4c8e090100400010"  # mov r68, s7 (mm128x64_sg4_f16: bit 60 = r64+ dst, reloads s7 into r68)
            "5c90090100000010"  # mov r69, s8
            "5ca2090102000000"  # mov r5, s81 (high_regs mov_gpr_hi: bank=1, slot=17 -> s81)
            "bcc8498502000010"  # mov r91, s100 (bit 60 = +64 dst, bit 22 = +16 -> r91; bank=1, slot=36 -> s100)
            "0c8010a5"  # mov r0, s0 (4B form)
            "1ca01006"  # get_sr r1, tid.x: byte 3 & 7 == 6 stays a special-register read
            "dca0510600000010"  # get_sr r93, tid.x (atomic_ret_hp92: 8B bit 60 = r64+ dst)
            "0e000000"  # stop
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        self.assertEqual(
            [(inst.mnemonic, len(inst.raw)) for inst in insts],
            [
                ("mov", 8),
                ("mov", 8),
                ("mov", 8),
                ("mov", 8),
                ("mov", 4),
                ("get_sr", 4),
                ("get_sr", 8),
                ("stop", 4),
            ],
        )
        expected = [(68, 7), (69, 8), (5, 81), (91, 100), (0, 0)]
        for index in range(len(expected)):
            dst_index, slot_index = expected[index]
            self.assertEqual(insts[index].writes, (reg_r(dst_index),))
            self.assertEqual(insts[index].reads, (reg_s(slot_index),))
            self.assertEqual(insts[index].operands, f"r{dst_index}, s{slot_index}")
        self.assertEqual(insts[5].reads, (reg_sr(0xA0, name="tid.x", width=32),))
        self.assertEqual(insts[6].writes, (reg_r(93),))
        self.assertEqual(insts[6].operands, "r93, tid.x")

    def test_removed_get_sr_shapes_and_odd_mov_sources_stay_undecoded(self) -> None:
        for hex_str in (
            "0c800000",  # byte 3 & 7 == 0: neither get_sr nor a GPR mov selector
            "0ca00806",  # get_sr selector with byte-2 bit 19 instead of bit 20
            "0c8110a5",  # 32-bit mov with an odd source half index (never observed)
        ):
            self.assertIsNone(G15S_ISA.match(bytes.fromhex(hex_str), 0), hex_str)

    def test_mov16_half_selects_and_mov_imm32_b18_b19_and_10b_form(self) -> None:
        # probes.atomics atomic_old_u16_*: unified 16-bit GPR mov (including byte 3 & 7 == 6)
        # covering all four (bit 18 = dst.half, bit 8 = src.half) combinations.
        stream = (
            "048009a600200000"  # mov r0l, r64l
            "148109a600200000"  # mov r1l, r64h
            "04800da600200000"  # mov r0h, r64l
            "04810da600200000"  # mov r0h, r64h
            "14810da600200000"  # mov r1h, r64h
            "04f8060018080200"  # mov_imm32 r0h, 0x5678 (b18 = dst.half)
            "9ca00a0000000000"  # mov_imm32 r73, 0x20 (b19 = +64)
            "84e00a000e000000"  # mov_imm32 r72l, 0x3e0 (b19 = +64, 16-bit dst)
            "0cad4a2c14046909"  # mov_imm32 r80, 0x2d2d2d2d (b19 + b22 = +80)
            "a4f80e0018080200"  # synthetic: combined b18 + b19 mov_imm32 r74h, 0x5678
            "6cb20b32080891012080"  # mov_imm32 r70, 0x32323232 (bit 16 -> 10B form)
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        self.assertEqual(
            [(inst.mnemonic, len(inst.raw), inst.operands) for inst in insts],
            [
                ("mov", 8, "r0l, s0l"),
                ("mov", 8, "r1l, s0h"),
                ("mov", 8, "r0h, s0l"),
                ("mov", 8, "r0h, s0h"),
                ("mov", 8, "r1h, s0h"),
                ("mov_imm32", 8, "r0h, 0x5678"),
                ("mov_imm32", 8, "r73, 0x20"),
                ("mov_imm32", 8, "r72l, 0x3e0"),
                ("mov_imm32", 8, "r80, 0x2d2d2d2d"),
                ("mov_imm32", 8, "r74h, 0x5678"),
                ("mov_imm32", 10, "s70, 0x32323232"),
                ("stop", 4, ""),
            ],
        )
        self.assertEqual(insts[0].writes, (reg_r(0, width=16, half="l"),))
        self.assertEqual(insts[0].reads, (reg_s(0, width=16, half="l"),))
        self.assertEqual(insts[1].writes, (reg_r(1, width=16, half="l"),))
        self.assertEqual(insts[1].reads, (reg_s(0, width=16, half="h"),))
        self.assertEqual(insts[2].writes, (reg_r(0, width=16, half="h"),))
        self.assertEqual(insts[2].reads, (reg_s(0, width=16, half="l"),))
        self.assertEqual(insts[4].writes, (reg_r(1, width=16, half="h"),))
        self.assertEqual(insts[4].reads, (reg_s(0, width=16, half="h"),))
        self.assertEqual(insts[5].writes, (reg_r(0, width=16, half="h"),))
        self.assertEqual(insts[6].writes, (reg_r(73),))
        self.assertEqual(insts[7].writes, (reg_r(72, width=16, half="l"),))
        self.assertEqual(insts[8].writes, (reg_r(80),))
        self.assertEqual(insts[9].writes, (reg_r(74, width=16, half="h"),))
        self.assertEqual(insts[10].writes, (reg_s(70),))
        # get_sr must still win when byte-2 bit 20 is set and byte-3 bits 25-26 are 0b11.
        self.assertEqual(_decode_hex("24a414060e000000").instructions[0].mnemonic, "get_sr")
        # 10-byte spill mov_imm32 across all 6 bank bits (bits 19-20 and 65-68; banks 2, 3, 4, 5, 9, 17, 33).
        bank_stream = (
            "1cb313320c0899092060"  # mov_imm32 s129, 0x33333333 (bank=2, slot=1, mov_imm32_bank_arr64)
            "1cb31b320c0899092060"  # mov_imm32 s193, 0x33333333 (bank=3, slot=1, mov_imm32_bank_arr128)
            "2cb303320c0899092260"  # mov_imm32 s258, 0x33333333 (bank=4, slot=2, arr192)
            "1cb30b320c0899092260"  # mov_imm32 s321, 0x33333333 (bank=5, slot=1, mov_imm32_bank_arr256)
            "1cb30b320c0899092460"  # mov_imm32 s577, 0x33333333 (bank=9, slot=1, mov_imm32_bank_arr512)
            "1cb30b320c0899092860"  # mov_imm32 s1089, 0x33333333 (bank=17, slot=1, mov_imm32_bank_arr1024)
            "1cb30b320c0899093060"  # mov_imm32 s2113, 0x33333333 (bank=33, slot=1, mov_imm32_bank_arr2048)
            "0e000000"
        )
        bank_res = _decode_hex(bank_stream)
        self.assertEqual(bank_res.unknown_bytes, 0)
        self.assertEqual(
            [inst.operands for inst in bank_res.instructions[:7]],
            [
                "s129, 0x33333333",
                "s193, 0x33333333",
                "s258, 0x33333333",
                "s321, 0x33333333",
                "s577, 0x33333333",
                "s1089, 0x33333333",
                "s2113, 0x33333333",
            ],
        )
        self.assertEqual(bank_res.instructions[2].writes, (reg_s(258),))
        # Bit 20 is rejected on the 8-byte mov_imm32 form.
        self.assertIsNone(G15S_ISA.match(bytes.fromhex("9ca01a0000000000"), 0))

    def test_device_atomic_return_value_index_and_op_fields(self) -> None:
        # probes.atomics: the old value returns in spill slot sN, val is bits 47-53, idx bits 55-61.
        stream = (
            "6781541000802f00004800002000"  # atomic_ret_hp96: add s16, val=r95, idx=imm(0x0), slot 4
            "6711546500000100004200002000"  # atomic_ret_hp100: add s101, val=r2, idx=imm(0x0)
            "6701560000808182010200006002"  # atomic_val_lane_w: add s0, val=r3 (q.w), idx=r5
            "6711540000008181010200006002"  # atomic_val_exception: add s0, val=r2, idx=r3
            "6701560000000081000200006402"  # atomic_op_cas_u32: cas reads desired r0, expected r1
            "6701560000008080000200007a02"  # atomic_op_min_u32
            "6701560000008080014000006002"  # atomic_noret: no producer slot
            "67115400008001e2044200000000"  # atomic_imm_off_20000: large-offset form
            "6701560000008040000200006002"  # synthetic: unverified addr mode bits 62-63 = 0b01
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        self.assertEqual(insts[0].operands, "add s16, val=r95, base=u0:u1, idx=imm(0x0)")
        self.assertEqual(insts[0].reads, (reg_r(95), reg_u(0, width=64)))
        self.assertEqual(insts[0].writes, (reg_s(16),))
        self.assertEqual(insts[0].immediates, (Immediate(value=0, width=21),))
        assert insts[0].sync is not None
        self.assertEqual(insts[0].sync.producer_slot, 4)
        self.assertEqual(insts[1].operands, "add s101, val=r2, base=u0:u1, idx=imm(0x0)")
        self.assertEqual(insts[1].reads[0], reg_r(2))
        self.assertEqual(insts[1].writes, (reg_s(101),))
        self.assertEqual(insts[2].reads, (reg_r(3), reg_u(0, width=64), reg_r(5)))
        self.assertEqual(insts[2].immediates, ())
        self.assertEqual(insts[3].operands, "add s0, val=r2, base=u0:u1, idx=r3")
        self.assertEqual(insts[3].reads, (reg_r(2), reg_u(0, width=64), reg_r(3)))
        self.assertEqual(insts[4].subop, "cas")
        self.assertEqual(insts[4].reads, (reg_r(0, count=2), reg_u(0, width=64), reg_r(2)))
        self.assertEqual(insts[5].subop, "umin")
        assert insts[6].sync is not None
        self.assertIsNone(insts[6].sync.producer_slot)
        self.assertEqual(insts[6].writes, ())
        self.assertEqual(insts[6].operands, "add val=r0, base=u0:u1, idx=r1")
        self.assertEqual(insts[7].subop, "add")
        self.assertEqual(insts[7].reads, (reg_r(3), reg_u(0, width=64)))
        self.assertEqual(insts[7].immediates, (Immediate(value=0x13880, width=21),))
        self.assertEqual(insts[7].operands, "add s0, val=r3, base=u0:u1, idx=imm(0x13880)")
        self.assertEqual(insts[8].subop, "add")
        self.assertEqual(insts[8].reads, (reg_r(0), reg_u(0, width=64)))
        self.assertIn("ctrl=", insts[8].operands)

    def test_device_atomic_banks_bases_and_addressing_modes(self) -> None:
        # probes.atomics: return-register banks 4..64, uniform and GPR bases, uniform and 16-bit
        # half-GPR indices, combined register index + off16, and scaled large immediate offsets.
        stream = (
            "6711540101808280014200006002"  # atomic_bank_arr256: bank=4
            "6711540104808280014200006002"  # atomic_bank_arr1024: bank=16
            "6711540108808280014200006002"  # atomic_bank_arr2048: bank=32
            "6711540110808280014200006002"  # atomic_bank_arr4096: bank=64
            "6701560000018080000200006002"  # atomic_base_u1: base=u2:u3
            "6711540000038080000200006002"  # atomic_base_u3: base=u6:u7
            "6721540000020482002404006003"  # atomic_gpr_base_multi: base=r2:r3, idx=r4, off=0x4
            "6711540000800184004200006004"  # atomic_u_idx: idx=u8
            "6711540000800183004200002004"  # atomic_off_65537: idx=u6 (scale_code=1)
            "6701560000000001010200006002"  # atomic_idx_u16: idx=r2l
            "6721540000804101010400006002"  # atomic_idx_u16: idx=r2h
            "671154000080c1ff0f4200006000"  # atomic_imm_off_16383: imm(0xfffc)
            "6711540000800100044200000000"  # atomic_imm_off_16384: imm(0x10000)
            "6711540000804100104200006000"  # atomic_imm_off_16385: imm(0x10004)
            "6711540000804188134200006000"  # atomic_imm_off_20001: imm(0x13884)
            "6711540000800100204200000000"  # atomic_imm_off_131072: imm(0x80000)
            "67115400008001e2044200001600"  # atomic_off20000_sub: sub, imm(0x13880)
            "67015600000000e2040200001c00"  # atomic_off20000_xchg: xchg, imm(0x13880)
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        self.assertEqual(
            [inst.operands for inst in insts[:18]],
            [
                "add s257, val=r5, base=u0:u1, idx=r1",
                "add s1025, val=r5, base=u0:u1, idx=r1",
                "add s2049, val=r5, base=u0:u1, idx=r1",
                "add s4097, val=r5, base=u0:u1, idx=r1",
                "add s0, val=r0, base=u2:u3, idx=r1",
                "add s0, val=r0, base=u6:u7, idx=r1",
                "add s0, val=r8, base=r2:r3, idx=r4, off=0x4",
                "add s0, val=r3, base=u0:u1, idx=u8",
                "add s0, val=r3, base=u0:u1, idx=u6",
                "add s0, val=r0, base=u0:u1, idx=r2l",
                "add s0, val=r3, base=u0:u1, idx=r2h",
                "add s0, val=r3, base=u0:u1, idx=imm(0xfffc)",
                "add s0, val=r3, base=u0:u1, idx=imm(0x10000)",
                "add s0, val=r3, base=u0:u1, idx=imm(0x10004)",
                "add s0, val=r3, base=u0:u1, idx=imm(0x13884)",
                "add s0, val=r3, base=u0:u1, idx=imm(0x80000)",
                "sub s0, val=r3, base=u0:u1, idx=imm(0x13880)",
                "xchg s0, val=r0, base=u0:u1, idx=imm(0x13880)",
            ],
        )
        self.assertEqual(insts[6].reads, (reg_r(8), reg_r(2, width=64), reg_r(4)))
        self.assertEqual(insts[6].immediates, (Immediate(value=4, width=16),))
        self.assertEqual(insts[7].reads, (reg_r(3), reg_u(0, width=64), reg_u(8)))
        self.assertEqual(insts[9].reads, (reg_r(0), reg_u(0, width=64), reg_r(2, width=16, half="l")))
        self.assertEqual(insts[10].reads, (reg_r(3), reg_u(0, width=64), reg_r(2, width=16, half="h")))
        self.assertEqual((insts[16].subop, insts[17].subop), ("sub", "xchg"))

    def test_wait_slots_and_atomic_read_back_waits(self) -> None:
        # probes.atomics atomic_wait_hp*: wait byte-1 bits 2-7 and read-back mov bits 45-47/61-63
        # both select scoreboard slots 1-6.
        stream = (
            "0640"  # wait slots=5
            "2c8019a500200000"  # mov r2, r64: waits on slot 1 (bit 45)
            "0c80192500400000"  # mov r0, r64: slot 2 (bit 46)
            "bc88494500800010"  # mov r27, r68: slot 3 (bit 47, atomic_wait_hp90_a6) + hint bit 60
            "ec8a590300000030"  # mov r30, r69: slot 4 (bit 61) + hint bit 60
            "cc8c592100000090"  # mov r28, r70: slot 6 (bit 63) + hint bit 60
            "0c8010a5"  # mov r0, r64 (4B form carries no wait)
            "5ca2090102000000"  # mov r5, r81, bank=1 (8B form whose tail only sets bank bit 33, mov_gpr_hi)
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        self.assertEqual((insts[0].mnemonic, insts[0].kind, insts[0].operands), ("wait", "sync", "slots=5"))
        expected_slots = [(5,), (1,), (2,), (3,), (4,), (6,)]
        for index in range(len(expected_slots)):
            sync = insts[index].sync
            assert sync is not None
            self.assertEqual(sync.wait_slots, expected_slots[index])
            self.assertEqual(sync.wait_mask, 1 << expected_slots[index][0])
        assert insts[4].sync is not None
        # Bit 60 is now decoded as r64+ dst (r94, s5), leaving only bit 19 as an unverified hint.
        self.assertEqual(insts[4].writes, (reg_r(94),))
        self.assertEqual(insts[4].reads, (reg_s(5),))
        self.assertEqual(insts[4].sync.unverified_bits, 1 << 19)
        for index in (6, 7):
            sync = insts[index].sync
            assert sync is not None
            self.assertEqual(sync.wait_slots, ())

    def test_mov_gpr_16bit_byte3_zero(self) -> None:
        # Byte-3 & 7 == 0 16-bit spill-load mov forms from probes.mpp_large (mm64x128_sg4_f32 on g15s
        # and mm128x64_sg4_f32 on g16g).
        stream = (
            "04800400"  # mov r0h, s0l (4B, bit 18 = dst.half)
            "848c1820"  # mov r8l, s6l (4B)
            "44800800"  # mov r4l, s0l (4B)
            "0480152000000010"  # mov r64h, s0l (8B, bit 18 = dst.half, bit 60 = +64 dst)
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        self.assertEqual(
            [(inst.mnemonic, len(inst.raw), inst.operands) for inst in insts],
            [
                ("mov", 4, "r0h, s0l"),
                ("mov", 4, "r8l, s6l"),
                ("mov", 4, "r4l, s0l"),
                ("mov", 8, "r64h, s0l"),
                ("stop", 4, ""),
            ],
        )
        assert insts[3].sync is not None
        self.assertEqual(insts[3].sync.unverified_bits, 0)

    def test_mov_gpr_result_and_release_slots(self) -> None:
        # probes.atomics mov_slot_chain_a7 and mov_local_on: bits 29-31 + 1 = result slot,
        # bits 20/25/26 (bit 20 lowest) + 1 = release slot, 6 = none, bits 33-36 = spill bank.
        stream = (
            "6c80190500200000"  # mov r6, s0: result 1, release 6, waits on slot 1
            "4c80194500800000"  # mov r4, s0: result 3, release 6, waits on slot 3
            "2c8009a500000040"  # mov r2, s0: result 6, release 5, waits on slot 5
            "0c80094300800000"  # mov r0, s0: result 3, release 3
            "0c8009a700200000"  # mov r0, s0: result 6, no release slot (atomic_idx_reg)
            "3c82190502200000"  # mov r3, s65 (bank=1, slot=1, mov_local_on)
            "3c80192104200000"  # mov r3, s128 (bank=2, slot=0, atomic_bank_hp127)
            "3cfe19a506200000"  # mov r3, s255 (bank=3, slot=63, atomic_bank_hp254)
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        expected = [(1, 6, (1,)), (3, 6, (3,)), (6, 5, (5,)), (3, 3, (3,)), (6, None, (1,)), (1, 6, (1,))]
        for index in range(len(expected)):
            sync = res.instructions[index].sync
            assert sync is not None
            self.assertTrue(sync.is_async_producer)
            self.assertEqual(sync.async_domain, "move")
            self.assertEqual((sync.producer_slot, sync.release_slot, sync.wait_slots), expected[index])
        self.assertEqual(res.instructions[0].operands, "r6, s0")
        self.assertEqual(
            [inst.operands for inst in res.instructions[5:8]],
            ["r3, s65", "r3, s128", "r3, s255"],
        )
        self.assertEqual(
            [inst.reads for inst in res.instructions[5:8]],
            [(reg_s(65),), (reg_s(128),), (reg_s(255),)],
        )
        # Verified high banks across bits 33-36, 42-43, and 48 (probes.atomics atomic_bank_arr*).
        hi_bank_res = _decode_hex(
            "1c8209a108200000"  # bank 4, slot 1 -> s257 (arr256)
            "1c8209a100240000"  # bank 16, slot 1 -> s1025 (arr1024)
            "1c8209a100280000"  # bank 32, slot 1 -> s2049 (arr2048)
            "1c8209a100200100"  # bank 64, slot 1 -> s4097 (arr4096)
            "0e000000"
        )
        self.assertEqual(
            [inst.operands for inst in hi_bank_res.instructions[:4]],
            ["r1, s257", "r1, s1025", "r1, s2049", "r1, s4097"],
        )

    def test_mov_gpr_rejects_never_observed_bits(self) -> None:
        valid = "2c8019a500200000"  # mov r2, r64 (mov_slot_icmp)
        res = _decode_hex(valid + "0e000000")
        self.assertEqual(res.unknown_bytes, 0)
        for variant in (
            "2c8039a500200000",  # bit 21
            "2c801da500200000",  # bit 18 on a 32-bit copy
            "2c8019ad00200000",  # bit 27
            "2c8019c500200000",  # result field 6
            "2c8019a700200000",  # release field 7 with bit 19 set
            "2c8019a500200200",  # bit 49 (never observed)
            "2c8019a500220000",  # bit 41
        ):
            res = _decode_hex(variant + "0e000000")
            self.assertTrue(res.instructions[0].is_unknown, variant)

    def test_slot_waits_on_mov_readers_and_rewriters(self) -> None:
        # probes.atomics mov_slot_chain_a2..a7: readers wait on the copy's result slot, and the
        # instruction that rewrites r64 waits on its release slot.
        stream = (
            "2b073e05022800000000"  # xor r2, r3, r2: slot 1 (bit 45)
            "0b000600204000040000"  # lut0x0 r64: slot 2 (bit 46)
            "0b000600208000080000"  # lut0x0 r64: slot 3 (bit 47)
            "0b0006002000002c0000"  # lut0x0 r64: slot 4 (bit 61)
            "0b000600200000500000"  # lut0x0 r64: slot 5 (bit 62)
            "0b000600200000840000"  # lut0x0 r64: slot 6 (bit 63)
            "0b000022"  # mov r64, 0x0: slot 1 (bits 29-31)
            "0b0000c2"  # mov r64, 0x0: slot 6 (atomic_val_exception)
            "0b000002"  # mov r64, 0x0 without a wait
            "9f015604030810e81605"  # iadd r2, r2, r2: slot 6 (bit 17)
            "e710540001072100110000901100"  # device_store: slot 1 (bit 12, atomic_wait_hp94_a3)
            "e720541800000000178000900000"  # device_store: slot 2 (bit 13, sr_all6_slots)
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        waits = []
        for inst in res.instructions[:12]:
            if inst.sync is None:
                waits.append(())
            else:
                waits.append(inst.sync.wait_slots)
        self.assertEqual(waits, [(1,), (2,), (3,), (4,), (5,), (6,), (1,), (6,), (), (6,), (1,), (2,)])

    def test_atomic_return_register_zeroing_forms(self) -> None:
        # probes.atomics, probes.high_regs, probes.mpp_large: 4B mov bit 25 and 10B bitop bit 37
        # redirect dst to per-thread spill slots sN across all LUTs; non-spill bitop bit 44 adds +64 GPRs.
        stream = (
            "4b000002"  # mov s4, 0x0 (atomic_ret_hp92)
            "0b000600200000140000"  # bitop lut0x0 s0 (atomic_val_lane_x keeps r0 intact)
            "5b008600201000000000"  # bitop lut0x0 s101 (atomic_ret_hp100: bank=1, slot=37)
            "ab004600001000000000"  # bitop lut0x0 r90 without bit 37 (bit 44 = +64 GPR dst, mm128x64_sg4_f32)
            "4b830700220000100000"  # bitop lut0xc s4, r1 (bit 37 = spill dst)
            "5b131e05223d00140000"  # bitop xor s69, r73, r66 (mov_imm32_b19_r80_r95: bit 37 + bank 1 + b40/b42)
            "4b014f83302200000000"  # bitop and s20, r0, 0x3 (mm128x64_sg4_f16: bit 37 = spill dst)
            "1b0401c2"  # mov s1, r2 (mov_gpr_hi: 4B copy bit 25 = spill dst, wait slot 6)
            "cb260912"  # mov s12, r83 (mm128x64_sg4_f16: 4B copy bit 25 = spill dst, bit 28 = +64 src)
            "73080922"  # mov s7l, r4l (mm128x64_sg4_f32: 16-bit 4B spill copy, wait slot 1)
            "13020901"  # mov r1h, r1l (mov_imm32_b18_lo: 16-bit bit 24 = dst.half)
            "cb80c110"  # mov r60, r64 (mov_imm32_b19_store: bit 15 hint, bit 28 = +64 src)
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        self.assertEqual(
            [inst.writes for inst in res.instructions[:12]],
            [
                (reg_s(4),),
                (reg_s(0),),
                (reg_s(101),),
                (reg_r(90),),
                (reg_s(4),),
                (reg_s(69),),
                (reg_s(20),),
                (reg_s(1),),
                (reg_s(12),),
                (reg_s(7, width=16, half="l"),),
                (reg_r(1, width=16, half="h"),),
                (reg_r(60),),
            ],
        )
        self.assertEqual(res.instructions[0].operands, "s4, 0x0")
        self.assertEqual(res.instructions[1].operands, "lut0x0 s0")
        self.assertEqual(res.instructions[1].reads, ())
        self.assertEqual(res.instructions[2].operands, "lut0x0 s101")
        self.assertEqual(res.instructions[3].operands, "lut0x0 r90")
        self.assertEqual(res.instructions[3].reads, ())
        self.assertEqual(res.instructions[5].operands, "xor s69, r73, r66")
        self.assertEqual(res.instructions[5].reads, (reg_r(73), reg_r(66)))
        self.assertEqual(res.instructions[6].operands, "and s20, r0l, 0x3")
        self.assertEqual(res.instructions[7].operands, "s1, r2")
        self.assertEqual(res.instructions[7].reads, (reg_r(2),))
        assert res.instructions[7].sync is not None
        self.assertEqual(res.instructions[7].sync.wait_slots, (6,))
        self.assertEqual(res.instructions[8].operands, "s12, r83")
        self.assertEqual(res.instructions[8].reads, (reg_r(83),))
        self.assertEqual(res.instructions[9].operands, "s7l, r4l")
        self.assertEqual(res.instructions[10].operands, "r1h, r1l")
        self.assertEqual(res.instructions[11].operands, "r60, r64")
        # Verified 7-bit bank field on bitop with bit 37 (bits 44, 50-53, 67-68).
        lut_banks = _decode_hex(
            "0b000600200004000000"  # lut0x0 s128 (bank=2, slot=0, atomic_bank_hp127)
            "fb00c600201004000000"  # lut0x0 s255 (bank=3, slot=63, atomic_bank_hp254)
            "1b000600200008000000"  # lut0x0 s257 (bank=4, slot=1, atomic_bank_arr256)
            "1b000600200020000000"  # lut0x0 s1025 (bank=16, slot=1, atomic_bank_arr1024)
            "1b000600200000000800"  # lut0x0 s2049 (bank=32, slot=1, atomic_bank_arr2048)
            "1b000600200000001000"  # lut0x0 s4097 (bank=64, slot=1, atomic_bank_arr4096)
            "0e000000"
        )
        self.assertEqual(
            [inst.operands for inst in lut_banks.instructions[:6]],
            [
                "lut0x0 s128",
                "lut0x0 s255",
                "lut0x0 s257",
                "lut0x0 s1025",
                "lut0x0 s2049",
                "lut0x0 s4097",
            ],
        )

    def test_get_sr_slots_half_bit18_and_icmp_icmpsel_waits(self) -> None:
        stream = (
            "1ca05006"              # get_sr r17, tid.x (slot 1)
            "fca11026"              # get_sr r15, tid.y (slot 2)
            "dca21046"              # get_sr r13, tid.z (slot 3)
            "bc9c1066"              # get_sr r11, tg_id.x (slot 4)
            "24951486"              # get_sr r2h, active_thread_index_in_simdgroup (slot 5, bit 18)
            "249410a6"              # get_sr r2l, active_thread_index_in_quad (slot 6)
            "2ca01106a0000000"      # get_sr r2, tid.x (8B, slot 1, hint bits 37-39=5)
            "0a0022900522"          # icmp 6B ult p0, r0l, 0x10 (wait slot 1)
            "0a042b80060007a20200"  # icmp 10B ieq p0, r2l, 0x0 (wait slot 5)
            "120126840622"          # icmpsel 6B cmpsel.0x6 (wait slot 1)
            "32046d8026810fa22280"  # icmpsel 10B (wait slot 5)
            "32040d80268107c22280"  # icmpsel 10B (wait slot 6)
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        for idx, slot in enumerate((1, 2, 3, 4, 5, 6, 1)):
            assert insts[idx].sync is not None
            self.assertTrue(insts[idx].sync.is_async_producer)
            self.assertEqual(insts[idx].sync.async_domain, "move")
            self.assertEqual(insts[idx].sync.producer_slot, slot)
        self.assertEqual(insts[4].operands, "r2h, active_thread_index_in_simdgroup")
        self.assertEqual(insts[4].writes, (reg_r(2, width=16, half="h"),))
        assert insts[6].sync is not None
        self.assertEqual(insts[6].sync.unverified_bits, 5 << 37)
        for idx, expected_ws in ((7, (1,)), (8, (5,)), (9, (1,)), (10, (5,)), (11, (6,))):
            assert insts[idx].sync is not None
            self.assertEqual(insts[idx].sync.wait_slots, expected_ws)
        # Result fields 6 and 7 are rejected on get_sr.
        self.assertIsNone(G15S_ISA.match(bytes.fromhex("0ca010c6"), 0))
        self.assertIsNone(G15S_ISA.match(bytes.fromhex("0ca010e6"), 0))

    def test_device_load_store_gpr_base_u16_idx_and_bit39(self) -> None:
        stream = (
            "6700540200810000410100404400"  # u16_idx_load: base=u0:u1, idx=r1l
            "6700440380810000410100404400"  # u16_idx_load: base=u0:u1, idx=r1h (bit 39 = 1)
            "e700540301000100010000101100"  # u16_idx_load_store: store base=u2:u3, idx=r0l
            "e700540281000100010000101100"  # u16_idx_load_store: store base=u2:u3, idx=r0h
            "6700560800020000410100406400"  # gpr_base_u16_idx: load base=r0:r1, idx=r2l
            "6700440980020000410500406400"  # gpr_base_u16_idx: load base=r0:r1, idx=r2h
            "e700540a80020100010100101900"  # gpr_base_u16_idx: store base=r0:r1, idx=r2h
            "6700541004000000490100402200"  # mma_f16_acc_diff_c: load base=r4:r5 (last-use hint 0)
            "e700541000000000090000900800"  # mma_f16_acc_diff_c: store base=r0:r1
            "670054a8ce018801890000402100"  # coop_64x128_sg4_f16: load base=r78:r79, idx=imm(0x3)
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        self.assertEqual(
            [inst.operands for inst in insts[:10]],
            [
                "reg=r1l, base=u0:u1, idx=r1l",
                "reg=r1h, base=u0:u1, idx=r1h",
                "reg=r1h, base=u2:u3, idx=r0l",
                "reg=r1l, base=u2:u3, idx=r0h",
                "reg=r4l, base=r0:r1, idx=r2l",
                "reg=r4h, base=r0:r1, idx=r2h",
                "reg=r5l, base=r0:r1, idx=r2h",
                "reg=r8l..r8h, base=r4:r5, idx=imm(0x0)",
                "reg=r8l..r8h, base=r0:r1, idx=imm(0x0)",
                "reg=r84l..r84h, base=r78:r79, idx=imm(0x3)",
            ],
        )
        self.assertEqual(insts[1].reads, (reg_u(0, width=64), reg_r(1, width=16, half="h")))
        self.assertEqual(insts[6].reads, (reg_r(5, width=16, half="l"), reg_r(0, width=64), reg_r(2, width=16, half="h")))
        self.assertEqual(insts[9].reads, (reg_r(78, width=64),))

    def test_fimm_and_extra_special_registers(self) -> None:
        # Exact compiler bytes from probes.basic (fimm_values, fimm_f16_values, sr_*).
        stream = (
            "2981048188c0"  # fadd32.imm r2, 0.015625, r0 (fimm_values)
            "498544818000"  # fadd32.imm r20, 0.0625, r0 (fimm_values)
            "298944818000"  # fadd32.imm r18, 0.125, r0 (fimm_values)
            "09a144818000"  # fadd32.imm r16, 0.5, r0 (fimm_values)
            "e9b104818000"  # fadd32.imm r14, 1.0, r0 (fimm_values)
            "c9b104818800"  # fadd32.imm r12, 1.0625, r0 (fimm_values)
            "a9b904818000"  # fadd32.imm r10, 1.5, r0 (fimm_values)
            "89c104818000"  # fadd32.imm r8, 2.0, r0 (fimm_values)
            "69c904818000"  # fadd32.imm r6, 3.0, r0 (fimm_values)
            "49ff04818800"  # fadd32.imm r4, 31.0, r0 (fimm_values)
            "29b10c818000"  # fadd32.imm r2, -1.0, r0 (fimm_values)
            "09c11d018000"  # fmul32.imm r0, -2.0, r0 (fimm_values)
            "58a0048080c0"  # fadd16.imm r5h, 0.5, r0l (fimm_f16_values)
            "48b004808000"  # fadd16.imm r4h, 1.0, r0l (fimm_f16_values)
            "50b804808000"  # fadd16.imm r5l, 1.5, r0l (fimm_f16_values)
            "40c01c008000"  # fadd16.imm r4l, -2.0, r0l (fimm_f16_values)
            "04a71006"  # get_sr r0l, tgit_linear
            "04a81006"  # get_sr r0l, dispatch_tptg.x
            "14a91006"  # get_sr r1l, dispatch_tptg.y
            "24aa1006"  # get_sr r2l, dispatch_tptg.z
            "04941006"  # get_sr r0l, active_thread_index_in_quad
            "04951006"  # get_sr r0l, active_thread_index_in_simdgroup
            "04971006"  # get_sr r0l, active_thread_count_in_simdgroup
            "0e000000"  # stop
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        expected_fvals = [
            0.015625,
            0.0625,
            0.125,
            0.5,
            1.0,
            1.0625,
            1.5,
            2.0,
            3.0,
            31.0,
            -1.0,
            -2.0,
            0.5,
            1.0,
            1.5,
            -2.0,
        ]
        for idx, expected in enumerate(expected_fvals):
            self.assertEqual(len(insts[idx].immediates), 1)
            imm = insts[idx].immediates[0]
            self.assertTrue(imm.is_float)
            self.assertEqual(imm.float_value, expected)
            self.assertNotIn("fimm(", insts[idx].operands)
        self.assertEqual(insts[4].operands, "fadd32.imm r14, 1.0, r0")
        self.assertEqual(insts[9].operands, "fadd32.imm r4, 31.0, r0")
        self.assertEqual(insts[10].operands, "fadd32.imm r2, -1.0, r0")
        self.assertEqual(insts[11].operands, "fmul32.imm r0, -2.0, r0")
        self.assertEqual(insts[12].operands, "fadd16.imm r5h, 0.5, r0l")
        self.assertEqual(insts[15].operands, "fadd16.imm r4l, -2.0, r0l")
        self.assertEqual(insts[16].operands, "r0l, tgit_linear")
        self.assertEqual(insts[17].operands, "r0l, dispatch_tptg.x")
        self.assertEqual(insts[18].operands, "r1l, dispatch_tptg.y")
        self.assertEqual(insts[19].operands, "r2l, dispatch_tptg.z")
        self.assertEqual(insts[20].operands, "r0l, active_thread_index_in_quad")
        self.assertEqual(insts[21].operands, "r0l, active_thread_index_in_simdgroup")
        self.assertEqual(insts[22].operands, "r0l, active_thread_count_in_simdgroup")

    def test_icmp_and_exec_icmp_conditions(self) -> None:
        # Verified vectors from probes.conditions (applegpu_g15s), plus explicit unverified checks.
        stream = (
            "0a0d2380060087020000"  # 0: icmp ieq p0, u6, 0x0
            "0a03230d060007020000"  # 1: icmp ieq p0, r1, u6
            "0a833305060007c00000"  # 2: icmp ieq p0, r1, r2 (byte 2 0x33)
            "0a832385060007c00000"  # 3: icmp ieq p0, r1, r2 (b3 high bit set, GPR not imm)
            "0a83228505c0"          # 4: icmp ult p0, r1, r2
            "0a83228504c0"          # 5: icmp ugt p0, r1, r2
            "0a83228507c0"          # 6: icmp slt p0, r1, r2
            "0a83228506c0"          # 7: icmp sgt p0, r1, r2
            "1a0d22808702"          # 8: synthetic unobserved inverted integer icmp (kept raw)
            "0a03220d0502"          # 9: icmp ult p0, r1, u6 (6B uniform s1)
            "0a83228415c2"          # 10: icmp ult p0, r1, 0x5 (imm8 lsb in byte 4 bit 4)
            "0a8d3380060007020000"  # 11: icmp ieq p0, r6, 0x80 (u32_imm_hi8, imm8 msb in byte 2 bit 4)
            "0a8d33fe060017020000"  # 12: icmp ieq p0, r6, 0xff (u32_imm_hi8)
            "0a82228215c0"          # 13: icmp ult p0, r1l, r1h (16-bit half-reg s1)
            "0a832385060000c00000"  # 14: icmp feq p0, r1, r2
            "1a832385060000c00000"  # 15: icmp fne p0, r1, r2
            "0a83228503c0"          # 16: icmp flt p0, r1, r2
            "1a832385060003c00000"  # 17: icmp fnle p0, r1, r2
            "0a83228502c0"          # 18: icmp fgt p0, r1, r2
            "1a832385060002c00000"  # 19: icmp fnge p0, r1, r2
            "0a8822920380"          # 20: icmp flt p0, r4l, r9l (f16_reg_cmp)
            "0a882392060000000000"  # 21: icmp feq p0, r4l, r9l (f16_reg_cmp)
            "1a083b12060002000000"  # 22: icmp fnge p0, r4l, r9l (f16_reg_cmp)
            "0a0c2381060080020000"  # 23: unverified uniform bool form (kept raw)
            "6a08238006001c020000"  # 24: unverified b0_hi=6 / cmp_byte=0x1c (kept raw)
            "0f055401"              # 25: if_icmp if
            "0f055421"              # 26: if_icmp if.not
            "0f05541a"              # 27: if_icmp loop_push
            "0f05540d"              # 28: unverified if_icmp mode (kept raw)
            "8f045402"              # 29: while_icmp while
            "8f045422"              # 30: while_icmp while.not
            "0f040419"              # 31: else_icmp (kept raw)
            "0e000000"              # 32: stop
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        got = [(inst.mnemonic, inst.subop, inst.operands) for inst in res.instructions]
        expected = [
            ("icmp", "ieq", "ieq p0, u6, 0x0"),
            ("icmp", "ieq", "ieq p0, r1, u6"),
            ("icmp", "ieq", "ieq p0, r1, r2"),
            ("icmp", "ieq", "ieq p0, r1, r2"),
            ("icmp", "ult", "ult p0, r1, r2"),
            ("icmp", "ugt", "ugt p0, r1, r2"),
            ("icmp", "slt", "slt p0, r1, r2"),
            ("icmp", "sgt", "sgt p0, r1, r2"),
            ("icmp", "", "p0.inv, u6, 0x0"),
            ("icmp", "ult", "ult p0, r1, u6"),
            ("icmp", "ult", "ult p0, r1, 0x5"),
            ("icmp", "ieq", "ieq p0, r6, 0x80"),
            ("icmp", "ieq", "ieq p0, r6, 0xff"),
            ("icmp", "ult", "ult p0, r1l, r1h"),
            ("icmp", "feq", "feq p0, r1, r2"),
            ("icmp", "fne", "fne p0, r1, r2"),
            ("icmp", "flt", "flt p0, r1, r2"),
            ("icmp", "fnle", "fnle p0, r1, r2"),
            ("icmp", "fgt", "fgt p0, r1, r2"),
            ("icmp", "fnge", "fnge p0, r1, r2"),
            ("icmp", "flt", "flt p0, r4l, r9l"),
            ("icmp", "feq", "feq p0, r4l, r9l"),
            ("icmp", "fnge", "fnge p0, r4l, r9l"),
            ("icmp", "", "p0, u6l, 0x1"),
            ("icmp", "ieq", "ieq p3, r4h, 0x1"),
            ("if_icmp", "if", "if p0, ctrl=0x15405"),
            ("if_icmp", "if.not", "if.not p0, ctrl=0x215405"),
            ("if_icmp", "loop_push", "loop_push ctrl=0x1a5405"),
            ("if_icmp", "if", "if p3, ctrl=0xd5405"),
            ("while_icmp", "while", "while p0, ctrl=0x25404"),
            ("while_icmp", "while.not", "while.not p0, ctrl=0x225404"),
            ("else_icmp", "", "ctrl=0x190404"),
            ("stop", "", ""),
        ]
        self.assertEqual(got, expected)
        self.assertEqual(res.instructions[11].immediates[0].value, 0x80)
        self.assertEqual(res.instructions[12].immediates[0].value, 0xFF)
        self.assertEqual(res.instructions[9].reads[1].file, "u")
        self.assertEqual(res.instructions[9].reads[1].index, 6)
        self.assertEqual(res.instructions[13].reads[1].half, "h")

    def test_mma_high_regs_float_alu_forms_and_bitop_imms_halves(self) -> None:
        # Verified vectors from probes.mpp_large, probes.basic, probes.convert, probes.math,
        # probes.conditions, probes.metadata, probes.mma, and probes.high_regs.
        stream = (
            "cf02564300a9ab834a422401"  # 0: mma acc.f32 r67..r68, a=r84l..r84h, b=r85l..r85h, c=r67..r68 (coop_64x128_sg4_f16)
            "cf02543500a5ab3a4a422401"  # 1: mma acc.f32 r53..r54, a=r82l..r82h, b=r85l..r85h, c=r53..r54 (coop_64x128_sg4_f16)
            "19030ec121b002c2"          # 2: ffma32 r1, r1, 2.0, 1.0 (early_ret_eq, slot 6)
            "19030ec1a004"              # 3: ffma32 r1, r1, 2.0, r2 (u32_reg_lt, 6B ffma)
            "09111601211282c0"          # 4: ffma32 r0, u8, r0, u9 (buf_with_const_struct, slot 6)
            "29957322"                  # 5: ffma32 r18, r18, r10, r17 (gpr_high, 4B sub=3)
            "790d3a0b"                  # 6: ffma32 r7, r6, r5, r7 (gpr_high, 4B sub=2)
            "09011c0500c8"              # 7: fadd32 r0, r0, -r2 (fsub_rr, slot 6)
            "09011c03020800000100"      # 8: fadd32 r0, |r0|, -r1 (f32_ops_diff 10B)
            "09011c8101020002"          # 9: fadd32.sat r0, r0, -0.0 (f32_min_max_clamp)
            "11031c8101024080"          # 10: f32_to_bf16 r1l, r1, -0.0 (f32_to_bf16, slot 4)
            "d175dc810402"              # 11: fadd16 r61h, r58, -0.0 (coop_64x128_sg4_f16: b23 + dst.half)
            "c1091c810413"              # 12: fadd16 r76h, r68, -0.0 (coop_64x128_sg4_f16: dst+64 + s0+64)
            "0b012f85000200000000"      # 13: bitop and r0, r0, 0x4 (even imm, sg_mma_f16_f32_acc)
            "23040681160a00000000"      # 14: bitop xor r2h, r2l, 0x1 (16-bit dst.half, tg_4096b)
            "638007800c0000000000"      # 15: bitop and r6h, r0h, r0l (16-bit dst/s0 half, int_u16_diff)
            "0b790f00021000000000"      # 16: bitop lut0xc r64, r60 (unary: reads only r60)
            "0a03232d07000705000000006000"  # 17: 14-byte icmp (mov_imm32_bank_arr1024)
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        self.assertEqual(insts[0].operands, "acc.f32 r67..r68, a=r84l..r84h, b=r85l..r85h, c=r67..r68")
        self.assertEqual(insts[1].operands, "acc.f32 r53..r54, a=r82l..r82h, b=r85l..r85h, c=r53..r54")
        self.assertEqual(insts[2].operands, "ffma32 r1, r1, 2.0, 1.0")
        self.assertEqual(insts[2].reads, (reg_r(1),))
        self.assertEqual(insts[2].sync.wait_slots, (6,))
        self.assertEqual(insts[3].operands, "ffma32 r1, r1, 2.0, r2")
        self.assertEqual(insts[3].reads, (reg_r(1), reg_r(2)))
        self.assertIsNone(insts[3].sync)
        self.assertEqual(insts[4].operands, "ffma32 r0, u8, r0, u9")
        self.assertEqual(insts[4].reads, (reg_u(8), reg_r(0), reg_u(9)))
        self.assertEqual(insts[5].operands, "ffma32 r18, r18, r10, r17")
        self.assertEqual(insts[5].reads, (reg_r(18), reg_r(10), reg_r(17)))
        self.assertEqual(insts[6].operands, "ffma32 r7, r6, r5, r7")
        self.assertEqual(insts[6].reads, (reg_r(6), reg_r(5), reg_r(7)))
        self.assertEqual(insts[7].operands, "fadd32 r0, r0, -r2")
        self.assertEqual(insts[8].operands, "fadd32 r0, |r0|, -r1")
        self.assertEqual(insts[9].operands, "fadd32.sat r0, r0, -0.0")
        self.assertEqual(insts[10].operands, "f32_to_bf16 r1l, r1, -0.0")
        assert insts[10].sync is not None
        self.assertEqual(insts[10].sync.wait_slots, (6,))
        self.assertEqual(insts[11].operands, "fadd16 r61h, r58, -0.0")
        self.assertEqual(insts[11].writes, (reg_r(61, width=16, half="h"),))
        self.assertEqual(insts[12].operands, "fadd16 r76h, r68, -0.0")
        self.assertEqual(insts[12].writes, (reg_r(76, width=16, half="h"),))
        self.assertEqual(insts[12].reads, (reg_r(68),))
        self.assertEqual(insts[13].operands, "and r0, r0l, 0x4")
        self.assertEqual(insts[13].reads, (reg_r(0, width=16, half="l"),))
        self.assertEqual(insts[13].immediates, (Immediate(value=4, width=8),))
        self.assertEqual(insts[14].operands, "xor r2h, r2l, 0x1")
        self.assertEqual(insts[14].writes, (reg_r(2, width=16, half="h"),))
        self.assertEqual(insts[14].reads, (reg_r(2, width=16, half="l"),))
        self.assertEqual(insts[15].operands, "and r6h, r0h, r0l")
        self.assertEqual(insts[15].reads, (reg_r(0, width=16, half="h"), reg_r(0, width=16, half="l")))
        self.assertEqual(insts[16].operands, "lut0xc r64, r60")
        self.assertEqual(insts[16].reads, (reg_r(60),))
        self.assertEqual(insts[16].writes, (reg_r(64),))
        self.assertEqual((insts[17].mnemonic, len(insts[17].raw)), ("icmp", 14))

    def test_phase2b_iadd_imad_cmpsel_conv_sfu_unary_mem_and_spill_dst(self) -> None:
        # Verified vectors from probes.{int_alu,convert,math,fcmp,basic,conditions,mma,mpp_large,high_regs,atomics}.
        stream = (
            "9f115404020412a81505"          # 0: iadd r2, r1, r2 (loop_dynamic_short, live s0 GPR)
            "9f01540a026419ac1305"          # 1: iadd r5, r89, r3 (mov_gpr_hi, s0 +64 GPR)
            "9f015600020000081303"          # 2: iadd r0, sext(r0l), 0x0 (i16_to_i32)
            "9f015404020010501704"          # 3: iadd r2:r3, u0:u1, r2:r3 (64-bit, mem_base_r_diff)
            "9f015600020010e81615"          # 4: iadd r0, r0, (r2 << 3) (iadd_shl)
            "9f0154960804408e0104"          # 5: iadd s1099, 0x2, r72 (spill-dst bank 17, arr1024)
            "9f00540402140a0070280600"      # 6: imad r2:r3, r5, 0x2, u0:u1 (64-bit u0 addend, mma_chain_dep)
            "9f005420020c824158212200"      # 7: imad r16, r3, 0x60, r4 (imm8 multiplier 96, imad_imm_and_mulhi)
            "9f00560002000800e0260a00"      # 8: imul r0:r1, r0, r1 (64-bit mulhi, u32_mul_hi_add)
            "9f00540a00008040d0062200"      # 9: imad s5, r0, u16, r4l (spill-dst imad, mm128x64_sg4_f16)
            "428106fa1402"                  # 10: umax r4, r0, 0x7b (123u, int_u_and_imm)
            "02090fa1810403c2"              # 11: fcmpsel.flt r0, r4, 0.5, r2, r0 (f32_select)
            "5281038322b0030020c0"          # 12: fcmpsel.flt r5, r0, r1, 1.0, 2.0 (cmpsel_variants)
            "02014e800612"                  # 13: smax r80, r0, 0x0 (6B +64 dst, mm128x64_sg4_f32)
            "1a870385820805202080"          # 14: icmpsel.ult p1, r3, r2, r4l, 0x0 (predicate-only, u32_two_preds)
            "b2030f8083022602208000080000"  # 15: icmpsel.sgt s11, r1, 0x0, r1, 0x0 (spill-dst, mm128x64_sg4_f16)
            "a70756040204a420"              # 16: u16_to_f32 r2, r1l (conv_cross_width)
            "270754020204b0080300"          # 17: f32_to_u16 r1l, r1 (conv_cross_width)
            "af005417020402463000"          # 18: rcp r11h, r1l (f16_math_ops)
            "2f0054030202ac600600"          # 19: trunc r1h, r0h (sfu_f16_hi)
            "a705560403004e04"              # 20: fls r2, r0 (clz_u32)
            "a704540002005c04"              # 21: bitrev r0, r0 (bitop_unary_all)
            "2705560002005c04"              # 22: popcount r0, r0 (popcount_u32)
            "2700540403280800f0110000"      # 23: shl r2, u10, 0x2 (uniform s0, mem_base_r_diff)
            "2701540203141010f0150900"      # 24: extr r1, r5, r1, 0x4 (k0_64x32_sg4_f16)
            "6700540c02000000190020402200"  # 25: device_load off=0x100 (sg_mma_diff_c)
            "6702540a040c8000240d00800c00"  # 26: threadgroup_load half2 0x24 (sg_load_f16_tg)
            "670044000a042000610100408200"  # 27: device_load idx=u4 (coop_8)
            "cf02560e002a8f3f4a262401"      # 28: mma acc.f32 s14..s15 (spill-dst, mm128x64_sg4_f16)
            "471454060074010c0400"          # 29: simd_shuffle s3, r93, lane=0x0 (spill-dst, atomic_wait_hp90_a4)
            "bf015508000c0409"              # 30: simd_reduce s4, r3 (spill-dst, atomic_wait_hp90_a4)
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        self.assertEqual(insts[0].operands, "iadd r2, r1, r2")
        self.assertEqual(insts[0].reads, (reg_r(1), reg_r(2)))
        self.assertEqual(insts[1].operands, "iadd r5, r89, r3")
        self.assertEqual(insts[1].reads, (reg_r(89), reg_r(3)))
        self.assertEqual(insts[2].operands, "iadd r0, sext(r0l), 0x0")
        self.assertEqual(insts[2].writes, (reg_r(0),))
        self.assertEqual(insts[2].reads, (reg_r(0, width=16, half="l"),))
        self.assertEqual(insts[3].operands, "iadd r2:r3, u0:u1, r2:r3")
        self.assertEqual(insts[3].writes, (reg_r(2, width=64),))
        self.assertEqual(insts[3].reads, (reg_u(0, width=64), reg_r(2, width=64)))
        self.assertEqual(insts[4].operands, "iadd r0, r0, (r2 << 3)")
        self.assertEqual(insts[5].operands, "iadd s1099, 0x2, r72")
        self.assertEqual(insts[5].writes, (reg_s(1099),))
        self.assertEqual(insts[5].reads, (reg_r(72),))
        self.assertEqual(insts[6].operands, "imad r2:r3, sext(r5), 0x2, u0:u1")
        self.assertEqual(insts[6].writes, (reg_r(2, width=64),))
        self.assertEqual(insts[6].reads, (reg_r(5), reg_u(0, width=64)))
        self.assertEqual(insts[7].operands, "imad r16, r3, 0x60, r4")
        self.assertEqual(insts[7].reads, (reg_r(3), reg_r(4)))
        self.assertEqual(insts[8].operands, "imul r0:r1, r0, r1")
        self.assertEqual(insts[8].writes, (reg_r(0, width=64),))
        self.assertEqual(insts[9].operands, "imad s5, r0, u16, r4l")
        self.assertEqual(insts[9].writes, (reg_s(5),))
        self.assertEqual(insts[10].operands, "umax r4, r0, 0x7b")
        self.assertEqual(insts[11].operands, "fcmpsel.flt r0, r4, 0.5, r2, r0")
        self.assertEqual(insts[12].operands, "fcmpsel.flt r5, r0, r1, 1.0, 2.0")
        self.assertEqual(insts[13].operands, "smax r80, r0, 0x0")
        self.assertEqual(insts[13].writes, (reg_r(80),))
        self.assertEqual(insts[14].operands, "icmpsel.ult p0, r3, r2, r4l, 0x0")
        self.assertEqual(insts[14].writes, ())
        self.assertEqual(insts[14].reads, (reg_r(3), reg_r(2), reg_r(4, width=16, half="l")))
        self.assertEqual(insts[15].writes, (reg_s(11),))
        self.assertEqual(insts[16].operands, "u16_to_f32 r2, r1l")
        self.assertEqual(insts[16].reads, (reg_r(1, width=16, half="l"),))
        self.assertEqual(insts[16].writes, (reg_r(2),))
        self.assertEqual(insts[17].operands, "f32_to_u16 r1l, r1")
        self.assertEqual(insts[17].reads, (reg_r(1),))
        self.assertEqual(insts[17].writes, (reg_r(1, width=16, half="l"),))
        self.assertEqual(insts[18].operands, "rcp r11h, r1l")
        self.assertEqual(insts[18].reads, (reg_r(1, width=16, half="l"),))
        self.assertEqual(insts[18].writes, (reg_r(11, width=16, half="h"),))
        self.assertEqual(insts[19].operands, "trunc r1h, r0h")
        self.assertEqual(insts[20].subop, "fls")
        self.assertEqual(insts[21].subop, "bitrev")
        self.assertEqual(insts[22].subop, "popcount")
        self.assertEqual(insts[23].operands, "shl r2, u10, 0x2")
        self.assertEqual(insts[23].reads, (reg_u(10),))
        self.assertEqual(insts[24].operands, "extr r1, r5, r1, 0x4")
        self.assertEqual(insts[24].reads, (reg_r(5), reg_r(1)))
        self.assertEqual(insts[25].operands, "reg=r6..r7, base=r2:r3, idx=imm(0x0), off=0x100")
        assert insts[25].sync is not None
        self.assertEqual(insts[25].sync.producer_slot, 1)
        self.assertEqual(insts[26].writes, (reg_r(5, width=16, half="l", count=2),))
        self.assertEqual(
            insts[26].reads,
            (reg_r(2, width=16, half="l"), reg_r(3, width=16, half="l")),
        )
        assert insts[26].sync is not None
        self.assertEqual(insts[26].sync.producer_slot, 6)
        self.assertEqual(insts[27].reads, (reg_u(20, width=64), reg_u(4)))
        assert insts[27].sync is not None
        self.assertEqual(insts[27].sync.producer_slot, 6)
        self.assertEqual(insts[28].writes, (reg_s(14, width=32, count=2),))
        self.assertEqual(insts[29].writes, (reg_s(3),))
        self.assertEqual(insts[29].reads, (reg_r(93),))
        self.assertEqual(insts[30].writes, (reg_s(4),))
        self.assertEqual(insts[30].reads, (reg_r(3),))

    def test_audit_tg_bitop4_ffma12_and_sfu_pow_fixup(self) -> None:
        stream = (
            "6702542825300000440b00c00c00"  # 0: threadgroup_load r20, base=r18h, idx=r12l (gemm_tiled)
            "e702561019300000440100300300"  # 1: threadgroup_store r8, base=r12h, idx=r12l (gemm_tiled)
            "e702540004000000440200120000"  # 2: threadgroup_store r0, base=u2l, idx=imm(0x0), off=0x4000
            "6702540008180000440d00c01000"  # 3: threadgroup_load r0, base=u4l, idx=u6l
            "5b030301"                      # 4: bitop4_xor r5, r1, r0 (atomic_bank_arr256)
            "2b051a1b"                      # 5: bitop4_and r2, r2, r13 (dev_atomic_u32)
            "1b033c17"                      # 6: bitop4_or r1, r1, r11 (dev_atomic_u32)
            "4983068d821602000082"          # 7: 10B ffma32.sat r4, r1, r6, r11 (wait slot 6)
            "39070e91830e022800000100"      # 8: 12B ffma32 r3, |r3|, -r8, r7 (wait slot 1)
            "190d1e119302020000020300"      # 9: 12B ffma32.sat r1, |r6|, |r8|, -r1
            "09013e0309840200"              # 10: 8B ffma32 r0, r0, r1, |r2|
            "09051c01020000800300"          # 11: 10B fadd32 r0, |r2|, |r0| (wait slot 6)
            "2f0454200308920041b54012"      # 12: 12B sfu pow_fixup r16, r2, r18, r16
            "2f0454010206181030bb6012"      # 13: 12B sfu pow_fixup r0h, r1h, r3, r1l
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        self.assertEqual(insts[0].operands, "reg=r20, base=r18h, idx=r12l")
        self.assertEqual(insts[0].reads, (reg_r(18, width=16, half="h"), reg_r(12, width=16, half="l")))
        self.assertEqual(insts[1].operands, "reg=r8, base=r12h, idx=r12l")
        self.assertEqual(
            insts[1].reads,
            (reg_r(8), reg_r(12, width=16, half="h"), reg_r(12, width=16, half="l")),
        )
        self.assertEqual(insts[2].operands, "reg=r0, base=u2l, idx=imm(0x0), off=0x4000")
        self.assertEqual(insts[2].reads, (reg_r(0), reg_u(2, width=16, half="l")))
        self.assertEqual(insts[3].operands, "reg=r0, base=u4l, idx=u6l")
        self.assertEqual(insts[3].reads, (reg_u(4, width=16, half="l"), reg_u(6, width=16, half="l")))
        self.assertEqual((insts[4].mnemonic, insts[4].operands), ("bitop4_xor", "xor r5, r1, r0"))
        self.assertEqual((insts[5].mnemonic, insts[5].operands), ("bitop4_and", "and r2, r2, r13"))
        self.assertEqual((insts[6].mnemonic, insts[6].operands), ("bitop4_or", "or r1, r1, r11"))
        self.assertEqual(insts[7].operands, "ffma32.sat r4, r1, r6, r11")
        assert insts[7].sync is not None
        self.assertEqual(insts[7].sync.wait_slots, (6,))
        self.assertEqual(insts[8].operands, "ffma32 r3, |r3|, -r8, r7")
        assert insts[8].sync is not None
        self.assertEqual(insts[8].sync.wait_slots, (1,))
        self.assertEqual(insts[9].operands, "ffma32.sat r1, |r6|, |r8|, -r1")
        self.assertEqual(insts[10].operands, "ffma32 r0, r0, r1, |r2|")
        self.assertEqual(insts[11].operands, "fadd32 r0, |r2|, |r0|")
        assert insts[11].sync is not None
        self.assertEqual(insts[11].sync.wait_slots, (6,))
        self.assertEqual(insts[12].operands, "pow_fixup r16, r2, r18, r16")
        self.assertEqual(insts[12].writes, (reg_r(16),))
        self.assertEqual(insts[12].reads, (reg_r(2), reg_r(18), reg_r(16)))
        self.assertEqual(insts[13].operands, "pow_fixup r0h, r1h, r3, r1l")
        self.assertEqual(insts[13].writes, (reg_r(0, width=16, half="h"),))
        self.assertEqual(
            insts[13].reads,
            (reg_r(1, width=16, half="h"), reg_r(3), reg_r(1, width=16, half="l")),
        )

        # Unobserved sfu sub-ops (>= 5) and bitop4 sub-op 5 must not match.
        bad_sfu = _decode_hex("2f055400000000000000")
        self.assertTrue(bad_sfu.instructions[0].is_unknown)
        bad_bitop4 = _decode_hex("1b030501")
        self.assertTrue(bad_bitop4.instructions[0].is_unknown)

    def test_audit_predicates_icmp_fimm_icmpsel_mods_imad_sext_and_f32_bits(self) -> None:
        stream = (
            "4a500700228000002081"          # 0: psel r4h, p0, 0x0, 0x1 (nested_if_return)
            "da4a4700228100102080"          # 1: psel r93l, p5, 0x1, 0x0 (high GPR, l half)
            "da5a4700228100102080"          # 2: psel r93h, p5, 0x1, 0x0 (high GPR, h half)
            "ba3a238006000c030000"          # 3: icmp ine p5, r93h, 0x0
            "2a1d2380060087020000"          # 4: icmp ieq p1, u14, 0x0
            "0f055425"                      # 5: if_icmp if.not p1
            "8f045426"                      # 6: while_icmp while.not p1
            "0a82228a0dc2"                  # 7: icmp ult p0, r1h, 0xa (16-bit high half)
            "0a83228102c2"                  # 8: icmp fgt p0, r1, 0.0 (float imm 0.0)
            "0a8322b112c2"                  # 9: icmp fgt p0, r1, 1.0625 (odd mantissa float imm)
            "0a8232b102c2"                  # 10: icmp fgt p0, r1l, -1.0 (f16 negative float imm)
            "f2832382960606028006"          # 11: icmpsel.tst r15, r1, 0x2, -r3, r3 (fast::sin)
            "228d03810a8602c21888"          # 12: fcmpsel.fgt r2, r6, 0.0, |r3|, -|r4|
            "320d0b81320c0202280c"          # 13: fcmpsel.fgt r3, r6, 0.0, -u6, |u6|
            "9f00560402204a04e0201e00"      # 14: imul r2:r3, sext(r8), sext(r9) (signed 32x32->64)
            "9f00540c02204a80e8257e00"      # 15: imad r6:r7, sext(r8), sext(r9), sext(r8)
            "9f005412024e5080102f3a00"      # 16: imad r9, r19h, sext(r10l), r8
            "a98104a21000"                  # 17: fadd32 r10, r0, r17h (16-bit high half s1)
            "89a205a20800"                  # 18: fmul32 r8, r17h, r17l (16-bit high half s0)
            "498106b13082"                  # 19: ffma32 r4, r0, 1.0625, r1 (6B ffma mant[0]=1)
            "c9b1061101828a02"              # 20: ffma32.imm r12, 1.0625, u8, r1 (8B ffma s0 mant[0]=1)
            "49810419000a"                  # 21: fadd32 r4, r0, -u12 (uniform s1 neg)
            "09010e19311c020a"              # 22: ffma32 r0, r0, -u12, -u14 (uniform s1/s2 neg)
            "091116012b14820000000300"      # 23: ffma32 r0, |u8|, |r0|, |u10| (uniform s2 abs)
            "7983048101080280"              # 24: fadd32 r7, -r1, -r0 (8B 2-op s0 neg)
            "a0141c150015"                  # 25: fadd16 r74l, r74l, r74h (+64 GPR on f16_alu)
            "e01d2e08c11c0013"              # 26: ffma16 r78l, r78h, u4l, r78l (+64 dst/s0/s2)
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        self.assertEqual(insts[0].operands, "psel r4h, p0, 0x0, 0x1")
        self.assertEqual(insts[0].reads, ())
        self.assertEqual(insts[0].writes, (reg_r(4, width=16, half="h"),))
        self.assertEqual(insts[1].operands, "psel r93l, p5, 0x1, 0x0")
        self.assertEqual(insts[1].writes, (reg_r(93, width=16, half="l"),))
        self.assertEqual(insts[2].operands, "psel r93h, p5, 0x1, 0x0")
        self.assertEqual(insts[2].writes, (reg_r(93, width=16, half="h"),))
        self.assertEqual(insts[3].operands, "ine p5, r93h, 0x0")
        self.assertEqual(insts[4].operands, "ieq p1, u14, 0x0")
        self.assertEqual(insts[5].operands, "if.not p1, ctrl=0x255405")
        self.assertEqual(insts[6].operands, "while.not p1, ctrl=0x265404")
        self.assertEqual(insts[7].operands, "ult p0, r1h, 0xa")
        self.assertEqual(insts[8].operands, "fgt p0, r1, 0.0")
        self.assertEqual(insts[8].immediates[0].float_value, 0.0)
        self.assertEqual(insts[9].operands, "fgt p0, r1, 1.0625")
        self.assertAlmostEqual(insts[9].immediates[0].float_value or 0.0, 1.0625)
        self.assertEqual(insts[10].operands, "fgt p0, r1l, -1.0")
        self.assertEqual(insts[11].operands, "icmpsel.tst r15, r1, 0x2, -r3, r3")
        self.assertEqual(insts[12].operands, "fcmpsel.fgt r2, r6, 0.0, |r3|, -|r4|")
        self.assertEqual(insts[13].operands, "fcmpsel.fgt r3, r6, 0.0, -u6, |u6|")
        self.assertEqual(insts[14].operands, "imul r2:r3, sext(r8), sext(r9)")
        self.assertEqual(insts[15].operands, "imad r6:r7, sext(r8), sext(r9), sext(r8)")
        self.assertEqual(insts[15].reads, (reg_r(8), reg_r(9), reg_r(8)))
        self.assertEqual(insts[16].operands, "imad r9, r19h, sext(r10l), r8")
        self.assertEqual(insts[17].operands, "fadd32 r10, r0, r17h")
        self.assertEqual(insts[17].reads, (reg_r(0), reg_r(17, width=16, half="h")))
        self.assertEqual(insts[18].operands, "fmul32 r8, r17h, r17l")
        self.assertEqual(insts[19].operands, "ffma32 r4, r0, 1.0625, r1")
        self.assertEqual(insts[20].operands, "ffma32.imm r12, 1.0625, u8, r1")
        self.assertEqual(insts[21].operands, "fadd32 r4, r0, -u12")
        self.assertEqual(insts[22].operands, "ffma32 r0, r0, -u12, -u14")
        self.assertEqual(insts[23].operands, "ffma32 r0, |u8|, |r0|, |u10|")
        self.assertEqual(insts[24].operands, "fadd32 r7, -r1, -r0")
        self.assertEqual(insts[25].operands, "fadd16 r74l, r74l, r74h")
        self.assertEqual(insts[26].operands, "ffma16 r78l, r78h, u4l, r78l")

    def test_audit_ext_6bit_slot_waits(self) -> None:
        stream = (
            "bf1154bc02741601"              # 0: simd_reduce sub=0x1, wait slot 1
            "bf2154b8022c1401"              # 1: simd_reduce sub=0x1, wait slot 2
            "bf4154bc02141401"              # 2: simd_reduce sub=0x1, wait slot 3
            "bf8154b802141401"              # 3: simd_reduce sub=0x1, wait slot 4
            "bf01550400080c09"              # 4: simd_reduce sub=0x1, wait slot 5
            "bf01560402041401"              # 5: simd_reduce sub=0x1, wait slot 6
            "2f12540a0214b0400000"          # 6: sfu log2 r5, r5, wait slot 1
            "af225406020cb0400000"          # 7: sfu exp2 r3, r3, wait slot 2
            "af405402020410482000"          # 8: sfu rcp r1, r1, wait slot 3
            "af01560c0218b0400000"          # 9: sfu rsqrt r6, r6, wait slot 6
            "67035602040200001c00004c"      # 10: threadgroup_atomic, wait slot 6
            "ef10541e040217430160"          # 11: local_store, wait slot 1
            "6f005690900a490101000300"      # 12: local_load, wait slot 6
            "0ff55721"                      # 13: if_icmp if.not p0, wait slots 1..6
            "8f145422"                      # 14: while_icmp while.not p0, wait slot 1
            "8f045522"                      # 15: while_icmp while.not p0, wait slot 5
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        for idx, expected_slot in enumerate((1, 2, 3, 4, 5, 6)):
            self.assertIn("sub=0x1,", insts[idx].operands)
            assert insts[idx].sync is not None
            self.assertEqual(insts[idx].sync.wait_slots, (expected_slot,))
        expected_rest = [
            (6, (1,)),
            (7, (2,)),
            (8, (3,)),
            (9, (6,)),
            (10, (6,)),
            (11, (1,)),
            (12, (6,)),
            (13, (1, 2, 3, 4, 5, 6)),
            (14, (1,)),
            (15, (5,)),
        ]
        for idx, slots in expected_rest:
            assert insts[idx].sync is not None
            self.assertEqual(insts[idx].sync.wait_slots, slots)
        self.assertEqual(insts[6].subop, "log2")
        self.assertEqual(insts[7].subop, "exp2")
        self.assertEqual(insts[8].subop, "rcp")
        self.assertEqual(insts[9].subop, "rsqrt")

    def test_audit_fmul32_ext12_and_mov4_uniform(self) -> None:
        # 12-byte 2-source fmul32 (ext == 2, sub == 1), 10-byte fmul16 (ext == 2, sub == 1),
        # and 4-byte uniform-dst mov (raw[3] & 0x04 != 0).
        stream = (
            "09051d010200008003000000"      # 0: 12B fmul32 r0, |r2|, |r0| (wait slot 6)
            "09c915018200008002000000"      # 1: 12B fmul32.imm r0, 3.0, |r0| (wait slot 6)
            "09051d010200008202000000"      # 2: 12B fmul32.sat r0, r2, |r0| (wait slot 6)
            "10031d02020000800300"          # 3: 10B fmul16 r1l, |r1h|, |r1l| (wait slot 6)
            "eb060904"                      # 4: 4B mov u14, r3
            "cb000944"                      # 5: 4B mov u12, r0 (wait slot 2)
            "1b864104"                      # 6: 4B mov u17, r3
            "0e000000"
        )
        res = _decode_hex(stream)
        self.assertEqual(res.unknown_bytes, 0)
        insts = res.instructions
        self.assertEqual((len(insts[0].raw), insts[0].operands), (12, "fmul32 r0, |r2|, |r0|"))
        self.assertEqual((len(insts[1].raw), insts[1].operands), (12, "fmul32.imm r0, 3.0, |r0|"))
        self.assertEqual((len(insts[2].raw), insts[2].operands), (12, "fmul32.sat r0, r2, |r0|"))
        self.assertEqual((len(insts[3].raw), insts[3].operands), (10, "fmul16 r1l, |r1h|, |r1l|"))
        for idx in (0, 1, 2, 3):
            assert insts[idx].sync is not None
            self.assertEqual(insts[idx].sync.wait_slots, (6,))
        self.assertEqual(insts[4].operands, "u14, r3")
        self.assertEqual([w.format() for w in insts[4].writes], ["u14"])
        self.assertEqual(insts[5].operands, "u12, r0")
        assert insts[5].sync is not None
        self.assertEqual(insts[5].sync.wait_slots, (2,))
        self.assertEqual(insts[6].operands, "u17, r3")
        self.assertEqual(insts[7].mnemonic, "stop")


if __name__ == "__main__":
    unittest.main()
