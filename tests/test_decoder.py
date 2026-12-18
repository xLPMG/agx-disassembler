"""Unit tests for bitfield extraction, ISA matching, and instruction decoding."""

import unittest

from agx_disasm.decoder import decode, format_disassembly
from agx_disasm.isa.base import (
    DecodedOperands,
    Immediate,
    IsaProfile,
    OpcodeSpec,
    Register,
    extract_bits,
    reg_from_half,
    reg_r,
    reg_sr,
    reg_u,
)
from agx_disasm.macho import KernelBinary


class DecoderTests(unittest.TestCase):
    def test_extract_bits_unsigned_and_signed(self) -> None:
        raw = bytes.fromhex("3412f0ff")
        # 0xfff01234 -> bits 0..3 = 0x4, bits 4..11 = 0x23, bits 24..31 = 0xff (-1 signed)
        self.assertEqual(extract_bits(raw, 0, 4), 0x4)
        self.assertEqual(extract_bits(raw, 4, 8), 0x23)
        self.assertEqual(extract_bits(raw, 24, 8, signed=False), 0xFF)
        self.assertEqual(extract_bits(raw, 24, 8, signed=True), -1)

    def test_opcode_spec_validation(self) -> None:
        with self.assertRaises(ValueError):
            OpcodeSpec(
                name="bad",
                mask=b"\x0f",
                value=b"\xf0",
                length=2,
                kind="alu",
                provenance="test",
            )

    def test_decode_coalesces_unknown_and_flags_bad_branch(self) -> None:
        isa = IsaProfile(
            arch="test_arch",
            opcodes=(
                OpcodeSpec(
                    name="nop",
                    mask=b"\xff\xff",
                    value=b"\x01\x00",
                    length=2,
                    kind="other",
                    provenance="test",
                ),
                OpcodeSpec(
                    name="jmp",
                    mask=b"\xff\x00",
                    value=b"\x80\x00",
                    length=2,
                    kind="branch",
                    provenance="test",
                    decode_branch_target=lambda data, off: off + extract_bits(data[off : off + 2], 8, 8, signed=True),
                    note="unconditional",
                ),
                OpcodeSpec(
                    name="stop",
                    mask=b"\xff\xff\xff\xff",
                    value=b"\x0e\x00\x00\x00",
                    length=4,
                    kind="stop",
                    provenance="test",
                ),
            ),
        )
        # main_offset = 4:
        # 0x04: nop (0100)
        # 0x06: unknown 4 bytes (aaaa bbbb)
        # 0x0a: jmp -6 -> target 0x04 (valid) (80fa)
        # 0x0c: jmp +2 -> target 0x0e, wait 0x0e is stop (valid); test invalid target +1 -> 0x0d (8001)
        # 0x0e: stop (0e000000)
        text = bytes.fromhex("00000000" + "0100" + "aaaabbbb" + "80fa" + "8001" + "0e000000")
        binary = KernelBinary(
            arch="test_arch",
            text=text,
            main_offset=4,
            symbols={"_agc.main": 4},
            sha256="deadbeef",
            source_path="synthetic",
        )
        result = decode(binary, isa=isa)
        self.assertEqual(result.total_bytes, 14)
        self.assertEqual(result.decoded_bytes, 10)
        self.assertEqual(result.unknown_bytes, 4)
        self.assertEqual(result.decoded_instruction_count, 4)
        self.assertEqual(result.unknown_span_count, 1)
        self.assertEqual(
            [inst.mnemonic for inst in result.instructions],
            ["nop", "unknown", "jmp", "jmp", "stop"],
        )
        self.assertEqual(result.invalid_branch_targets, ((0x0C, 0x0D),))
        self.assertEqual(result.instructions[2].note, "unconditional")
        formatted = format_disassembly(result)
        self.assertIn("insts=4 ", formatted)
        self.assertIn("unknown_spans=1", formatted)
        self.assertIn("WARNING invalid branch targets: 0x000c->0x000d", formatted)
        self.assertIn("; unconditional", formatted)

    def test_register_and_immediate_models(self) -> None:
        r0 = reg_r(0)
        self.assertEqual(r0.format(), "r0")
        self.assertEqual(r0.half_slots(), (0, 1))

        r1h = reg_from_half("r", 3, width=16)
        self.assertEqual(r1h, Register(file="r", index=1, width=16, half="h", count=1))
        self.assertEqual(r1h.format(), "r1h")
        self.assertEqual(r1h.half_slots(), (3,))

        r2_vec = reg_r(2, width=32, count=4)
        self.assertEqual(r2_vec.format(), "r2..r5")
        self.assertEqual(r2_vec.half_slots(), (4, 5, 6, 7, 8, 9, 10, 11))

        r_odd_32 = reg_from_half("r", 3, width=32)
        self.assertEqual(r_odd_32.format(), "r1h..r2l")
        self.assertEqual(r_odd_32.half_slots(), (3, 4))

        u4_pair = reg_u(4, width=64)
        self.assertEqual(u4_pair.format(), "u4:u5")
        self.assertEqual(u4_pair.half_slots(), (8, 9, 10, 11))

        sr = reg_sr(0xA0, name="tid.x")
        self.assertEqual(sr.format(), "tid.x")
        self.assertEqual(sr.half_slots(), ())

        imm = Immediate(value=42, width=8)
        self.assertEqual(imm.format(), "0x2a")
        self.assertEqual(imm.to_dict()["text"], "0x2a")

        with self.assertRaises(ValueError):
            Register(file="r", index=-1)
        with self.assertRaises(ValueError):
            Register(file="r", index=0, width=24)
        with self.assertRaises(ValueError):
            Register(file="r", index=0, width=32, half="l")
        with self.assertRaises(ValueError):
            Register(file="sr", index=0xA0, width=16, half="l")

    def test_decode_unpacks_structured_operands(self) -> None:
        isa = IsaProfile(
            arch="test_arch",
            opcodes=(
                OpcodeSpec(
                    name="add",
                    mask=b"\xff\x00",
                    value=b"\x10\x00",
                    length=2,
                    kind="alu",
                    provenance="test",
                    decode_operands=lambda data, off: DecodedOperands(
                        text="r0, r1, 0x3",
                        reads=(reg_r(1),),
                        writes=(reg_r(0),),
                        immediates=(Immediate(value=3, width=8),),
                        op="iadd",
                    ),
                ),
                OpcodeSpec(
                    name="legacy",
                    mask=b"\xff\x00",
                    value=b"\x20\x00",
                    length=2,
                    kind="other",
                    provenance="test",
                    decode_operands=lambda data, off: "legacy_str",
                ),
            ),
        )
        binary = KernelBinary(
            arch="test_arch",
            text=bytes.fromhex("10032000"),
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="deadbeef",
            source_path="synthetic",
        )
        result = decode(binary, isa=isa)
        self.assertEqual(result.instructions[0].operands, "r0, r1, 0x3")
        self.assertEqual(result.instructions[0].reads, (reg_r(1),))
        self.assertEqual(result.instructions[0].writes, (reg_r(0),))
        self.assertEqual(result.instructions[0].immediates, (Immediate(value=3, width=8),))
        self.assertEqual(result.instructions[0].subop, "iadd")
        self.assertEqual(result.instructions[1].operands, "legacy_str")
        self.assertEqual(result.instructions[1].reads, ())
        self.assertEqual(result.instructions[1].writes, ())

    def test_format_instruction_annotates_uniform_labels(self) -> None:
        from agx_disasm.decoder import Instruction, format_instruction
        from agx_disasm.isa import reg_u

        inst = Instruction(
            offset=0x44,
            raw=b"\x67\x10",
            mnemonic="device_load",
            operands="reg=r0, base=u0:u1, idx=r1",
            kind="mem",
            reads=(reg_u(0, width=64), reg_r(1)),
            writes=(reg_r(0),),
        )
        line = format_instruction(inst, show_hex=False, uniform_labels={0: "in0", 1: "in0"})
        self.assertTrue(line.endswith("; in0"), msg=line)


if __name__ == "__main__":
    unittest.main()
