"""Unit tests for the applegpu_g15g (M3) profile layered on applegpu_g15s rules."""

import unittest

from agx_disasm.decoder import decode
from agx_disasm.isa import G15S_ISA, get_isa
from agx_disasm.macho import KernelBinary


class G15gIsaTests(unittest.TestCase):
    def test_registered_profile_decodes_m3_probe_bytes(self) -> None:
        # Byte sequence from probes.smoke add_const_1 compiled for applegpu_g15g via metal-tt,
        # including the g15g-specific wait + 3x nop sequences.
        raw = bytes.fromhex(
            "1ca01006"  # get_sr r1, tid.x
            "0604"  # wait slots=1
            "060006000600"  # 3x nop
            "6710440000012000510100404600"  # device_load reg=r0, base=u0:u1, idx=r1
            "0680"  # wait slots=6
            "060006000600"  # 3x nop
            "09b1140180c0"  # fadd32.imm r0, 1.0, r0
            "0e000000"  # stop
        )
        binary = KernelBinary(
            arch="applegpu_g15g",
            text=raw,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="unit-test",
            source_path="synthetic-from-probes",
        )
        res = decode(binary)
        self.assertEqual(res.arch, "applegpu_g15g")
        self.assertEqual(res.unknown_bytes, 0)
        self.assertEqual(
            [inst.mnemonic for inst in res.instructions],
            [
                "get_sr",
                "wait",
                "nop",
                "nop",
                "nop",
                "device_load",
                "wait",
                "nop",
                "nop",
                "nop",
                "f32_alu",
                "stop",
            ],
        )
        self.assertEqual(res.instructions[1].operands, "slots=1")
        self.assertEqual(res.instructions[6].operands, "slots=6")
        self.assertEqual(res.instructions[10].operands, "fadd32.imm r0, 1.0, r0")

    def test_inherited_rules_record_cross_generation_provenance(self) -> None:
        g15g = get_isa("applegpu_g15g")
        self.assertEqual(len(g15g.opcodes), len(G15S_ISA.opcodes))
        for base_spec, spec in zip(G15S_ISA.opcodes, g15g.opcodes):
            self.assertEqual(spec.name, base_spec.name)
            self.assertTrue(spec.provenance.startswith(base_spec.provenance + "; applegpu_g15g: "))


if __name__ == "__main__":
    unittest.main()
