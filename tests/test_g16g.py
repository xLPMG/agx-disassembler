"""Unit tests for the applegpu_g16g profile layered on applegpu_g15s rules."""

import unittest

from agx_disasm.decoder import decode
from agx_disasm.isa import G15S_ISA, get_isa
from agx_disasm.macho import KernelBinary


class G16gIsaTests(unittest.TestCase):
    def test_registered_profile_decodes_m4_probe_bytes(self) -> None:
        # Byte sequences from probes.mma coop_8 and probes.mpp_large mm128x64_sg4_f32 on M4 (applegpu_g16g).
        raw = bytes.fromhex(
            "598725190002"  # fmul32 r5, r3, r12
            "0480152000000010"  # mov r0h, r64l (8B, byte 3 & 7 == 0, bit 18 = dst.half, unverified bit 60)
            "0e000000"  # stop
        )
        binary = KernelBinary(
            arch="applegpu_g16g",
            text=raw,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="unit-test",
            source_path="synthetic-from-probes",
        )
        res = decode(binary)
        self.assertEqual(res.arch, "applegpu_g16g")
        self.assertEqual(res.unknown_bytes, 0)
        self.assertEqual([inst.mnemonic for inst in res.instructions], ["f32_alu", "mov", "stop"])
        self.assertEqual(res.instructions[0].operands, "fmul32 r5, r3, r12")
        self.assertEqual(res.instructions[1].operands, "r0h, r64l")
        self.assertEqual(res.instructions[1].sync.unverified_bits, 0x1000)

    def test_inherited_rules_record_cross_generation_provenance(self) -> None:
        g16g = get_isa("applegpu_g16g")
        self.assertEqual(len(g16g.opcodes), len(G15S_ISA.opcodes))
        for base_spec, spec in zip(G15S_ISA.opcodes, g16g.opcodes):
            self.assertEqual(spec.name, base_spec.name)
            self.assertTrue(spec.provenance.startswith(base_spec.provenance + "; applegpu_g16g: "))


if __name__ == "__main__":
    unittest.main()
