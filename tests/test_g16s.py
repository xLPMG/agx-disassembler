"""Unit tests for the applegpu_g16s profile layered on applegpu_g15s rules."""

import unittest

from agx_disasm.decoder import decode
from agx_disasm.isa import G15S_ISA, IsaProfile, OpcodeSpec, derive_profile, get_isa
from agx_disasm.macho import KernelBinary


class G16sIsaTests(unittest.TestCase):
    def test_registered_profile_decodes_m4_probe_bytes(self) -> None:
        # Byte sequences from probes.mma coop_8 compiled on an M4 Max (applegpu_g16s).
        raw = bytes.fromhex(
            "598725190002"  # fmul32 r5, r3, r12
            "8987251b0002"  # fmul32 r8, r3, r13
            "0e000000"  # stop
        )
        binary = KernelBinary(
            arch="applegpu_g16s",
            text=raw,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="unit-test",
            source_path="synthetic-from-probes",
        )
        res = decode(binary)
        self.assertEqual(res.arch, "applegpu_g16s")
        self.assertEqual(res.unknown_bytes, 0)
        self.assertEqual([inst.mnemonic for inst in res.instructions], ["f32_alu", "f32_alu", "stop"])
        self.assertEqual(res.instructions[0].operands, "fmul32 r5, r3, r12")
        self.assertEqual(res.instructions[1].operands, "fmul32 r8, r3, r13")

    def test_inherited_rules_record_cross_generation_provenance(self) -> None:
        g16s = get_isa("applegpu_g16s")
        self.assertEqual(len(g16s.opcodes), len(G15S_ISA.opcodes))
        for base_spec, spec in zip(G15S_ISA.opcodes, g16s.opcodes):
            self.assertEqual(spec.name, base_spec.name)
            self.assertTrue(spec.provenance.startswith(base_spec.provenance + "; applegpu_g16s: "))


class DeriveProfileTests(unittest.TestCase):
    def test_overrides_take_precedence_over_base_rules(self) -> None:
        base_rule = OpcodeSpec(name="base_op", mask=b"\xff", value=b"\x0e", length=4, kind="stop", provenance="base probe")
        override = OpcodeSpec(name="new_op", mask=b"\xff", value=b"\x0e", length=2, kind="other", provenance="new probe")
        base = IsaProfile(arch="applegpu_test_a", opcodes=(base_rule,))
        derived = derive_profile(base, arch="applegpu_test_b", provenance="diff", overrides=(override,))
        match = derived.match(bytes.fromhex("0e000000"), 0)
        self.assertIsNotNone(match)
        self.assertEqual(match[0].name, "new_op")
        self.assertEqual(derived.opcodes[1].provenance, "base probe; applegpu_test_b: diff")

    def test_rejects_same_arch_or_missing_provenance(self) -> None:
        with self.assertRaises(ValueError):
            derive_profile(G15S_ISA, arch=G15S_ISA.arch, provenance="diff")
        with self.assertRaises(ValueError):
            derive_profile(G15S_ISA, arch="applegpu_test_b", provenance="")


if __name__ == "__main__":
    unittest.main()
