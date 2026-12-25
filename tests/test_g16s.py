"""Unit tests for the applegpu_g16s profile layered on applegpu_g15s rules."""

import unittest

from agx_disasm.cfg import build_cfg
from agx_disasm.dataflow import analyze_dataflow
from agx_disasm.decoder import decode
from agx_disasm.isa import G15S_ISA, IsaProfile, OpcodeSpec, derive_profile, get_isa
from agx_disasm.isa.base import reg_r, reg_u
from agx_disasm.macho import KernelBinary
from agx_disasm.scoreboard import analyze_scoreboard


class G16sIsaTests(unittest.TestCase):
    def test_registered_profile_decodes_m4_probe_bytes_and_analyses(self) -> None:
        # Byte sequences from probes.mma coop_8 and probes.smoke add_const_1 on M4 Max (applegpu_g16s).
        raw = bytes.fromhex(
            "1ca01006"                      # get_sr r1, tid.x (slot 1)
            "6710440000012000510100404600"  # device_load reg=r0, base=u0:u1, idx=r1 (slot 6)
            "598725190002"                  # fmul32 r5, r3, u12 (coop_8)
            "8987251b0002"                  # fmul32 r8, r3, u13 (coop_8)
            "9f015404020412a81505"          # iadd r2, r1, r2
            "e700540001012100110000901100"  # device_store reg=r0, base=u2:u3, idx=r1
            "0e000000"                      # stop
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
        self.assertEqual(
            [inst.mnemonic for inst in res.instructions],
            ["get_sr", "device_load", "f32_alu", "f32_alu", "iadd_isub", "device_store", "stop"],
        )
        self.assertEqual(res.instructions[2].operands, "fmul32 r5, r3, u12")
        self.assertEqual(res.instructions[2].reads, (reg_r(3), reg_u(12)))
        self.assertEqual(res.instructions[3].operands, "fmul32 r8, r3, u13")
        self.assertEqual(res.instructions[3].reads, (reg_r(3), reg_u(13)))
        self.assertEqual(res.instructions[4].operands, "iadd r2, r1, r2")

        cfg = build_cfg(res)
        df = analyze_dataflow(cfg)
        sb = analyze_scoreboard(cfg, df)
        self.assertEqual(sb.total_async_producers, 2)

    def test_inherited_rules_record_cross_generation_provenance(self) -> None:
        g16s = get_isa("applegpu_g16s")
        self.assertEqual(len(g16s.opcodes), len(G15S_ISA.opcodes))
        for base_spec, spec in zip(G15S_ISA.opcodes, g16s.opcodes):
            self.assertEqual(spec.name, base_spec.name)
            self.assertTrue(spec.provenance.startswith(base_spec.provenance + "; applegpu_g16s: "))


class DeriveProfileTests(unittest.TestCase):
    def test_overrides_take_precedence_over_base_rules(self) -> None:
        base_rule = OpcodeSpec(name="base_op", mask=b"\xff", value=b"\x0e", length=4, kind="stop", provenance="base probe")
        unv_rule = OpcodeSpec(name="mpp_op", mask=b"\xff", value=b"\x0f", length=4, kind="sync", provenance="mpp probe")
        override = OpcodeSpec(name="new_op", mask=b"\xff", value=b"\x0e", length=2, kind="other", provenance="new probe")
        base = IsaProfile(arch="applegpu_test_a", opcodes=(base_rule, unv_rule))
        derived = derive_profile(
            base,
            arch="applegpu_test_b",
            provenance="diff",
            overrides=(override,),
            unverified_rules=("mpp_op",),
            unverified_provenance="unverified on test_b",
        )
        match = derived.match(bytes.fromhex("0e000000"), 0)
        self.assertIsNotNone(match)
        self.assertEqual(match[0].name, "new_op")
        self.assertEqual(derived.opcodes[1].provenance, "base probe; applegpu_test_b: diff")
        self.assertEqual(derived.opcodes[2].provenance, "mpp probe; applegpu_test_b: unverified on test_b")

    def test_rejects_same_arch_missing_provenance_or_missing_unverified_provenance(self) -> None:
        with self.assertRaises(ValueError):
            derive_profile(G15S_ISA, arch=G15S_ISA.arch, provenance="diff")
        with self.assertRaises(ValueError):
            derive_profile(G15S_ISA, arch="applegpu_test_b", provenance="")
        with self.assertRaises(ValueError):
            derive_profile(G15S_ISA, arch="applegpu_test_b", provenance="diff", unverified_rules=("alu_17",))


if __name__ == "__main__":
    unittest.main()
