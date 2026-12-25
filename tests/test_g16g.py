"""Unit tests for the applegpu_g16g profile layered on applegpu_g15s rules."""

import unittest

from agx_disasm.cfg import build_cfg
from agx_disasm.dataflow import analyze_dataflow
from agx_disasm.decoder import decode
from agx_disasm.isa import G15S_ISA, get_isa
from agx_disasm.isa.base import reg_r, reg_s, reg_u
from agx_disasm.macho import KernelBinary
from agx_disasm.scoreboard import analyze_scoreboard


class G16gIsaTests(unittest.TestCase):
    def test_registered_profile_decodes_m4_probe_bytes_and_analyses(self) -> None:
        # Byte sequences from probes.mma coop_8, probes.mpp_large mm128x64_sg4_f32, and
        # probes.smoke add_const_1 on M4 (applegpu_g16g).
        raw = bytes.fromhex(
            "1ca01006"                      # get_sr r1, tid.x (slot 1)
            "6710440000012000510100404600"  # device_load reg=r0, base=u0:u1, idx=r1 (slot 6)
            "598725190002"                  # fmul32 r5, r3, u12 (coop_8)
            "0480152000000010"              # mov r64h, s0l (8B, bit 18 = dst.half, bit 60 = +64 dst)
            "cf02564300a9ab834a422401"      # mma acc.f32 r67..r68, a=r84l..r84h, b=r85l..r85h, c=r67..r68
            "e700540001012100110000901100"  # device_store reg=r0, base=u2:u3, idx=r1
            "0e000000"                      # stop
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
        self.assertEqual(
            [inst.mnemonic for inst in res.instructions],
            ["get_sr", "device_load", "f32_alu", "mov", "mma", "device_store", "stop"],
        )
        self.assertEqual(res.instructions[2].operands, "fmul32 r5, r3, u12")
        self.assertEqual(res.instructions[2].reads, (reg_r(3), reg_u(12)))
        self.assertEqual(res.instructions[3].operands, "r64h, s0l")
        self.assertEqual(res.instructions[3].writes, (reg_r(64, width=16, half="h"),))
        self.assertEqual(res.instructions[3].reads, (reg_s(0, width=16, half="l"),))
        assert res.instructions[3].sync is not None
        self.assertEqual(res.instructions[3].sync.unverified_bits, 0)
        self.assertEqual(
            res.instructions[4].operands,
            "acc.f32 r67..r68, a=r84l..r84h, b=r85l..r85h, c=r67..r68",
        )

        cfg = build_cfg(res)
        df = analyze_dataflow(cfg)
        sb = analyze_scoreboard(cfg, df)
        self.assertEqual(sb.total_async_producers, 4)

    def test_inherited_rules_record_cross_generation_provenance(self) -> None:
        g16g = get_isa("applegpu_g16g")
        self.assertEqual(len(g16g.opcodes), len(G15S_ISA.opcodes))
        for base_spec, spec in zip(G15S_ISA.opcodes, g16g.opcodes):
            self.assertEqual(spec.name, base_spec.name)
            self.assertTrue(spec.provenance.startswith(base_spec.provenance + "; applegpu_g16g: "))


if __name__ == "__main__":
    unittest.main()
