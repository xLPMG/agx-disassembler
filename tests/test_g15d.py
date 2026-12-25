"""Unit tests for the applegpu_g15d (M3 Ultra) profile layered on applegpu_g15s rules."""

import unittest

from agx_disasm.cfg import build_cfg
from agx_disasm.dataflow import analyze_dataflow
from agx_disasm.decoder import decode
from agx_disasm.isa import G15S_ISA, get_isa
from agx_disasm.isa.g15d import G15D_PROVENANCE, G15D_UNVERIFIED_PROVENANCE, G15D_UNVERIFIED_RULES
from agx_disasm.macho import KernelBinary
from agx_disasm.scoreboard import analyze_scoreboard


class G15dIsaTests(unittest.TestCase):
    def test_registered_profile_decodes_m3_ultra_probe_bytes_and_analyses(self) -> None:
        # Byte sequence from probes.smoke add_const_1 compiled for applegpu_g15d via metal-tt.
        raw = bytes.fromhex(
            "1ca01006"                      # get_sr r1, tid.x (slot 1)
            "6710440000012000510100404600"  # device_load reg=r0, base=u0:u1, idx=r1 (slot 6)
            "09b1140180c0"                  # fadd32.imm r0, 1.0, r0 (wait slot 6)
            "e700540001012100110000901100"  # device_store reg=r0, base=u2:u3, idx=r1
            "0e000000"                      # stop
        )
        binary = KernelBinary(
            arch="applegpu_g15d",
            text=raw,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="unit-test",
            source_path="synthetic-from-probes",
        )
        res = decode(binary)
        self.assertEqual(res.arch, "applegpu_g15d")
        self.assertEqual(res.unknown_bytes, 0)
        self.assertEqual(
            [inst.mnemonic for inst in res.instructions],
            ["get_sr", "device_load", "f32_alu", "device_store", "stop"],
        )
        self.assertEqual(res.instructions[2].operands, "fadd32.imm r0, 1.0, r0")

        cfg = build_cfg(res)
        df = analyze_dataflow(cfg)
        sb = analyze_scoreboard(cfg, df)
        self.assertEqual(df.blocks[cfg.entry].live_in, ())
        self.assertEqual(sb.high_stall_count, 2)

    def test_inherited_rules_distinguish_verified_vs_unverified_mpp_provenance(self) -> None:
        g15d = get_isa("applegpu_g15d")
        self.assertEqual(len(g15d.opcodes), len(G15S_ISA.opcodes))
        unverified_seen = set()
        for base_spec, spec in zip(G15S_ISA.opcodes, g15d.opcodes):
            self.assertEqual(spec.name, base_spec.name)
            if spec.name in G15D_UNVERIFIED_RULES:
                unverified_seen.add(spec.name)
                self.assertEqual(
                    spec.provenance,
                    f"{base_spec.provenance}; applegpu_g15d: {G15D_UNVERIFIED_PROVENANCE}",
                )
            else:
                self.assertEqual(
                    spec.provenance,
                    f"{base_spec.provenance}; applegpu_g15d: {G15D_PROVENANCE}",
                )
        self.assertEqual(unverified_seen, set(G15D_UNVERIFIED_RULES))


if __name__ == "__main__":
    unittest.main()
