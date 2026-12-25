"""Unit tests for pipeline metadata extraction and constant_program preamble decoding."""

import unittest

from agx_disasm.macho import KernelBinary
from agx_disasm.metadata import (
    BufferBinding,
    PipelineMetadata,
    decode_preamble,
    extract_metadata,
    format_metadata,
    format_preamble,
    metadata_to_dict,
    preamble_to_dict,
    uniform_binding_labels,
)


# Real captured section snapshots from probes.metadata (tg_1024b and buf_with_const_u32).
_TG_1024B_PREAMBLE = bytes.fromhex(
    "030007000200000060000e000000"
    + "0600" * 25
)
_TG_1024B_GPU_MD = bytes.fromhex(
    "100000000c000e0008000000000004000c000000140000006c00000000000a000c00000008000400"
    "0a0000000001000004000000080000006167632e6d61696e00000000400040003c0030002c002400"
    "28000000200000001c000000180000001400100000003b003a000000390000000000000000000000"
    "000000000c00080034000400400000004000000038000000440000008c0000009c0000009c000000"
    "9c0000009c0000001000000098000000a00000000800000000040000000101010300000000000000"
    "02000000330000005000000001000000100000000c00140010000f00080004000c00000010000000"
    "01000000000000030800000000000000190000006167632e6d61696e2e636f6e7374616e745f7072"
    "6f6772616d0000001000000000000000000000000000000000000000000000000000000000000000"
    "00000000020000006c00000050000000020000002c0000001000000000000a000c000700"
    "000008000a00000000000003040000000c0010000b0000000c0004000c0000000400000000000006"
    "040000000c0012000a0004000c000b000c0000000100000000000501020000000000060008000700"
    "0600000000000005"
)
_TG_1024B_LD_MD = bytes.fromhex(
    "14000000000000000c000c0008000000000004000c00000014000000740000000c00080000000000"
    "000007000c000000000000015c003400000000002800000000002400200030000000000000000000"
    "0000000000000000000000001f0000000000000000001e0000000000000000000000100000000000"
    "0000000000000000000000002c000f0008000000000004005c0000005c0000005c00000000000002"
    "01000000000000000000000000000101400000002400000028000000080000000c00000000000000"
    "000000000500000070726f6265000000010000000000000007000000636f6d707574650004000400"
    "0400000000000000"
)
_TG_1024B_STATS_MD = bytes.fromhex(
    "140000000000000000000a0018000400100014000a000000e51c040000000000000000000c000000"
    "0c0000000400040004000000010000000c000000080010000c000400080000008e1a010000000000"
    "04000000070000006261636b656e6400"
)
_TG_1024B_REFL = bytes.fromhex(
    "240000004149525200001a001c00040010000000000014000000000000000000000018001a000000"
    "000000000400000000000000280000001c00000004000000010000000400000044ffffff00040000"
    "0400000001000000000000000500000010010000a800000068000000280000000400000070ffffff"
    "0010040004000000deffffff080000003c00000003000000746964002cffffff0710040010000000"
    "00000a000c000000080004000a000000080000001000000004000000746769740000000004000000"
    "75696e7400000000ccffffff0000040004000000c4ffffff00000003010000000100000004000000"
    "040000006800000004000000030000006f75740008000c0004000800080000000000040020000000"
    "1c0020000000000008000c0007000000000000001000140018001c001c0000000000000100000000"
    "010000000400000004000000100000000400000003000000696e300005000000666c6f6174000000"
    "08000e000400080008000000020000001000000000000a000c000400000008000a0000001c000000"
    "0400000004000000010000000200000003000000040000000500000070726f626500000000000000"
    "0000000000000000"
)
_TG_1024B_DESC = bytes.fromhex(
    "1800000041495250000000000c00180008000600070014000c000000000002020000000004000000"
    "000000000c00000008000c0008000400080000002c000000040000000500000070726f6265001a00"
    "0c00000000000000000004000000000000000000000008001a000000240000000400000003000000"
    "0000000000000000000000000000000000000000000000001f000000f8000000ec000000e4000000"
    "dc000000d4000000cc000000c4000000bc000000b4000000ac000000a40000009c00000094000000"
    "8c000000840000007c000000740000006c000000640000005c000000540000004c00000044000000"
    "3c000000340000002c000000240000001c000000140000000c0000000400000088ffffff8cffffff"
    "90ffffff94ffffff98ffffff9cffffffa0ffffffa4ffffffa8ffffffacffffffb0ffffffb4ffffff"
    "b8ffffffbcffffffc0ffffffc4ffffffc8ffffffccffffffd0ffffffd4ffffffd8ffffffdcffffff"
    "e0ffffffe4ffffffe8ffffffecfffffff0fffffff4fffffff8fffffffcffffff0400040004000000"
)

_CONST_U32_PREAMBLE = bytes.fromhex(
    "0c880927600000801c8a08276720440000000000110400402200a717640c0000ac200e000000"
    + "0600" * 13
)


class MetadataTests(unittest.TestCase):
    def test_extract_metadata_from_real_probe_snapshots(self) -> None:
        binary = KernelBinary(
            arch="applegpu_g15s",
            text=_TG_1024B_PREAMBLE + bytes.fromhex("0e000000"),
            main_offset=64,
            symbols={"_agc.main.constant_program": 0, "_agc.main": 64},
            sha256="snap",
            source_path="tg_1024b.archive",
            name="probe",
            kernel_index=0,
            metadata_sections={
                "__GPU_METADATA": _TG_1024B_GPU_MD,
                "__GPU_LD_MD": _TG_1024B_LD_MD,
                "__GPU_STATS_MD": _TG_1024B_STATS_MD,
                "__reflection": _TG_1024B_REFL,
                "__descriptor": _TG_1024B_DESC,
            },
        )
        meta = extract_metadata(binary)
        self.assertEqual(meta.kernel_name, "probe")
        self.assertEqual(meta.stage, "compute")
        self.assertEqual(meta.entry_symbol, "agc.main")
        self.assertEqual(meta.preamble_symbol, "_agc.main.constant_program")
        self.assertEqual(meta.gpr_count, 3)
        self.assertEqual(meta.uniform_reg_count, 8)
        self.assertEqual(meta.threadgroup_memory_bytes, 1024)
        self.assertEqual(meta.spill_bytes, 0)
        self.assertTrue(meta.has_barrier)
        self.assertFalse(meta.uses_dynamic_threadgroup_memory)
        self.assertEqual(len(meta.bindings), 2)
        self.assertEqual(meta.bindings[0].name, "in0")
        self.assertEqual(meta.bindings[0].access, "read")
        self.assertEqual(meta.bindings[0].uniform_reg, "u0:u1")
        self.assertEqual(meta.bindings[1].name, "out")
        self.assertEqual(meta.bindings[1].access, "read_write")
        self.assertEqual(meta.bindings[1].uniform_reg, "u2:u3")
        self.assertEqual(
            [arg.name for arg in meta.reflection_args],
            ["in0", "out", "tgit", "tid"],
        )
        self.assertEqual([(st.name, st.value) for st in meta.stats], [("total", 269541), ("backend", 72334)])

        text = format_metadata(meta)
        self.assertIn("gpr_count: 3", text)
        self.assertIn("threadgroup_memory_bytes: 1024", text)
        self.assertIn("in0 size=4 @ u0:u1", text)
        self.assertIn("out size=4 @ u2:u3", text)
        self.assertEqual(uniform_binding_labels(meta), {0: "in0", 1: "in0", 2: "out", 3: "out"})

        meta_dict = metadata_to_dict(meta)
        self.assertEqual(meta_dict["threadgroup_memory_bytes"], 1024)

        # Unverified fields must not report FlatBuffer uoffset pointers as raw scalar integers
        # or fabricate scalar widths across multi-byte padded inline regions.
        gm_unv = meta.unverified_fields["__GPU_METADATA.f0"]
        for ptr_field in ("f6", "f8", "f10", "f12", "f13", "f26", "f27", "f29"):
            self.assertEqual(gm_unv[ptr_field]["kind"], "indirect_offset")
        self.assertEqual(gm_unv["f15"]["kind"], "u8")
        self.assertEqual(gm_unv["f15"]["value"], 1)
        self.assertEqual(gm_unv["f16"]["kind"], "u8")

        ld_unv = meta.unverified_fields["__GPU_LD_MD.f0"]
        for ptr_field in ("f5", "f38", "f40", "f43"):
            self.assertEqual(ld_unv[ptr_field]["kind"], "indirect_offset")
        self.assertEqual(ld_unv["f29"]["kind"], "inline_bytes")
        self.assertEqual(ld_unv["f29"]["max_bytes"], 14)
        self.assertEqual(ld_unv["f39"]["kind"], "u8")
        self.assertEqual(ld_unv["f39"]["value"], 2)

        # Empty/no-op preamble must report no uniform register writes.
        tg_pre = decode_preamble(binary)
        assert tg_pre is not None
        self.assertEqual(tg_pre.uniforms_written, ())

    def test_decode_preamble_and_padding(self) -> None:
        binary = KernelBinary(
            arch="applegpu_g15s",
            text=_CONST_U32_PREAMBLE + bytes.fromhex("0e000000"),
            main_offset=64,
            symbols={"_agc.main.constant_program": 0, "_agc.main": 64},
            sha256="pre",
            source_path="buf_with_const_u32.archive",
        )
        pre = decode_preamble(binary)
        assert pre is not None
        self.assertEqual(pre.symbol_name, "_agc.main.constant_program")
        self.assertEqual(pre.total_bytes, 64)
        self.assertEqual(pre.active_bytes, 38)
        self.assertEqual(pre.padding_bytes, 26)
        self.assertEqual(pre.decode_result.unknown_bytes, 0)
        # Only uniform-targeting preamble instructions (a717640c0000ac20 writing u6) populate uniforms_written.
        self.assertEqual(pre.uniforms_written, ("u6",))
        # The constant buffer pointer is copied out of s4:s5 into the device_load base r0:r1.
        first = pre.decode_result.instructions[0]
        second = pre.decode_result.instructions[1]
        self.assertEqual((first.mnemonic, first.operands), ("mov", "r0, s4"))
        self.assertEqual((second.mnemonic, second.operands), ("mov", "r1, s5"))

        formatted = format_preamble(pre)
        self.assertIn("active=38 padding=26", formatted)
        self.assertIn("26 bytes nop (0x0600) padding", formatted)

        pre_dict = preamble_to_dict(pre)
        self.assertEqual(pre_dict["active_bytes"], 38)
        self.assertEqual(pre_dict["unknown_bytes"], 0)
        self.assertEqual(pre_dict["uniforms_written"], ["u6"])

        # Multi-uniform preamble writes (4B mov bit 26, 10B bitop bit 38, ext ALU b4&2==0)
        # must be extracted as uN and sorted deterministically by numeric register index.
        multi_pre_bytes = bytes.fromhex(
            "db0a0904"                      # 4B mov writing u13 (bit 26 set)
            "9f016410000800881504"          # iadd writing u8 (b4 & 2 == 0)
            "6b010f00420000006000"          # bitop writing u6 (bit 38 set)
            "9f015400030010a81615"          # scratch GPR iadd r0 (b4 & 2 != 0, ignored)
            "0e000000"
        )
        multi_bin = KernelBinary(
            arch="applegpu_g15s",
            text=multi_pre_bytes + bytes.fromhex("0e000000"),
            main_offset=len(multi_pre_bytes),
            symbols={"_agc.main.constant_program": 0, "_agc.main": len(multi_pre_bytes)},
            sha256="multi-pre",
            source_path="multi_pre.archive",
        )
        multi_pre = decode_preamble(multi_bin)
        assert multi_pre is not None
        self.assertEqual(multi_pre.uniforms_written, ("u6", "u8", "u13"))

    def test_handles_empty_metadata_gracefully(self) -> None:
        binary = KernelBinary(
            arch="applegpu_g15s",
            text=bytes.fromhex("0e000000"),
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="empty",
            source_path="synthetic.archive",
        )
        meta = extract_metadata(binary)
        self.assertEqual(meta.present_sections, ())
        self.assertIsNone(meta.gpr_count)
        self.assertEqual(meta.bindings, ())
        self.assertIsNone(decode_preamble(binary))

    def test_handles_zero_length_metadata_sections(self) -> None:
        binary = KernelBinary(
            arch="applegpu_g15s",
            text=_TG_1024B_PREAMBLE + bytes.fromhex("0e000000"),
            main_offset=64,
            symbols={"_agc.main.constant_program": 0, "_agc.main": 64},
            sha256="empty-stats",
            source_path="offline.metallib",
            name="probe",
            metadata_sections={
                "__GPU_METADATA": _TG_1024B_GPU_MD,
                "__GPU_LD_MD": _TG_1024B_LD_MD,
                "__GPU_STATS_MD": b"",
                "__reflection": b"",
                "__descriptor": b"",
            },
        )
        meta = extract_metadata(binary)
        self.assertEqual(meta.gpr_count, 3)
        self.assertEqual(meta.stats, ())
        self.assertEqual(meta.bindings, ())
        self.assertIn("__GPU_STATS_MD", meta.present_sections)

        bad = KernelBinary(
            arch="applegpu_g15s",
            text=bytes.fromhex("0e000000"),
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="bad-stats",
            source_path="broken.archive",
            metadata_sections={"__GPU_STATS_MD": b"\x01\x02"},
        )
        with self.assertRaises(ValueError):
            extract_metadata(bad)

    def test_uniform_binding_labels_ranges(self) -> None:
        meta = PipelineMetadata(
            kernel_name="k",
            stage="compute",
            entry_symbol="agc.main",
            preamble_symbol="",
            gpr_count=None,
            uniform_reg_count=None,
            threadgroup_memory_bytes=None,
            spill_bytes=None,
            max_total_threads_per_threadgroup=None,
            has_barrier=None,
            uses_dynamic_threadgroup_memory=None,
            bindings=(
                BufferBinding(0, "a", "float", "device", "read", 4, "u0:u1"),
                BufferBinding(2, "count", "uint", "constant", "read", 4, "u6"),
                BufferBinding(3, "params", "Params", "constant", "read", 12, "u8..u10"),
            ),
            reflection_args=(),
            stats=(),
            present_sections=(),
            unverified_fields={},
        )
        self.assertEqual(
            uniform_binding_labels(meta),
            {
                0: "a",
                1: "a",
                6: "count",
                8: "params",
                9: "params[+1]",
                10: "params[+2]",
            },
        )


if __name__ == "__main__":
    unittest.main()
