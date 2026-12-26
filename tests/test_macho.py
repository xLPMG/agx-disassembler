"""Unit tests for Mach-O, multi-kernel archive, and .metallib extraction."""

from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

from agx_disasm.flatbuffers import FlatBuffer
from agx_disasm.macho import (
    CPU_TYPE_AIR64,
    CPU_TYPE_APPLEGPU,
    LC_SEGMENT_64,
    LC_SYMTAB,
    MACHO_MAGIC_64,
    METAL_FAT_MAGIC,
    extract_kernel,
    extract_kernels,
    list_kernels,
    parse_macho_sections,
    parse_macho_symbols,
    parse_metallib_info,
)


def _build_synthetic_macho(
    sections: dict[str, bytes],
    symbols: list[tuple[str, int, int]],
    cputype: int = 0,
    cpusubtype: int = 0,
) -> bytes:
    """Construct a minimal little-endian 64-bit Mach-O blob in memory."""
    strtab = bytearray(b"\x00")
    nlist_entries = bytearray()
    for name, sect, value in symbols:
        strx = len(strtab)
        strtab.extend(name.encode("ascii") + b"\x00")
        nlist_entries.extend(struct.pack("<IBBHQ", strx, 0x0F, sect, 0, value))

    seg_cmd_size = 72 + 80 * len(sections)
    sym_cmd_size = 24
    ncmds = 2
    sizeofcmds = seg_cmd_size + sym_cmd_size
    payload_offset = 32 + sizeofcmds

    section_headers = bytearray()
    payload = bytearray()
    cursor = payload_offset
    for name, data in sections.items():
        sect_name = name.encode("ascii")[:16].ljust(16, b"\x00")
        seg_name = b"__TEXT".ljust(16, b"\x00")
        header = bytearray(80)
        header[0:16] = sect_name
        header[16:32] = seg_name
        struct.pack_into("<QI", header, 40, len(data), cursor)
        section_headers.extend(header)
        payload.extend(data)
        cursor += len(data)

    symoff = cursor
    payload.extend(nlist_entries)
    cursor += len(nlist_entries)
    stroff = cursor
    payload.extend(strtab)

    macho_header = struct.pack(
        "<IIIIIIII", MACHO_MAGIC_64, cputype, cpusubtype, 1, ncmds, sizeofcmds, 0, 0
    )
    seg_cmd = bytearray(72)
    struct.pack_into("<II", seg_cmd, 0, LC_SEGMENT_64, seg_cmd_size)
    seg_cmd[8:24] = b"__TEXT".ljust(16, b"\x00")
    struct.pack_into("<II", seg_cmd, 64, len(sections), 0)

    sym_cmd = struct.pack("<IIIIII", LC_SYMTAB, sym_cmd_size, symoff, len(symbols), stroff, len(strtab))
    return bytes(macho_header + seg_cmd + section_headers + sym_cmd + payload)


def _build_synthetic_ld_md(kernel_name: str) -> bytes:
    """Build a minimal FlatBuffer matching __GPU_LD_MD root.f0.f7 = kernel_name."""
    # 0x00: root_off = 0x10 (16)
    # 0x04: root_vtable (vsize=6, tsize=8, f0=+4) -> 0x0a (+2 pad -> 0x0c)
    # 0x10: root_table (8B): vtable_rel = 0x10 - 0x04 = 12, f0 rel -> 0x18 (0x18 - 0x14 = 4)
    # 0x18: inner_vtable (vsize=4+2*8=20, tsize=8, f7=+4) -> 0x2c
    # 0x2c: inner_table (8B): vtable_rel = 0x2c - 0x18 = 20, f7 rel -> 0x34 (0x34 - 0x30 = 4)
    # 0x34: string
    name_bytes = kernel_name.encode("utf-8")
    buf = bytearray(0x38 + len(name_bytes) + 1)
    struct.pack_into("<I", buf, 0x00, 0x10)
    struct.pack_into("<HHH", buf, 0x04, 6, 8, 4)
    struct.pack_into("<iI", buf, 0x10, 12, 0x2C - 0x14)
    vtable_fields = [0, 0, 0, 0, 0, 0, 0, 4]
    struct.pack_into("<HH", buf, 0x18, 4 + 2 * len(vtable_fields), 8)
    for idx, foff in enumerate(vtable_fields):
        struct.pack_into("<H", buf, 0x18 + 4 + 2 * idx, foff)
    struct.pack_into("<iI", buf, 0x2C, 20, 4)
    struct.pack_into("<I", buf, 0x34, len(name_bytes))
    buf[0x38 : 0x38 + len(name_bytes)] = name_bytes
    return bytes(buf)


def _build_synthetic_airp(kernel_name: str) -> bytes:
    """Build a minimal FlatBuffer matching __descriptor ('AIRP') root.f3.f0 = kernel_name."""
    name_bytes = kernel_name.encode("utf-8")
    # 0x00: root_off = 0x14, ident = b"AIRP"
    # 0x08: root_vtable (vsize=12, tsize=8, f3=+4) -> 0x14
    # 0x14: root_table (8B): vtable_rel = 0x14 - 0x08 = 12, f3 rel -> 0x1c (0x1c - 0x18 = 4)
    # 0x1c: inner_vtable (vsize=6, tsize=8, f0=+4) -> 0x22 (+2 pad -> 0x24)
    # 0x24: inner_table (8B): vtable_rel = 0x24 - 0x1c = 8, f0 rel -> 0x2c (0x2c - 0x28 = 4)
    # 0x2c: string
    buf = bytearray(0x30 + len(name_bytes) + 1)
    struct.pack_into("<I", buf, 0x00, 0x14)
    buf[0x04:0x08] = b"AIRP"
    struct.pack_into("<HHHHHH", buf, 0x08, 12, 8, 0, 0, 0, 4)
    struct.pack_into("<iI", buf, 0x14, 12, 0x24 - 0x18)
    struct.pack_into("<HHH", buf, 0x1C, 6, 8, 4)
    struct.pack_into("<iI", buf, 0x24, 8, 4)
    struct.pack_into("<I", buf, 0x2C, len(name_bytes))
    buf[0x30 : 0x30 + len(name_bytes)] = name_bytes
    return bytes(buf)


def _build_synthetic_mtlb(fn_names: list[str], exclude_final_endt: bool = False) -> bytes:
    """Build a minimal MTLB payload with function records."""
    records = bytearray()
    for idx, name in enumerate(fn_names):
        name_b = name.encode("utf-8") + b"\x00"
        body = bytearray()
        body.extend(b"NAME")
        body.extend(struct.pack("<H", len(name_b)))
        body.extend(name_b)
        body.extend(b"TYPE")
        body.extend(struct.pack("<H", 1))
        body.append(2)  # compute
        body.extend(b"ENDT")
        rec_size = 4 + len(body)
        records.extend(struct.pack("<I", rec_size))
        records.extend(body)

    fn_list_off = 88
    fn_list_payload = struct.pack("<I", len(fn_names)) + bytes(records)
    if exclude_final_endt and fn_names:
        fn_list_size = len(fn_list_payload) - 4
    else:
        fn_list_size = len(fn_list_payload)
    total_size = 88 + len(fn_list_payload)

    header = bytearray(88)
    header[0:4] = b"MTLB"
    struct.pack_into(
        "<QQQQQQQQQ",
        header,
        16,
        total_size,
        fn_list_off,
        fn_list_size,
        total_size,
        0,
        total_size,
        0,
        total_size,
        0,
    )
    return bytes(header) + fn_list_payload


def _build_fat_container(slices: list[tuple[int, int, bytes]]) -> bytes:
    header_size = 8 + 20 * len(slices)
    body = bytearray()
    headers = bytearray(struct.pack(">II", METAL_FAT_MAGIC, len(slices)))
    cursor = header_size
    for cputype, cpusubtype, payload in slices:
        headers.extend(struct.pack(">IIIII", cputype, cpusubtype, cursor, len(payload), 4))
        body.extend(payload)
        cursor += len(payload)
    return bytes(headers + body)


class MachoTests(unittest.TestCase):
    def test_parse_sections_and_symbols(self) -> None:
        blob = _build_synthetic_macho(
            sections={"__text": b"\x11\x22\x33\x44\x0e\x00\x00\x00", "__const": b"\xaa\xbb"},
            symbols=[("_const_prog", 1, 0), ("_agc.main", 1, 4), ("_other_sec", 2, 8)],
        )
        parsed_sections = parse_macho_sections(blob)
        self.assertEqual(parsed_sections["__const"], b"\xaa\xbb")
        self.assertEqual(parsed_sections["__text"], b"\x11\x22\x33\x44\x0e\x00\x00\x00")

        parsed_symbols = parse_macho_symbols(blob)
        self.assertEqual(parsed_symbols, {"_const_prog": 0, "_agc.main": 4})

    def test_parse_symbols_resolves_text_section_index_virtual_addr_and_filters_stab(self) -> None:
        # Put __const as section 1 and (__TEXT, __text) as section 2 with virtual addr 0x1000,
        # plus N_STAB debug and N_UNDF entries that must be ignored.
        strtab = bytearray(b"\x00")
        nlist = bytearray()
        entries = [
            ("_const_sym", 0x0F, 1, 0x0000),      # section 1 (__const) -> skipped
            ("_debug_stab", 0x24, 2, 0x1000),     # N_STAB -> skipped
            ("_undef_sym", 0x01, 0, 0x0000),      # N_UNDF -> skipped
            ("_agc.main", 0x0F, 2, 0x1008),       # N_SECT in __text -> offset 0x8
        ]
        for name, n_type, sect, val in entries:
            strx = len(strtab)
            strtab.extend(name.encode("ascii") + b"\x00")
            nlist.extend(struct.pack("<IBBHQ", strx, n_type, sect, 0, val))

        seg_cmd_size = 72 + 80 * 2
        sym_cmd_size = 24
        payload_off = 32 + seg_cmd_size + sym_cmd_size
        sec1_data = b"\xaa\xbb\xcc\xdd"
        sec2_data = b"\x06\x00" * 4 + b"\x0e\x00\x00\x00"

        sh1 = bytearray(80)
        sh1[0:16] = b"__const".ljust(16, b"\x00")
        sh1[16:32] = b"__DATA".ljust(16, b"\x00")
        struct.pack_into("<QQI", sh1, 32, 0x0, len(sec1_data), payload_off)

        sh2 = bytearray(80)
        sh2[0:16] = b"__text".ljust(16, b"\x00")
        sh2[16:32] = b"__TEXT".ljust(16, b"\x00")
        struct.pack_into("<QQI", sh2, 32, 0x1000, len(sec2_data), payload_off + len(sec1_data))

        symoff = payload_off + len(sec1_data) + len(sec2_data)
        stroff = symoff + len(nlist)
        header = struct.pack("<IIIIIIII", MACHO_MAGIC_64, 0, 0, 1, 2, seg_cmd_size + sym_cmd_size, 0, 0)
        seg_cmd = bytearray(72)
        struct.pack_into("<II", seg_cmd, 0, LC_SEGMENT_64, seg_cmd_size)
        seg_cmd[8:24] = b"__TEXT".ljust(16, b"\x00")
        struct.pack_into("<II", seg_cmd, 64, 2, 0)
        sym_cmd = struct.pack("<IIIIII", LC_SYMTAB, sym_cmd_size, symoff, len(entries), stroff, len(strtab))
        blob = bytes(header + seg_cmd + sh1 + sh2 + sym_cmd + sec1_data + sec2_data + nlist + strtab)

        self.assertEqual(parse_macho_symbols(blob), {"_agc.main": 8})

    def test_rejects_bad_magic(self) -> None:
        with self.assertRaises(ValueError):
            parse_macho_sections(b"\x00" * 32)

    def test_rejects_truncated_section_extent(self) -> None:
        blob = bytearray(_build_synthetic_macho(sections={"__text": b"\x01\x02\x03\x04"}, symbols=[]))
        struct.pack_into("<Q", blob, 32 + 72 + 40, 9999)
        with self.assertRaises(ValueError):
            parse_macho_sections(bytes(blob))

    def test_parse_metallib_info_and_air_only_rejection(self) -> None:
        mtlb = _build_synthetic_mtlb(["kernel_a", "kernel_b"], exclude_final_endt=True)
        info = parse_metallib_info(mtlb)
        self.assertEqual(info.function_names, ("kernel_a", "kernel_b"))
        self.assertEqual(info.function_types, {"kernel_a": 2, "kernel_b": 2})

        with tempfile.TemporaryDirectory() as tmp:
            p_raw = Path(tmp) / "air.metallib"
            p_raw.write_bytes(mtlb)
            with self.assertRaises(ValueError) as ctx:
                extract_kernels(p_raw)
            self.assertIn("AIR-only", str(ctx.exception))
            self.assertIn("kernel_a", str(ctx.exception))
            self.assertIn("kernel_b", str(ctx.exception))

            fat_air = _build_fat_container([(CPU_TYPE_AIR64, 0xD, mtlb)])
            p_fat = Path(tmp) / "fat_air.metallib"
            p_fat.write_bytes(fat_air)
            with self.assertRaises(ValueError) as ctx2:
                extract_kernel(p_fat)
            self.assertIn("AIR-only", str(ctx2.exception))
            self.assertIn("kernel_a", str(ctx2.exception))

    def test_rejects_corrupt_metallib_and_fat_headers(self) -> None:
        with self.assertRaises(ValueError):
            parse_metallib_info(b"MTLB" + b"\x00" * 10)

        bad_mtlb = bytearray(_build_synthetic_mtlb(["k0"]))
        struct.pack_into("<Q", bad_mtlb, 16, 999999)
        with self.assertRaises(ValueError):
            parse_metallib_info(bytes(bad_mtlb))

        with tempfile.TemporaryDirectory() as tmp:
            bad_fat = Path(tmp) / "bad_fat.archive"
            bad_fat.write_bytes(struct.pack(">II", METAL_FAT_MAGIC, 5) + b"\x00" * 16)
            with self.assertRaises(ValueError):
                extract_kernels(bad_fat)

    def test_multi_kernel_container_list_and_selection(self) -> None:
        inner0 = _build_synthetic_macho(
            sections={
                "__text": bytes.fromhex("0e00000006000600" + "0e000000"),
                "__GPU_LD_MD": _build_synthetic_ld_md("alpha"),
            },
            symbols=[("_agc.main.constant_program", 1, 0), ("_agc.main", 1, 8)],
        )
        inner1 = _build_synthetic_macho(
            sections={
                "__text": bytes.fromhex("0c2a0e000000"),
                "__GPU_LD_MD": _build_synthetic_ld_md("beta"),
            },
            symbols=[("_agc.main", 1, 0)],
        )
        desc_concat = _build_synthetic_airp("beta").ljust(64, b"\x00") + _build_synthetic_airp("alpha")
        outer = _build_synthetic_macho(
            sections={
                "__compute": inner0 + inner1,
                "__descriptor": desc_concat,
            },
            symbols=[],
            cputype=CPU_TYPE_APPLEGPU,
            cpusubtype=0x1A3,
        )
        mtlb = _build_synthetic_mtlb(["alpha", "beta"])
        archive = _build_fat_container(
            [
                (CPU_TYPE_AIR64, 0xD, mtlb),
                (CPU_TYPE_APPLEGPU, 0x1A3, outer),
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "multi.archive"
            p.write_bytes(archive)

            entries = list_kernels(p)
            self.assertEqual([e.name for e in entries], ["alpha", "beta"])
            self.assertEqual([e.index for e in entries], [0, 1])

            kernels = extract_kernels(p)
            self.assertEqual(len(kernels), 2)
            self.assertEqual(kernels[0].name, "alpha")
            self.assertEqual(kernels[0].arch, "applegpu_g15s")
            self.assertIn("__GPU_LD_MD", kernels[0].metadata_sections)
            self.assertIn("__descriptor", kernels[0].metadata_sections)
            self.assertIn("__descriptor", kernels[1].metadata_sections)
            # Reversed AIRP descriptors in __descriptor must pair by kernel name, not position.
            desc0_name = FlatBuffer(kernels[0].metadata_sections["__descriptor"]).root_table().read_table(3).read_string(0)
            desc1_name = FlatBuffer(kernels[1].metadata_sections["__descriptor"]).root_table().read_table(3).read_string(0)
            self.assertEqual(desc0_name, "alpha")
            self.assertEqual(desc1_name, "beta")
            self.assertEqual(kernels[1].name, "beta")

            with self.assertRaises(ValueError):
                extract_kernel(p)

            by_name = extract_kernel(p, kernel="beta")
            self.assertEqual(by_name.kernel_index, 1)
            by_idx_str = extract_kernel(p, kernel="0")
            self.assertEqual(by_idx_str.name, "alpha")
            by_idx_int = extract_kernel(p, kernel=1)
            self.assertEqual(by_idx_int.name, "beta")

            with self.assertRaises(ValueError):
                extract_kernel(p, kernel="nonexistent")
            with self.assertRaises(ValueError):
                extract_kernel(p, kernel=9)

    def test_g16g_fat_slice_resolves_without_lipo(self) -> None:
        # CPU subtype 0x193 observed in the fat header of archives compiled on a base M4.
        inner = _build_synthetic_macho(
            sections={
                "__text": bytes.fromhex("0c2a0e000000"),
                "__GPU_LD_MD": _build_synthetic_ld_md("solo"),
            },
            symbols=[("_agc.main", 1, 0)],
        )
        outer = _build_synthetic_macho(
            sections={"__compute": inner},
            symbols=[],
            cputype=CPU_TYPE_APPLEGPU,
            cpusubtype=0x193,
        )
        archive = _build_fat_container([(CPU_TYPE_APPLEGPU, 0x193, outer)])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m4_base.archive"
            p.write_bytes(archive)
            with mock.patch(
                "agx_disasm.macho.find_metal_lipo",
                side_effect=AssertionError("g16g slice must not need metal-lipo"),
            ):
                kernel = extract_kernel(p)
            self.assertEqual(kernel.arch, "applegpu_g16g")
            self.assertEqual(kernel.name, "solo")

    def test_g16s_fat_slice_resolves_without_lipo(self) -> None:
        # CPU subtype 0x1D3 observed in the fat header of archives compiled on an M4 Max.
        inner = _build_synthetic_macho(
            sections={
                "__text": bytes.fromhex("0c2a0e000000"),
                "__GPU_LD_MD": _build_synthetic_ld_md("solo"),
            },
            symbols=[("_agc.main", 1, 0)],
        )
        outer = _build_synthetic_macho(
            sections={"__compute": inner},
            symbols=[],
            cputype=CPU_TYPE_APPLEGPU,
            cpusubtype=0x1D3,
        )
        archive = _build_fat_container([(CPU_TYPE_APPLEGPU, 0x1D3, outer)])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m4.archive"
            p.write_bytes(archive)
            with mock.patch(
                "agx_disasm.macho.find_metal_lipo",
                side_effect=AssertionError("g16s slice must not need metal-lipo"),
            ):
                kernel = extract_kernel(p)
            self.assertEqual(kernel.arch, "applegpu_g16s")
            self.assertEqual(kernel.name, "solo")

    def test_g15g_and_g15d_slices_resolve_without_lipo(self) -> None:
        # CPU subtypes 0x113 (applegpu_g15g / M3) and 0xB3 (applegpu_g15d / M3 Ultra)
        # observed from offline metal-tt native Mach-O outputs.
        inner = _build_synthetic_macho(
            sections={
                "__text": bytes.fromhex("0c2a0e000000"),
                "__GPU_LD_MD": _build_synthetic_ld_md("solo"),
            },
            symbols=[("_agc.main", 1, 0)],
        )
        for subtype, expected_arch in ((0x113, "applegpu_g15g"), (0xB3, "applegpu_g15d")):
            outer = _build_synthetic_macho(
                sections={"__compute": inner},
                symbols=[],
                cputype=CPU_TYPE_APPLEGPU,
                cpusubtype=subtype,
            )
            archive = _build_fat_container([(CPU_TYPE_APPLEGPU, subtype, outer)])
            with tempfile.TemporaryDirectory() as tmp:
                fat_path = Path(tmp) / f"{expected_arch}.archive"
                fat_path.write_bytes(archive)
                thin_path = Path(tmp) / f"{expected_arch}.thin.archive"
                thin_path.write_bytes(outer)
                with mock.patch(
                    "agx_disasm.macho.find_metal_lipo",
                    side_effect=AssertionError(f"{expected_arch} slice must not need metal-lipo"),
                ):
                    fat_kernel = extract_kernel(fat_path)
                    thin_kernel = extract_kernel(thin_path)
                self.assertEqual(fat_kernel.arch, expected_arch)
                self.assertEqual(thin_kernel.arch, expected_arch)
                self.assertEqual(fat_kernel.name, "solo")

    def test_offline_fat_binary_extracts_requested_known_arch_despite_unknown_slice(self) -> None:
        inner = _build_synthetic_macho(
            sections={
                "__text": bytes.fromhex("0c2a0e000000"),
                "__GPU_LD_MD": _build_synthetic_ld_md("solo"),
            },
            symbols=[("_agc.main", 1, 0)],
        )
        outer = _build_synthetic_macho(
            sections={"__compute": inner},
            symbols=[],
            cputype=CPU_TYPE_APPLEGPU,
            cpusubtype=0x1A3,
        )
        # Coexists with an unrecognized applegpu_* subtype (e.g., future M5/G17 slice).
        archive = _build_fat_container(
            [
                (CPU_TYPE_APPLEGPU, 0x00000999, b"\x00" * 64),
                (CPU_TYPE_APPLEGPU, 0x1A3, outer),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mixed.archive"
            p.write_bytes(archive)
            with mock.patch(
                "agx_disasm.macho.find_metal_lipo",
                side_effect=AssertionError("known requested arch must not invoke metal-lipo"),
            ):
                kernels = extract_kernels(p, arch="applegpu_g15s")
            self.assertEqual(len(kernels), 1)
            self.assertEqual(kernels[0].arch, "applegpu_g15s")
            self.assertEqual(kernels[0].name, "solo")

    def test_single_inner_metadata_section_and_embedded_ident_in_kernel_name(self) -> None:
        # Build an inner Mach-O whose ONLY metadata section has (segname="__GPU_METADATA",
        # sectname="__compute"), plus trailing relocations extending past section data.
        text_data = bytes.fromhex("0e000000")
        md_data = _build_synthetic_ld_md("my_AIRP_kernel")
        strtab = b"\x00_agc.main\x00"
        nlist = struct.pack("<IBBHQ", 1, 0x0F, 1, 0, 0)
        seg_cmd_size = 72 + 80 * 2
        sym_cmd_size = 24
        payload_off = 32 + seg_cmd_size + sym_cmd_size
        sh_text = bytearray(80)
        sh_text[0:16] = b"__text".ljust(16, b"\x00")
        sh_text[16:32] = b"__TEXT".ljust(16, b"\x00")
        reloc_off = payload_off + len(text_data) + len(md_data) + len(nlist) + len(strtab)
        struct.pack_into("<QI", sh_text, 40, len(text_data), payload_off)
        struct.pack_into("<II", sh_text, 56, reloc_off, 1)  # 1 relocation entry (8 bytes)

        sh_md = bytearray(80)
        sh_md[0:16] = b"__compute".ljust(16, b"\x00")
        sh_md[16:32] = b"__GPU_LD_MD".ljust(16, b"\x00")
        struct.pack_into("<QI", sh_md, 40, len(md_data), payload_off + len(text_data))

        symoff = payload_off + len(text_data) + len(md_data)
        stroff = symoff + len(nlist)
        reloc_bytes = b"\x11\x22\x33\x44\x55\x66\x77\x88"
        header = struct.pack("<IIIIIIII", MACHO_MAGIC_64, 0, 0, 1, 2, seg_cmd_size + sym_cmd_size, 0, 0)
        seg_cmd = bytearray(72)
        struct.pack_into("<II", seg_cmd, 0, LC_SEGMENT_64, seg_cmd_size)
        seg_cmd[8:24] = b"__TEXT".ljust(16, b"\x00")
        struct.pack_into("<QQ", seg_cmd, 40, payload_off, len(text_data) + len(md_data))
        struct.pack_into("<II", seg_cmd, 64, 2, 0)
        sym_cmd = struct.pack("<IIIIII", LC_SYMTAB, sym_cmd_size, symoff, 1, stroff, len(strtab))
        inner0 = bytes(header + seg_cmd + sh_text + sh_md + sym_cmd + text_data + md_data + nlist + strtab + reloc_bytes)

        inner1 = _build_synthetic_macho(
            sections={
                "__text": bytes.fromhex("0e000000"),
                "__GPU_LD_MD": _build_synthetic_ld_md("second"),
            },
            symbols=[("_agc.main", 1, 0)],
        )
        # Put a kernel name with 4-byte-aligned embedded "AIRP" inside __descriptor.
        desc_concat = _build_synthetic_airp("aaaaAIRPbbbb").ljust(80, b"\x00") + _build_synthetic_airp("second")
        outer = _build_synthetic_macho(
            sections={
                "__compute": inner0 + inner1,
                "__descriptor": desc_concat,
            },
            symbols=[],
            cputype=CPU_TYPE_APPLEGPU,
            cpusubtype=0x1A3,
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "edge.archive"
            p.write_bytes(outer)
            kernels = extract_kernels(p)
            self.assertEqual(len(kernels), 2)
            # Single (__GPU_LD_MD, __compute) section must NOT be dropped.
            self.assertIn("__GPU_LD_MD", kernels[0].metadata_sections)
            self.assertEqual(kernels[0].name, "my_AIRP_kernel")
            # Embedded "AIRP" inside "aaaaAIRPbbbb" must not falsely split __descriptor.
            self.assertIn("__descriptor", kernels[0].metadata_sections)
            self.assertIn("__descriptor", kernels[1].metadata_sections)
            d0 = FlatBuffer(kernels[0].metadata_sections["__descriptor"]).root_table().read_table(3).read_string(0)
            d1 = FlatBuffer(kernels[1].metadata_sections["__descriptor"]).root_table().read_table(3).read_string(0)
            self.assertEqual((d0, d1), ("aaaaAIRPbbbb", "second"))


if __name__ == "__main__":
    unittest.main()
