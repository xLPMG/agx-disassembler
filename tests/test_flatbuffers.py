"""Unit tests for the minimal stdlib FlatBuffers parser."""

import struct
import unittest

from agx_disasm.flatbuffers import FlatBuffer


def _build_forward_flatbuffer() -> bytes:
    """Build a valid FlatBuffers buffer where all uoffsets point strictly forward."""
    # Pre-calculate exact layout with forward uoffsets:
    # 0x00: root_off = 0x18 (u32), ident = b"TEST"
    # 0x08: root vtable (4 + 2*6 = 16B): f0=+4(u8), f1=+8(u32), f2=+12(str), f3=+16(tbl), f4=+20(vec_tbl), f5=+24(vec_u32)
    # 0x18: root table (28B -> 0x18..0x34):
    #   +0x00: vtable_rel = 0x18 - 0x08 = 0x10 (16)
    #   +0x04: u8 = 0x7f, +0x05: i8 = -5 (0xfb), +0x06: bool=1
    #   +0x08: u32 = 123456
    #   +0x0c: str_rel -> 0x34 (0x34 - 0x24 = 0x10)
    #   +0x10: tbl_rel -> 0x50 (0x50 - 0x28 = 0x28)
    #   +0x14: vec_tbl_rel -> 0x64 (0x64 - 0x2c = 0x38)
    #   +0x18: vec_u32_rel -> 0x90 (0x90 - 0x30 = 0x60)
    # 0x34: str "hello" (4 + 5 + 1 = 10B -> padded to 12B -> 0x40)
    # 0x40: child vtable (4 + 2*2 = 8B -> 0x48) + 8B pad -> 0x50
    # 0x50: child table (12B -> 0x5c) + 8B -> 0x64
    #   +0x00: vtable_rel = 0x50 - 0x40 = 0x10
    #   +0x04: u16 = 0x1234
    #   +0x08: vec_u8_rel -> 0x9c (0x9c - 0x58 = 0x44)
    # 0x64: vec_tbl len=2 (4 + 8 = 12B -> 0x70)
    #   +0x04: elem0 rel -> 0x78 (0x78 - 0x68 = 0x10)
    #   +0x08: elem1 rel -> 0x84 (0x84 - 0x6c = 0x18)
    # 0x70: elem vtable (8B -> 0x78): f0=+4(u32)
    # 0x78: elem0 table (8B -> 0x80): vtable_rel = 0x78 - 0x70 = 8, u32 = 111
    # 0x80: 4B pad -> 0x84
    # 0x84: elem1 table (8B -> 0x8c): vtable_rel = 0x84 - 0x70 = 20, u32 = 222
    # 0x8c: 4B pad -> 0x90
    # 0x90: vec_u32 len=2 (12B -> 0x9c): [10, 20]
    # 0x9c: vec_u8 len=3 (4 + 3 + 1 = 8B -> 0xa4): b"\xaa\xbb\xcc"
    buf = bytearray(0xA4)
    struct.pack_into("<I", buf, 0x00, 0x18)
    buf[0x04:0x08] = b"TEST"

    # Root vtable @ 0x08: vsize=16, tsize=28, fields=[4, 8, 12, 16, 20, 24]
    struct.pack_into("<HHHHHHHH", buf, 0x08, 16, 28, 4, 8, 12, 16, 20, 24)
    # Root table @ 0x18
    struct.pack_into("<i", buf, 0x18, 0x10)
    buf[0x1C] = 0x7F
    struct.pack_into("<b", buf, 0x1D, -5)
    buf[0x1E] = 1
    struct.pack_into("<I", buf, 0x20, 123456)
    struct.pack_into("<I", buf, 0x24, 0x34 - 0x24)
    struct.pack_into("<I", buf, 0x28, 0x50 - 0x28)
    struct.pack_into("<I", buf, 0x2C, 0x64 - 0x2C)
    struct.pack_into("<I", buf, 0x30, 0x90 - 0x30)

    # String "hello" @ 0x34
    struct.pack_into("<I", buf, 0x34, 5)
    buf[0x38:0x3D] = b"hello"

    # Child vtable @ 0x40: f0=+4, f1=+8
    struct.pack_into("<HHHH", buf, 0x40, 8, 12, 4, 8)
    # Child table @ 0x50
    struct.pack_into("<iHI", buf, 0x50, 0x10, 0x1234, 0)
    struct.pack_into("<I", buf, 0x58, 0x9C - 0x58)

    # vec_tbl @ 0x64
    struct.pack_into("<III", buf, 0x64, 2, 0x78 - 0x68, 0x84 - 0x6C)
    # elem vtable @ 0x70
    struct.pack_into("<HHH", buf, 0x70, 6, 8, 4)
    # elem0 @ 0x78
    struct.pack_into("<iI", buf, 0x78, 0x78 - 0x70, 111)
    # elem1 @ 0x84
    struct.pack_into("<iI", buf, 0x84, 0x84 - 0x70, 222)

    # vec_u32 @ 0x90
    struct.pack_into("<III", buf, 0x90, 2, 10, 20)
    # vec_u8 @ 0x9c
    struct.pack_into("<I", buf, 0x9C, 3)
    buf[0xA0:0xA3] = b"\xaa\xbb\xcc"

    return bytes(buf)


class FlatBuffersTests(unittest.TestCase):
    def test_reads_scalars_strings_tables_and_vectors(self) -> None:
        raw = _build_forward_flatbuffer()
        fb = FlatBuffer(raw)
        self.assertEqual(fb.file_identifier(), "TEST")

        root = fb.root_table()
        self.assertEqual(root.present_fields(), (0, 1, 2, 3, 4, 5))
        self.assertTrue(root.has_field(2))
        self.assertFalse(root.has_field(9))
        self.assertEqual(root.read_u8(0), 0x7F)
        self.assertEqual(root.read_u32(1), 123456)
        self.assertEqual(root.read_u32(9, default=99), 99)
        self.assertEqual(root.read_string(2), "hello")
        self.assertIsNone(root.read_string(9))

        child = root.read_table(3)
        assert child is not None
        self.assertEqual(child.read_u16(0), 0x1234)
        self.assertEqual(child.read_vector_u8(1), b"\xaa\xbb\xcc")

        vec_tables = root.read_vector_tables(4)
        self.assertEqual(len(vec_tables), 2)
        self.assertEqual(vec_tables[0].read_u32(0), 111)
        self.assertEqual(vec_tables[1].read_u32(0), 222)
        self.assertEqual(root.read_vector_u32(5), (10, 20))

    def test_rejects_corrupt_and_truncated_buffers(self) -> None:
        with self.assertRaises(ValueError):
            FlatBuffer(b"\x00\x01")

        bad_root = bytearray(_build_forward_flatbuffer())
        struct.pack_into("<I", bad_root, 0, 0xFFFF)
        with self.assertRaises(ValueError):
            FlatBuffer(bytes(bad_root)).root_table()

        bad_str = bytearray(_build_forward_flatbuffer())
        struct.pack_into("<I", bad_str, 0x34, 9999)
        root = FlatBuffer(bytes(bad_str)).root_table()
        with self.assertRaises(ValueError):
            root.read_string(2)

        bad_vtable = bytearray(_build_forward_flatbuffer())
        struct.pack_into("<H", bad_vtable, 0x08 + 4, 999)
        root_bad_vt = FlatBuffer(bytes(bad_vtable)).root_table()
        with self.assertRaises(ValueError):
            root_bad_vt.read_u8(0)


if __name__ == "__main__":
    unittest.main()
