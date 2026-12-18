"""Minimal pure-Python stdlib read-only FlatBuffers parser."""

from dataclasses import dataclass
import struct
from typing import List, Optional, Tuple


def _read_table_at(buf: bytes, offset: int) -> "Table":
    if offset < 0 or offset + 4 > len(buf):
        raise ValueError(
            f"FlatBuffer table offset out of bounds (offset={offset}, buf_len={len(buf)})"
        )
    vtable_rel = struct.unpack_from("<i", buf, offset)[0]
    vtable_offset = offset - vtable_rel
    if vtable_offset < 0 or vtable_offset + 4 > len(buf):
        raise ValueError(
            f"FlatBuffer vtable offset out of bounds (table_offset={offset}, "
            f"vtable_rel={vtable_rel}, vtable_offset={vtable_offset}, buf_len={len(buf)})"
        )
    vtable_size, table_size = struct.unpack_from("<HH", buf, vtable_offset)
    if vtable_size < 4 or (vtable_size % 2) != 0:
        raise ValueError(
            f"Invalid FlatBuffer vtable_size={vtable_size} at vtable_offset={vtable_offset}"
        )
    if vtable_offset + vtable_size > len(buf):
        raise ValueError(
            f"Truncated FlatBuffer vtable (vtable_offset={vtable_offset}, "
            f"vtable_size={vtable_size}, buf_len={len(buf)})"
        )
    if table_size < 4 or offset + table_size > len(buf):
        raise ValueError(
            f"Invalid FlatBuffer table extent (table_offset={offset}, "
            f"table_size={table_size}, buf_len={len(buf)})"
        )
    num_fields = (vtable_size - 4) // 2
    return Table(
        buf=buf,
        offset=offset,
        vtable_offset=vtable_offset,
        vtable_size=vtable_size,
        table_size=table_size,
        num_fields=num_fields,
    )


def _read_string_at(buf: bytes, str_offset: int) -> str:
    if str_offset < 0 or str_offset + 4 > len(buf):
        raise ValueError(
            f"FlatBuffer string offset out of bounds (str_offset={str_offset}, buf_len={len(buf)})"
        )
    byte_len = struct.unpack_from("<I", buf, str_offset)[0]
    end = str_offset + 4 + byte_len
    if end > len(buf):
        raise ValueError(
            f"Truncated FlatBuffer string (str_offset={str_offset}, byte_len={byte_len}, "
            f"buf_len={len(buf)})"
        )
    return buf[str_offset + 4 : end].decode("utf-8", errors="replace")


@dataclass(frozen=True)
class Table:
    """Read-only view of a single FlatBuffers table.

    Attributes:
        buf: Underlying FlatBuffers byte buffer.
        offset: Absolute byte offset of the table start in ``buf``.
        vtable_offset: Absolute byte offset of this table's vtable.
        vtable_size: Size of the vtable in bytes.
        table_size: Declared inline byte size of the table.
        num_fields: Number of field slots in the vtable.
    """

    buf: bytes
    offset: int
    vtable_offset: int
    vtable_size: int
    table_size: int
    num_fields: int

    def field_offset(self, field_index: int) -> Optional[int]:
        """Return the absolute byte offset of ``field_index``, or None if absent.

        Args:
            field_index: Zero-based vtable field slot index.

        Returns:
            Absolute byte offset into ``self.buf`` if present, else None.

        Raises:
            ValueError: If ``field_index < 0`` or the vtable entry exceeds table/buffer bounds.
        """
        if field_index < 0:
            raise ValueError(f"FlatBuffer field_index must be >= 0, got {field_index}")
        if field_index >= self.num_fields:
            return None
        rel = struct.unpack_from("<H", self.buf, self.vtable_offset + 4 + 2 * field_index)[0]
        if rel == 0:
            return None
        if rel < 4 or rel >= self.table_size:
            raise ValueError(
                f"FlatBuffer vtable field offset out of table bounds (field_index={field_index}, "
                f"rel={rel}, table_size={self.table_size})"
            )
        abs_off = self.offset + rel
        if abs_off > len(self.buf):
            raise ValueError(
                f"FlatBuffer field offset exceeds buffer (abs_off={abs_off}, buf_len={len(self.buf)})"
            )
        return abs_off

    def has_field(self, field_index: int) -> bool:
        """Return True if ``field_index`` is present in this table."""
        return self.field_offset(field_index) is not None

    def present_fields(self) -> Tuple[int, ...]:
        """Return sorted tuple of field indices present in this table."""
        fields: List[int] = []
        for idx in range(self.num_fields):
            if self.field_offset(idx) is not None:
                fields.append(idx)
        return tuple(fields)

    def _scalar_bytes(self, field_index: int, size: int) -> Optional[int]:
        pos = self.field_offset(field_index)
        if pos is None:
            return None
        if pos + size > self.offset + self.table_size or pos + size > len(self.buf):
            raise ValueError(
                f"FlatBuffer scalar field {field_index} of size {size} at {pos} exceeds bounds "
                f"(table_end={self.offset + self.table_size}, buf_len={len(self.buf)})"
            )
        return pos

    def read_u8(self, field_index: int, default: Optional[int] = None) -> Optional[int]:
        """Read an unsigned 8-bit integer field."""
        pos = self._scalar_bytes(field_index, 1)
        if pos is None:
            return default
        return self.buf[pos]

    def read_i8(self, field_index: int, default: Optional[int] = None) -> Optional[int]:
        """Read a signed 8-bit integer field."""
        pos = self._scalar_bytes(field_index, 1)
        if pos is None:
            return default
        return struct.unpack_from("<b", self.buf, pos)[0]

    def read_bool(self, field_index: int, default: Optional[bool] = None) -> Optional[bool]:
        """Read a boolean field."""
        pos = self._scalar_bytes(field_index, 1)
        if pos is None:
            return default
        return self.buf[pos] != 0

    def read_u16(self, field_index: int, default: Optional[int] = None) -> Optional[int]:
        """Read an unsigned 16-bit integer field."""
        pos = self._scalar_bytes(field_index, 2)
        if pos is None:
            return default
        return struct.unpack_from("<H", self.buf, pos)[0]

    def read_i16(self, field_index: int, default: Optional[int] = None) -> Optional[int]:
        """Read a signed 16-bit integer field."""
        pos = self._scalar_bytes(field_index, 2)
        if pos is None:
            return default
        return struct.unpack_from("<h", self.buf, pos)[0]

    def read_u32(self, field_index: int, default: Optional[int] = None) -> Optional[int]:
        """Read an unsigned 32-bit integer field."""
        pos = self._scalar_bytes(field_index, 4)
        if pos is None:
            return default
        return struct.unpack_from("<I", self.buf, pos)[0]

    def read_i32(self, field_index: int, default: Optional[int] = None) -> Optional[int]:
        """Read a signed 32-bit integer field."""
        pos = self._scalar_bytes(field_index, 4)
        if pos is None:
            return default
        return struct.unpack_from("<i", self.buf, pos)[0]

    def read_u64(self, field_index: int, default: Optional[int] = None) -> Optional[int]:
        """Read an unsigned 64-bit integer field."""
        pos = self._scalar_bytes(field_index, 8)
        if pos is None:
            return default
        return struct.unpack_from("<Q", self.buf, pos)[0]

    def read_i64(self, field_index: int, default: Optional[int] = None) -> Optional[int]:
        """Read a signed 64-bit integer field."""
        pos = self._scalar_bytes(field_index, 8)
        if pos is None:
            return default
        return struct.unpack_from("<q", self.buf, pos)[0]

    def read_f32(self, field_index: int, default: Optional[float] = None) -> Optional[float]:
        """Read a 32-bit IEEE float field."""
        pos = self._scalar_bytes(field_index, 4)
        if pos is None:
            return default
        return struct.unpack_from("<f", self.buf, pos)[0]

    def read_struct_bytes(self, field_index: int, size: int) -> Optional[bytes]:
        """Read an inline fixed-size struct field as raw bytes."""
        if size <= 0:
            raise ValueError(f"Struct size must be positive, got {size}")
        pos = self._scalar_bytes(field_index, size)
        if pos is None:
            return None
        return self.buf[pos : pos + size]

    def _follow_uoffset(self, field_index: int) -> Optional[int]:
        pos = self._scalar_bytes(field_index, 4)
        if pos is None:
            return None
        rel = struct.unpack_from("<I", self.buf, pos)[0]
        target = pos + rel
        if target < 0 or target > len(self.buf):
            raise ValueError(
                f"FlatBuffer indirect offset out of bounds (field_index={field_index}, "
                f"pos={pos}, rel={rel}, target={target}, buf_len={len(self.buf)})"
            )
        return target

    def read_string(self, field_index: int) -> Optional[str]:
        """Read a UTF-8 string field, or None if absent."""
        target = self._follow_uoffset(field_index)
        if target is None:
            return None
        return _read_string_at(self.buf, target)

    def read_table(self, field_index: int) -> Optional["Table"]:
        """Read a nested table field, or None if absent."""
        target = self._follow_uoffset(field_index)
        if target is None:
            return None
        return _read_table_at(self.buf, target)

    def _vector_header(self, field_index: int, elem_size: int) -> Optional[Tuple[int, int]]:
        target = self._follow_uoffset(field_index)
        if target is None:
            return None
        if target + 4 > len(self.buf):
            raise ValueError(
                f"Truncated FlatBuffer vector length at {target} (buf_len={len(self.buf)})"
            )
        length = struct.unpack_from("<I", self.buf, target)[0]
        data_start = target + 4
        if data_start + length * elem_size > len(self.buf):
            raise ValueError(
                f"Truncated FlatBuffer vector body (field_index={field_index}, length={length}, "
                f"elem_size={elem_size}, data_start={data_start}, buf_len={len(self.buf)})"
            )
        return (data_start, length)

    def read_vector_len(self, field_index: int) -> Optional[int]:
        """Return the number of elements in a vector field, or None if absent."""
        hdr = self._vector_header(field_index, 0)
        if hdr is None:
            return None
        return hdr[1]

    def read_vector_u8(self, field_index: int) -> Optional[bytes]:
        """Read a vector of bytes, or None if absent."""
        hdr = self._vector_header(field_index, 1)
        if hdr is None:
            return None
        data_start, length = hdr
        return self.buf[data_start : data_start + length]

    def read_vector_u32(self, field_index: int) -> Tuple[int, ...]:
        """Read a vector of unsigned 32-bit integers (empty tuple if absent)."""
        hdr = self._vector_header(field_index, 4)
        if hdr is None:
            return ()
        data_start, length = hdr
        values: List[int] = []
        for idx in range(length):
            values.append(struct.unpack_from("<I", self.buf, data_start + 4 * idx)[0])
        return tuple(values)

    def read_vector_u64(self, field_index: int) -> Tuple[int, ...]:
        """Read a vector of unsigned 64-bit integers (empty tuple if absent)."""
        hdr = self._vector_header(field_index, 8)
        if hdr is None:
            return ()
        data_start, length = hdr
        values: List[int] = []
        for idx in range(length):
            values.append(struct.unpack_from("<Q", self.buf, data_start + 8 * idx)[0])
        return tuple(values)

    def read_vector_tables(self, field_index: int) -> Tuple["Table", ...]:
        """Read a vector of tables (empty tuple if absent)."""
        hdr = self._vector_header(field_index, 4)
        if hdr is None:
            return ()
        data_start, length = hdr
        tables: List[Table] = []
        for idx in range(length):
            elem_pos = data_start + 4 * idx
            rel = struct.unpack_from("<I", self.buf, elem_pos)[0]
            tables.append(_read_table_at(self.buf, elem_pos + rel))
        return tuple(tables)

    def read_vector_strings(self, field_index: int) -> Tuple[str, ...]:
        """Read a vector of strings (empty tuple if absent)."""
        hdr = self._vector_header(field_index, 4)
        if hdr is None:
            return ()
        data_start, length = hdr
        strings: List[str] = []
        for idx in range(length):
            elem_pos = data_start + 4 * idx
            rel = struct.unpack_from("<I", self.buf, elem_pos)[0]
            strings.append(_read_string_at(self.buf, elem_pos + rel))
        return tuple(strings)


@dataclass(frozen=True)
class FlatBuffer:
    """Root FlatBuffers container wrapping raw bytes.

    Attributes:
        buf: Raw FlatBuffers binary payload.
    """

    buf: bytes

    def __post_init__(self) -> None:
        if len(self.buf) < 4:
            raise ValueError(f"FlatBuffer too small (len={len(self.buf)})")

    def file_identifier(self) -> Optional[str]:
        """Return the 4-character file identifier if present and printable ASCII, else None."""
        if len(self.buf) < 8:
            return None
        ident = self.buf[4:8]
        for byte in ident:
            if byte < 0x20 or byte >= 0x7F:
                return None
        return ident.decode("ascii")

    def root_table(self) -> Table:
        """Return the root :class:`Table` of this FlatBuffer."""
        root_offset = struct.unpack_from("<I", self.buf, 0)[0]
        return _read_table_at(self.buf, root_offset)
