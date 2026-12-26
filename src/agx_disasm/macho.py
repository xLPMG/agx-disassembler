"""Extract native Apple GPU machine code from MTLBinaryArchive and .metallib files."""

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from typing import Dict, List, Optional, Set, Tuple, Union

from agx_disasm.flatbuffers import FlatBuffer, Table


MACHO_MAGIC_64 = 0xFEEDFACF
LC_SYMTAB = 0x2
LC_SEGMENT_64 = 0x19

METAL_FAT_MAGIC = 0xCBFEBABE
FAT_MAGIC = 0xCAFEBABE
FAT_MAGIC_64 = 0xCAFEBABF
MTLB_MAGIC = b"MTLB"

CPU_TYPE_AIR64 = 0x01000017
CPU_TYPE_APPLEGPU = 0x01000013
_APPLEGPU_SUBTYPES: Dict[int, str] = {
    0x000000B3: "applegpu_g15d",
    0x00000113: "applegpu_g15g",
    0x00000193: "applegpu_g16g",
    0x000001A3: "applegpu_g15s",
    0x000001D3: "applegpu_g16s",
}

_INNER_METADATA_SECTIONS = (
    "__GPU_METADATA",
    "__GPU_LD_MD",
    "__GPU_STATS_MD",
    "__GPU_ARCH_LD_MD",
    "__GPU_REMARKS_MD",
)
_OUTER_METADATA_SECTIONS = (
    "__descriptor",
    "__reflection",
    "__metallib",
)

_CRYPTEX_MNT_DIR = Path("/private/var/run/com.apple.security.cryptexd/mnt")
_CACHED_LIPO: Optional[str] = None


@dataclass(frozen=True)
class KernelBinary:
    """Extracted native GPU kernel binary from a Metal binary archive or .metallib.

    Attributes:
        arch: Target GPU architecture slice name (for example, ``applegpu_g15s``).
        text: Raw ``__text`` section bytes from the nested ``__compute`` Mach-O object.
        main_offset: Byte offset of ``_agc.main`` within ``text``.
        symbols: Mapping from symbol name to address in section 1 (``__text``).
        sha256: Hex SHA-256 digest of ``text``.
        source_path: Archive path from which this binary was extracted.
        name: Kernel function name if present in archive metadata, else ``""``.
        kernel_index: Zero-based index of this kernel within the container.
        metadata_sections: Raw metadata section payloads keyed by canonical section name.
    """

    arch: str
    text: bytes
    main_offset: int
    symbols: Dict[str, int]
    sha256: str
    source_path: str
    name: str = ""
    kernel_index: int = 0
    metadata_sections: Dict[str, bytes] = field(default_factory=dict)


@dataclass(frozen=True)
class KernelEntry:
    """Lightweight summary entry for one kernel inside a binary archive or .metallib.

    Attributes:
        index: Zero-based kernel index inside the container.
        name: Kernel function name (or ``"kernel_<index>"`` fallback if unnamed).
        arch: Target GPU architecture slice name.
        text_bytes: Total byte length of ``__text``.
        main_offset: Byte offset of ``_agc.main`` within ``__text``.
        symbols: Symbol table mapping for section 1.
        sha256: Hex SHA-256 digest of ``__text``.
    """

    index: int
    name: str
    arch: str
    text_bytes: int
    main_offset: int
    symbols: Dict[str, int]
    sha256: str


@dataclass(frozen=True)
class MetallibInfo:
    """Parsed header and function-list summary from an ``MTLB`` (``.metallib``) payload.

    Attributes:
        file_size: Total declared size of the ``MTLB`` payload in bytes.
        function_names: Ordered tuple of function names declared in the function list.
        function_types: Mapping from function name to raw Metal function type byte.
    """

    file_size: int
    function_names: Tuple[str, ...]
    function_types: Dict[str, int]


@dataclass(frozen=True)
class _FatSlice:
    cputype: int
    cpusubtype: int
    offset: int
    size: int
    align: int


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_metal_lipo() -> str:
    """Locate the ``metal-lipo`` executable without poisoning ``xcrun`` caches.

    Checks ``AGX_METAL_LIPO`` first, then queries ``xcodebuild -showComponent MetalToolchain``
    to resolve ``<Toolchain Search Path>/Metal.xctoolchain/usr/bin/metal-lipo``, and falls
    back to mounted ``MetalToolchain`` cryptexes under ``/private/var/run/com.apple.security.cryptexd/mnt``.

    Returns:
        Absolute path to an executable ``metal-lipo`` binary.

    Raises:
        ValueError: If ``metal-lipo`` cannot be located or is not executable.
    """
    global _CACHED_LIPO

    override = os.environ.get("AGX_METAL_LIPO")
    if override:
        candidate = Path(override)
        if not _is_executable(candidate):
            raise ValueError(f"Invalid AGX_METAL_LIPO executable: {override!r}")
        return str(candidate)

    if _CACHED_LIPO is not None and _is_executable(Path(_CACHED_LIPO)):
        return _CACHED_LIPO

    checked: list[str] = []
    proc = subprocess.run(
        ["xcodebuild", "-showComponent", "MetalToolchain"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        search_path: Optional[str] = None
        for line in proc.stdout.splitlines():
            stripped = line.strip()
            if stripped.startswith("Toolchain Search Path:"):
                search_path = stripped.split(":", 1)[1].strip()
                break
        if search_path:
            lipo_path = Path(search_path) / "Metal.xctoolchain" / "usr/bin/metal-lipo"
            checked.append(str(lipo_path))
            if _is_executable(lipo_path):
                _CACHED_LIPO = str(lipo_path)
                return _CACHED_LIPO
        else:
            checked.append(f"xcodebuild -showComponent MetalToolchain ({proc.stdout.strip()})")
    else:
        checked.append(f"xcodebuild -showComponent MetalToolchain (returncode={proc.returncode})")

    if _CRYPTEX_MNT_DIR.is_dir():
        cryptex_candidates: list[Path] = []
        for entry in _CRYPTEX_MNT_DIR.iterdir():
            if not entry.name.startswith("com.apple.MobileAsset.MetalToolchain-"):
                continue
            lipo_path = entry / "Metal.xctoolchain" / "usr" / "bin" / "metal-lipo"
            checked.append(str(lipo_path))
            if _is_executable(lipo_path):
                cryptex_candidates.append(lipo_path)
        if cryptex_candidates:
            cryptex_candidates.sort(key=lambda p: p.parts[-5], reverse=True)
            _CACHED_LIPO = str(cryptex_candidates[0])
            return _CACHED_LIPO

    raise ValueError(
        "Could not locate executable metal-lipo; set AGX_METAL_LIPO. "
        f"Checked: {checked}"
    )


def _validate_macho_header(blob: bytes) -> int:
    if len(blob) < 32:
        raise ValueError(f"Mach-O blob too small (length={len(blob)})")
    magic = struct.unpack_from("<I", blob, 0)[0]
    if magic != MACHO_MAGIC_64:
        raise ValueError(f"Expected 64-bit little-endian Mach-O magic 0xfeedfacf, got {magic:#x}")
    ncmds = struct.unpack_from("<I", blob, 16)[0]
    return ncmds


def _parse_macho_sections_by_pair(blob: bytes) -> Dict[Tuple[str, str], bytes]:
    """Parse all ``(segname, sectname) -> payload`` entries from ``LC_SEGMENT_64`` commands."""
    ncmds = _validate_macho_header(blob)
    pairs: Dict[Tuple[str, str], bytes] = {}
    offset = 32
    for cmd_index in range(ncmds):
        if offset + 8 > len(blob):
            raise ValueError(f"Truncated Mach-O load command header at index={cmd_index}, offset={offset}")
        cmd, cmdsize = struct.unpack_from("<II", blob, offset)
        if cmdsize < 8 or offset + cmdsize > len(blob):
            raise ValueError(
                f"Invalid Mach-O load command size (cmd={cmd:#x}, cmdsize={cmdsize}, offset={offset})"
            )
        if cmd == LC_SEGMENT_64:
            if cmdsize < 72:
                raise ValueError(f"Truncated LC_SEGMENT_64 at offset={offset}, cmdsize={cmdsize}")
            nsects = struct.unpack_from("<I", blob, offset + 64)[0]
            expected_min = 72 + 80 * nsects
            if cmdsize < expected_min:
                raise ValueError(
                    f"LC_SEGMENT_64 too small for {nsects} sections (cmdsize={cmdsize}, expected={expected_min})"
                )
            for sect_index in range(nsects):
                base = offset + 72 + 80 * sect_index
                raw_name = blob[base : base + 16]
                raw_seg = blob[base + 16 : base + 32]
                name = raw_name.split(b"\0", 1)[0].decode("ascii", errors="replace")
                segname = raw_seg.split(b"\0", 1)[0].decode("ascii", errors="replace")
                sect_size, sect_offset = struct.unpack_from("<QI", blob, base + 40)
                if sect_offset + sect_size > len(blob):
                    raise ValueError(
                        f"Invalid section extent (name={name!r}, offset={sect_offset}, size={sect_size}, blob_len={len(blob)})"
                    )
                pair = (segname, name)
                if pair in pairs:
                    raise ValueError(f"Duplicate Mach-O section {pair!r}")
                pairs[pair] = blob[sect_offset : sect_offset + sect_size]
        offset += cmdsize
    return pairs


def parse_macho_sections(blob: bytes) -> Dict[str, bytes]:
    """Parse all section payloads from ``LC_SEGMENT_64`` commands in a 64-bit Mach-O blob.

    Args:
        blob: Raw little-endian 64-bit Mach-O bytes.

    Returns:
        Mapping from section name (e.g. ``__compute``, ``__text``) to raw section bytes.

    Raises:
        ValueError: If the header, load commands, or section extents are invalid,
            or if duplicate section names appear.
    """
    pairs = _parse_macho_sections_by_pair(blob)
    by_name: Dict[str, List[Tuple[str, bytes]]] = {}
    for (segname, name), payload in pairs.items():
        if name not in by_name:
            by_name[name] = []
        by_name[name].append((segname, payload))

    sections: Dict[str, bytes] = {}
    for name, entries in by_name.items():
        if len(entries) == 1:
            sections[name] = entries[0][1]
        else:
            for segname, payload in entries:
                sections[f"{segname},{name}"] = payload
    return sections


def parse_macho_symbols(blob: bytes) -> Dict[str, int]:
    """Parse ``LC_SYMTAB`` symbol offsets in the ``__text`` section of a 64-bit Mach-O blob.

    Resolves the 1-based section index and virtual address of ``(__TEXT, __text)`` (falling
    back to section 1 when no ``__text`` section is present), ignores ``N_STAB`` debug
    entries, requires ``N_SECT`` symbols, and subtracts the ``__text`` section base address.

    Args:
        blob: Raw little-endian 64-bit Mach-O bytes.

    Returns:
        Mapping from symbol name to byte offset relative to the start of ``__text``.

    Raises:
        ValueError: If the Mach-O header, segment commands, or ``LC_SYMTAB`` offsets are invalid.
    """
    ncmds = _validate_macho_header(blob)
    text_sect_idx: Optional[int] = None
    text_sect_addr = 0
    fallback_text_idx: Optional[int] = None
    fallback_text_addr = 0
    sect_counter = 0

    symtab_cmds: List[Tuple[int, int, int, int]] = []
    offset = 32
    for cmd_index in range(ncmds):
        if offset + 8 > len(blob):
            raise ValueError(f"Truncated Mach-O load command header at index={cmd_index}, offset={offset}")
        cmd, cmdsize = struct.unpack_from("<II", blob, offset)
        if cmdsize < 8 or offset + cmdsize > len(blob):
            raise ValueError(
                f"Invalid Mach-O load command size (cmd={cmd:#x}, cmdsize={cmdsize}, offset={offset})"
            )
        if cmd == LC_SEGMENT_64:
            if cmdsize < 72:
                raise ValueError(f"Truncated LC_SEGMENT_64 at offset={offset}, cmdsize={cmdsize}")
            nsects = struct.unpack_from("<I", blob, offset + 64)[0]
            if cmdsize < 72 + 80 * nsects:
                raise ValueError(f"LC_SEGMENT_64 too small for {nsects} sections at offset={offset}")
            for sect_index in range(nsects):
                sect_counter += 1
                base = offset + 72 + 80 * sect_index
                sectname = blob[base : base + 16].split(b"\0", 1)[0].decode("ascii", errors="replace")
                segname = blob[base + 16 : base + 32].split(b"\0", 1)[0].decode("ascii", errors="replace")
                sect_addr = struct.unpack_from("<Q", blob, base + 32)[0]
                if sectname == "__text":
                    if segname == "__TEXT" and text_sect_idx is None:
                        text_sect_idx = sect_counter
                        text_sect_addr = sect_addr
                    elif fallback_text_idx is None:
                        fallback_text_idx = sect_counter
                        fallback_text_addr = sect_addr
        elif cmd == LC_SYMTAB:
            if cmdsize < 24:
                raise ValueError(f"Truncated LC_SYMTAB at offset={offset}, cmdsize={cmdsize}")
            symoff, nsyms, stroff, strsize = struct.unpack_from("<IIII", blob, offset + 8)
            if symoff + 16 * nsyms > len(blob):
                raise ValueError(
                    f"Symbol table exceeds blob length (symoff={symoff}, nsyms={nsyms}, blob_len={len(blob)})"
                )
            if stroff + strsize > len(blob):
                raise ValueError(
                    f"String table exceeds blob length (stroff={stroff}, strsize={strsize}, blob_len={len(blob)})"
                )
            symtab_cmds.append((symoff, nsyms, stroff, strsize))
        offset += cmdsize

    if text_sect_idx is not None:
        target_sect = text_sect_idx
        target_addr = text_sect_addr
    elif fallback_text_idx is not None:
        target_sect = fallback_text_idx
        target_addr = fallback_text_addr
    else:
        target_sect = 1
        target_addr = 0

    symbols: Dict[str, int] = {}
    for symoff, nsyms, stroff, strsize in symtab_cmds:
        for idx in range(nsyms):
            n_strx, n_type, n_sect, _n_desc, n_value = struct.unpack_from(
                "<IBBHQ", blob, symoff + 16 * idx
            )
            if (n_type & 0xE0) != 0:
                continue  # Skip N_STAB debug entries.
            if (n_type & 0x0E) != 0x0E:
                continue  # Require N_SECT symbol.
            if n_strx >= strsize:
                raise ValueError(f"Symbol string index out of range (n_strx={n_strx}, strsize={strsize})")
            end = blob.find(b"\0", stroff + n_strx, stroff + strsize)
            if end == -1:
                end = stroff + strsize
            name = blob[stroff + n_strx : end].decode("ascii", errors="replace")
            if n_sect == target_sect and name:
                if n_value < target_addr:
                    raise ValueError(
                        f"Symbol {name!r} address {n_value:#x} precedes __text base {target_addr:#x}"
                    )
                symbols[name] = n_value - target_addr
    return symbols


def parse_metallib_info(blob: bytes) -> MetallibInfo:
    """Parse an ``MTLB`` (``.metallib``) header and function-list TLV records.

    Args:
        blob: Raw ``MTLB`` bytes.

    Returns:
        Parsed :class:`MetallibInfo`.

    Raises:
        ValueError: If the ``MTLB`` magic, header bounds, or function-list records are invalid.
    """
    if len(blob) < 88:
        raise ValueError(f"MTLB payload too small (length={len(blob)}, expected>=88)")
    if blob[:4] != MTLB_MAGIC:
        raise ValueError(f"Expected MTLB magic b'MTLB', got {blob[:4]!r}")

    (
        file_size,
        fn_list_off,
        fn_list_size,
        pub_off,
        pub_size,
        priv_off,
        priv_size,
        bc_off,
        bc_size,
    ) = struct.unpack_from("<QQQQQQQQQ", blob, 16)

    if file_size < 88 or file_size > len(blob):
        raise ValueError(f"Invalid MTLB file_size={file_size} for {len(blob)}-byte payload")

    ranges = (
        ("fn_list", fn_list_off, fn_list_size),
        ("pub_md", pub_off, pub_size),
        ("priv_md", priv_off, priv_size),
        ("bitcode", bc_off, bc_size),
    )
    for label, off, sz in ranges:
        if off + sz > len(blob):
            raise ValueError(
                f"MTLB {label} extent out of bounds (offset={off}, size={sz}, blob_len={len(blob)})"
            )

    function_names: List[str] = []
    function_types: Dict[str, int] = {}
    if fn_list_size > 0:
        if fn_list_size < 4:
            raise ValueError(f"Truncated MTLB function list (size={fn_list_size})")
        fn_blob = blob[fn_list_off : fn_list_off + fn_list_size]
        fn_count = struct.unpack_from("<I", fn_blob, 0)[0]
        cursor = 4
        for idx in range(fn_count):
            if cursor + 4 > len(fn_blob):
                raise ValueError(f"Truncated MTLB function record header at index={idx}")
            rec_size = struct.unpack_from("<I", fn_blob, cursor)[0]
            if rec_size < 4:
                raise ValueError(
                    f"Invalid MTLB function record size={rec_size} at index={idx}, cursor={cursor}"
                )
            rec_end = cursor + rec_size
            # Apple's MTLB writer often excludes the final 4-byte ENDT from fn_list_size
            # while still counting it inside the last record's declared rec_size.
            if (
                rec_end == len(fn_blob) + 4
                and idx == fn_count - 1
                and fn_list_off + fn_list_size + 4 <= len(blob)
                and blob[fn_list_off + fn_list_size : fn_list_off + fn_list_size + 4] == b"ENDT"
            ):
                rec_end = len(fn_blob)
            if rec_end > len(fn_blob):
                raise ValueError(
                    f"Invalid MTLB function record size={rec_size} at index={idx}, cursor={cursor}"
                )
            rec = fn_blob[cursor + 4 : rec_end]
            pos = 0
            fn_name = ""
            fn_type: Optional[int] = None
            while pos + 4 <= len(rec):
                tag = rec[pos : pos + 4]
                if tag == b"ENDT":
                    break
                if pos + 6 > len(rec):
                    raise ValueError(f"Truncated MTLB tag header in record {idx} at offset={pos}")
                val_len = struct.unpack_from("<H", rec, pos + 4)[0]
                if pos + 6 + val_len > len(rec):
                    raise ValueError(
                        f"Truncated MTLB tag value for {tag!r} in record {idx} (len={val_len})"
                    )
                val = rec[pos + 6 : pos + 6 + val_len]
                if tag == b"NAME":
                    fn_name = val.split(b"\0", 1)[0].decode("utf-8", errors="replace")
                elif tag == b"TYPE" and val_len >= 1:
                    fn_type = val[0]
                pos += 6 + val_len
            if fn_name:
                function_names.append(fn_name)
                if fn_type is not None:
                    function_types[fn_name] = fn_type
            cursor += rec_size

    return MetallibInfo(
        file_size=file_size,
        function_names=tuple(function_names),
        function_types=function_types,
    )


def _parse_fat_slices(blob: bytes) -> List[_FatSlice]:
    if len(blob) < 8:
        raise ValueError(f"Universal binary too small (length={len(blob)})")
    magic, nfat = struct.unpack_from(">II", blob, 0)
    if magic not in (METAL_FAT_MAGIC, FAT_MAGIC, FAT_MAGIC_64):
        raise ValueError(f"Unsupported fat container magic {magic:#x}")
    entry_size = 32 if magic == FAT_MAGIC_64 else 20
    if 8 + nfat * entry_size > len(blob):
        raise ValueError(
            f"Truncated fat header (nfat={nfat}, entry_size={entry_size}, blob_len={len(blob)})"
        )
    slices: List[_FatSlice] = []
    for idx in range(nfat):
        base = 8 + idx * entry_size
        if magic == FAT_MAGIC_64:
            cputype, cpusubtype, offset, size, align, _reserved = struct.unpack_from(
                ">IIQQII", blob, base
            )
        else:
            cputype, cpusubtype, offset, size, align = struct.unpack_from(">IIIII", blob, base)
        if offset + size > len(blob):
            raise ValueError(
                f"Fat slice {idx} exceeds container length (offset={offset}, size={size}, blob_len={len(blob)})"
            )
        slices.append(
            _FatSlice(
                cputype=cputype,
                cpusubtype=cpusubtype,
                offset=offset,
                size=size,
                align=align,
            )
        )
    return slices


def _macho_object_end(blob: bytes, start: int) -> int:
    sub = blob[start:]
    ncmds = _validate_macho_header(sub)
    sizeofcmds = struct.unpack_from("<I", sub, 20)[0]
    if 32 + sizeofcmds > len(sub):
        raise ValueError(
            f"Mach-O load commands exceed buffer (sizeofcmds={sizeofcmds}, available={len(sub)})"
        )
    max_end = 32 + sizeofcmds
    offset = 32
    for cmd_index in range(ncmds):
        if offset + 8 > len(sub):
            raise ValueError(f"Truncated Mach-O load command at index={cmd_index}")
        cmd, cmdsize = struct.unpack_from("<II", sub, offset)
        if cmdsize < 8 or offset + cmdsize > len(sub):
            raise ValueError(f"Invalid Mach-O load command size={cmdsize} at index={cmd_index}")
        if cmd == LC_SEGMENT_64:
            if cmdsize < 72:
                raise ValueError(f"Truncated LC_SEGMENT_64 at index={cmd_index}")
            seg_fileoff, seg_filesize = struct.unpack_from("<QQ", sub, offset + 40)
            if seg_filesize > 0:
                seg_end = seg_fileoff + seg_filesize
                if seg_end > len(sub):
                    raise ValueError(
                        f"Mach-O segment extent exceeds buffer (fileoff={seg_fileoff}, filesize={seg_filesize})"
                    )
                if seg_end > max_end:
                    max_end = seg_end
            nsects = struct.unpack_from("<I", sub, offset + 64)[0]
            if cmdsize < 72 + 80 * nsects:
                raise ValueError(f"Truncated LC_SEGMENT_64 sections at index={cmd_index}")
            for sect_index in range(nsects):
                base = offset + 72 + 80 * sect_index
                sect_size, sect_offset = struct.unpack_from("<QI", sub, base + 40)
                if sect_offset + sect_size > len(sub):
                    raise ValueError(
                        f"Mach-O section extent exceeds buffer (offset={sect_offset}, size={sect_size})"
                    )
                if sect_offset + sect_size > max_end:
                    max_end = sect_offset + sect_size
                reloff, nreloc = struct.unpack_from("<II", sub, base + 56)
                if nreloc > 0:
                    rel_end = reloff + 8 * nreloc
                    if rel_end > len(sub):
                        raise ValueError(
                            f"Mach-O section relocations exceed buffer (reloff={reloff}, nreloc={nreloc})"
                        )
                    if rel_end > max_end:
                        max_end = rel_end
        elif cmd == LC_SYMTAB:
            if cmdsize < 24:
                raise ValueError(f"Truncated LC_SYMTAB at index={cmd_index}")
            symoff, nsyms, stroff, strsize = struct.unpack_from("<IIII", sub, offset + 8)
            sym_end = symoff + 16 * nsyms
            str_end = stroff + strsize
            if sym_end > len(sub) or str_end > len(sub):
                raise ValueError("Mach-O symbol or string table exceeds buffer")
            if sym_end > max_end:
                max_end = sym_end
            if str_end > max_end:
                max_end = str_end
        offset += cmdsize
    return start + max_end


def _split_compute_objects(compute_blob: bytes) -> List[bytes]:
    if len(compute_blob) < 32:
        raise ValueError(f"__compute section too small (length={len(compute_blob)})")
    objects: List[bytes] = []
    pos = 0
    while pos < len(compute_blob):
        while pos < len(compute_blob) and compute_blob[pos] == 0:
            pos += 1
        if pos >= len(compute_blob):
            break
        end = _macho_object_end(compute_blob, pos)
        objects.append(compute_blob[pos:end])
        pos = end
    if not objects:
        raise ValueError("__compute section contained no Mach-O objects")
    return objects


def _extract_name_from_ld_md(ld_md: bytes) -> str:
    try:
        root = FlatBuffer(ld_md).root_table()
        inner = root.read_table(0)
        if inner is not None:
            name = inner.read_string(7)
            if name:
                return name
    except ValueError:
        return ""
    return ""


def _extract_name_from_descriptor(desc_blob: bytes) -> str:
    try:
        fb = FlatBuffer(desc_blob)
        if fb.file_identifier() != "AIRP":
            return ""
        root = fb.root_table()
        inner = root.read_table(3)
        if inner is not None:
            name = inner.read_string(0)
            if name:
                return name
    except ValueError:
        return ""
    return ""


def _extract_name_from_reflection(refl_blob: bytes) -> str:
    try:
        fb = FlatBuffer(refl_blob)
        if fb.file_identifier() != "AIRR":
            return ""
        root = fb.root_table()
        entries = root.read_vector_tables(1)
        if entries:
            sub = entries[0].read_table(1)
            if sub is not None:
                name = sub.read_string(0)
                if name:
                    return name
    except ValueError:
        return ""
    return ""


def _flatbuffer_reachable_end(blob: bytes, start: int) -> int:
    """Compute a conservative lower bound on the byte extent of one FlatBuffer at ``start``.

    Walks reachable tables, vtables, strings, and table vectors so embedded ASCII strings
    containing ``AIRR`` or ``AIRP`` are skipped before searching for the next concatenated
    FlatBuffer header.
    """
    sub_blob = blob[start:]
    fb = FlatBuffer(sub_blob)
    root = fb.root_table()
    max_end = max(root.offset + root.table_size, root.vtable_offset + root.vtable_size)
    visited: Set[int] = {root.offset}
    queue: List[Table] = [root]

    while queue:
        tbl = queue.pop()
        if tbl.offset + tbl.table_size > max_end:
            max_end = tbl.offset + tbl.table_size
        if tbl.vtable_offset + tbl.vtable_size > max_end:
            max_end = tbl.vtable_offset + tbl.vtable_size

        present = tbl.present_fields()
        field_positions: List[Tuple[int, int]] = []
        for fi in present:
            pos = tbl.field_offset(fi)
            if pos is not None:
                field_positions.append((fi, pos))

        for fi, pos in field_positions:
            rel = pos - tbl.offset
            if (rel % 4) != 0:
                continue
            next_offs: List[int] = [tbl.table_size]
            for _fj, other_pos in field_positions:
                if other_pos > pos:
                    next_offs.append(other_pos - tbl.offset)
            max_span = (tbl.offset + min(next_offs)) - pos
            if max_span < 4:
                continue
            if max_span > 4 and any(b != 0 for b in sub_blob[pos + 4 : pos + max_span]):
                continue
            try:
                uoff = tbl.read_u32(fi)
            except ValueError:
                continue
            if uoff is None or uoff < 4 or (uoff % 4) != 0:
                continue
            target = pos + uoff
            if target < tbl.offset + tbl.table_size or target >= len(sub_blob):
                continue
            if tbl.vtable_offset <= target < tbl.vtable_offset + tbl.vtable_size:
                continue

            matched_table = False
            try:
                child = tbl.read_table(fi)
                if child is not None and child.table_size >= 4 and child.vtable_size >= 4:
                    matched_table = True
                    if child.offset not in visited:
                        visited.add(child.offset)
                        queue.append(child)
            except ValueError:
                pass
            if matched_table:
                continue

            try:
                vlen = tbl.read_vector_len(fi)
            except ValueError:
                continue
            if vlen is None:
                continue
            if target + 4 + vlen <= len(sub_blob):
                vec_end = target + 4 + vlen
                if vec_end < len(sub_blob) and sub_blob[vec_end] == 0:
                    vec_end += 1
                if vec_end > max_end:
                    max_end = vec_end
            if vlen > 0 and target + 4 + 4 * vlen <= len(sub_blob):
                try:
                    vec_tables = tbl.read_vector_tables(fi)
                    if len(vec_tables) == vlen:
                        if target + 4 + 4 * vlen > max_end:
                            max_end = target + 4 + 4 * vlen
                        for vt in vec_tables:
                            if vt.offset not in visited:
                                visited.add(vt.offset)
                                queue.append(vt)
                except ValueError:
                    pass

    aligned_end = (max_end + 3) & ~3
    if aligned_end > len(sub_blob):
        aligned_end = len(sub_blob)
    return start + aligned_end


def _split_concatenated_flatbuffers(blob: bytes, ident: bytes) -> List[bytes]:
    if not blob:
        return []
    starts: List[int] = []
    pos = 0
    while pos + 8 <= len(blob):
        if blob[pos + 4 : pos + 8] == ident:
            root_rel = struct.unpack_from("<I", blob, pos)[0]
            if 8 <= root_rel < len(blob) - pos:
                try:
                    end_pos = _flatbuffer_reachable_end(blob, pos)
                    starts.append(pos)
                    pos = max(pos + 4, end_pos)
                    continue
                except ValueError:
                    pass
        pos += 4
    if not starts:
        return [blob]
    chunks: List[bytes] = []
    for idx, start in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else len(blob)
        chunks.append(blob[start:end])
    return chunks


def _pair_metadata_chunks(
    chunks: List[bytes],
    name_extractor: object,
    kernel_names: List[str],
) -> List[Optional[bytes]]:
    if not chunks:
        return [None] * len(kernel_names)
    if len(chunks) == 1 and len(kernel_names) == 1:
        return [chunks[0]]
    by_name: Dict[str, List[bytes]] = {}
    for chunk in chunks:
        extracted = name_extractor(chunk)  # type: ignore[operator]
        if extracted:
            if extracted not in by_name:
                by_name[extracted] = []
            by_name[extracted].append(chunk)
    result: List[Optional[bytes]] = []
    for idx, kname in enumerate(kernel_names):
        if kname and kname in by_name and by_name[kname]:
            result.append(by_name[kname].pop(0))
        elif len(chunks) == len(kernel_names):
            result.append(chunks[idx])
        else:
            result.append(None)
    return result


def _normalize_inner_metadata(inner_pairs: Dict[Tuple[str, str], bytes]) -> Dict[str, bytes]:
    normalized: Dict[str, bytes] = {}
    for (segname, sectname), payload in inner_pairs.items():
        if segname in _INNER_METADATA_SECTIONS and segname not in normalized:
            normalized[segname] = payload
        elif sectname in _INNER_METADATA_SECTIONS and sectname not in normalized:
            normalized[sectname] = payload
    return normalized


def _select_gpu_arch(archs: list[str], requested: Optional[str], archive_path: str) -> str:
    if requested is not None:
        if requested not in archs:
            raise ValueError(
                f"Requested arch {requested!r} not in archive {archive_path!r} (available={sorted(archs)})"
            )
        return requested

    gpu_archs = [item for item in archs if item.startswith("applegpu_")]
    if len(gpu_archs) != 1:
        raise ValueError(
            f"Expected one applegpu_* slice in {archive_path!r}, found {sorted(gpu_archs)}"
        )
    return gpu_archs[0]


def _arch_from_macho_header(blob: bytes) -> Optional[str]:
    if len(blob) < 12:
        return None
    magic, cputype, cpusubtype = struct.unpack_from("<III", blob, 0)
    if magic != MACHO_MAGIC_64:
        return None
    if cputype == CPU_TYPE_APPLEGPU and cpusubtype in _APPLEGPU_SUBTYPES:
        return _APPLEGPU_SUBTYPES[cpusubtype]
    return None


def _air_only_error(path: Path, mtlb_blobs: List[bytes]) -> ValueError:
    all_names: List[str] = []
    for mtlb in mtlb_blobs:
        try:
            info = parse_metallib_info(mtlb)
            for fn_name in info.function_names:
                if fn_name not in all_names:
                    all_names.append(fn_name)
        except ValueError:
            pass
    fn_summary = ", ".join(all_names) if all_names else "none"
    return ValueError(
        f"{str(path)!r} is an AIR-only .metallib without native applegpu_* machine code "
        f"(air_functions=[{fn_summary}]). Compile to an MTLBinaryArchive or include a native "
        "applegpu_* slice."
    )


def _extract_outer_macho(
    outer_blob: bytes,
    selected_arch: str,
    source_path: str,
) -> Tuple[KernelBinary, ...]:
    outer_sections = parse_macho_sections(outer_blob)
    if "__compute" not in outer_sections:
        raise ValueError(
            f"Missing '__compute' section in {source_path!r} (sections={sorted(outer_sections)})"
        )

    inner_objects = _split_compute_objects(outer_sections["__compute"])
    parsed_inners: List[Tuple[bytes, Dict[str, int], Dict[str, bytes], str]] = []
    kernel_names: List[str] = []

    for idx, inner_blob in enumerate(inner_objects):
        inner_pairs = _parse_macho_sections_by_pair(inner_blob)
        text: Optional[bytes] = None
        if ("__TEXT", "__text") in inner_pairs:
            text = inner_pairs[("__TEXT", "__text")]
        else:
            for (_seg, sect), payload in inner_pairs.items():
                if sect == "__text":
                    text = payload
                    break
        if text is None:
            raise ValueError(
                f"Missing '__text' section in __compute[{idx}] of {source_path!r} "
                f"(sections={sorted(inner_pairs)})"
            )
        if not text:
            raise ValueError(f"Empty '__text' section in __compute[{idx}] of {source_path!r}")

        symbols = parse_macho_symbols(inner_blob)
        if "_agc.main" not in symbols:
            raise ValueError(
                f"Missing '_agc.main' symbol in __compute[{idx}] of {source_path!r} "
                f"(symbols={sorted(symbols)})"
            )
        main_offset = symbols["_agc.main"]
        if main_offset >= len(text):
            raise ValueError(
                f"_agc.main offset out of range in __compute[{idx}] "
                f"(main_offset={main_offset}, text_len={len(text)})"
            )

        inner_md = _normalize_inner_metadata(inner_pairs)
        kname = ""
        if "__GPU_LD_MD" in inner_md:
            kname = _extract_name_from_ld_md(inner_md["__GPU_LD_MD"])
        parsed_inners.append((text, symbols, inner_md, kname))
        kernel_names.append(kname)

    refl_chunks = (
        _split_concatenated_flatbuffers(outer_sections["__reflection"], b"AIRR")
        if "__reflection" in outer_sections
        else []
    )
    desc_chunks = (
        _split_concatenated_flatbuffers(outer_sections["__descriptor"], b"AIRP")
        if "__descriptor" in outer_sections
        else []
    )
    paired_refl = _pair_metadata_chunks(refl_chunks, _extract_name_from_reflection, kernel_names)
    paired_desc = _pair_metadata_chunks(desc_chunks, _extract_name_from_descriptor, kernel_names)

    kernels: List[KernelBinary] = []
    for idx, (text, symbols, inner_md, kname) in enumerate(parsed_inners):
        main_offset = symbols["_agc.main"]
        md_map: Dict[str, bytes] = {}
        for key, payload in inner_md.items():
            md_map[key] = payload
        if paired_refl[idx] is not None:
            md_map["__reflection"] = paired_refl[idx]  # type: ignore[assignment]
        if paired_desc[idx] is not None:
            md_map["__descriptor"] = paired_desc[idx]  # type: ignore[assignment]
        if "__metallib" in outer_sections:
            md_map["__metallib"] = outer_sections["__metallib"]

        resolved_name = kname
        if not resolved_name and "__descriptor" in md_map:
            resolved_name = _extract_name_from_descriptor(md_map["__descriptor"])
        if not resolved_name and "__reflection" in md_map:
            resolved_name = _extract_name_from_reflection(md_map["__reflection"])

        digest = hashlib.sha256(text).hexdigest()
        kernels.append(
            KernelBinary(
                arch=selected_arch,
                text=text,
                main_offset=main_offset,
                symbols=symbols,
                sha256=digest,
                source_path=source_path,
                name=resolved_name,
                kernel_index=idx,
                metadata_sections=md_map,
            )
        )
    return tuple(kernels)


def _extract_outer_blob_with_lipo(
    path: Path,
    arch: Optional[str],
    lipo: Optional[str],
) -> Tuple[str, bytes]:
    lipo_bin = lipo if lipo is not None else find_metal_lipo()
    archs_proc = subprocess.run(
        [lipo_bin, str(path), "-archs"],
        capture_output=True,
        text=True,
        check=False,
    )
    if archs_proc.returncode != 0:
        raise ValueError(
            f"metal-lipo -archs failed for {str(path)!r} "
            f"(returncode={archs_proc.returncode}, stderr={archs_proc.stderr.strip()!r})"
        )

    selected_arch = _select_gpu_arch(archs_proc.stdout.split(), arch, str(path))

    with tempfile.TemporaryDirectory() as tmp_dir:
        thin_path = Path(tmp_dir) / "native.macho"
        thin_proc = subprocess.run(
            [lipo_bin, str(path), "-thin", selected_arch, "-output", str(thin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if thin_proc.returncode != 0:
            raise ValueError(
                f"metal-lipo -thin {selected_arch} failed for {str(path)!r} "
                f"(returncode={thin_proc.returncode}, stderr={thin_proc.stderr.strip()!r})"
            )
        outer_blob = thin_path.read_bytes()
    return (selected_arch, outer_blob)


def extract_kernels(
    archive_path: Union[Path, str],
    arch: Optional[str] = None,
    lipo: Optional[str] = None,
) -> Tuple[KernelBinary, ...]:
    """Extract all native GPU compute kernels from an ``MTLBinaryArchive`` or ``.metallib``.

    Supports single-kernel and multi-kernel ``MTLBinaryArchive`` files, fat ``.metallib``
    containers with native ``applegpu_*`` slices, and thin native GPU Mach-O blobs.
    Raises a descriptive ``ValueError`` for AIR-only ``.metallib`` bitcode libraries.

    Args:
        archive_path: Path to the ``.archive`` or ``.metallib`` file.
        arch: Optional GPU architecture slice (defaults to the unique ``applegpu_*`` slice).
        lipo: Optional path to ``metal-lipo``.

    Returns:
        Ordered tuple of extracted :class:`KernelBinary` objects.

    Raises:
        ValueError: If the file is missing, AIR-only, malformed, or lacks ``__compute``/``__text``.
    """
    path = Path(archive_path)
    if not path.is_file():
        raise ValueError(f"Archive file does not exist: {str(path)!r}")

    raw = path.read_bytes()
    if len(raw) < 4:
        raise ValueError(f"Archive file too small: {str(path)!r} (length={len(raw)})")

    if raw[:4] == MTLB_MAGIC:
        raise _air_only_error(path, [raw])

    le_magic = struct.unpack_from("<I", raw, 0)[0]
    if le_magic == MACHO_MAGIC_64:
        detected = _arch_from_macho_header(raw)
        if arch is not None:
            if detected is not None and arch != detected:
                raise ValueError(
                    f"Requested arch {arch!r} not in archive {str(path)!r} (available={[detected]})"
                )
            selected_arch = arch
        else:
            selected_arch = detected if detected is not None else "applegpu_unknown"
        return _extract_outer_macho(raw, selected_arch, str(path))

    be_magic = struct.unpack_from(">I", raw, 0)[0]
    if be_magic in (METAL_FAT_MAGIC, FAT_MAGIC, FAT_MAGIC_64):
        slices = _parse_fat_slices(raw)
        gpu_by_arch: Dict[str, bytes] = {}
        unknown_gpu_slices: List[_FatSlice] = []
        mtlb_blobs: List[bytes] = []

        for sl in slices:
            slice_bytes = raw[sl.offset : sl.offset + sl.size]
            if slice_bytes[:4] == MTLB_MAGIC or sl.cputype == CPU_TYPE_AIR64:
                if slice_bytes[:4] == MTLB_MAGIC:
                    mtlb_blobs.append(slice_bytes)
                continue
            if sl.cputype == CPU_TYPE_APPLEGPU:
                if sl.cpusubtype in _APPLEGPU_SUBTYPES:
                    gpu_by_arch[_APPLEGPU_SUBTYPES[sl.cpusubtype]] = slice_bytes
                else:
                    unknown_gpu_slices.append(sl)

        if not gpu_by_arch and not unknown_gpu_slices:
            if mtlb_blobs:
                raise _air_only_error(path, mtlb_blobs)
            raise ValueError(f"No applegpu_* slice found in {str(path)!r}")

        if lipo is None:
            if arch is not None and arch in gpu_by_arch:
                return _extract_outer_macho(gpu_by_arch[arch], arch, str(path))
            if not unknown_gpu_slices:
                selected_arch = _select_gpu_arch(list(gpu_by_arch.keys()), arch, str(path))
                return _extract_outer_macho(gpu_by_arch[selected_arch], selected_arch, str(path))

        selected_arch, outer_blob = _extract_outer_blob_with_lipo(path, arch, lipo)
        return _extract_outer_macho(outer_blob, selected_arch, str(path))

    if lipo is not None:
        selected_arch, outer_blob = _extract_outer_blob_with_lipo(path, arch, lipo)
        return _extract_outer_macho(outer_blob, selected_arch, str(path))

    raise ValueError(
        f"Unrecognized archive/metallib format in {str(path)!r} (magic={raw[:4]!r})"
    )


def list_kernels(
    archive_path: Union[Path, str],
    arch: Optional[str] = None,
    lipo: Optional[str] = None,
) -> Tuple[KernelEntry, ...]:
    """List all native GPU compute kernels in an ``MTLBinaryArchive`` or ``.metallib``.

    Args:
        archive_path: Path to the ``.archive`` or ``.metallib`` file.
        arch: Optional GPU architecture slice.
        lipo: Optional path to ``metal-lipo``.

    Returns:
        Ordered tuple of :class:`KernelEntry` summaries.
    """
    kernels = extract_kernels(archive_path, arch=arch, lipo=lipo)
    entries: List[KernelEntry] = []
    for item in kernels:
        display_name = item.name if item.name else f"kernel_{item.kernel_index}"
        entries.append(
            KernelEntry(
                index=item.kernel_index,
                name=display_name,
                arch=item.arch,
                text_bytes=len(item.text),
                main_offset=item.main_offset,
                symbols=item.symbols,
                sha256=item.sha256,
            )
        )
    return tuple(entries)


def extract_kernel(
    archive_path: Union[Path, str],
    arch: Optional[str] = None,
    lipo: Optional[str] = None,
    kernel: Optional[Union[str, int]] = None,
) -> KernelBinary:
    """Extract a single native GPU compute binary from an archive or ``.metallib``.

    Args:
        archive_path: Path to the ``.archive`` or ``.metallib`` file.
        arch: Optional GPU architecture slice (defaults to the unique ``applegpu_*`` slice).
        lipo: Optional path to ``metal-lipo``.
        kernel: Optional kernel name or zero-based index when selecting from a multi-kernel container.

    Returns:
        Extracted :class:`KernelBinary` containing ``__text`` bytes and symbol offsets.

    Raises:
        ValueError: If the archive is missing, AIR-only, malformed, has multiple kernels
            without ``kernel`` specified, or ``kernel`` does not match cleanly.
    """
    kernels = extract_kernels(archive_path, arch=arch, lipo=lipo)
    if kernel is None:
        if len(kernels) == 1:
            return kernels[0]
        available = ", ".join(
            f"{item.kernel_index}:{item.name if item.name else f'kernel_{item.kernel_index}'}"
            for item in kernels
        )
        raise ValueError(
            f"Archive {str(archive_path)!r} contains {len(kernels)} kernels ([{available}]); "
            "specify kernel index or name (--kernel or --all-kernels)"
        )

    if isinstance(kernel, int):
        if kernel < 0 or kernel >= len(kernels):
            raise ValueError(
                f"Kernel index {kernel} out of range for {str(archive_path)!r} (count={len(kernels)})"
            )
        return kernels[kernel]

    exact_matches: List[KernelBinary] = []
    for item in kernels:
        if item.name == kernel:
            exact_matches.append(item)
    if len(exact_matches) == 1:
        return exact_matches[0]
    if len(exact_matches) > 1:
        indices = [item.kernel_index for item in exact_matches]
        raise ValueError(
            f"Multiple kernels named {kernel!r} in {str(archive_path)!r} (indices={indices}); "
            "select by numeric index"
        )

    if kernel.isdigit():
        idx = int(kernel)
        if 0 <= idx < len(kernels):
            return kernels[idx]
        raise ValueError(
            f"Kernel index {idx} out of range for {str(archive_path)!r} (count={len(kernels)})"
        )

    available = ", ".join(
        f"{item.kernel_index}:{item.name if item.name else f'kernel_{item.kernel_index}'}"
        for item in kernels
    )
    raise ValueError(
        f"Kernel {kernel!r} not found in {str(archive_path)!r} (available=[{available}])"
    )
