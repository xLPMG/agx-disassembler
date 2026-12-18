"""Content-addressed Metal probe compilation and binary extraction cache."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agx_disasm.macho import KernelBinary, extract_kernel


CACHE_DIR = REPO_ROOT / ".cache"
ARCHIVE_BIN = REPO_ROOT / "build" / "archive"


def cache_key(source: str, entry: str, msl: str) -> str:
    """Return the content-addressed cache key for ``(source, entry, msl)``."""
    payload = json.dumps({"entry": entry, "msl": msl, "source": source}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compile_msl_archive(
    source: str,
    entry: str = "probe",
    msl: str = "4.0",
    name: str = "probe",
) -> Path:
    """Compile MSL source to an ``MTLBinaryArchive`` and return the cached archive path.

    Pass ``entry="*"`` to compile every kernel entry point into one multi-kernel archive.
    """
    if not ARCHIVE_BIN.is_file():
        raise ValueError(
            f"Missing native archive compiler at {str(ARCHIVE_BIN)!r}; run ./scripts/build_tools.sh first"
        )

    key = cache_key(source, entry, msl)
    slot = CACHE_DIR / key
    archive_path = slot / f"{name}.metal.archive"
    if archive_path.is_file():
        return archive_path

    slot.mkdir(parents=True, exist_ok=True)
    metal_path = slot / f"{name}.metal"
    metal_path.write_text(source, encoding="utf-8")

    entry_args = ["--entry", entry]
    if entry == "*":
        entry_args = ["--all-entries"]
    proc = subprocess.run(
        [
            str(ARCHIVE_BIN),
            *entry_args,
            "--msl",
            msl,
            "--out",
            str(archive_path),
            str(metal_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ValueError(
            f"Failed to compile probe {name!r} (returncode={proc.returncode}): {proc.stderr.strip()}"
        )
    return archive_path


def compile_msl(
    source: str,
    entry: str = "probe",
    msl: str = "4.0",
    name: str = "probe",
) -> KernelBinary:
    """Compile MSL source to an ``MTLBinaryArchive`` and return the extracted kernel.

    Results are cached under ``.cache/<key>/`` by ``(source, entry, msl)``.

    Args:
        source: Metal Shading Language source code.
        entry: Compute kernel function name.
        msl: Metal language version (``"3.1"``, ``"3.2"``, or ``"4.0"``).
        name: Short label used in metadata and error messages.

    Returns:
        Extracted :class:`KernelBinary`.

    Raises:
        ValueError: If ``build/archive`` is missing or compilation/extraction fails.
    """
    key = cache_key(source, entry, msl)
    slot = CACHE_DIR / key
    meta_path = slot / "meta.json"
    text_path = slot / "text.bin"
    archive_path = slot / f"{name}.metal.archive"

    if archive_path.is_file():
        binary = extract_kernel(archive_path)
        if not text_path.is_file():
            text_path.write_bytes(binary.text)
        if not meta_path.is_file():
            meta = {
                "arch": binary.arch,
                "main_offset": binary.main_offset,
                "symbols": binary.symbols,
                "sha256": binary.sha256,
                "source_path": binary.source_path,
                "entry": entry,
                "msl": msl,
                "name": name,
            }
            meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return binary

    if meta_path.is_file() and text_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        text = text_path.read_bytes()
        return KernelBinary(
            arch=meta["arch"],
            text=text,
            main_offset=meta["main_offset"],
            symbols=meta["symbols"],
            sha256=meta["sha256"],
            source_path=meta["source_path"],
        )

    archive_path = compile_msl_archive(source, entry=entry, msl=msl, name=name)
    binary = extract_kernel(archive_path)
    text_path.write_bytes(binary.text)
    meta = {
        "arch": binary.arch,
        "main_offset": binary.main_offset,
        "symbols": binary.symbols,
        "sha256": binary.sha256,
        "source_path": binary.source_path,
        "entry": entry,
        "msl": msl,
        "name": name,
    }
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return binary
