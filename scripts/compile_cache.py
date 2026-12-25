"""Content-addressed Metal probe compilation and binary extraction cache."""

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agx_disasm.macho import KernelBinary, extract_kernel


CACHE_DIR = REPO_ROOT / ".cache"
ARCHIVE_BIN = REPO_ROOT / "build" / "archive"


def _env_fingerprint() -> str:
    """Return a fingerprint of the host macOS version, architecture, and archive compiler."""
    bin_hash = "missing"
    if ARCHIVE_BIN.is_file():
        bin_hash = hashlib.sha256(ARCHIVE_BIN.read_bytes()).hexdigest()[:16]
    return (
        f"macos={platform.mac_ver()[0]}"
        f"|kern={platform.version()}"
        f"|arch={platform.machine()}"
        f"|bin={bin_hash}"
    )


def cache_key(source: str, entry: str, msl: str, include_env: bool = True) -> str:
    """Return the content-addressed cache key for ``(source, entry, msl)``.

    When ``include_env`` is True (default), the host OS version, architecture,
    and ``build/archive`` binary hash are mixed into the key so toolchain or OS
    upgrades never silently reuse stale compiled archives.
    """
    payload_obj = {"entry": entry, "msl": msl, "source": source}
    if include_env:
        payload_obj["env"] = _env_fingerprint()
    payload = json.dumps(payload_obj, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compile_msl_archive(
    source: str,
    entry: str = "probe",
    msl: str = "4.0",
    name: str = "probe",
    no_cache: bool = False,
) -> Path:
    """Compile MSL source to an ``MTLBinaryArchive`` and return the cached archive path.

    Pass ``entry="*"`` to compile every kernel entry point into one multi-kernel archive.
    Pass ``no_cache=True`` to bypass an existing cached archive and recompile fresh bytes.
    """
    if not ARCHIVE_BIN.is_file():
        raise ValueError(
            f"Missing native archive compiler at {str(ARCHIVE_BIN)!r}; run ./scripts/build_tools.sh first"
        )

    key = cache_key(source, entry, msl)
    slot = CACHE_DIR / key
    archive_path = slot / "kernel.archive"
    if not no_cache and archive_path.is_file():
        return archive_path

    slot.mkdir(parents=True, exist_ok=True)
    metal_path = slot / "kernel.metal"
    metal_path.write_text(source, encoding="utf-8")
    tmp_archive = slot / "kernel.archive.tmp"
    if tmp_archive.exists():
        tmp_archive.unlink()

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
            str(tmp_archive),
            str(metal_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        if tmp_archive.exists():
            tmp_archive.unlink()
        raise ValueError(
            f"Failed to compile probe {name!r} (returncode={proc.returncode}): {proc.stderr.strip()}"
        )
    tmp_archive.replace(archive_path)
    return archive_path


def compile_msl(
    source: str,
    entry: str = "probe",
    msl: str = "4.0",
    name: str = "probe",
    no_cache: bool = False,
) -> KernelBinary:
    """Compile MSL source to an ``MTLBinaryArchive`` and return the extracted kernel.

    Results are cached under ``.cache/<key>/kernel.archive`` by ``(source, entry, msl)``
    plus the local host/compiler fingerprint so duplicate-source probes always load full
    metadata sections and kernel names from the canonical archive.

    Args:
        source: Metal Shading Language source code.
        entry: Compute kernel function name.
        msl: Metal language version (``"3.1"``, ``"3.2"``, or ``"4.0"``).
        name: Short label used in error messages.
        no_cache: If True, bypass existing cached archives and recompile cleanly.

    Returns:
        Extracted :class:`KernelBinary`.

    Raises:
        ValueError: If ``build/archive`` is missing or compilation/extraction fails.
    """
    archive_path = compile_msl_archive(
        source,
        entry=entry,
        msl=msl,
        name=name,
        no_cache=no_cache,
    )
    return extract_kernel(archive_path)
