"""Offline unit tests for verification scripts in scripts/."""

import argparse
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from agx_disasm.macho import CPU_TYPE_APPLEGPU, KernelBinary, MetallibInfo
from tests.test_macho import (
    _build_fat_container,
    _build_synthetic_ld_md,
    _build_synthetic_macho,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import compile_cache  # noqa: E402
import coverage  # noqa: E402
import cross_compile  # noqa: E402
import diff_arches  # noqa: E402


def _make_archive_bytes(kernels: list[tuple[str, bytes, int]]) -> bytes:
    """Build a synthetic fat applegpu_g15s archive containing one or more kernels."""
    inner_blobs: list[bytes] = []
    for kname, text, main_off in kernels:
        syms = [("_agc.main", 1, main_off)]
        if main_off > 0:
            syms.insert(0, ("_agc.main.constant_program", 1, 0))
        inner_blobs.append(
            _build_synthetic_macho(
                sections={
                    "__text": text,
                    "__GPU_LD_MD": _build_synthetic_ld_md(kname),
                },
                symbols=syms,
            )
        )
    outer = _build_synthetic_macho(
        sections={"__compute": b"".join(inner_blobs)},
        symbols=[],
        cputype=CPU_TYPE_APPLEGPU,
        cpusubtype=0x1A3,
    )
    return _build_fat_container([(CPU_TYPE_APPLEGPU, 0x1A3, outer)])


class ScriptTests(unittest.TestCase):
    def test_compile_cache_duplicate_source_preserves_metadata_and_key_tracks_binary(self) -> None:
        archive_bytes = _make_archive_bytes([("probe", bytes.fromhex("0e000000"), 0)])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_bin = tmp_path / "archive"
            fake_bin.write_bytes(b"binary-v1")
            cache_dir = tmp_path / "cache"
            calls = []

            def fake_run(cmd, **_kwargs):
                calls.append(cmd)
                out_idx = cmd.index("--out") + 1
                Path(cmd[out_idx]).write_bytes(archive_bytes)
                return mock.Mock(returncode=0, stderr="")

            with (
                mock.patch.object(compile_cache, "CACHE_DIR", cache_dir),
                mock.patch.object(compile_cache, "ARCHIVE_BIN", fake_bin),
                mock.patch.object(compile_cache.subprocess, "run", side_effect=fake_run),
            ):
                k1 = compile_cache.cache_key("kernel void probe() {}", "probe", "4.0")
                b1 = compile_cache.compile_msl("kernel void probe() {}", name="first_name")
                b2 = compile_cache.compile_msl("kernel void probe() {}", name="second_name")
                self.assertEqual(len(calls), 1)
                self.assertEqual(b1.name, "probe")
                self.assertEqual(b2.name, "probe")
                self.assertIn("__GPU_LD_MD", b1.metadata_sections)
                self.assertIn("__GPU_LD_MD", b2.metadata_sections)
                self.assertTrue((cache_dir / k1 / "kernel.archive").is_file())

                # --no-cache must invoke the compiler even on a cache hit.
                b3 = compile_cache.compile_msl(
                    "kernel void probe() {}", name="third_name", no_cache=True
                )
                self.assertEqual(len(calls), 2)
                self.assertEqual(b3.name, "probe")

                # Rebuilding build/archive must change the local cache key, while include_env=False
                # remains stable for remote cache paths.
                k_remote_1 = compile_cache.cache_key(
                    "kernel void probe() {}", "probe", "4.0", include_env=False
                )
                fake_bin.write_bytes(b"binary-v2")
                k2 = compile_cache.cache_key("kernel void probe() {}", "probe", "4.0")
                k_remote_2 = compile_cache.cache_key(
                    "kernel void probe() {}", "probe", "4.0", include_env=False
                )
                self.assertNotEqual(k1, k2)
                self.assertEqual(k_remote_1, k_remote_2)

    def test_cross_compile_deduplicates_file_stems_and_filters_compute_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            f1 = tmp_path / "01_add" / "kernel.metal"
            f2 = tmp_path / "02_loop" / "kernel.metal"
            f3 = tmp_path / "nested" / "01_add" / "kernel.metal"
            for fpath in (f1, f2, f3):
                fpath.parent.mkdir(parents=True, exist_ok=True)
                fpath.write_text("kernel void probe() {}\n", encoding="utf-8")

            ns = argparse.Namespace(
                all_families=False,
                family=None,
                names=None,
                skip_mpp=False,
                all_entries=False,
                entry="probe",
                msl="4.0",
                files=[str(f1), str(f2), str(f3)],
            )
            jobs, skipped = cross_compile._collect_jobs(ns)
            self.assertEqual(skipped, 0)
            out_names = [job.out_name for job in jobs]
            self.assertEqual(len(set(out_names)), 3)
            self.assertEqual(
                out_names,
                ["01_add__kernel.archive", "02_loop__kernel.archive", "01_add__kernel_2.archive"],
            )

        info = MetallibInfo(
            file_size=128,
            function_names=("vert_main", "frag_main", "comp_a", "comp_b", "untyped_fn"),
            function_types={"vert_main": 0, "frag_main": 1, "comp_a": 2, "comp_b": 2},
        )
        self.assertEqual(
            cross_compile._select_compute_entries(info),
            ("comp_a", "comp_b", "untyped_fn"),
        )
        only_gfx = MetallibInfo(
            file_size=128,
            function_names=("vert_main", "frag_main"),
            function_types={"vert_main": 0, "frag_main": 1},
        )
        self.assertEqual(cross_compile._select_compute_entries(only_gfx), ())

    def test_diff_arches_empty_dirs_quiet_preamble_name_pairing_and_bad_kernel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dir_a = tmp_path / "a"
            dir_b = tmp_path / "b"
            dir_a.mkdir()
            dir_b.mkdir()

            # Empty --dirs must exit non-zero instead of reporting 0/0 identical.
            with mock.patch.object(sys, "argv", ["diff_arches.py", "--dirs", str(dir_a), str(dir_b)]):
                with self.assertRaises(SystemExit):
                    diff_arches.main()

            # Reversed multi-kernel order must pair by kernel name (identical 2/2).
            k_a_code = bytes.fromhex("0e000000")
            k_b_code = bytes.fromhex("1ca010060e000000")
            (dir_a / "multi.archive").write_bytes(
                _make_archive_bytes([("k_a", k_a_code, 0), ("k_b", k_b_code, 0)])
            )
            (dir_b / "multi.archive").write_bytes(
                _make_archive_bytes([("k_b", k_b_code, 0), ("k_a", k_a_code, 0)])
            )
            buf = io.StringIO()
            with (
                mock.patch.object(
                    sys, "argv", ["diff_arches.py", "--dirs", str(dir_a), str(dir_b), "--quiet"]
                ),
                contextlib.redirect_stdout(buf),
            ):
                rc = diff_arches.main()
            self.assertEqual(rc, 0)
            self.assertIn("identical _agc.main: 2/2", buf.getvalue())

            # Unknown preamble bytes must surface under --quiet and return exit code 1.
            bad_pre = bytes.fromhex("fffe0000") + bytes.fromhex("0e000000")
            (dir_a / "pre_unk.archive").write_bytes(_make_archive_bytes([("probe", bad_pre, 4)]))
            (dir_b / "pre_unk.archive").write_bytes(_make_archive_bytes([("probe", bad_pre, 4)]))
            buf2 = io.StringIO()
            with (
                mock.patch.object(
                    sys, "argv", ["diff_arches.py", "--dirs", str(dir_a), str(dir_b), "--quiet"]
                ),
                contextlib.redirect_stdout(buf2),
            ):
                rc2 = diff_arches.main()
            self.assertEqual(rc2, 1)
            self.assertIn("pre_unk.archive", buf2.getvalue())
            self.assertIn("preamble_unknown", buf2.getvalue())

        # _analyze_binary must catch per-kernel ValueError (e.g., malformed FlatBuffers metadata).
        bad_bin = KernelBinary(
            arch="applegpu_g15s",
            text=bytes.fromhex("0e000000"),
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="badmd",
            source_path="bad.archive",
            name="bad_kernel",
            metadata_sections={"__GPU_METADATA": b"\x01\x02"},
        )
        side = diff_arches._analyze_binary(bad_bin, isa=None)
        self.assertIsNone(side.result)
        self.assertTrue(bool(side.error))

    def test_coverage_handles_multi_kernel_archives_and_skips_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Subdirectory matching '*.archive' must be ignored, not crash.
            (tmp_path / "subdir.archive").mkdir()
            (tmp_path / "multi.archive").write_bytes(
                _make_archive_bytes(
                    [
                        ("k_one", bytes.fromhex("0e000000"), 0),
                        ("k_two", bytes.fromhex("1ca010060e000000"), 0),
                    ]
                )
            )
            buf = io.StringIO()
            with (
                mock.patch.object(sys, "argv", ["coverage.py", "--corpus", str(tmp_path)]),
                contextlib.redirect_stdout(buf),
            ):
                rc = coverage.main()
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("multi.archive:k_one", out)
            self.assertIn("multi.archive:k_two", out)
            self.assertIn("Total archives=1 kernels=2", out)


if __name__ == "__main__":
    unittest.main()
