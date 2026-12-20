"""CLI tests for disasm --dataflow, --dot, --json, --summary, and .metal input handling."""

import contextlib
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from agx_disasm import cli
from agx_disasm.macho import KernelBinary, KernelEntry


class CliTests(unittest.TestCase):
    def _mock_binary(self) -> KernelBinary:
        # Verified applegpu_g15s instructions from test_g15s.py:
        code = bytes.fromhex(
            "1ca01006"  # 0x00: get_sr r1, tid.x (4B)
            "0c2a"      # 0x04: mov_imm8 r0, 0x2a (2B)
            "0e000000"  # 0x06: stop (4B)
        )
        return KernelBinary(
            arch="applegpu_g15s",
            text=code,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="abc123",
            source_path="synthetic.archive",
        )

    def _run_cli(self, argv: list[str], binary: KernelBinary) -> str:
        buf = io.StringIO()
        with patch("agx_disasm.cli.extract_kernel", return_value=binary):
            with contextlib.redirect_stdout(buf):
                rc = cli.main(argv)
        self.assertEqual(rc, 0)
        return buf.getvalue()

    def _run_cli_error(self, argv: list[str]) -> str:
        stderr_buf = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf):
            rc = cli.main(argv)
        self.assertEqual(rc, 1)
        message = stderr_buf.getvalue()
        self.assertTrue(message.startswith("agx-disasm: error: "), message)
        self.assertNotIn("Traceback", message)
        return message

    def test_disasm_dataflow_output(self) -> None:
        out = self._run_cli(["disasm", "--dataflow", "dummy.archive"], self._mock_binary())
        self.assertIn("insts=3 coverage=100.0%", out)
        self.assertIn("DATAFLOW SUMMARY:", out)
        self.assertIn("BLOCK LIVENESS:", out)
        self.assertIn("peak_regs=", out)

    def test_disasm_headers_report_decoded_insts_and_unknown_spans(self) -> None:
        code = bytes.fromhex(
            "1ca01006"  # get_sr r1, tid.x (4B)
            "fffefffe"  # unknown 4B span (0xfeff is unmatched)
            "0e000000"  # stop (4B)
        )
        binary = KernelBinary(
            arch="applegpu_g15s",
            text=code,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="unk123",
            source_path="partial.archive",
            name="partial",
        )
        plain = self._run_cli(["disasm", "partial.archive"], binary)
        self.assertIn("insts=2 ", plain)
        self.assertIn("unknown_spans=1", plain)

        cfg_out = self._run_cli(["disasm", "--cfg", "partial.archive"], binary)
        self.assertIn("insts=2 coverage=", cfg_out)
        self.assertIn("unknown_spans=1", cfg_out)
        self.assertIn("; CFG blocks=1 loops=0 insts=2 unknown_spans=1", cfg_out)
        self.assertIn("block_0x0000 (0x0000..0x000c, insts=2, unknown_spans=1,", cfg_out)

        sum_out = self._run_cli(["disasm", "--summary", "partial.archive"], binary)
        self.assertIn("code: 2 insts, 12B", sum_out)
        self.assertIn("unknown_spans=1", sum_out)
        self.assertNotIn("other=2", sum_out)

    def test_disasm_dot_and_dot_dataflow(self) -> None:
        out_plain = self._run_cli(["disasm", "--dot", "dummy.archive"], self._mock_binary())
        self.assertIn("digraph cfg {", out_plain)
        self.assertIn("bb_0x0000", out_plain)
        self.assertNotIn("peak_half=", out_plain)

        out_df = self._run_cli(["disasm", "--dot", "--dataflow", "dummy.archive"], self._mock_binary())
        self.assertIn("digraph cfg {", out_df)
        self.assertIn("peak_half=", out_df)

    def test_disasm_json_output(self) -> None:
        out = self._run_cli(["disasm", "--json", "dummy.archive"], self._mock_binary())
        payload = json.loads(out)
        self.assertEqual(payload["binary"]["arch"], "applegpu_g15s")
        self.assertEqual(payload["decode"]["unknown_bytes"], 0)
        self.assertEqual(payload["decode"]["kind_counts"], {"alu": 2, "stop": 1})
        self.assertEqual(payload["decode"]["mnemonic_counts"]["get_sr"], 1)
        self.assertEqual(payload["decode"]["subop_counts"]["stop"], 1)
        self.assertIn("instructions", payload)
        self.assertIn("cfg", payload)
        self.assertIn("dataflow", payload)
        self.assertGreaterEqual(len(payload["instructions"]), 2)

    def test_disasm_svg_and_out_flag(self) -> None:
        out_plain = self._run_cli(["disasm", "--svg", "dummy.archive"], self._mock_binary())
        self.assertIn("<svg xmlns=", out_plain)
        self.assertIn('id="bb_0x0000"', out_plain)
        self.assertNotIn("peak_half=", out_plain)

        out_df = self._run_cli(
            ["disasm", "--svg", "--dataflow", "dummy.archive"], self._mock_binary()
        )
        self.assertIn("<svg xmlns=", out_df)
        self.assertIn("peak_half=", out_df)

        # High stall coloring in SVG
        stall_code = bytes.fromhex(
            "1ca01006"                      # get_sr r1, tid.x
            "6710440000012000510100404600"  # device_load reg=r0
            "09b9150180c0"                  # fmul32.imm r0 (wait)
            "e700540001012100110000901100"  # device_store reg=r0
            "0e000000"                      # stop
        )
        stall_bin = KernelBinary(
            arch="applegpu_g15s",
            text=stall_code,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="stalls123",
            source_path="stalls.archive",
        )
        out_stalls = self._run_cli(["disasm", "--svg", "--stalls", "stalls.archive"], stall_bin)
        self.assertIn("high stall", out_stalls)
        self.assertIn('stroke="#ea580c"', out_stalls)

        # --out writes directly to file (creating nested parent dirs) and leaves stdout empty.
        with tempfile.TemporaryDirectory() as tmp:
            svg_path = Path(tmp) / "nested" / "cfg.svg"
            stdout = self._run_cli(
                ["disasm", "--svg", "--dataflow", "--out", str(svg_path), "dummy.archive"],
                self._mock_binary(),
            )
            self.assertEqual(stdout, "")
            written = svg_path.read_text(encoding="utf-8")
            self.assertIn("<svg xmlns=", written)
            self.assertIn("peak_half=", written)

            dot_path = Path(tmp) / "cfg.dot"
            stdout_dot = self._run_cli(
                ["disasm", "--dot", "--out", str(dot_path), "dummy.archive"],
                self._mock_binary(),
            )
            self.assertEqual(stdout_dot, "")
            self.assertIn("digraph cfg {", dot_path.read_text(encoding="utf-8"))

            # --out with --svg and multiple kernels must fail clearly.
            k0 = self._mock_binary()
            k1 = KernelBinary(
                arch="applegpu_g15s",
                text=self._mock_binary().text,
                main_offset=0,
                symbols={"_agc.main": 0},
                sha256="def456",
                source_path="multi.archive",
                name="kernel_b",
                kernel_index=1,
            )
            with patch("agx_disasm.cli.extract_kernels", return_value=(k0, k1)):
                self._run_cli_error(
                    ["disasm", "--all-kernels", "--svg", "--out", str(svg_path), "multi.archive"]
                )

        # Mutual exclusivity of --svg with --dot / --json / --summary
        stderr_buf = io.StringIO()
        for bad_argv in (
            ["disasm", "--svg", "--dot", "dummy.archive"],
            ["disasm", "--svg", "--json", "dummy.archive"],
            ["disasm", "--svg", "--summary", "dummy.archive"],
        ):
            with contextlib.redirect_stderr(stderr_buf):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main(bad_argv)
            self.assertEqual(ctx.exception.code, 2)

    def test_dot_and_json_mutually_exclusive(self) -> None:
        stderr_buf = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf):
            with self.assertRaises(SystemExit) as ctx:
                cli.main(["disasm", "--dot", "--json", "dummy.archive"])
        self.assertEqual(ctx.exception.code, 2)

    def test_list_and_multi_kernel_flags(self) -> None:
        entry0 = KernelEntry(
            index=0,
            name="kernel_a",
            arch="applegpu_g15s",
            text_bytes=10,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="deadbeef0000",
        )
        entry1 = KernelEntry(
            index=1,
            name="kernel_b",
            arch="applegpu_g15s",
            text_bytes=10,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="cafebabe1111",
        )
        buf = io.StringIO()
        with patch("agx_disasm.cli.list_kernels", return_value=(entry0, entry1)):
            with contextlib.redirect_stdout(buf):
                rc = cli.main(["list", "dummy.archive"])
        self.assertEqual(rc, 0)
        self.assertIn("[0] kernel_a", buf.getvalue())
        self.assertIn("[1] kernel_b", buf.getvalue())

        buf_json = io.StringIO()
        with patch("agx_disasm.cli.list_kernels", return_value=(entry0, entry1)):
            with contextlib.redirect_stdout(buf_json):
                rc = cli.main(["list", "--json", "dummy.archive"])
        self.assertEqual(rc, 0)
        listed = json.loads(buf_json.getvalue())
        self.assertEqual([item["name"] for item in listed], ["kernel_a", "kernel_b"])

        k0 = KernelBinary(
            arch="applegpu_g15s",
            text=self._mock_binary().text,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="aaa",
            source_path="multi.archive",
            name="kernel_a",
            kernel_index=0,
        )
        k1 = KernelBinary(
            arch="applegpu_g15s",
            text=self._mock_binary().text,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="bbb",
            source_path="multi.archive",
            name="kernel_b",
            kernel_index=1,
        )

        buf_sel = io.StringIO()
        with patch("agx_disasm.cli.extract_kernel", return_value=k1) as mock_extract:
            with contextlib.redirect_stdout(buf_sel):
                rc = cli.main(["info", "--kernel", "kernel_b", "multi.archive"])
        self.assertEqual(rc, 0)
        mock_extract.assert_called_once_with("multi.archive", arch=None, kernel="kernel_b")
        self.assertIn("name: kernel_b", buf_sel.getvalue())

        buf_all = io.StringIO()
        with patch("agx_disasm.cli.extract_kernels", return_value=(k0, k1)):
            with contextlib.redirect_stdout(buf_all):
                rc = cli.main(["disasm", "--all-kernels", "--json", "multi.archive"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf_all.getvalue())
        self.assertEqual(len(payload["kernels"]), 2)

    def test_info_metadata_and_disasm_preamble(self) -> None:
        from tests.test_metadata import _CONST_U32_PREAMBLE, _TG_1024B_GPU_MD, _TG_1024B_LD_MD

        code = _CONST_U32_PREAMBLE + bytes.fromhex("1ca01006" + "0c2a" + "0e000000")
        binary = KernelBinary(
            arch="applegpu_g15s",
            text=code,
            main_offset=64,
            symbols={"_agc.main.constant_program": 0, "_agc.main": 64},
            sha256="meta123",
            source_path="meta.archive",
            name="probe",
            metadata_sections={
                "__GPU_METADATA": _TG_1024B_GPU_MD,
                "__GPU_LD_MD": _TG_1024B_LD_MD,
            },
        )
        info_out = self._run_cli(["info", "meta.archive"], binary)
        self.assertIn("metadata:", info_out)
        self.assertIn("gpr_count: 3", info_out)
        self.assertIn("threadgroup_memory_bytes: 1024", info_out)
        self.assertIn("preamble: active=38B total=64B", info_out)

        pre_out = self._run_cli(["disasm", "--preamble", "meta.archive"], binary)
        self.assertIn("; preamble=_agc.main.constant_program", pre_out)
        self.assertIn("get_sr", pre_out)

        json_out = self._run_cli(["disasm", "--json", "meta.archive"], binary)
        payload = json.loads(json_out)
        self.assertIn("metadata", payload)
        self.assertIn("preamble", payload)
        self.assertEqual(payload["metadata"]["threadgroup_memory_bytes"], 1024)
        self.assertEqual(payload["preamble"]["active_bytes"], 38)

    def test_disasm_stalls_dot_and_json(self) -> None:
        code = bytes.fromhex(
            "1ca01006"                      # get_sr r1, tid.x
            "6710440000012000510100404600"  # device_load reg=r0
            "09b9150180c0"                  # fmul32.imm r0 (wait)
            "e700540001012100110000901100"  # device_store reg=r0
            "0e000000"                      # stop
        )
        binary = KernelBinary(
            arch="applegpu_g15s",
            text=code,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="stalls123",
            source_path="stalls.archive",
        )
        stalls_out = self._run_cli(["disasm", "--stalls", "stalls.archive"], binary)
        self.assertIn("SCOREBOARD / STALL SUMMARY:", stalls_out)
        self.assertIn("high_stalls=1", stalls_out)

        dot_out = self._run_cli(["disasm", "--dot", "--stalls", "stalls.archive"], binary)
        # The device_load waits on slot 1 (bit 12) and the fmul32.imm on its own wait code.
        self.assertIn("waits=2", dot_out)
        self.assertIn("min_dist=0", dot_out)
        self.assertIn('color="orange"', dot_out)

        json_out = self._run_cli(["disasm", "--json", "stalls.archive"], binary)
        payload = json.loads(json_out)
        self.assertIn("scoreboard", payload)
        self.assertEqual(payload["scoreboard"]["high_stall_count"], 1)
        self.assertIsNotNone(payload["instructions"][1]["sync"])
        self.assertTrue(payload["instructions"][1]["sync"]["is_async_producer"])

    def test_disasm_summary_output_and_exclusivity(self) -> None:
        from tests.test_metadata import _CONST_U32_PREAMBLE, _TG_1024B_GPU_MD, _TG_1024B_LD_MD

        code = _CONST_U32_PREAMBLE + bytes.fromhex(
            "1ca01006"                      # get_sr r1, tid.x
            "6710440000012000510100404600"  # device_load reg=r0
            "09b9150180c0"                  # fmul32.imm r0 (wait)
            "e700540001012100110000901100"  # device_store reg=r0
            "0e000000"                      # stop
        )
        binary = KernelBinary(
            arch="applegpu_g15s",
            text=code,
            main_offset=64,
            symbols={"_agc.main.constant_program": 0, "_agc.main": 64},
            sha256="sum123",
            source_path="summary.archive",
            name="my_kernel",
            metadata_sections={
                "__GPU_METADATA": _TG_1024B_GPU_MD,
                "__GPU_LD_MD": _TG_1024B_LD_MD,
            },
        )
        summary_out = self._run_cli(["disasm", "--summary", "summary.archive"], binary)
        self.assertIn("KERNEL: my_kernel (applegpu_g15s)", summary_out)
        self.assertIn("source: summary.archive", summary_out)
        self.assertIn("code: 5 insts", summary_out)
        self.assertIn("cfg: 1 block, 0 loops", summary_out)
        self.assertIn("preamble: active=38B / 64B (unknown=0B)", summary_out)
        self.assertIn("METADATA:", summary_out)
        self.assertIn("gprs=3", summary_out)
        self.assertIn("tg_mem=1024B", summary_out)
        self.assertIn("DATAFLOW:", summary_out)
        self.assertIn("SCOREBOARD / STALLS:", summary_out)
        self.assertIn("high_stalls=1", summary_out)
        self.assertIn("mnemonics:", summary_out)
        self.assertIn("device_load=1", summary_out)
        self.assertIn("subops:", summary_out)
        self.assertIn("f32_alu/fmul32.imm=1", summary_out)
        # Compact summary must not dump raw disassembled instructions.
        self.assertNotIn("reg=r0, base=u0:u1", summary_out)
        self.assertNotIn("0x0040:", summary_out)

        stderr_buf = io.StringIO()
        for bad_argv in (
            ["disasm", "--summary", "--json", "dummy.archive"],
            ["disasm", "--summary", "--dot", "dummy.archive"],
        ):
            with contextlib.redirect_stderr(stderr_buf):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main(bad_argv)
            self.assertEqual(ctx.exception.code, 2)

    def test_metal_input_compilation_dispatch_and_source_path(self) -> None:
        temp_paths_seen: list[Path] = []

        def fake_compile(
            metal_path: str,
            out_path: Path,
            entries: list[str] | None = None,
            msl: str = "4.0",
            compiler: str | None = None,
        ) -> Path:
            temp_paths_seen.append(Path(out_path))
            Path(out_path).write_bytes(b"placeholder")
            return Path(out_path)

        mock_bin = self._mock_binary()
        entry0 = KernelEntry(
            index=0,
            name="k_main",
            arch="applegpu_g15s",
            text_bytes=10,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="deadbeef0000",
        )

        buf_list = io.StringIO()
        with patch("agx_disasm.cli.compile_metal_archive", side_effect=fake_compile) as mock_comp:
            with patch("agx_disasm.cli.list_kernels", return_value=(entry0,)) as mock_list:
                with contextlib.redirect_stdout(buf_list):
                    rc = cli.main(["list", "demo.metal"])
        self.assertEqual(rc, 0)
        self.assertIn("[0] k_main", buf_list.getvalue())
        self.assertEqual(mock_comp.call_count, 1)
        _, kwargs = mock_comp.call_args
        self.assertIsNone(kwargs["entries"])
        self.assertEqual(kwargs["msl"], "4.0")
        self.assertIsNone(kwargs["compiler"])
        self.assertEqual(mock_list.call_count, 1)
        # Temporary directory and archive must be cleaned up after the command returns.
        self.assertFalse(temp_paths_seen[0].exists())

        buf_info = io.StringIO()
        with patch("agx_disasm.cli.compile_metal_archive", side_effect=fake_compile) as mock_comp:
            with patch("agx_disasm.cli.extract_kernel", return_value=mock_bin):
                with contextlib.redirect_stdout(buf_info):
                    rc = cli.main(
                        [
                            "info",
                            "--entry",
                            "k_a",
                            "--entry",
                            "k_b",
                            "--msl",
                            "3.2",
                            "--compiler",
                            "/opt/agx/archive",
                            "dir/demo.metal",
                        ]
                    )
        self.assertEqual(rc, 0)
        _, kwargs = mock_comp.call_args
        self.assertEqual(kwargs["entries"], ["k_a", "k_b"])
        self.assertEqual(kwargs["msl"], "3.2")
        self.assertEqual(kwargs["compiler"], "/opt/agx/archive")
        self.assertIn("source: dir/demo.metal", buf_info.getvalue())
        self.assertFalse(temp_paths_seen[1].exists())

        message = self._run_cli_error(["info", "--entry", "probe", "already_compiled.archive"])
        self.assertIn("--entry is only supported for .metal", message)

        # A missing compiler is reported with the --compiler hint instead of a traceback.
        with tempfile.TemporaryDirectory() as tmp:
            metal_file = Path(tmp) / "demo.metal"
            metal_file.write_text("kernel void k() {}\n", encoding="utf-8")
            message = self._run_cli_error(
                ["info", "--compiler", str(Path(tmp) / "missing_archive"), str(metal_file)]
            )
        self.assertIn("missing_archive", message)
        self.assertIn("not executable", message)

    def test_compile_metal_archive_command_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            metal_file = tmp_dir / "sample.metal"
            metal_file.write_text("kernel void foo() {}\n", encoding="utf-8")
            fake_bin = tmp_dir / "archive"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(fake_bin, 0o755)
            out_file = tmp_dir / "out.archive"

            # Missing source file raises ValueError
            with self.assertRaises(ValueError):
                cli.compile_metal_archive(tmp_dir / "missing.metal", out_file, compiler=fake_bin)

            # Unsupported MSL version raises ValueError
            with self.assertRaises(ValueError):
                cli.compile_metal_archive(metal_file, out_file, msl="2.4", compiler=fake_bin)

            # Invalid AGX_ARCHIVE_BIN raises ValueError
            with patch.dict(os.environ, {"AGX_ARCHIVE_BIN": str(tmp_dir / "nope")}):
                with self.assertRaises(ValueError):
                    cli.find_archive_compiler()

            # Default entries=None passes --all-entries
            ok_proc = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
            with patch("agx_disasm.cli.subprocess.run", return_value=ok_proc) as mock_run:
                cli.compile_metal_archive(metal_file, out_file, compiler=fake_bin)
            called_cmd = mock_run.call_args[0][0]
            self.assertIn("--all-entries", called_cmd)
            self.assertNotIn("--entry", called_cmd)
            self.assertIn("--msl", called_cmd)
            self.assertIn("4.0", called_cmd)

            # Explicit entries passes repeated --entry
            with patch("agx_disasm.cli.subprocess.run", return_value=ok_proc) as mock_run:
                cli.compile_metal_archive(
                    metal_file,
                    out_file,
                    entries=["k1", "k2"],
                    msl="3.1",
                    compiler=fake_bin,
                )
            called_cmd = mock_run.call_args[0][0]
            self.assertNotIn("--all-entries", called_cmd)
            self.assertEqual(
                called_cmd,
                [
                    str(fake_bin),
                    "--entry",
                    "k1",
                    "--entry",
                    "k2",
                    "--msl",
                    "3.1",
                    "--out",
                    str(out_file),
                    str(metal_file),
                ],
            )

            # Compiler failure surfaces stderr in ValueError
            fail_proc = subprocess.CompletedProcess(
                args=[], returncode=4, stdout="", stderr="error: undeclared identifier"
            )
            with patch("agx_disasm.cli.subprocess.run", return_value=fail_proc):
                with self.assertRaises(ValueError) as ctx:
                    cli.compile_metal_archive(metal_file, out_file, compiler=fake_bin)
            self.assertIn("undeclared identifier", str(ctx.exception))

    def test_diff_subcommand_text_json_and_metal_dispatch(self) -> None:
        bin_a = self._mock_binary()
        bin_b = KernelBinary(
            arch="applegpu_g15s",
            text=bytes.fromhex(
                "1ca01006"
                "6710440000012000510100404600"
                "09b9150180c0"
                "e700540001012100110000901100"
                "0e000000"
            ),
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="def456",
            source_path="cand.archive",
            name="cand",
        )

        buf_txt = io.StringIO()
        with patch("agx_disasm.cli.extract_kernel", side_effect=[bin_a, bin_b]) as mock_ext:
            with contextlib.redirect_stdout(buf_txt):
                rc = cli.main(
                    [
                        "diff",
                        "--arch-a",
                        "applegpu_g15s",
                        "--arch-b",
                        "applegpu_g16s",
                        "--kernel-a",
                        "0",
                        "--kernel-b",
                        "cand",
                        "base.archive",
                        "cand.archive",
                    ]
                )
        self.assertEqual(rc, 0)
        self.assertEqual(mock_ext.call_count, 2)
        self.assertEqual(
            mock_ext.call_args_list[0].kwargs,
            {"arch": "applegpu_g15s", "kernel": "0"},
        )
        self.assertEqual(
            mock_ext.call_args_list[1].kwargs,
            {"arch": "applegpu_g16s", "kernel": "cand"},
        )
        out_txt = buf_txt.getvalue()
        self.assertIn("KERNEL DIFF:", out_txt)
        self.assertIn("instructions", out_txt)
        self.assertIn("+2 (+66.7%)", out_txt)

        def fake_compile(
            metal_path: str,
            out_path: Path,
            entries: list[str] | None = None,
            msl: str = "4.0",
            compiler: str | None = None,
        ) -> Path:
            Path(out_path).write_bytes(b"placeholder")
            return Path(out_path)

        buf_json = io.StringIO()
        with patch("agx_disasm.cli.compile_metal_archive", side_effect=fake_compile) as mock_comp:
            with patch("agx_disasm.cli.extract_kernel", side_effect=[bin_a, bin_b]):
                with contextlib.redirect_stdout(buf_json):
                    rc = cli.main(
                        [
                            "diff",
                            "--entry-a",
                            "k_a",
                            "--entry-b",
                            "k_b",
                            "--msl",
                            "3.2",
                            "--compiler",
                            "/opt/agx/archive",
                            "--json",
                            "a.metal",
                            "b.metal",
                        ]
                    )
        self.assertEqual(rc, 0)
        self.assertEqual(mock_comp.call_count, 2)
        self.assertEqual(mock_comp.call_args_list[0].kwargs["entries"], ["k_a"])
        self.assertEqual(mock_comp.call_args_list[1].kwargs["entries"], ["k_b"])
        self.assertEqual(mock_comp.call_args_list[0].kwargs["msl"], "3.2")
        self.assertEqual(mock_comp.call_args_list[0].kwargs["compiler"], "/opt/agx/archive")
        self.assertEqual(mock_comp.call_args_list[1].kwargs["compiler"], "/opt/agx/archive")
        payload = json.loads(buf_json.getvalue())
        self.assertEqual(payload["a"]["source_path"], "a.metal")
        self.assertEqual(payload["b"]["source_path"], "b.metal")
        self.assertGreater(len(payload["deltas"]), 5)

        # --by-mnemonic and --by-subop flags
        buf_mnem = io.StringIO()
        with patch("agx_disasm.cli.extract_kernel", side_effect=[bin_a, bin_b]):
            with contextlib.redirect_stdout(buf_mnem):
                rc = cli.main(["diff", "--by-mnemonic", "base.archive", "cand.archive"])
        self.assertEqual(rc, 0)
        self.assertIn("[mnemonics]", buf_mnem.getvalue())
        self.assertIn("device_load", buf_mnem.getvalue())

        buf_sub = io.StringIO()
        with patch("agx_disasm.cli.extract_kernel", side_effect=[bin_a, bin_b]):
            with contextlib.redirect_stdout(buf_sub):
                rc = cli.main(["diff", "--by-subop", "--json", "base.archive", "cand.archive"])
        self.assertEqual(rc, 0)
        sub_payload = json.loads(buf_sub.getvalue())
        self.assertEqual(sub_payload["granularity"], "subop")
        self.assertTrue(
            any(
                d["section"] == "subops" and d["name"] == "f32_alu/fmul32.imm"
                for d in sub_payload["deltas"]
            )
        )

        # --by-mnemonic and --by-subop are mutually exclusive
        stderr_buf = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf):
            with self.assertRaises(SystemExit) as ctx:
                cli.main(["diff", "--by-mnemonic", "--by-subop", "a.archive", "b.archive"])
        self.assertEqual(ctx.exception.code, 2)

    def test_disasm_counts_and_stats_subcommand(self) -> None:
        code = bytes.fromhex(
            "1ca01006"                      # get_sr r1, tid.x
            "6710440000012000510100404600"  # device_load reg=r0
            "09b9150180c0"                  # f32_alu fmul32.imm r0
            "e700540001012100110000901100"  # device_store reg=r0
            "0e000000"                      # stop
        )
        binary = KernelBinary(
            arch="applegpu_g15s",
            text=code,
            main_offset=0,
            symbols={"_agc.main": 0},
            sha256="cnt123",
            source_path="counts.archive",
            name="count_kern",
        )

        # Composable disasm --cfg --counts
        cfg_counts = self._run_cli(["disasm", "--cfg", "--counts", "counts.archive"], binary)
        self.assertIn("; CFG blocks=1 loops=0 insts=5", cfg_counts)
        self.assertIn("INSTRUCTION COUNTS: count_kern (applegpu_g15s)", cfg_counts)
        self.assertIn("f32_alu/fmul32.imm", cfg_counts)

        # Standalone disasm --counts
        only_counts = self._run_cli(["disasm", "--counts", "counts.archive"], binary)
        self.assertIn("INSTRUCTION COUNTS: count_kern", only_counts)
        self.assertIn("BY SUBOP:", only_counts)

        # stats subcommand with --group, --top, --loops-only, --json
        stats_sub = self._run_cli(
            ["stats", "--group", "subop", "--top", "2", "counts.archive"],
            binary,
        )
        self.assertNotIn("BY KIND:", stats_sub)
        self.assertIn("BY SUBOP:", stats_sub)
        self.assertIn("... (3 more omitted)", stats_sub)

        stats_loops = self._run_cli(["stats", "--loops-only", "counts.archive"], binary)
        self.assertIn("LOOP INSTRUCTION COUNTS (0): none", stats_loops)

        stats_json = self._run_cli(["stats", "--json", "counts.archive"], binary)
        payload = json.loads(stats_json)
        self.assertEqual(payload["label"], "count_kern")
        self.assertEqual(payload["kernel"]["decoded_instructions"], 5)
        self.assertEqual(payload["kernel"]["subop_counts"]["f32_alu/fmul32.imm"], 1)

        # Multi-kernel stats --all-kernels --json includes aggregate
        buf_all = io.StringIO()
        with patch("agx_disasm.cli.extract_kernels", return_value=(binary, self._mock_binary())):
            with contextlib.redirect_stdout(buf_all):
                rc = cli.main(["stats", "--all-kernels", "--json", "multi.archive"])
        self.assertEqual(rc, 0)
        multi_payload = json.loads(buf_all.getvalue())
        self.assertEqual(multi_payload["kernel_count"], 2)
        self.assertEqual(len(multi_payload["kernels"]), 2)
        self.assertEqual(multi_payload["aggregate"]["decoded_instructions"], 8)

        # Multi-kernel stats --all-kernels --table and --no-aggregate
        buf_tbl = io.StringIO()
        with patch("agx_disasm.cli.extract_kernels", return_value=(binary, self._mock_binary())):
            with contextlib.redirect_stdout(buf_tbl):
                rc = cli.main(
                    ["stats", "--all-kernels", "--table", "--group", "kind", "multi.archive"]
                )
        self.assertEqual(rc, 0)
        self.assertIn("KERNEL INSTRUCTION TABLE (2 kernels):", buf_tbl.getvalue())
        self.assertIn("AGGREGATE INSTRUCTION COUNTS (2 kernels):", buf_tbl.getvalue())

        # Directory expansion with --glob and --csv
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "k1.archive").write_bytes(b"a")
            (tmp_dir / "k2.archive").write_bytes(b"b")
            buf_csv = io.StringIO()
            with patch(
                "agx_disasm.cli.extract_kernel",
                side_effect=[binary, self._mock_binary()],
            ):
                with contextlib.redirect_stdout(buf_csv):
                    rc = cli.main(["stats", "--csv", "--glob", "*.archive", str(tmp_dir)])
            self.assertEqual(rc, 0)
            rows = list(csv.DictReader(io.StringIO(buf_csv.getvalue())))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["insts"], "5")
            self.assertEqual(rows[1]["insts"], "3")

            empty_dir = tmp_dir / "empty"
            empty_dir.mkdir()
            self._run_cli_error(["stats", "--table", str(empty_dir)])

        # Mutual exclusivity of --table, --csv, --json
        stderr_buf = io.StringIO()
        for bad_argv in (
            ["stats", "--table", "--csv", "counts.archive"],
            ["stats", "--csv", "--json", "counts.archive"],
        ):
            with contextlib.redirect_stderr(stderr_buf):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main(bad_argv)
            self.assertEqual(ctx.exception.code, 2)

        message = self._run_cli_error(["stats", "--top", "0", "counts.archive"])
        self.assertIn("--top must be a positive integer", message)


if __name__ == "__main__":
    unittest.main()
