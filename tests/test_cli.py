"""CLI tests for disasm --dataflow, --dot, and --json flags."""

import contextlib
import io
import json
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

    def test_disasm_dataflow_output(self) -> None:
        out = self._run_cli(["disasm", "--dataflow", "dummy.archive"], self._mock_binary())
        self.assertIn("DATAFLOW SUMMARY:", out)
        self.assertIn("BLOCK LIVENESS:", out)
        self.assertIn("peak_regs=", out)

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
        self.assertIn("instructions", payload)
        self.assertIn("cfg", payload)
        self.assertIn("dataflow", payload)
        self.assertGreaterEqual(len(payload["instructions"]), 2)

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
        self.assertIn("waits=1", dot_out)
        self.assertIn("min_dist=0", dot_out)
        self.assertIn('color="orange"', dot_out)

        json_out = self._run_cli(["disasm", "--json", "stalls.archive"], binary)
        payload = json.loads(json_out)
        self.assertIn("scoreboard", payload)
        self.assertEqual(payload["scoreboard"]["high_stall_count"], 1)
        self.assertIsNotNone(payload["instructions"][1]["sync"])
        self.assertTrue(payload["instructions"][1]["sync"]["is_async_producer"])


if __name__ == "__main__":
    unittest.main()
