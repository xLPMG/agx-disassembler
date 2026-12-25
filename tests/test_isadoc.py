"""Unit tests for the generated Markdown ISA reference."""

from pathlib import Path
import unittest
from unittest import mock

from agx_disasm.cfg import build_cfg
from agx_disasm.dataflow import analyze_dataflow
from agx_disasm.decoder import decode
from agx_disasm.isa import G15S_ISA, DecodedOperands, Immediate, IsaProfile, OpcodeSpec, get_isa
from agx_disasm.isadoc import (
    FieldRange,
    ProbeKernel,
    dump_probe_corpus,
    format_bit_pattern,
    infer_field_forms,
    load_probe_corpus,
    render_isa_markdown,
    split_provenance,
)
from agx_disasm.macho import KernelBinary

REPO_ROOT = Path(__file__).resolve().parent.parent


def _kernel(main_hex: str, name: str = "k", arch: str = "applegpu_g15s") -> ProbeKernel:
    return ProbeKernel(
        family="probes.synthetic",
        name=name,
        entry="probe",
        arch=arch,
        sha256="unit-test",
        main=bytes.fromhex(main_hex),
    )


class IsaDocTests(unittest.TestCase):
    def test_bit_pattern_marks_fixed_and_free_bits_msb_first(self) -> None:
        text = format_bit_pattern(bytes.fromhex("0780"), bytes.fromhex("0400"))
        self.assertEqual(text, "bits    7..0      15..8\npattern .....100  0.......")

    def test_split_provenance_keeps_parenthesized_separators(self) -> None:
        items = split_provenance("probes.a (x; y + z) + probes.b; applegpu_g16s: diff")
        self.assertEqual(items, ["probes.a (x; y + z)", "probes.b", "applegpu_g16s: diff"])

    def test_corpus_round_trip_and_malformed_input(self) -> None:
        kernel = _kernel("0e000000")
        self.assertEqual(load_probe_corpus(dump_probe_corpus([kernel])), (kernel,))
        with self.assertRaises(ValueError):
            load_probe_corpus('{"format": 1, "kernels": [{"family": "probes.x"}]}')
        with self.assertRaises(ValueError):
            load_probe_corpus('{"format": 99, "kernels": []}')

    def test_render_attributes_examples_and_unknown_spans_to_rules(self) -> None:
        # fmul32 r5, r3, u12 (probes.mma coop_8), an undecodable span, then stop.
        markdown = render_isa_markdown([_kernel("598725190002" + "ffff" + "0e000000")])
        self.assertIn("| 1 | [`stop`](#rule-1) | stop | 4 | `ffffffff` / `0e000000` | 1 | 1 |  |", markdown)
        self.assertIn("598725190002", markdown)
        self.assertIn("f32_alu fmul32 r5, r3, u12", markdown)
        self.assertIn("# probes.synthetic:k", markdown)
        self.assertIn("| `applegpu_g15s` | `ffff` | 1 | 2 | `probes.synthetic:k` |", markdown)
        self.assertIn("- **Probe hits:** 1 instruction in 1 kernel", markdown)
        self.assertIn("(1 encoding)", markdown)

    def test_render_reports_unknown_spans_for_derived_arches(self) -> None:
        markdown = render_isa_markdown([_kernel("0e000000"), _kernel("ffff", name="bad", arch="applegpu_g16s")])
        self.assertIn("1 unknown span", markdown)
        self.assertIn("| `applegpu_g16s` | `ffff` | 1 | 2 | `probes.synthetic:bad` |", markdown)

    def test_render_overview_lists_arches_and_special_registers(self) -> None:
        # get_sr r0, tid.x; get_sr r2l, active_thread_index_in_simdgroup; get_sr r1l, sr0x96 (unnamed); stop.
        markdown = render_isa_markdown([_kernel("0ca01006" + "24951006" + "14961006" + "0e000000")])
        title = markdown.splitlines()[0]
        for arch in ("applegpu_g15s", "applegpu_g15g", "applegpu_g15d", "applegpu_g16g", "applegpu_g16s"):
            self.assertIn(arch, title)
        self.assertIn("| `0xa0` | `tid.x` | 1 | `probes.synthetic:k` |", markdown)
        self.assertIn("| `0x95` | `active_thread_index_in_simdgroup` | 1 | `probes.synthetic:k` |", markdown)
        self.assertIn("| `0x96` | unnamed (`sr0x96`) | 1 | `probes.synthetic:k` |", markdown)
        self.assertIn("| `0x82` | `lane_id` | 0 |  |", markdown)

    def test_render_rejects_mismatched_derived_provenance(self) -> None:
        base = IsaProfile(
            arch="base",
            opcodes=(
                OpcodeSpec(
                    name="stop",
                    mask=b"\xff\xff\xff\xff",
                    value=b"\x0e\x00\x00\x00",
                    length=4,
                    kind="stop",
                    provenance="base-prov",
                ),
            ),
        )
        derived = IsaProfile(
            arch="child",
            opcodes=(
                OpcodeSpec(
                    name="stop",
                    mask=b"\xff\xff\xff\xff",
                    value=b"\x0e\x00\x00\x00",
                    length=4,
                    kind="stop",
                    provenance="unrelated-prov",
                ),
            ),
        )
        profiles = {"base": base, "child": derived}
        with mock.patch("agx_disasm.isadoc.get_isa", side_effect=lambda arch: profiles[arch]):
            with self.assertRaises(ValueError):
                render_isa_markdown([], base_arch="base", derived_arches=("child",))

    def test_infer_field_forms_detects_width_count_reshaping(self) -> None:
        spec = [s for s in G15S_ISA.opcodes if s.name == "local_load"][0]
        # reg=r80l..r80h (16x2) reshapes to reg=r80 (32x1) when layout bits 48, 49, or 53 flip.
        forms = infer_field_forms(spec, G15S_ISA, [bytes.fromhex("6f0054a0980a490301000300")])
        self.assertEqual(len(forms), 1)
        roles_by_range = {(r.lo, r.hi): r.role for r in forms[0].ranges}
        self.assertEqual(roles_by_range[(48, 53)], "data.width")

    def test_infer_field_forms_recovers_mov_imm8_layout(self) -> None:
        spec = [s for s in G15S_ISA.opcodes if s.name == "mov_imm8"][0]
        # mov_imm8 r1, 0x2a (probes.basic mov_imm_42 shape) and its 16-bit-dst twin; duplicates collapse.
        forms = infer_field_forms(spec, G15S_ISA, [bytes.fromhex("1c2a"), bytes.fromhex("142a"), bytes.fromhex("1c2a")])
        self.assertEqual(len(forms), 1)
        self.assertEqual(forms[0].key, "mov_imm8 · 2 B · dst:r imm:imm")
        self.assertEqual(forms[0].encodings, 2)
        self.assertEqual(
            forms[0].ranges,
            (
                FieldRange(lo=0, hi=2, role="fixed"),
                FieldRange(lo=3, hi=3, role="dst.width"),
                FieldRange(lo=4, hi=7, role="dst[1..4]"),
                FieldRange(lo=8, hi=14, role="imm[0..6]"),
                FieldRange(lo=15, hi=15, role="fixed"),
            ),
        )

    def test_infer_field_forms_rejects_foreign_encoding(self) -> None:
        spec = [s for s in G15S_ISA.opcodes if s.name == "mov_imm8"][0]
        with self.assertRaises(ValueError):
            infer_field_forms(spec, G15S_ISA, [bytes.fromhex("0e000000")])

    def test_decoded_operands_reject_duplicate_field_labels(self) -> None:
        imm = Immediate(value=1, width=1)
        with self.assertRaises(ValueError):
            DecodedOperands(text="", fields=(("a", imm), ("a", imm)))

    def test_probe_decodes_label_every_operand(self) -> None:
        corpus = load_probe_corpus((REPO_ROOT / "docs" / "data" / "isa_probes.json").read_text(encoding="utf-8"))
        for kernel in corpus:
            profile = get_isa(kernel.arch)
            offset = 0
            while offset < len(kernel.main):
                matched = profile.match(kernel.main, offset)
                self.assertIsNotNone(matched, f"{kernel.label} @ {offset:#x}")
                spec, length = matched
                if spec.decode_operands is not None:
                    decoded = spec.decode_operands(kernel.main, offset)
                    self.assertIsInstance(decoded, DecodedOperands, spec.name)
                    self.assertTrue(decoded.fields, f"{spec.name} in {kernel.label} @ {offset:#x}")
                    labelled = [operand for _, operand in decoded.fields]
                    for operand in decoded.reads + decoded.writes + decoded.immediates:
                        self.assertIn(operand, labelled, f"{spec.name} in {kernel.label} @ {offset:#x}")
                offset += length

    def test_every_base_rule_has_a_summary(self) -> None:
        for spec in G15S_ISA.opcodes:
            self.assertTrue(spec.summary.strip(), f"Rule {spec.name!r} is missing a summary")

    def test_committed_reference_is_up_to_date(self) -> None:
        corpus = load_probe_corpus((REPO_ROOT / "docs" / "data" / "isa_probes.json").read_text(encoding="utf-8"))
        expected = render_isa_markdown(corpus)
        current = (REPO_ROOT / "docs" / "isa.md").read_text(encoding="utf-8")
        self.assertEqual(current, expected, "docs/isa.md is stale; run ./scripts/gen_isa_docs.py")

    def test_corpus_kernels_have_zero_unknowns_and_no_decoder_entry_live_in(self) -> None:
        corpus = load_probe_corpus((REPO_ROOT / "docs" / "data" / "isa_probes.json").read_text(encoding="utf-8"))
        # Path-insensitive CFG analysis sees one infeasible path in mov_imm32_b18_lo where
        # both branches of a structured if/else (each of which writes r0l) are skipped.
        known_cfg_infeasible = {"probes.high_regs:mov_imm32_b18_lo": (0,)}
        for kernel in corpus:
            kb = KernelBinary(
                name=kernel.entry,
                arch=kernel.arch,
                text=kernel.main,
                main_offset=0,
                symbols={"_agc.main": 0},
                sha256=kernel.sha256,
                source_path=kernel.label,
            )
            res = decode(kb)
            self.assertEqual(res.unknown_bytes, 0, f"{kernel.label} has unknown bytes")
            cfg = build_cfg(res)
            df = analyze_dataflow(cfg)
            expected_li = known_cfg_infeasible[kernel.label] if kernel.label in known_cfg_infeasible else ()
            self.assertEqual(
                df.blocks[cfg.entry].live_in,
                expected_li,
                f"Unexpected entry live_in in {kernel.label}",
            )
            if not any(insn.mnemonic == "local_store" for insn in res.instructions):
                written_spill: set[int] = set()
                for insn in res.instructions:
                    for reg in insn.reads:
                        if reg.file == "s":
                            for slot in reg.half_slots():
                                self.assertIn(
                                    slot,
                                    written_spill,
                                    f"Spill read {reg.format()} before write in {kernel.label} @ {insn.offset:#x}",
                                )
                    for reg in insn.writes:
                        if reg.file == "s":
                            for slot in reg.half_slots():
                                written_spill.add(slot)


if __name__ == "__main__":
    unittest.main()
