# AGENTS.md

Instructions for AI coding agents working in `agx-disassembler`.

## Repository layout

- `src/agx_disasm/macho.py`: `MTLBinaryArchive`, `.metallib` (`MTLB`), fat slice, and nested 64-bit Mach-O (`__compute`/`__text`, `LC_SYMTAB`, metadata sections) extraction.
- `src/agx_disasm/flatbuffers.py`: Minimal stdlib read-only FlatBuffers table/vtable reader with strict bounds checks.
- `src/agx_disasm/metadata.py`: Pipeline metadata (`__GPU_METADATA`, `__GPU_LD_MD`, `__GPU_STATS_MD`, `__reflection`, `__descriptor`) and `_agc.main.constant_program` preamble decoding.
- `src/agx_disasm/isa/{base,g15s,g15g,g15d,g16g,g16s}.py`: `OpcodeSpec`/`IsaProfile` model, `applegpu_g15s` rules, and `applegpu_g15g`/`applegpu_g15d`/`applegpu_g16g`/`applegpu_g16s` profiles layered via `derive_profile(...)`.
- `src/agx_disasm/decoder.py`: Linear instruction decode, unknown-span coalescing, and branch-target boundary validation.
- `src/agx_disasm/cfg.py`: Basic blocks, dominators, and natural loop detection.
- `src/agx_disasm/dataflow.py`: 16-bit half-register def-use chains, liveness/register pressure, loop summaries, DOT, and JSON formatting.
- `src/agx_disasm/svg.py`: Pure-Python layered DAG SVG renderer for CFGs (loops, back-edges, forward skip edges, optional dataflow/stall annotations).
- `src/agx_disasm/scoreboard.py`: Async producer/wait tracking, barrier drains, and static stall summaries.
- `src/agx_disasm/stats.py`: Instruction and byte count histograms (`kind`, `mnemonic`, `subop`), functional mix ratios, and multi-kernel/corpus table and CSV summaries.
- `src/agx_disasm/diff.py`: Side-by-side static metric comparison between two kernels (metadata, instruction/loop mix with kind/mnemonic/subop granularity, liveness, and stalls).
- `src/agx_disasm/isadoc.py`: Markdown ISA reference renderer that re-decodes the committed probe corpus (`docs/data/isa_probes.json`) with the current ISA profiles (`analyze_probe_corpus`) and infers operand field layouts by bit-flipping real encodings. Renders named sections (`render_markdown_sections`) that the static HTML reference reuses.
- `src/agx_disasm/isasite.py` and `src/agx_disasm/site_assets/`: Static HTML reference (GitHub Pages) with one ARM-manual-style page per rule (bit-box encoding diagrams per form, field tables, examples, and provenance). The prose pages are converted from the Markdown sections, so edit their prose in `isadoc.py` only.
- `src/agx_disasm/cli.py`: `agx-disasm` CLI (`list`, `info`, `disasm`, `stats`, `diff`, `--summary`, `--counts`, `--svg`, `--out`, `--version`, and direct `.metal` compilation via `build/archive`, located by `--compiler PATH`, `AGX_ARCHIVE_BIN`, or the repository checkout). `main()` reports `ValueError`/`OSError` as a one-line `agx-disasm: error: ...` with exit code 1.
- `tools/archive.mm`: Native Metal compiler wrapper producing `MTLBinaryArchive` files.
- `probes/`: Differential probe families exporting `PROBES: Dict[str, Tuple[str, str]]`.
- `scripts/`: Setup, test, probe inspection, bit-diff, offline cross-compilation (`cross_compile.py`), cross-arch diff, and coverage scripts.
- `docs/`: Generated `isa.md` reference and its probe-byte corpus `data/isa_probes.json` (never edit `isa.md` by hand). The static HTML reference is not committed: `.github/workflows/pages.yml` renders it with `--site` and deploys it to GitHub Pages.
- `examples/`: Sample `.metal` inputs, outputs, and Python/shell usage scripts.
- `tests/`: `unittest` suite (offline unit tests and GPU-dependent integration checks).
- `CITATION.cff`: Citation metadata (archived with a DOI by Zenodo on each GitHub release).

## Scope and rules

- **Compute and MPP only:** Scope strictly to Apple GPU (AGX3) compute and matrix/MPP instructions. Do not build a general-purpose MSL decompiler, and ignore graphics/raster/texture/raytracing opcodes unless encountered in a target compute kernel.
- **Compile-only probing:** Compile `.metal` probes to `MTLBinaryArchive` and extract bytes. Never patch raw machine code back into a binary archive or execute patched kernels on the GPU without explicit user approval.
- **Empirical ground truth:** Prior art (`dougallj/applegpu`, Mesa Asahi `src/asahi`, `go-macos/metallib`) may be used for structural priors and naming, but every opcode, length rule, operand bitfield, metadata offset, and sync bit added to `src/agx_disasm/` must be verified by a reproducible differential probe in `probes/` and documented in `provenance`. Keep unverified bits explicit.
- **ISA rule ordering:** Matching in `src/agx_disasm/isa/g15s.py` is **first-match-wins**, so narrower masks must precede broader ones (e.g., `mov_imm32` before `mov_imm8`, `stop`/`get_sr` before `f16_alu`). Layer additional architectures via `derive_profile(...)`. After changing rules run `./scripts/gen_isa_docs.py` (and `--collect` after changing probes); `tests/test_isadoc.py` fails while `docs/isa.md` is stale.
- **Zero third-party Python dependencies:** Pure Python stdlib (`>=3.10`) only. Raise `ValueError` with named context on malformed inputs or Mach-O/FlatBuffers/ISA bounds errors.
- **Keep binaries and local paths out of git:** Never commit `.archive` or `.metallib` binaries, external corpora, or private/local hostnames and paths. Read external archives in-place via `--corpus` or `AGX_CORPUS_DIR`.
- **Do not commit automatically** unless asked.
- **Versioning:** `__version__` in `src/agx_disasm/__init__.py` is the single package version (read by `pyproject.toml`); keep `CITATION.cff` `version`/`date-released` in sync, and tag releases as `vX.Y.Z`. Pushing the tag runs `.github/workflows/release.yml`. The workflow fails unless the tag matches both versions; otherwise it tests, builds, and creates the GitHub release (archived with a DOI by Zenodo). Do not add a `CHANGELOG.md`; release notes are generated on the GitHub release.

## Toolchain and testing

- **Compile `tools/archive.mm` with `/usr/bin/clang++`** (Apple Clang), not Homebrew LLVM.
- **Never run `xcrun metal` without `--no-cache` or inside a sandbox**, because it can cache broken stubs in `/var/folders/.../T/xcrun_db`. `src/agx_disasm/macho.py` parses fat/Mach-O/`MTLB` containers directly in Python and locates `metal-lipo` via `AGX_METAL_LIPO`, `xcodebuild -showComponent MetalToolchain`, or mounted `MetalToolchain` cryptexes.
- **Offline vs GPU tests:** `tests/test_{macho,decoder,cfg,g15s,g15g,g15d,g16g,g16s,flatbuffers,metadata,scoreboard,diff,cli,svg,isadoc,isasite}.py` and the synthetic cases in `tests/test_dataflow.py` run completely offline without GPU access. Live probe compiles and `tests/test_integration.py` require host Metal GPU access.

## Commands

Run from the repository root:

```bash
# Build native archive compiler and set up offline .venv
./scripts/build_tools.sh

# Run full test suite (unit tests and local GPU integration checks)
./scripts/check.sh

# Compile and inspect a single probe
./scripts/probe.py --family probes.smoke --name empty --disasm --cfg

# Aligned byte and bit diff between probes
./scripts/diff_probes.py --family probes.smoke --names add_const_1,add_const_2

# Cross-compile probes offline for any applegpu_* slice via MetalToolchain (metal-tt)
./scripts/cross_compile.py --list-archs
./scripts/cross_compile.py --arch applegpu_g15g --all-families --skip-mpp --out /tmp/g15g

# Cross-generation diff against a remote Mac over SSH (or --dirs DIR_A DIR_B)
./scripts/diff_arches.py --all-families --remote <host> --quiet --show-diff

# Regenerate docs/isa.md after changing ISA rules (offline); --collect refreshes probe bytes (needs GPU) after changing probes
./scripts/gen_isa_docs.py
./scripts/gen_isa_docs.py --collect

# Render the static HTML reference offline (published on GitHub Pages)
./scripts/gen_isa_docs.py --site build/site

# Measure decode coverage across a directory of .archive files
./scripts/coverage.py --corpus /path/to/archives --glob '*.archive'

# CLI disassembly, instruction stats, compact summary, or side-by-side diff (accepts .archive, .metallib, or .metal)
.venv/bin/python -m agx_disasm disasm --summary path/to/kernel.metal
.venv/bin/python -m agx_disasm disasm --cfg --loops --dataflow --stalls --counts path/to/kernel.archive
.venv/bin/python -m agx_disasm disasm --svg --dataflow --stalls --out cfg.svg path/to/kernel.metal
.venv/bin/python -m agx_disasm stats --table path/to/corpus/
.venv/bin/python -m agx_disasm diff --by-subop path/to/a.metal path/to/b.metal
```

## Code conventions

- `@dataclass(frozen=True)` for model types; construct via keyword arguments.
- Operand decoders return `DecodedOperands` with `fields` labelling every read, write, and immediate (`dst`, sources `a`/`b`/`c`/`d` in assembly order, `src` for single-source moves, `data`/`base`/`idx` for memory, raw values like `ctrl` as `Immediate`); `tests/test_isadoc.py` enforces this.
- Closed enums as `Literal[...]` aliases (e.g., `OpcodeKind`).
- Google-style docstrings (`Args` / `Returns` / `Raises`).
- Plain, explicit Python: standard loops and `if` statements over nested comprehensions, no walrus (`:=`), no clever unpacking, and no `setdefault`/`dict.get` control-flow tricks.
- `unittest` test suite under `tests/`.

## Documentation style

User-facing text (`README.md`, `examples/README.md`, the prose that `src/agx_disasm/isadoc.py` and `src/agx_disasm/isasite.py` render into `docs/isa.md` and the static HTML reference, `provenance`/`note` strings, and CLI or script help) follows a dry technical style:

- Use descriptive headings, never questions or teasers, and put at least one sentence between a heading and its first subheading.
- Do not use em-dashes in prose; use commas, parentheses, colons, or separate sentences instead. The `—` placeholder for ignored bits in the `docs/isa.md` field tables (`IGNORED_ROLE`) is intentional.
- Keep one canonical term per concept (e.g., *instruction count histograms*, *Quick start*), and pair demonstratives with a noun (*This rule*, not *This*).
- Write *e.g.,* and *i.e.,* with a trailing comma, use the Oxford comma, and do not start a sentence with a numeral or an acronym.
- State mechanisms and measurements directly, without importance-signaling sentences, clichés, or anthropomorphism.
