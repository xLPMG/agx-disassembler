# agx-disassembler

[![DOI](https://zenodo.org/badge/github/1501992925.svg)](https://doi.org/10.5281/zenodo.25418150)

`agx-disasm` disassembles compiled GPU compute and matrix kernels for the Apple9 GPU family (M3 and M4 series, AGX3 instruction set). It reads Metal `MTLBinaryArchive` (`.archive`) and native `.metallib` files and runs static control-flow graph (CFG), loop, register-pressure, and async stall analyses. The tool is written in pure Python 3.10+ and has no third-party dependencies.

The generated [ISA reference (`docs/isa.md`)](https://github.com/xLPMG/agx-disassembler/blob/main/docs/isa.md) documents every verified opcode rule with its inferred bitfield layout, example encodings, provenance, and known gaps. The [static HTML reference](https://xlpmg.github.io/agx-disassembler/) presents the same content with one page per opcode rule and a bit-box encoding diagram for each inferred form.

## Supported devices

`agx-disasm` supports the Mac GPUs of the **Apple9 family (M3 and M4 series)**, which share the AGX3 instruction set. The older Apple7 and Apple8 GPUs (M1 and M2) and the newer Apple10 GPUs (M5) use different instruction encodings and are not supported.

Support depends on the native `applegpu_*` slice that Metal compiles for a GPU rather than on the exact chip. Hardware verification covers every probe kernel, including kernels that use MetalPerformancePrimitives (MPP). Offline verification with `metal-tt` covers only the non-MPP probes, because offline compilation cannot lower MPP code.

| Chip | Metal slice | GPU family | Status |
| --- | --- | --- | --- |
| M1, M1 Pro, M1 Max, M1 Ultra | `applegpu_g13*` | Apple7 | ❌ Not supported |
| M2, M2 Pro, M2 Max, M2 Ultra | `applegpu_g14*` | Apple8 | ❌ Not supported |
| M3 | `applegpu_g15g` | Apple9 | 🟡 Supported (unverified on hardware; non-MPP probes verified offline) |
| M3 Pro | `applegpu_g15s` | Apple9 | ✅ Verified (hardware; reference profile) |
| M3 Max | `applegpu_g15s` | Apple9 | 🟡 Supported (unverified on hardware; shares `g15s`) |
| M3 Ultra | `applegpu_g15d` | Apple9 | 🟡 Supported (unverified on hardware; non-MPP probes verified offline) |
| M4 | `applegpu_g16g` | Apple9 | ✅ Verified (hardware) |
| M4 Pro | `applegpu_g16s` | Apple9 | 🟡 Supported (unverified on hardware; shares `g16s`) |
| M4 Max | `applegpu_g16s` | Apple9 | ✅ Verified (hardware) |
| M5 family | `applegpu_g17*` | Apple10 | ❌ Not supported |
| A-series (iPhone, iPad) | `applegpu_g*p` | Various | ❌ Not supported |

- ✅ **Verified (hardware):** the slice is registered, and every `probes/` kernel (including MPP kernels) compiled on that hardware decodes completely.
- 🟡 **Supported (unverified on hardware):** the slice is registered but has not been tested on that specific Mac. Either the chip uses the same slice as a hardware-verified chip (the Metal toolchain defines no separate slice for it), or `scripts/cross_compile.py` verified the offline non-MPP probe set (332 non-MPP probes at the time of `metal-tt` verification; MPP-only rules `alu_17` and `exec_ctrl` remain inherited without verification on those slices).
- ❌ **Not supported:** the slice is not registered, so `agx-disasm` rejects it.

## Installation

Install the `agx-disasm` command and the `agx_disasm` Python package (Python 3.10+, no third-party dependencies) with pip:

```bash
pip install git+https://github.com/xLPMG/agx-disassembler.git
agx-disasm --version
```

Disassembly of `.archive` and `.metallib` files works on any operating system. Passing `.metal` source files directly also requires the native compiler wrapper `build/archive`. The wrapper compiles through the Metal runtime, so it needs a Mac with a supported GPU and the Xcode Command Line Tools. Build it in a clone of this repository with `./scripts/build_tools.sh` (see [Quick start](#quick-start)). Commands run inside that clone find the wrapper automatically; elsewhere, pass `--compiler PATH` or set the `AGX_ARCHIVE_BIN` environment variable:

```bash
agx-disasm info --compiler ~/agx-disassembler/build/archive kernel.metal
export AGX_ARCHIVE_BIN=~/agx-disassembler/build/archive
```

## Quick start

From a clone of this repository, build the native compiler wrapper `build/archive` (`.metal` to `MTLBinaryArchive`) and set up `.venv/`:

```bash
./scripts/build_tools.sh
```

Inspect a `.metal` kernel directly, or pass a prebuilt `.archive` or `.metallib` file:

```bash
.venv/bin/python -m agx_disasm info examples/01_add_const/kernel.metal
.venv/bin/python -m agx_disasm disasm --summary examples/01_add_const/kernel.metal
.venv/bin/python -m agx_disasm disasm --cfg --dataflow --stalls --counts examples/01_add_const/kernel.metal
.venv/bin/python -m agx_disasm stats --table examples/0*/kernel.metal
```

On `applegpu_g15s`, the third command starts with the basic block listing and the dataflow summary (excerpt):

```text
block_0x0040 (0x0040..0x006a, insts=5, preds=[-], succs=[-]):
  0040  1ca01006                          get_sr        r1, tid.x
  0044  6710440000012000510100404600      device_load   reg=r0, base=u0:u1, idx=r1  ; in
  0052  09b1140180c0                      f32_alu       fadd32.imm r0, 1.0, r0
  0058  e700540001012100110000901100      device_store  reg=r0, base=u2:u3, idx=r1  ; out
  0066  0e000000                          stop

DATAFLOW SUMMARY:
  peak_half_regs=4 peak_regs=2 max_gpr=r1 def_use_edges=8
  uniforms_read=u0, u1, u2, u3
  special_regs_read=tid.x
```

To render the CFG of the loop kernel in `examples/02_loop_sum` as a standalone SVG image (pure Python, no Graphviz required), run:

```bash
.venv/bin/python -m agx_disasm disasm --svg --dataflow --stalls --out cfg.svg examples/02_loop_sum/kernel.metal
```

![CFG of the examples/02_loop_sum kernel rendered with --svg --dataflow --stalls: five basic blocks, the loop cluster with its back-edge, branch condition edge labels, and per-block dataflow and stall annotations](https://raw.githubusercontent.com/xLPMG/agx-disassembler/main/examples/02_loop_sum/cfg.svg)

The Python API example runs offline and compiles nothing:

```bash
.venv/bin/python examples/python_api.py
```

Further examples in [examples/README.md](https://github.com/xLPMG/agx-disassembler/blob/main/examples/README.md) cover loops with Graphviz DOT output, threadgroup barriers, simdgroup matrix multiply-accumulate (MMA), and JSON export.

## CLI overview

All subcommands accept `.archive`, native `.metallib`, and `.metal` source files. For `.metal` inputs, `agx-disasm` compiles a temporary archive through `build/archive`, controlled by the optional `--entry NAME`, `--msl {3.1,3.2,4.0}`, and `--compiler PATH` options. The `--version` option prints the installed version.

- `list <input>`: list the kernels inside a file (`--json`, `--arch`, `--entry`, `--msl`).
- `info <input>`: print the slice architecture, symbols, resource counts (registers, threadgroup memory, and spill bytes), and buffer bindings (`--kernel`, `--all-kernels`).
- `disasm <input>`: disassemble or summarize `_agc.main`. Options: `--summary`, `--preamble`, `--cfg`, `--loops`, `--dataflow`, `--stalls`, `--counts`, `--dot`, `--svg` (pure Python, no Graphviz required), `--json`, `--out PATH`, `--no-hex`, `--kernel`, and `--all-kernels`.
- `stats <input>...`: count instructions and bytes by `kind`, `mnemonic`, and `subop`, kernel-wide and per loop, for single kernels, all kernels of a file (`--all-kernels`), or corpus directories. Options: `--glob`, `--group`, `--loops-only`, `--top`, `--table`, `--no-aggregate`, `--csv`, and `--json`.
- `diff <input_a> <input_b>`: compare two kernel variants side by side (`gpr_count`, `spill_bytes`, `threadgroup_memory_bytes`, instruction and loop mix, peak live registers, and barriers and stalls). Options: `--by-mnemonic`, `--by-subop`, `--kernel-a`/`--kernel-b`, `--entry-a`/`--entry-b`, `--arch-a`/`--arch-b`, and `--json`.

The helper scripts in `scripts/` support ISA research and maintenance:

- `probe.py`: compile and inspect a single `.metal` file, inline snippet, or `probes/` entry.
- `diff_probes.py`: print an aligned byte and bit diff between two compiled probes.
- `diff_arches.py`: compile and compare probes across the local GPU and a remote Apple GPU (`--remote <host>`), or compare two prebuilt directories (`--dirs`).
- `cross_compile.py`: cross-compile probes or `.metal` files offline for any `applegpu_*` slice with `metal-tt` from `Metal.xctoolchain`, producing input for `diff_arches.py --dirs` or `coverage.py`.
- `coverage.py`: report decode coverage and the most frequent unknown prefixes across a directory of `.archive` files.
- `gen_isa_docs.py`: regenerate the ISA reference [`docs/isa.md`](https://github.com/xLPMG/agx-disassembler/blob/main/docs/isa.md) offline from the ISA rules and the committed probe bytes. The `--check` option verifies that the reference is current, `--site DIR` writes the static HTML reference to `DIR` instead, and `--collect` recompiles all probes on a Metal host. The `Pages` workflow (`.github/workflows/pages.yml`) renders the static HTML reference whenever a push to `main` changes `docs/isa.md` or the site layout and assets, and deploys it to GitHub Pages.

## Method and limitations

Apple does not publish the AGX3 instruction set or the binary archive metadata schema. Every opcode rule, operand bitfield, FlatBuffers metadata field, and wait bit in `agx-disasm` therefore comes from differential Metal probes (`probes/`): we compile kernel variants that differ in one detail and diff the resulting binaries. Prior art (`dougallj/applegpu`, Mesa Asahi, and `go-macos/metallib`) informed naming and overall structure. The generated reference [`docs/isa.md`](https://github.com/xLPMG/agx-disassembler/blob/main/docs/isa.md) lists every rule with its bit pattern, automatically inferred operand field layouts, probe-derived example encodings, provenance, and known unknowns.

The probe-based method and the project scope impose the following limitations:

- **Compute and matrix/MPP only.** Graphics, raster, texture, and raytracing opcodes are out of scope.
- **Not a decompiler.** `agx-disasm` outputs assembly, CFGs and loops, liveness, and stall summaries rather than reconstructed MSL.
- **Apple9 Mac slices only.** `src/agx_disasm/macho.py` registers only the Mac Apple9 slices (`applegpu_g15g`, `applegpu_g15s`, `applegpu_g15d`, `applegpu_g16g`, and `applegpu_g16s`; see [Supported devices](#supported-devices)). The Apple7 and Apple8 slices (`g13*`, `g14*`) and the Apple10 slices (`g17*`) use different instruction encodings and would require dedicated ISA profiles.
- **Explicit unknowns.** The disassembler prints unverified control and flag bits and any unnamed special registers as raw values (e.g., `ctrl=0x...`, `sr0x...`) instead of guessing their meaning.
- **Heuristic stall analysis.** The `--stalls` analysis scores static instruction distances and verified wait bits; it does not model hardware caches or pipeline timing. Scoreboard producer slots (1 through 6) are decoded for `get_sr`, spill-load `mov`, `device_load`, `threadgroup_load`, `local_load`, and `device_atomic`; slot-specific waits (`wait`, 8-byte spill-load `mov`, `bitop`, 4-byte `mov`, `icmp`, `icmpsel`, 6- and 8-byte float ALU, and bits 12-17 of `device_*`, `threadgroup_*`, `iadd_isub`, `imad_imul`, `asr`, `shift_extr`, `conv`, `bitop_unary`, `simd_shuffle`, `mma`, and `alu_17*`) drain only producers carrying a matching slot tag. Producers without a decoded `producer_slot` (such as `mma` and `threadgroup_atomic`) are not drained by unrelated slot-specific waits and drain only on barriers or unmasked/generic waits.
- **No AIR bitcode disassembly.** For `.metallib` files that contain only Apple Intermediate Representation (AIR) bitcode and no compiled `applegpu_*` slice, `agx-disasm` raises an error that lists the functions inside.

## Testing

Run the offline unit tests and the local GPU integration tests with:

```bash
./scripts/check.sh
```

The offline unit tests (`tests/test_{macho,decoder,cfg,g15s,g15g,g15d,g16g,g16s,flatbuffers,metadata,scoreboard,diff,cli,svg,isadoc,isasite}.py` and the synthetic cases in `tests/test_dataflow.py`) run without GPU access.

## License

Released under the [MIT License](https://github.com/xLPMG/agx-disassembler/blob/main/LICENSE).
