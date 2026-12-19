# agx-disassembler

[![DOI](https://zenodo.org/badge/github/1501992925.svg)](https://doi.org/10.5281/zenodo.25418150)

`agx-disasm` disassembles compiled Apple9 (M3 and M4 family, AGX3) GPU compute and matrix kernels from Metal `MTLBinaryArchive` (`.archive`) and native `.metallib` files, and runs static CFG, loop, register-pressure, and async stall analyses in pure Python 3.10+ with no third-party dependencies.

Browse the generated [ISA reference (`docs/isa.md`)](https://github.com/xLPMG/agx-disassembler/blob/main/docs/isa.md) for every verified opcode rule, inferred bitfield layout, example encoding, provenance, and known gap.

## Supported devices

`agx-disasm` supports the **Mac Apple9 GPU family (M3 and M4 series)**, which share the AGX3 instruction set. Older Apple7/Apple8 GPUs (M1/M2) and newer Apple10 GPUs (M5) use different instruction encodings and are not supported.

Support is determined by the native `applegpu_*` slice that Metal compiles for the GPU, not the exact chip:

| Chip | Metal slice | GPU family | Status |
| --- | --- | --- | --- |
| M1, M1 Pro, M1 Max, M1 Ultra | `applegpu_g13*` | Apple7 | ❌ Not supported |
| M2, M2 Pro, M2 Max, M2 Ultra | `applegpu_g14*` | Apple8 | ❌ Not supported |
| M3 | `applegpu_g15g` | Apple9 | 🟡 Supported (unverified on hardware; non-MPP verified via `metal-tt`) |
| M3 Pro | `applegpu_g15s` | Apple9 | ✅ Verified (hardware; reference profile) |
| M3 Max | `applegpu_g15s` | Apple9 | 🟡 Supported (unverified on hardware; shares `g15s`) |
| M3 Ultra | `applegpu_g15d` | Apple9 | 🟡 Supported (unverified on hardware; non-MPP verified via `metal-tt`) |
| M4 | `applegpu_g16g` | Apple9 | ✅ Verified (hardware) |
| M4 Pro | `applegpu_g16s` | Apple9 | 🟡 Supported (unverified on hardware; shares `g16s`) |
| M4 Max | `applegpu_g16s` | Apple9 | ✅ Verified (hardware) |
| M5 family | `applegpu_g17*` | Apple10 | ❌ Not supported |
| A-series (iPhone, iPad) | `applegpu_g*p` | Various | ❌ Not supported |

- ✅ **Verified (hardware):** the slice is registered and every `probes/` kernel (including MPP) compiled on that hardware decodes 100%.
- 🟡 **Supported (unverified on hardware):** the slice is registered, but has not been tested on that specific Mac. Either it is expected to share a hardware-verified slice (Metal's toolchain defines no separate Max slice), or its non-MPP probes (332/332) were verified offline via `scripts/cross_compile.py` (`metal-tt`).
- ❌ **Not supported:** the slice is not registered, so `agx-disasm` rejects it.

## Installation

Install the `agx-disasm` command and the `agx_disasm` Python package (Python 3.10+, no third-party dependencies):

```bash
pip install git+https://github.com/xLPMG/agx-disassembler.git
agx-disasm --version
```

Disassembling `.archive` and `.metallib` files works on any OS. Passing `.metal` source files additionally needs the native compiler wrapper `build/archive`, which compiles through the Metal runtime and therefore requires a Mac with a supported GPU and the Xcode Command Line Tools. Build it in a clone of this repository with `./scripts/build_tools.sh` (see [Quick start](#quick-start)). Commands run from that clone find it automatically; elsewhere, pass `--compiler PATH` or set the `AGX_ARCHIVE_BIN` environment variable:

```bash
agx-disasm info --compiler ~/agx-disassembler/build/archive kernel.metal
export AGX_ARCHIVE_BIN=~/agx-disassembler/build/archive
```

## Quick start

From a clone of this repository, build the native `.metal` -> `MTLBinaryArchive` compiler wrapper (`build/archive`) and set up `.venv/`:

```bash
./scripts/build_tools.sh
```

Inspect a `.metal` kernel directly (or pass a prebuilt `.archive` / `.metallib`):

```bash
.venv/bin/python -m agx_disasm info examples/01_add_const/kernel.metal
.venv/bin/python -m agx_disasm disasm --summary examples/01_add_const/kernel.metal
.venv/bin/python -m agx_disasm disasm --cfg --dataflow --stalls --counts examples/01_add_const/kernel.metal
.venv/bin/python -m agx_disasm stats --table examples/0*/kernel.metal
```

Output on `applegpu_g15s`:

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

Render the CFG as a standalone SVG (pure Python, no Graphviz required), here for the loop kernel in `examples/02_loop_sum`:

```bash
.venv/bin/python -m agx_disasm disasm --svg --dataflow --stalls --out cfg.svg examples/02_loop_sum/kernel.metal
```

![CFG of examples/02_loop_sum rendered with --svg](https://raw.githubusercontent.com/xLPMG/agx-disassembler/main/examples/02_loop_sum/cfg.svg)

You can also run the Python API offline without compiling anything:

```bash
.venv/bin/python examples/python_api.py
```

See [examples/README.md](https://github.com/xLPMG/agx-disassembler/blob/main/examples/README.md) for more examples (loops with Graphviz DOT output, threadgroup barriers, simdgroup MMA, and JSON export).

## CLI overview

All subcommands accept `.archive`, native `.metallib`, or `.metal` source files (compiling `.metal` inputs into a temporary archive via `build/archive`, with optional `--entry NAME`, `--msl {3.1,3.2,4.0}`, and `--compiler PATH`). `agx-disasm --version` prints the installed version.

- `list <input>` — list kernels inside a file (`--json`, `--arch`, `--entry`, `--msl`)
- `info <input>` — print slice architecture, symbols, register/threadgroup/spill counts, and buffer bindings (`--kernel`, `--all-kernels`)
- `disasm <input>` — disassemble or summarize `_agc.main` with optional `--summary`, `--preamble`, `--cfg`, `--loops`, `--dataflow`, `--stalls`, `--counts`, `--dot`, `--svg` (pure-Python, no Graphviz required), `--json`, `--out PATH`, `--no-hex`, `--kernel`, `--all-kernels`
- `stats <input>...` — count instructions and bytes by `kind`, `mnemonic`, and `subop` (kernel-wide and per-loop) across single kernels, `--all-kernels`, or corpus directories (`--glob`, `--group`, `--loops-only`, `--top`, `--table`, `--no-aggregate`, `--csv`, `--json`)
- `diff <input_a> <input_b>` — compare two kernel variants side-by-side (`gpr_count`, `spill_bytes`, `threadgroup_memory_bytes`, instruction/loop mix, peak live regs, barriers/stalls; supports `--by-mnemonic`, `--by-subop`, `--kernel-a/--kernel-b`, `--entry-a/--entry-b`, `--arch-a/--arch-b`, `--json`)

Helper scripts in `scripts/`:

- `probe.py` — compile and inspect a single `.metal` file, inline snippet, or `probes/` entry
- `diff_probes.py` — aligned byte/bit diff between two compiled probes
- `diff_arches.py` — compile and compare probes across local and remote (`--remote <host>`) Apple GPUs, or compare two prebuilt directories (`--dirs`)
- `cross_compile.py` — cross-compile probes or `.metal` files offline for any `applegpu_*` slice via `Metal.xctoolchain` (`metal-tt`), ready for `diff_arches.py --dirs` or `coverage.py`
- `coverage.py` — report decode coverage and top unknown prefixes across a directory of `.archive` files
- `gen_isa_docs.py` — regenerate the ISA reference [`docs/isa.md`](https://github.com/xLPMG/agx-disassembler/blob/main/docs/isa.md) offline from the ISA rules and committed probe bytes (`--check` verifies it is current; `--collect` recompiles all probes on a Metal host)

## How it works and limitations

Apple does not publish the AGX3 instruction set or the binary archive metadata schema. Every opcode rule, operand bitfield, FlatBuffers metadata field, and wait bit here was isolated by compiling differential Metal probes (`probes/`) and diffing the resulting binaries; [`docs/isa.md`](https://github.com/xLPMG/agx-disassembler/blob/main/docs/isa.md) is a generated human-readable reference of every rule with bit patterns, automatically inferred operand field layouts, probe-derived example encodings, provenance, and known unknowns. Prior art (`dougallj/applegpu`, Mesa Asahi, `go-macos/metallib`) informed naming and overall structure.

Limitations:

- **Compute and matrix/MPP only.** Graphics, raster, texture, and raytracing opcodes are out of scope.
- **Not a decompiler.** Outputs assembly, CFG/loops, liveness, and stall summaries rather than reconstructed MSL.
- **Apple9 Mac slices only.** Only the Mac Apple9 (`applegpu_g15g`, `applegpu_g15s`, `applegpu_g15d`, `applegpu_g16g`, `applegpu_g16s`) slices are registered in `src/agx_disasm/macho.py` (see [Supported devices](#supported-devices)); Apple7/Apple8 (`g13*`, `g14*`) and Apple10 (`g17*`) use different instruction encodings and require dedicated ISA profiles.
- **Explicit unknowns.** Unverified control/flag bits and special registers are printed raw (e.g., `ctrl=0x...`, `sr0x95`) instead of being guessed.
- **Heuristic stall analysis.** `--stalls` scores static instruction distances and verified wait bits; it does not model hardware caches or pipeline timing. Slot-specific waits (`wait`, 8-byte read-back `mov`) drain only matching scoreboard slots when the producer's `producer_slot` is decoded (currently `device_atomic`); producers without a decoded `producer_slot` (such as `device_load` and `mma`) and non-slot wait bits still drain conservatively.
- **No AIR bitcode disassembly.** AIR-only `.metallib` files without a compiled `applegpu_*` slice raise an error listing the functions inside.

## Testing

```bash
# Run offline unit tests + local GPU integration tests
./scripts/check.sh
```

The offline unit tests (`tests/test_{macho,decoder,cfg,g15s,g15g,g15d,g16g,g16s,flatbuffers,metadata,scoreboard,diff,cli,svg,isadoc}.py` and the synthetic cases in `tests/test_dataflow.py`) run without GPU access.

## License

Released under the [MIT License](https://github.com/xLPMG/agx-disassembler/blob/main/LICENSE).
