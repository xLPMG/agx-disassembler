# Examples

Self-contained examples showing Metal Shading Language (`.metal`) inputs, compiled `applegpu_g15s` (M3 Pro) outputs, CLI usage, and Python API usage.

> **Note:** Checked-in `.txt`, `.dot`, `.svg`, and `.json` outputs were captured from real `MTLBinaryArchive` builds on `applegpu_g15s` (M3 Pro). Exact register allocation or scheduling can vary slightly across macOS/Metal toolchain versions or on M4/M4 Max (`applegpu_g16g`/`applegpu_g16s`). Compiled `.archive` binaries are gitignored and not committed.

## Quickstart

1. One-time setup (builds the native `build/archive` compiler and creates `.venv/`):

```bash
./scripts/build_tools.sh
```

2. Inspect a `.metal` compute kernel directly (or pass a prebuilt `.archive` / `.metallib`):

```bash
.venv/bin/python -m agx_disasm info examples/01_add_const/kernel.metal
.venv/bin/python -m agx_disasm disasm --summary examples/02_loop_sum/kernel.metal
.venv/bin/python -m agx_disasm disasm --cfg --loops --dataflow --stalls --counts examples/01_add_const/kernel.metal
.venv/bin/python -m agx_disasm stats --table examples/0*/kernel.metal
```

## Included examples

| Example | Input | Saved `applegpu_g15s` outputs | What it demonstrates |
| --- | --- | --- | --- |
| `01_add_const` | [kernel.metal](01_add_const/kernel.metal) | [info.txt](01_add_const/info.txt), [disasm.txt](01_add_const/disasm.txt), [analysis.json](01_add_const/analysis.json) | Minimal compute kernel, `_agc.main.constant_program` preamble (`--preamble`), instruction count histograms (`--counts`), reflection, and full JSON export (`--json`). |
| `02_loop_sum` | [kernel.metal](02_loop_sum/kernel.metal) | [info.txt](02_loop_sum/info.txt), [disasm.txt](02_loop_sum/disasm.txt), [summary.txt](02_loop_sum/summary.txt), [cfg.dot](02_loop_sum/cfg.dot), [cfg.svg](02_loop_sum/cfg.svg) | Dynamic `for` loop, 5-block CFG, verified branch condition edge labels (`icmp`/`if_icmp`/`while_icmp`), natural loop detection (`--loops`), kernel/loop instruction counts (`--summary`, `--counts`), Graphviz DOT export (`--dot`), and standalone SVG rendering (`--svg --out`). |
| `03_threadgroup_barrier` | [kernel.metal](03_threadgroup_barrier/kernel.metal) | [info.txt](03_threadgroup_barrier/info.txt), [disasm.txt](03_threadgroup_barrier/disasm.txt) | Shared `threadgroup` memory loads/stores (`256B` reported in metadata), `threadgroup_barrier` async drain tracking (`--stalls`), and opcode mix histograms (`--counts`). |
| `04_simdgroup_mma` | [kernel.metal](04_simdgroup_mma/kernel.metal) | [info.txt](04_simdgroup_mma/info.txt), [disasm.txt](04_simdgroup_mma/disasm.txt) | 8x8 `simdgroup_multiply_accumulate` (`mma`), 3 in-flight `device_load` ops, async stall distances, and compute-vs-address instruction mix (`--counts`). |

## Running the scripts

- **Python API (works offline):**

```bash
.venv/bin/python examples/python_api.py
```

Run with no arguments to decode an embedded 42-byte `applegpu_g15s` kernel (`01_add_const`), or pass any `.archive` or `.metallib` path:

```bash
.venv/bin/python examples/python_api.py /tmp/kernel.archive
```

- **Compile & disassemble all examples on your local Apple Silicon GPU:**

```bash
./examples/run_all.sh
```

## Common CLI recipes

- **Multi-kernel `.metal`, `.archive`, & `.metallib` files:**

```bash
.venv/bin/python -m agx_disasm list path/to/kernels.metal
.venv/bin/python -m agx_disasm disasm --summary --entry my_kernel path/to/kernels.metal
.venv/bin/python -m agx_disasm disasm --all-kernels --json path/to/multi.archive
```

- **Compile once to an `.archive` if reusing across commands:**

```bash
./build/archive --all-entries --out /tmp/multi.archive path/to/kernels.metal
.venv/bin/python -m agx_disasm disasm --kernel my_kernel --cfg /tmp/multi.archive
```

- **Instruction count histograms, corpus tables, and CSV export:**

```bash
.venv/bin/python -m agx_disasm stats --group subop examples/02_loop_sum/kernel.metal
.venv/bin/python -m agx_disasm stats --table examples/0*/kernel.metal
.venv/bin/python -m agx_disasm stats --csv --glob '*.archive' /path/to/corpus
```

- **Compare two kernel variants side-by-side:**

```bash
.venv/bin/python -m agx_disasm diff examples/01_add_const/kernel.metal examples/02_loop_sum/kernel.metal
.venv/bin/python -m agx_disasm diff --by-subop --entry-a kernel_v1 --entry-b kernel_v2 kernels.metal kernels.metal
```

- **Render a CFG as an SVG image (pure Python, no Graphviz required):**

```bash
.venv/bin/python -m agx_disasm disasm --svg --dataflow --stalls --out /tmp/loop_sum_cfg.svg examples/02_loop_sum/kernel.metal
```

  See the saved output at [02_loop_sum/cfg.svg](02_loop_sum/cfg.svg). Or render the exported DOT file with Graphviz if installed:

```bash
dot -Tsvg examples/02_loop_sum/cfg.dot -o /tmp/loop_sum_cfg.svg
```

- **One-shot compile + inspect from source (cached in `.cache/`):**

```bash
./scripts/probe.py --file examples/02_loop_sum/kernel.metal --entry probe --cfg
```
