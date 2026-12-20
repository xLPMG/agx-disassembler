# Examples

These self-contained examples pair Metal Shading Language (`.metal`) kernels with their compiled `applegpu_g15s` (M3 Pro) outputs and show CLI and Python API usage.

> **Note:** The checked-in `.txt`, `.dot`, `.svg`, and `.json` outputs come from real `MTLBinaryArchive` builds on `applegpu_g15s` (M3 Pro). Register allocation and scheduling can vary slightly across macOS and Metal toolchain versions and on the M4 and M4 Max (`applegpu_g16g`, `applegpu_g16s`). Compiled `.archive` binaries are gitignored.

## Quick start

1. Build the native `build/archive` compiler and create `.venv/` (one-time setup):

```bash
./scripts/build_tools.sh
```

2. Inspect a `.metal` compute kernel directly, or pass a prebuilt `.archive` or `.metallib` file:

```bash
.venv/bin/python -m agx_disasm info examples/01_add_const/kernel.metal
.venv/bin/python -m agx_disasm disasm --summary examples/02_loop_sum/kernel.metal
.venv/bin/python -m agx_disasm disasm --cfg --loops --dataflow --stalls --counts examples/01_add_const/kernel.metal
.venv/bin/python -m agx_disasm stats --table examples/0*/kernel.metal
```

## Included examples

Each example directory contains the kernel source and the outputs saved from `applegpu_g15s` builds.

| Example | Input | Saved `applegpu_g15s` outputs | What it demonstrates |
| --- | --- | --- | --- |
| `01_add_const` | [kernel.metal](01_add_const/kernel.metal) | [info.txt](01_add_const/info.txt), [disasm.txt](01_add_const/disasm.txt), [analysis.json](01_add_const/analysis.json) | Minimal compute kernel: the `_agc.main.constant_program` preamble (`--preamble`), instruction count histograms (`--counts`), reflection metadata, and full JSON export (`--json`). |
| `02_loop_sum` | [kernel.metal](02_loop_sum/kernel.metal) | [info.txt](02_loop_sum/info.txt), [disasm.txt](02_loop_sum/disasm.txt), [summary.txt](02_loop_sum/summary.txt), [cfg.dot](02_loop_sum/cfg.dot), [cfg.svg](02_loop_sum/cfg.svg) | Dynamic `for` loop: a five-block CFG, verified branch condition edge labels (`icmp`/`if_icmp`/`while_icmp`), natural loop detection (`--loops`), kernel/loop instruction counts (`--summary`, `--counts`), Graphviz DOT export (`--dot`), and standalone SVG rendering (`--svg --out`). |
| `03_threadgroup_barrier` | [kernel.metal](03_threadgroup_barrier/kernel.metal) | [info.txt](03_threadgroup_barrier/info.txt), [disasm.txt](03_threadgroup_barrier/disasm.txt) | Shared `threadgroup` memory: loads and stores (256 B reported in metadata), `threadgroup_barrier` async drain tracking (`--stalls`), and instruction count histograms (`--counts`). |
| `04_simdgroup_mma` | [kernel.metal](04_simdgroup_mma/kernel.metal) | [info.txt](04_simdgroup_mma/info.txt), [disasm.txt](04_simdgroup_mma/disasm.txt) | Simdgroup matrix multiply-accumulate: an 8x8 `simdgroup_multiply_accumulate` (`mma`), three in-flight `device_load` instructions, async stall distances, and the compute versus address instruction mix (`--counts`). |

## Running the scripts

The commands below assume the repository root as the working directory.

- **Python API (offline):**

```bash
.venv/bin/python examples/python_api.py
```

Without arguments, the script decodes an embedded 42-byte `applegpu_g15s` kernel (`01_add_const`). Pass an `.archive` or `.metallib` path to decode that file instead:

```bash
.venv/bin/python examples/python_api.py /tmp/kernel.archive
```

- **Compile and disassemble all examples on the local Apple Silicon GPU:**

```bash
./examples/run_all.sh
```

## Common CLI recipes

The following commands cover multi-kernel inputs, instruction statistics, kernel comparison, and CFG rendering.

- **Multi-kernel `.metal`, `.archive`, and `.metallib` files:**

```bash
.venv/bin/python -m agx_disasm list path/to/kernels.metal
.venv/bin/python -m agx_disasm disasm --summary --entry my_kernel path/to/kernels.metal
.venv/bin/python -m agx_disasm disasm --all-kernels --json path/to/multi.archive
```

- **Compile once to an `.archive` file to reuse it across commands:**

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

- **Compare two kernel variants side by side:**

```bash
.venv/bin/python -m agx_disasm diff examples/01_add_const/kernel.metal examples/02_loop_sum/kernel.metal
.venv/bin/python -m agx_disasm diff --by-subop --entry-a kernel_v1 --entry-b kernel_v2 kernels.metal kernels.metal
```

- **Render a CFG as an SVG image (pure Python, no Graphviz required):**

```bash
.venv/bin/python -m agx_disasm disasm --svg --dataflow --stalls --out /tmp/loop_sum_cfg.svg examples/02_loop_sum/kernel.metal
```

  The saved output is [02_loop_sum/cfg.svg](02_loop_sum/cfg.svg). With Graphviz installed, you can also render the exported DOT file:

```bash
dot -Tsvg examples/02_loop_sum/cfg.dot -o /tmp/loop_sum_cfg.svg
```

- **Compile and inspect a source file in one step (results are cached in `.cache/`):**

```bash
./scripts/probe.py --file examples/02_loop_sum/kernel.metal --entry probe --cfg
```
