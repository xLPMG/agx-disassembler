#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCHIVE_BIN="$ROOT/build/archive"

if [ ! -x "$ARCHIVE_BIN" ]; then
    echo "Missing $ARCHIVE_BIN. Run ./scripts/build_tools.sh first." >&2
    exit 1
fi

if [ -x "$ROOT/.venv/bin/python" ]; then
    PYTHON="$ROOT/.venv/bin/python"
else
    PYTHON="python3"
fi

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

for dir in "$ROOT"/examples/0*; do
    [ -d "$dir" ] || continue
    name="$(basename "$dir")"
    metal_file="$dir/kernel.metal"

    echo "========================================"
    echo "Inspecting $name/kernel.metal..."

    echo "--- agx-disasm disasm --summary ---"
    PYTHONPATH="$ROOT/src" "$PYTHON" -m agx_disasm disasm --summary "$metal_file"
    echo
done

echo "========================================"
echo "Instruction count table across all examples (agx-disasm stats --table)..."
PYTHONPATH="$ROOT/src" "$PYTHON" -m agx_disasm stats --table --group mnemonic --top 10 \
    "$ROOT"/examples/0*/kernel.metal
echo

echo "========================================"
echo "Comparing 01_add_const vs 02_loop_sum with agx-disasm diff --by-subop..."
PYTHONPATH="$ROOT/src" "$PYTHON" -m agx_disasm diff --by-subop \
    "$ROOT/examples/01_add_const/kernel.metal" \
    "$ROOT/examples/02_loop_sum/kernel.metal"
echo

echo "========================================"
echo "Rendering 02_loop_sum CFG as standalone SVG (--svg --dataflow --stalls --out)..."
PYTHONPATH="$ROOT/src" "$PYTHON" -m agx_disasm disasm --svg --dataflow --stalls \
    --out "$TMPDIR/02_loop_sum.svg" "$ROOT/examples/02_loop_sum/kernel.metal"
echo "Wrote $TMPDIR/02_loop_sum.svg"
echo

echo "========================================"
echo "Running python_api.py on 01_add_const..."
"$ARCHIVE_BIN" --entry probe --out "$TMPDIR/01_add_const.archive" \
    "$ROOT/examples/01_add_const/kernel.metal"
PYTHONPATH="$ROOT/src" "$PYTHON" "$ROOT/examples/python_api.py" "$TMPDIR/01_add_const.archive"
