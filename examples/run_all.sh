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
    archive_file="$TMPDIR/$name.archive"

    echo "========================================"
    echo "Compiling $name/kernel.metal..."
    "$ARCHIVE_BIN" --entry probe --out "$archive_file" "$metal_file"

    echo "--- agx-disasm info ---"
    PYTHONPATH="$ROOT/src" "$PYTHON" -m agx_disasm info "$archive_file"

    echo "--- agx-disasm disasm ---"
    PYTHONPATH="$ROOT/src" "$PYTHON" -m agx_disasm disasm \
        --preamble --cfg --loops --dataflow --stalls "$archive_file"
    echo
done

echo "========================================"
echo "Running python_api.py on 01_add_const..."
PYTHONPATH="$ROOT/src" "$PYTHON" "$ROOT/examples/python_api.py" "$TMPDIR/01_add_const.archive"
