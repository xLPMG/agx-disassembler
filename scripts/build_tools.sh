#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/build"

/usr/bin/clang++ \
    -std=c++17 \
    -O2 \
    -Wall \
    -Wextra \
    -fobjc-arc \
    -framework Foundation \
    -framework Metal \
    "$ROOT/tools/archive.mm" \
    -o "$ROOT/build/archive"

if [ ! -d "$ROOT/.venv" ]; then
    python3 -m venv "$ROOT/.venv"
fi

SITE_PACKAGES="$("$ROOT/.venv/bin/python" -c "import site; print(site.getsitepackages()[0])")"
printf '%s\n' "$ROOT/src" > "$SITE_PACKAGES/agx_disasm.pth"
printf '%s\n' "$ROOT" > "$SITE_PACKAGES/agx_repo_root.pth"

"$ROOT/build/archive" --info
