#!/usr/bin/env python3
"""Generate the ISA reference (docs/isa.md or the static HTML reference) from ISA rules and probe kernels.

Rendering is offline: it re-decodes the committed probe corpus (docs/data/isa_probes.json)
with the current ISA profiles. With --site DIR, the script writes the static HTML reference
(published on GitHub Pages) to DIR instead of docs/isa.md. Refreshing the corpus with --collect
compiles every probe and requires host Metal GPU access plus build/archive.
"""

import argparse
import importlib
from pathlib import Path
import pkgutil
import sys
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent
for extra in (REPO_ROOT / "src", REPO_ROOT, Path(__file__).resolve().parent):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from agx_disasm.isadoc import ProbeKernel, dump_probe_corpus, load_probe_corpus, render_isa_markdown
from agx_disasm.isasite import render_isa_site
from agx_disasm.metadata import extract_metadata

CORPUS_PATH = REPO_ROOT / "docs" / "data" / "isa_probes.json"
DOC_PATH = REPO_ROOT / "docs" / "isa.md"


def collect_kernels(msl: str, no_cache: bool = False) -> List[ProbeKernel]:
    """Compile every ``probes.*`` family and return their ``_agc.main`` byte slices."""
    from compile_cache import compile_msl
    import probes

    kernels = []
    modules = sorted(pkgutil.iter_modules(probes.__path__), key=lambda m: m.name)
    for module_info in modules:
        family = f"probes.{module_info.name}"
        module = importlib.import_module(family)
        if not hasattr(module, "PROBES"):
            continue
        for name in sorted(module.PROBES):
            entry, source = module.PROBES[name]
            binary = compile_msl(source, entry=entry, msl=msl, name=name, no_cache=no_cache)
            meta = extract_metadata(binary)
            kernels.append(
                ProbeKernel(
                    family=family,
                    name=name,
                    entry=entry,
                    arch=binary.arch,
                    sha256=binary.sha256,
                    main=binary.text[binary.main_offset :],
                    gpr_count=meta.gpr_count,
                    uniform_reg_count=meta.uniform_reg_count,
                    spill_bytes=meta.spill_bytes,
                )
            )
    return kernels


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate docs/isa.md or the static HTML ISA reference from ISA rules and probe kernels."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--collect",
        action="store_true",
        help="Recompile all probes (needs Metal GPU) and replace corpus entries for the host arch.",
    )
    mode.add_argument("--check", action="store_true", help="Exit 1 if docs/isa.md is out of date.")
    mode.add_argument(
        "--site",
        metavar="DIR",
        type=Path,
        help="Write the static HTML reference to DIR instead of docs/isa.md.",
    )
    parser.add_argument("--msl", default="4.0", help="MSL language version for --collect (default: 4.0).")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass .cache/ and recompile every probe during --collect.",
    )
    args = parser.parse_args()

    existing = ()
    if CORPUS_PATH.is_file():
        existing = load_probe_corpus(CORPUS_PATH.read_text(encoding="utf-8"))

    if args.collect:
        collected = collect_kernels(args.msl, no_cache=args.no_cache)
        arches = set()
        for kernel in collected:
            arches.add(kernel.arch)
        kernels = list(collected)
        for kernel in existing:
            if kernel.arch not in arches:
                kernels.append(kernel)
        CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        CORPUS_PATH.write_text(dump_probe_corpus(kernels), encoding="utf-8")
        print(f"Wrote {len(collected)} kernels ({', '.join(sorted(arches))}) to {CORPUS_PATH.relative_to(REPO_ROOT)}")
        existing = tuple(kernels)

    if not existing:
        raise SystemExit(f"Missing probe corpus {CORPUS_PATH.relative_to(REPO_ROOT)}; run with --collect first")

    if args.site is not None:
        files = render_isa_site(existing)
        for relative in sorted(files):
            target = args.site / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(files[relative], encoding="utf-8")
        print(f"Wrote {len(files)} files to {args.site}")
        return 0

    markdown = render_isa_markdown(existing)
    if args.check:
        current = ""
        if DOC_PATH.is_file():
            current = DOC_PATH.read_text(encoding="utf-8")
        if current != markdown:
            print(f"{DOC_PATH.relative_to(REPO_ROOT)} is out of date; run ./scripts/gen_isa_docs.py")
            return 1
        print(f"{DOC_PATH.relative_to(REPO_ROOT)} is up to date")
        return 0
    DOC_PATH.write_text(markdown, encoding="utf-8")
    print(f"Wrote {DOC_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
