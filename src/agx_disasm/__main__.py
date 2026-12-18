"""Module entrypoint for ``python -m agx_disasm``."""

import sys

from agx_disasm.cli import main

if __name__ == "__main__":
    sys.exit(main())
