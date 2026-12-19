"""applegpu_g16g (M4) profile layered on the verified applegpu_g15s rules."""

from agx_disasm.isa.base import derive_profile
from agx_disasm.isa.g15s import G15S_ISA

G16G_PROVENANCE = (
    "scripts/diff_arches.py --all-families --remote <M4 host>: every probes.* kernel decodes "
    "100% with 0 invalid branch targets and 0 preamble unknowns on applegpu_g16g (M4), with "
    "identical opcode usage to applegpu_g15s; differing kernels (mma.coop_8, mma.mpp_matmul_*, "
    "probes.mpp_large) differ only in register allocation, scheduling, and metadata counts"
)

G16G_ISA = derive_profile(
    G15S_ISA,
    arch="applegpu_g16g",
    provenance=G16G_PROVENANCE,
)
