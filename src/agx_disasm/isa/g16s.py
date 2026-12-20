"""applegpu_g16s (M4 Max) profile layered on the verified applegpu_g15s rules."""

from agx_disasm.isa.base import derive_profile
from agx_disasm.isa.g15s import G15S_ISA

G16S_PROVENANCE = (
    "scripts/diff_arches.py --all-families --remote <M4 host>: every probes.* kernel decodes "
    "100% with 0 invalid branch targets on applegpu_g16s (M4 Max), with identical opcode usage to "
    "applegpu_g15s; differing kernels (e.g., probes.mma coop_8, probes.mpp_large) differ only in "
    "register allocation and scheduling"
)

G16S_ISA = derive_profile(
    G15S_ISA,
    arch="applegpu_g16s",
    provenance=G16S_PROVENANCE,
)
