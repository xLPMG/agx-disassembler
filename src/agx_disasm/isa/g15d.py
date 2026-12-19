"""applegpu_g15d (M3 Ultra) profile layered on the verified applegpu_g15s rules."""

from agx_disasm.isa.base import derive_profile
from agx_disasm.isa.g15s import G15S_ISA

G15D_PROVENANCE = (
    "scripts/cross_compile.py --arch applegpu_g15d --all-families --skip-mpp + "
    "scripts/diff_arches.py --dirs: all 332 non-MPP probes.* kernels are byte-identical "
    "to applegpu_g15s (71,650 bytes, 100% decode, 0 invalid branch targets, 0 preamble "
    "unknowns, identical verified metadata) on applegpu_g15d (M3 Ultra); MPP probes and "
    "on-device M3 Ultra builds are not yet verified"
)

G15D_ISA = derive_profile(
    G15S_ISA,
    arch="applegpu_g15d",
    provenance=G15D_PROVENANCE,
)
