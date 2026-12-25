"""applegpu_g15g (M3) profile layered on the verified applegpu_g15s rules."""

from agx_disasm.isa.base import derive_profile
from agx_disasm.isa.g15s import G15S_ISA

G15G_UNVERIFIED_RULES = ("alu_17", "exec_ctrl")

G15G_PROVENANCE = (
    "scripts/cross_compile.py --arch applegpu_g15g --all-families --skip-mpp + "
    "scripts/diff_arches.py --dirs: 332 non-MPP probes.* kernels decode 100% "
    "(80,584 bytes, 0 invalid branch targets, 0 preamble unknowns) on applegpu_g15g (M3), "
    "using the same opcode encodings as applegpu_g15s with additional wait + 3x nop "
    "sequences and minor register-allocation differences; MPP probes and on-device M3 "
    "builds are not verified"
)

G15G_UNVERIFIED_PROVENANCE = (
    "inherited from applegpu_g15s without verification on applegpu_g15g "
    "(MPP-only rule; offline metal-tt cannot lower MPP probes)"
)

G15G_ISA = derive_profile(
    G15S_ISA,
    arch="applegpu_g15g",
    provenance=G15G_PROVENANCE,
    unverified_rules=G15G_UNVERIFIED_RULES,
    unverified_provenance=G15G_UNVERIFIED_PROVENANCE,
)
