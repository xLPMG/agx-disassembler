"""ISA profile registry per Apple GPU generation."""

from typing import Dict

from agx_disasm.isa.base import (
    AsyncDomain,
    BarrierScope,
    DecodedOperands,
    HalfPart,
    Immediate,
    IsaProfile,
    OpcodeKind,
    OpcodeSpec,
    Operand,
    RegFile,
    Register,
    SyncInfo,
    derive_profile,
    extract_bits,
    reg_from_half,
    reg_r,
    reg_s,
    reg_sr,
    reg_u,
)
from agx_disasm.isa.g15d import G15D_ISA
from agx_disasm.isa.g15g import G15G_ISA
from agx_disasm.isa.g15s import G15S_ISA
from agx_disasm.isa.g16g import G16G_ISA
from agx_disasm.isa.g16s import G16S_ISA

_ISA_REGISTRY: Dict[str, IsaProfile] = {
    G15D_ISA.arch: G15D_ISA,
    G15G_ISA.arch: G15G_ISA,
    G15S_ISA.arch: G15S_ISA,
    G16G_ISA.arch: G16G_ISA,
    G16S_ISA.arch: G16S_ISA,
}


def get_isa(arch: str) -> IsaProfile:
    """Return the :class:`IsaProfile` for ``arch``.

    Args:
        arch: Architecture name (e.g. ``applegpu_g15s``).

    Returns:
        Matching :class:`IsaProfile`.

    Raises:
        ValueError: If ``arch`` is not registered.
    """
    if arch not in _ISA_REGISTRY:
        raise ValueError(
            f"Unsupported GPU architecture {arch!r} (registered={sorted(_ISA_REGISTRY)})"
        )
    return _ISA_REGISTRY[arch]


__all__ = [
    "AsyncDomain",
    "BarrierScope",
    "DecodedOperands",
    "G15D_ISA",
    "G15G_ISA",
    "G15S_ISA",
    "G16G_ISA",
    "G16S_ISA",
    "HalfPart",
    "Immediate",
    "IsaProfile",
    "OpcodeKind",
    "OpcodeSpec",
    "Operand",
    "RegFile",
    "Register",
    "SyncInfo",
    "derive_profile",
    "extract_bits",
    "get_isa",
    "reg_from_half",
    "reg_r",
    "reg_s",
    "reg_sr",
    "reg_u",
]
