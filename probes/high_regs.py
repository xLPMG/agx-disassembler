"""Differential probes for r32+ destination register fields under high register pressure.

Each probe keeps ``N`` loaded values live so the compiler must place special-register reads,
32-bit immediates, and zero moves into r32+; ``*_lo`` variants use few registers as the
differential baseline. Consumers (``iadd``/``device_store``) independently name the register.
``mov_gpr_hi`` raises the pressure of ``mov_zero_hi`` until loop accumulators land in r64+, which
the compiler copies back into r0..r63 (``mov`` with an 8-bit source half index) before the
7-bit-source ``imad`` chain consumes them.
"""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""


def _pressure_probe(count: int, tail: str) -> str:
    return (
        _HEADER
        + f"""kernel void probe(device uint* out [[buffer(0)]],
                  device const uint* in [[buffer(1)]],
                  uint tid [[thread_position_in_grid]],
                  uint lid [[thread_position_in_threadgroup]]) {{
    uint v[{count}];
    for (int i = 0; i < {count}; i++) v[i] = in[tid * {count} + i];
    uint s = 0;
    for (int i = 0; i < {count}; i++) s += v[i] * (0x1001u + i * 0x111u);
{tail}
}}
"""
    )


_SR_TAIL = "    out[tid] = s ^ 0x12345678u;"
_IMM_TAIL = """    for (int i = 0; i < COUNT; i++) out[tid * COUNT + i] = v[i] + 0x5a5a00u + i;
    out[0] = s;"""
_ZERO_TAIL = """    uint acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint k = 0; k < in[0]; k++) {
        for (int j = 0; j < 8; j++) acc[j] += in[k * 8 + j] * v[(k + j) % COUNT];
    }
    for (int j = 0; j < 8; j++) out[tid * 8 + j] = acc[j] + s;"""

PROBES: Dict[str, Tuple[str, str]] = {
    "get_sr_lo": ("probe", _pressure_probe(8, _SR_TAIL)),
    "get_sr_hi": ("probe", _pressure_probe(48, _SR_TAIL)),
    "mov_imm32_lo": ("probe", _pressure_probe(8, _IMM_TAIL.replace("COUNT", "8"))),
    "mov_imm32_hi": ("probe", _pressure_probe(48, _IMM_TAIL.replace("COUNT", "48"))),
    "mov_zero_lo": ("probe", _pressure_probe(8, _ZERO_TAIL.replace("COUNT", "8"))),
    "mov_zero_hi": ("probe", _pressure_probe(48, _ZERO_TAIL.replace("COUNT", "48"))),
    "mov_gpr_hi": ("probe", _pressure_probe(80, _ZERO_TAIL.replace("COUNT", "80"))),
}
