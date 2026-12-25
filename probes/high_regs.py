"""Differential probes for r32+ and r64+ destination register fields and 16-bit half selects.

Each pressure probe keeps ``N`` loaded values live so the compiler must place special-register reads,
32-bit immediates, and zero moves into r32+ or r64+; ``*_lo`` variants use few registers as the
differential baseline. Consumers (``iadd``/``device_store``) independently name the register.
``mov_gpr_hi`` raises the pressure of ``mov_zero_hi`` until loop accumulators land in r64+, which
the compiler copies back into r0..r63 (``mov`` with an 8-bit source half index) before the
7-bit-source ``imad`` chain consumes them. ``mov_imm32_b18_*`` toggle bit 18 (16-bit ``dst.half``)
by writing constants into the low vs high lane of a ``ushort2``, while ``mov_imm32_b19_*`` force
32-bit and 16-bit ``mov_imm32`` destinations into r64..r95 (bit 19 = ``+64``). ``mov_imm32_b19_store``
also stores every constant right after it is set, so ``device_store`` reads 10-byte ``mov_imm32``
destinations in the next instruction.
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


def _mov_imm32_b18_probe(hi_lane: bool, use_flag: bool = False) -> str:
    if use_flag:
        return (
            _HEADER
            + """kernel void probe(device const ushort* in [[buffer(0)]],
                  device ushort2* out [[buffer(1)]],
                  constant uint& c1 [[buffer(2)]],
                  constant uint& c2 [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    ushort lo = in[tid];
    ushort hi = 0;
    if (c1 > 0u) {
        out[tid] = ushort2(lo, lo);
        hi = 0x1u;
    } else if (c2 > 0u) {
        out[tid + 1u] = ushort2(lo, lo);
        hi = 0x1u;
    }
    if (hi == 1u) out[tid + 2u] = ushort2(lo, 0x99u);
}
"""
        )
    pair1 = "ushort2(lo, hi)" if hi_lane else "ushort2(hi, lo)"
    return (
        _HEADER
        + f"""kernel void probe(device const ushort* in [[buffer(0)]],
                  device ushort2* out [[buffer(1)]],
                  constant uint& c1 [[buffer(2)]],
                  constant uint& c2 [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {{
    ushort lo = in[tid];
    ushort hi = 0;
    if (c1 > 0u) {{
        out[tid] = ushort2(lo, lo);
        hi = 0x1234u;
    }} else if (c2 > 0u) {{
        out[tid + 1u] = ushort2(lo, lo);
        hi = 0x5678u;
    }}
    out[tid + 2u] = {pair1};
}}
"""
    )


def _mov_imm32_b19_probe(nv: int, nk: int, early_store: bool = False) -> str:
    k_decls = []
    k_body = []
    k_stores = []
    for i in range(nk):
        k_decls.append(f"    uint k{i} = {0x11111111 + i * 0x01010101}u;")
        k_body.append(f"            k{i} ^= v[({i} + i) & 63u] + {0x101 + i * 0x11}u;")
        k_stores.append(f"    out[tid * {nk + 1} + {i}] = k{i};")
    if early_store:
        for i in range(nk):
            k_decls.append(f"    out[tid * 977 + {i}] = k{i};")
    return (
        _HEADER
        + f"""kernel void probe(device const uint* in [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  constant uint& K [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {{
    uint v[{nv}];
    for (int i = 0; i < {nv}; i++) v[i] = in[tid * {nv} + i];
{chr(10).join(k_decls)}
    if (K > 0u) {{
        for (uint i = 0; i < K; i++) {{
{chr(10).join(k_body)}
            for (int j = 0; j < {nv}; j++) v[j] += i;
        }}
    }}
{chr(10).join(k_stores)}
    uint s = 0;
    for (int j = 0; j < {nv}; j++) s += v[j] * (uint)(j + 3);
    out[tid * {nk + 1} + {nk}] = s;
}}
"""
    )


def _mov_imm32_b19_u16_probe() -> str:
    return (
        _HEADER
        + """kernel void probe(device const uint* in [[buffer(0)]],
                  device ushort* out [[buffer(1)]],
                  constant uint& K [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    uint v[72];
    for (int i = 0; i < 72; i++) v[i] = in[tid * 72 + i];
    ushort k0 = 0x1234u;
    ushort k1 = 0x2345u;
    ushort k2 = 0x3456u;
    ushort k3 = 0x4567u;
    if (K > 0u) {
        for (uint i = 0; i < K; i++) {
            k0 ^= (ushort)(v[i & 63u] + 0x101u);
            k1 ^= (ushort)(v[(i + 1u) & 63u] + 0x202u);
            k2 ^= (ushort)(v[(i + 2u) & 63u] + 0x303u);
            k3 ^= (ushort)(v[(i + 3u) & 63u] + 0x404u);
            for (int j = 0; j < 72; j++) v[j] += i;
        }
    }
    out[tid * 4 + 0] = k0;
    out[tid * 4 + 1] = k1;
    out[tid * 4 + 2] = k2;
    out[tid * 4 + 3] = k3;
    uint s = 0;
    for (int j = 0; j < 72; j++) s += v[j] * (uint)(j + 3);
    out[tid * 4 + 4] = (ushort)s;
}
"""
    )


def _mov_imm32_bank_probe(arr_len: int) -> str:
    nk = 36
    k_decls = [f"    uint k{i} = {0x11111111 + i * 0x01010101}u;" for i in range(nk)]
    k_body = [f"            k{i} ^= v[({i} + i) & 63u] + {0x101 + i * 0x11}u;" for i in range(nk)]
    k_stores = [f"    out[tid * {nk + 1} + {i}] = k{i};" for i in range(nk)]
    return (
        _HEADER
        + f"""kernel void probe(device const uint* in [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  constant uint& K [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {{
    uint v[64];
    for (int i = 0; i < 64; i++) v[i] = in[tid * 64 + i];
{chr(10).join(k_decls)}
    if (K > 0u) {{
        for (uint i = 0; i < K; i++) {{
{chr(10).join(k_body)}
            for (int j = 0; j < 64; j++) v[j] += i;
        }}
    }}
{chr(10).join(k_stores)}
    uint s = 0;
    for (int j = 0; j < 64; j++) s += v[j] * (uint)(j + 3);
    uint arr[{arr_len}];
    for (uint i = 0; i < {arr_len}u; ++i) arr[i] = in[tid + i];
    arr[in[tid] & {arr_len - 1}u] = s;
    s ^= arr[in[tid + 1u] & {arr_len - 1}u];
    out[tid * {nk + 1} + {nk}] = s;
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
    "mov_imm32_b18_lo": ("probe", _mov_imm32_b18_probe(hi_lane=False)),
    "mov_imm32_b18_hi": ("probe", _mov_imm32_b18_probe(hi_lane=True)),
    "mov_imm32_b18_flag": ("probe", _mov_imm32_b18_probe(hi_lane=True, use_flag=True)),
    "mov_imm32_b19_r73_r78": ("probe", _mov_imm32_b19_probe(72, 6)),
    "mov_imm32_b19_r80_r95": ("probe", _mov_imm32_b19_probe(64, 36)),
    "mov_imm32_b19_u16": ("probe", _mov_imm32_b19_u16_probe()),
    "mov_imm32_b19_store": ("probe", _mov_imm32_b19_probe(64, 44, early_store=True)),
    "mov_imm32_bank_arr64": ("probe", _mov_imm32_bank_probe(64)),
    "mov_imm32_bank_arr128": ("probe", _mov_imm32_bank_probe(128)),
    "mov_imm32_bank_arr192": ("probe", _mov_imm32_bank_probe(192)),
    "mov_imm32_bank_arr256": ("probe", _mov_imm32_bank_probe(256)),
    "mov_imm32_bank_arr512": ("probe", _mov_imm32_bank_probe(512)),
    "mov_imm32_bank_arr1024": ("probe", _mov_imm32_bank_probe(1024)),
    "mov_imm32_bank_arr2048": ("probe", _mov_imm32_bank_probe(2048)),
    "mov_zero_lo": ("probe", _pressure_probe(8, _ZERO_TAIL.replace("COUNT", "8"))),
    "mov_zero_hi": ("probe", _pressure_probe(48, _ZERO_TAIL.replace("COUNT", "48"))),
    "mov_gpr_hi": ("probe", _pressure_probe(80, _ZERO_TAIL.replace("COUNT", "80"))),
}
