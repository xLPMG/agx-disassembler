"""Differential probes for icmp, if_icmp, while_icmp, and branch condition encodings."""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""


def _make_reg_cmp_u32(op: str) -> str:
    return (
        _HEADER
        + f"""kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {{
    uint x = a[tid];
    uint y = b[tid];
    if (x {op} y) {{
        out[tid] = float(x) + float(y) * 2.0f + 1.0f;
    }}
}}
"""
    )


def _make_reg_cmp_i32(op: str) -> str:
    return (
        _HEADER
        + f"""kernel void probe(device const int* a [[buffer(0)]],
                  device const int* b [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {{
    int x = a[tid];
    int y = b[tid];
    if (x {op} y) {{
        out[tid] = float(x) + float(y) * 2.0f + 1.0f;
    }}
}}
"""
    )


def _make_imm_cmp_u32(op: str, imm: int = 5) -> str:
    return (
        _HEADER
        + f"""kernel void probe(device const uint* a [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {{
    uint x = a[tid];
    if (x {op} {imm}u) {{
        out[tid] = float(x) * 2.0f + 1.0f;
    }}
}}
"""
    )


def _make_imm_cmp_i32(op: str, imm: int = 5) -> str:
    return (
        _HEADER
        + f"""kernel void probe(device const int* a [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {{
    int x = a[tid];
    if (x {op} {imm}) {{
        out[tid] = float(x) * 2.0f + 1.0f;
    }}
}}
"""
    )


def _make_uni_imm_cmp_u32(op: str, imm: int = 0) -> str:
    return (
        _HEADER
        + f"""kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& n [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {{
    if (n {op} {imm}u) {{
        out[tid] = in[tid] * 2.0f + 1.0f;
    }}
}}
"""
    )


def _make_uni_reg_cmp_u32(op: str) -> str:
    return (
        _HEADER
        + f"""kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& n [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {{
    if (tid {op} n) {{
        out[tid] = in[tid] * 2.0f + 1.0f;
    }}
}}
"""
    )


def _make_uni_reg_early_ret(op: str) -> str:
    return (
        _HEADER
        + f"""kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& n [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {{
    if (tid {op} n) {{
        return;
    }}
    out[tid] = in[tid] * 2.0f + 1.0f;
}}
"""
    )


def _make_reg_cmp_f32(op: str) -> str:
    return (
        _HEADER
        + f"""kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {{
    float x = a[tid];
    float y = b[tid];
    if (x {op} y) {{
        out[tid] = x + y * 2.0f + 1.0f;
    }}
}}
"""
    )


def _make_while_cmp_u32(op: str) -> str:
    return (
        _HEADER
        + f"""kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& n [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {{
    float acc = 0.0f;
    uint i = tid;
    while (i {op} n) {{
        acc += in[i];
        ++i;
    }}
    out[tid] = acc;
}}
"""
    )


def _make_while_cmp_i32(op: str) -> str:
    return (
        _HEADER
        + f"""kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant int& n [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {{
    float acc = 0.0f;
    int i = int(tid);
    while (i {op} n) {{
        acc += in[i];
        ++i;
    }}
    out[tid] = acc;
}}
"""
    )


PROBES: Dict[str, Tuple[str, str]] = {
    "u32_reg_eq": ("probe", _make_reg_cmp_u32("==")),
    "u32_reg_ne": ("probe", _make_reg_cmp_u32("!=")),
    "u32_reg_lt": ("probe", _make_reg_cmp_u32("<")),
    "u32_reg_le": ("probe", _make_reg_cmp_u32("<=")),
    "u32_reg_gt": ("probe", _make_reg_cmp_u32(">")),
    "u32_reg_ge": ("probe", _make_reg_cmp_u32(">=")),
    "i32_reg_eq": ("probe", _make_reg_cmp_i32("==")),
    "i32_reg_ne": ("probe", _make_reg_cmp_i32("!=")),
    "i32_reg_lt": ("probe", _make_reg_cmp_i32("<")),
    "i32_reg_le": ("probe", _make_reg_cmp_i32("<=")),
    "i32_reg_gt": ("probe", _make_reg_cmp_i32(">")),
    "i32_reg_ge": ("probe", _make_reg_cmp_i32(">=")),
    "u32_imm_eq": ("probe", _make_imm_cmp_u32("==")),
    "u32_imm_ne": ("probe", _make_imm_cmp_u32("!=")),
    "u32_imm_lt": ("probe", _make_imm_cmp_u32("<")),
    "u32_imm_le": ("probe", _make_imm_cmp_u32("<=")),
    "u32_imm_gt": ("probe", _make_imm_cmp_u32(">")),
    "u32_imm_ge": ("probe", _make_imm_cmp_u32(">=")),
    "i32_imm_eq": ("probe", _make_imm_cmp_i32("==")),
    "i32_imm_ne": ("probe", _make_imm_cmp_i32("!=")),
    "i32_imm_lt": ("probe", _make_imm_cmp_i32("<")),
    "i32_imm_le": ("probe", _make_imm_cmp_i32("<=")),
    "i32_imm_gt": ("probe", _make_imm_cmp_i32(">")),
    "i32_imm_ge": ("probe", _make_imm_cmp_i32(">=")),
    "u32_uni_imm_eq0": ("probe", _make_uni_imm_cmp_u32("==", 0)),
    "u32_uni_imm_ne0": ("probe", _make_uni_imm_cmp_u32("!=", 0)),
    "u32_uni_imm_gt5": ("probe", _make_uni_imm_cmp_u32(">", 5)),
    "u32_uni_imm_ge5": ("probe", _make_uni_imm_cmp_u32(">=", 5)),
    "u32_uni_imm_lt5": ("probe", _make_uni_imm_cmp_u32("<", 5)),
    "u32_uni_imm_le5": ("probe", _make_uni_imm_cmp_u32("<=", 5)),
    "u32_reg_uni_eq": ("probe", _make_uni_reg_cmp_u32("==")),
    "u32_reg_uni_ne": ("probe", _make_uni_reg_cmp_u32("!=")),
    "u32_reg_uni_lt": ("probe", _make_uni_reg_cmp_u32("<")),
    "u32_reg_uni_le": ("probe", _make_uni_reg_cmp_u32("<=")),
    "u32_reg_uni_gt": ("probe", _make_uni_reg_cmp_u32(">")),
    "u32_reg_uni_ge": ("probe", _make_uni_reg_cmp_u32(">=")),
    "early_ret_lt": ("probe", _make_uni_reg_early_ret("<")),
    "early_ret_le": ("probe", _make_uni_reg_early_ret("<=")),
    "early_ret_gt": ("probe", _make_uni_reg_early_ret(">")),
    "early_ret_ge": ("probe", _make_uni_reg_early_ret(">=")),
    "early_ret_eq": ("probe", _make_uni_reg_early_ret("==")),
    "early_ret_ne": ("probe", _make_uni_reg_early_ret("!=")),
    "while_u32_lt": ("probe", _make_while_cmp_u32("<")),
    "while_u32_le": ("probe", _make_while_cmp_u32("<=")),
    "while_u32_ne": ("probe", _make_while_cmp_u32("!=")),
    "while_i32_lt": ("probe", _make_while_cmp_i32("<")),
    "while_i32_le": ("probe", _make_while_cmp_i32("<=")),
    "while_i32_ne": ("probe", _make_while_cmp_i32("!=")),
    "f32_reg_lt": ("probe", _make_reg_cmp_f32("<")),
    "f32_reg_le": ("probe", _make_reg_cmp_f32("<=")),
    "f32_reg_eq": ("probe", _make_reg_cmp_f32("==")),
    "f32_reg_ne": ("probe", _make_reg_cmp_f32("!=")),
    "f32_reg_gt": ("probe", _make_reg_cmp_f32(">")),
    "f32_reg_ge": ("probe", _make_reg_cmp_f32(">=")),
    "u32_reg_lt_neg": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = a[tid];
    uint y = b[tid];
    if (x < y) {
        out[tid] = float(x) + 1.0f;
    } else {
        out[tid] = float(y) * 2.0f;
    }
}
""",
    ),
    "i32_reg_lt_neg": (
        "probe",
        _HEADER
        + """kernel void probe(device const int* a [[buffer(0)]],
                  device const int* b [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    int x = a[tid];
    int y = b[tid];
    if (x < y) {
        out[tid] = float(x) + 1.0f;
    } else {
        out[tid] = float(y) * 2.0f;
    }
}
""",
    ),
    "i16_reg_lt": (
        "probe",
        _HEADER
        + """kernel void probe(device const short* a [[buffer(0)]],
                  device const short* b [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    short x = a[tid];
    short y = b[tid];
    if (x < y) {
        out[tid] = float(x) + float(y) * 2.0f + 1.0f;
    }
}
""",
    ),
    "u16_reg_lt": (
        "probe",
        _HEADER
        + """kernel void probe(device const ushort* a [[buffer(0)]],
                  device const ushort* b [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    ushort x = a[tid];
    ushort y = b[tid];
    if (x < y) {
        out[tid] = float(x) + float(y) * 2.0f + 1.0f;
    }
}
""",
    ),
    "u32_two_preds": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device const uint* c [[buffer(2)]],
                  device float* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = a[tid];
    uint y = b[tid];
    uint z = c[tid];
    if (x < y && y < z) {
        out[tid] = float(x) + float(y) + float(z);
    }
}
""",
    ),
    "icmp_half_regs": (
        "probe",
        _HEADER
        + """kernel void probe(device const ushort2* a [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    ushort2 v = a[tid];
    uint r = 0u;
    if (v.x == 5u) r += 1u;
    if (v.y == 5u) r += 2u;
    if (v.x < v.y) r += 4u;
    if (v.y < v.x) r += 8u;
    out[tid] = r;
}
""",
    ),
    "u32_imm_hi8": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = a[tid];
    if (x == 0x80u) out[tid] = 1u;
    if (x == 0xffu) out[tid + 1] = 2u;
}
""",
    ),
    "f16_reg_cmp": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    half x = a[tid];
    half y = b[tid];
    if (x < y) out[tid] = 1u;
    if (x == y) out[tid + 1] = 2u;
    if (x >= y) out[tid + 2] = 4u;
}
""",
    ),
    "nested_if_return_psel": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  device const uint* in [[buffer(1)]],
                  constant uint& n [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    if (tid < n) {
        if (in[tid] > 5u) {
            out[tid] = 1u;
            return;
        }
        out[tid] = 3u;
    }
    out[tid + 1u] = 2u;
}
""",
    ),
    "multi_pred_if_while": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* in [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  constant uint& n0 [[buffer(2)]],
                  constant uint& n1 [[buffer(3)]],
                  constant uint& n2 [[buffer(4)]],
                  constant uint& n3 [[buffer(5)]],
                  uint tid [[thread_position_in_grid]]) {
    uint acc = in[tid];
    for (uint i = 0u; i < n0; ++i) {
        for (uint j = 0u; j < n1; ++j) {
            if (acc < n2) {
                if ((acc ^ i) == n3) {
                    acc += in[tid + i + j];
                }
            }
        }
    }
    out[tid] = acc;
}
""",
    ),
    "icmp_u16_hi_while": (
        "probe",
        _HEADER
        + """kernel void probe(device ushort2* buf [[buffer(0)]],
                  uint tid [[thread_position_in_grid]]) {
    ushort2 v = buf[tid];
    while (v.y < 10u) {
        v.x += 1u;
        v.y += 1u;
    }
    while (v.y == 10u) {
        v.x += 2u;
        v.y += 1u;
    }
    buf[tid] = v;
}
""",
    ),
}
