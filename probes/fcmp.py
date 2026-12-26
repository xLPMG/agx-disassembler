"""Differential probes for floating-point compare, select, min/max, and float predication."""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""

PROBES: Dict[str, Tuple[str, str]] = {
    "f32_cmp_ops": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = a[tid];
    float y = b[tid];
    out[tid + 0u] = (x < y) ? 1u : 0u;
    out[tid + 1u] = (x <= y) ? 1u : 0u;
    out[tid + 2u] = (x == y) ? 1u : 0u;
    out[tid + 3u] = (x != y) ? 1u : 0u;
    out[tid + 4u] = (x > y) ? 1u : 0u;
    out[tid + 5u] = (x >= y) ? 1u : 0u;
}
""",
    ),
    "f32_min_max_clamp": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = a[tid];
    float y = b[tid];
    out[tid + 0u] = min(x, y);
    out[tid + 1u] = max(x, y);
    out[tid + 2u] = clamp(x, 0.0f, 1.0f);
}
""",
    ),
    "f16_min_max_select": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device half* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    half x = a[tid];
    half y = b[tid];
    out[tid + 0u] = min(x, y);
    out[tid + 1u] = max(x, y);
    out[tid + 2u] = select(x, y, x < y);
}
""",
    ),
    "f32_select": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device const float* c [[buffer(2)]],
                  device float* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = select(a[tid], b[tid], c[tid] < 0.5f);
}
""",
    ),
    "if_fcmp": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float v = a[tid];
    if (v > 0.0f) {
        out[tid] = v * 2.0f + 1.0f;
        out[tid + 1u] = v + 3.0f;
    }
}
""",
    ),
    "while_fcmp": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float v = a[tid];
    float acc = 0.0f;
    while (v > 0.0f) {
        acc += v;
        v -= 1.0f;
    }
    out[tid] = acc;
}
""",
    ),
    "cmpsel_variants": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* fa [[buffer(0)]],
                  device const float* fb [[buffer(1)]],
                  device const half2* ha [[buffer(2)]],
                  device const uint* ua [[buffer(3)]],
                  constant float& uf [[buffer(4)]],
                  constant uint& uu [[buffer(5)]],
                  device float* of [[buffer(6)]],
                  device half2* oh [[buffer(7)]],
                  device uint* ou [[buffer(8)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = fa[tid];
    float y = fb[tid];
    of[tid + 0u] = min(x, y);
    of[tid + 1u] = max(x, y);
    of[tid + 2u] = min(x, 0.5f);
    of[tid + 3u] = max(x, uf);
    of[tid + 4u] = (x < y) ? 1.0f : 2.0f;
    of[tid + 5u] = (x == 0.5f) ? x : uf;
    of[tid + 6u] = (x <= 0.0f) ? y : 0.25f;
    half2 h = ha[tid];
    oh[tid + 0u] = half2(min(h.x, h.y), max(h.x, h.y));
    oh[tid + 1u] = half2(min(h.x, half(0.5h)), max(h.y, half(1.0h)));
    uint u = ua[tid];
    ou[tid + 0u] = min(u, 122u);
    ou[tid + 1u] = min(u, 123u);
    ou[tid + 2u] = min(u, 128u);
    ou[tid + 3u] = max(u, 129u);
    ou[tid + 4u] = min(int(u), int(uu));
    ou[tid + 5u] = max(int(u), -5);
    ou[tid + 6u] = (u < uu) ? u : 99u;
}
""",
    ),
    "while_fcmp_fimm_vals": (
        "probe",
        _HEADER
        + """kernel void probe(device float* fbuf [[buffer(0)]],
                  device half* hbuf [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float v = fbuf[tid];
    while (v > 0.5f) { v -= 0.25f; }
    while (v > 1.0625f) { v -= 0.25f; }
    while (v > -1.0f) { v -= 0.25f; }
    fbuf[tid] = v;
    half h = hbuf[tid];
    while (h > half(0.0h)) { h -= half(0.25h); }
    while (h > half(1.0625h)) { h -= half(0.25h); }
    while (h > half(-1.0h)) { h -= half(0.25h); }
    hbuf[tid] = h;
}
""",
    ),
    "icmpsel_val_mods": (
        "probe",
        _HEADER
        + """kernel void probe(device const float4* in [[buffer(0)]],
                  constant float& u0 [[buffer(1)]],
                  device float4* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float4 v = in[tid];
    bool c = (v.w > 0.0f);
    float r0 = c ? (-v.x) : v.y;
    float r1 = c ? v.x : (-v.y);
    float r2 = c ? fabs(v.x) : (-fabs(v.y));
    float r3 = c ? (-u0) : fabs(u0);
    out[tid] = float4(r0, r1, r2, r3);
}
""",
    ),
}
