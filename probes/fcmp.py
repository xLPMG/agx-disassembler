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
}
