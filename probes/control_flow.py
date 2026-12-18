"""Differential probes for branches, loops, execution-mask predication, and barriers."""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""

PROBES: Dict[str, Tuple[str, str]] = {
    "if_uniform": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& flag [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float v = in[tid];
    if (flag != 0u) {
        v = v + 1.0f;
    }
    out[tid] = v;
}
""",
    ),
    "if_divergent": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float v = in[tid];
    if ((tid & 1u) != 0u) {
        v = v * 2.0f + 1.0f;
    }
    out[tid] = v;
}
""",
    ),
    "if_else_divergent": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float v = in[tid];
    if (v > 0.0f) {
        v = v + 1.0f;
    } else {
        v = v - 1.0f;
    }
    out[tid] = v;
}
""",
    ),
    "early_return": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& n [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    if (tid >= n) {
        return;
    }
    out[tid] = in[tid] + 1.0f;
}
""",
    ),
    "loop_dynamic_short": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& count [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float acc = 0.0f;
    for (uint i = 0; i < count; ++i) {
        acc += in[tid + i];
    }
    out[tid] = acc;
}
""",
    ),
    "loop_dynamic_long": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& count [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float acc = 0.0f;
    for (uint i = 0; i < count; ++i) {
        float x0 = in[tid + i * 4u + 0u];
        float x1 = in[tid + i * 4u + 1u];
        float x2 = in[tid + i * 4u + 2u];
        float x3 = in[tid + i * 4u + 3u];
        acc = fma(x0, x1, acc);
        acc = fma(x2, x3, acc);
        acc = acc + 1.0f;
    }
    out[tid] = acc;
}
""",
    ),
    "loop_two_sequential": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& count [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float a = 0.0f;
    for (uint i = 0; i < count; ++i) {
        a += in[tid + i];
    }
    float b = 0.0f;
    for (uint j = 0; j < count; ++j) {
        b += in[tid + j + 16u];
    }
    out[tid] = a + b;
}
""",
    ),
    "loop_nested": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& outer_n [[buffer(2)]],
                  constant uint& inner_n [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    float acc = 0.0f;
    for (uint i = 0; i < outer_n; ++i) {
        for (uint j = 0; j < inner_n; ++j) {
            acc += in[tid + i * inner_n + j];
        }
    }
    out[tid] = acc;
}
""",
    ),
    "barrier_tg": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]],
                  uint tgit [[thread_position_in_threadgroup]]) {
    threadgroup float buf[64];
    buf[tgit] = in[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tid] = buf[(tgit + 1u) & 63u];
}
""",
    ),
    "barrier_dev": (
        "probe",
        _HEADER
        + """kernel void probe(device float* data [[buffer(0)]],
                  uint tid [[thread_position_in_grid]]) {
    data[tid] = data[tid] + 1.0f;
    threadgroup_barrier(mem_flags::mem_device);
    data[tid] = data[tid] * 2.0f;
}
""",
    ),
    "barrier_none": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]],
                  uint tgit [[thread_position_in_threadgroup]]) {
    threadgroup float buf[64];
    buf[tgit] = in[tid];
    threadgroup_barrier(mem_flags::mem_none);
    out[tid] = buf[tgit];
}
""",
    ),
    "simd_barrier": (
        "probe",
        _HEADER
        + """kernel void probe(device float* data [[buffer(0)]],
                  uint tid [[thread_position_in_grid]]) {
    data[tid] = data[tid] + 1.0f;
    simdgroup_barrier(mem_flags::mem_device);
    data[tid] = data[tid] * 2.0f;
}
""",
    ),
}
