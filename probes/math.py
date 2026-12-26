"""Differential probes for transcendental and special float math instructions."""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""

PROBES: Dict[str, Tuple[str, str]] = {
    "f32_sfu_ops": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = in[tid];
    out[tid + 0u] = 1.0f / x;
    out[tid + 1u] = rsqrt(x);
    out[tid + 2u] = sqrt(x);
    out[tid + 3u] = exp2(x);
    out[tid + 4u] = log2(x);
    out[tid + 5u] = fast::sin(x);
    out[tid + 6u] = fast::cos(x);
}
""",
    ),
    "f32_round_ops": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = in[tid];
    out[tid + 0u] = abs(x);
    out[tid + 1u] = fract(x);
    out[tid + 2u] = floor(x);
    out[tid + 3u] = ceil(x);
    out[tid + 4u] = rint(x);
    out[tid + 5u] = trunc(x);
}
""",
    ),
    "f16_math_ops": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* in [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    half x = in[tid];
    out[tid + 0u] = half(1.0h) / x;
    out[tid + 1u] = rsqrt(x);
    out[tid + 2u] = sqrt(x);
    out[tid + 3u] = exp2(x);
    out[tid + 4u] = log2(x);
    out[tid + 5u] = abs(x);
    out[tid + 6u] = floor(x);
    out[tid + 7u] = ceil(x);
}
""",
    ),
    "sfu_f16_hi": (
        "probe",
        _HEADER
        + """kernel void probe(device const half2* in [[buffer(0)]],
                  device half2* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    half2 v = in[tid];
    out[tid + 0u] = half2(half(1.0h) / v.x, half(1.0h) / v.y);
    out[tid + 1u] = half2(rsqrt(v.x), rsqrt(v.y));
    out[tid + 2u] = half2(rint(v.x), trunc(v.y));
}
""",
    ),
    "f32_pow": (
        "probe",
        _HEADER
        + """kernel void probe(device const float4* in [[buffer(0)]],
                  device float2* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float4 v = in[tid];
    out[tid] = float2(pow(v.x, v.y), pow(v.z, v.w));
}
""",
    ),
    "f32_powr": (
        "probe",
        _HEADER
        + """kernel void probe(device const float2* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float2 v = in[tid];
    out[tid] = powr(v.x, v.y);
}
""",
    ),
    "f16_pow": (
        "probe",
        _HEADER
        + """kernel void probe(device const half4* in [[buffer(0)]],
                  device half2* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    half4 v = in[tid];
    out[tid] = half2(pow(v.x, v.y), pow(v.z, v.w));
}
""",
    ),
    "f32_tan": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = tan(in[tid]);
}
""",
    ),
}
