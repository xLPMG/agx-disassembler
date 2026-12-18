"""Differential probes for simdgroup and quadgroup shuffle/reduction instructions."""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""

PROBES: Dict[str, Tuple[str, str]] = {
    "simd_shuffles": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]],
                  uint lane [[thread_index_in_simdgroup]]) {
    float x = in[tid];
    out[tid + 0u] = simd_shuffle(x, (lane + 3u) & 31u);
    out[tid + 1u] = simd_shuffle_xor(x, 1u);
    out[tid + 2u] = simd_shuffle_down(x, 4u);
    out[tid + 3u] = simd_shuffle_up(x, 2u);
    out[tid + 4u] = simd_broadcast(x, 0u);
    out[tid + 5u] = simd_broadcast_first(x);
}
""",
    ),
    "simd_reductions": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = in[tid];
    out[tid + 0u] = simd_sum(x);
    out[tid + 1u] = simd_max(x);
    out[tid + 2u] = simd_min(x);
    out[tid + 3u] = simd_prefix_exclusive_sum(x);
}
""",
    ),
    "simd_int_and_quad": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* in [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = in[tid];
    out[tid + 0u] = simd_shuffle_xor(x, 16u);
    out[tid + 1u] = quad_shuffle_xor(x, 1u);
    out[tid + 2u] = simd_sum(x);
}
""",
    ),
    "simd_shuf_diff": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device const uint* lane_src [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = in[tid];
    uint l = lane_src[tid];
    float y = simd_shuffle(x, l);
    float z = simd_shuffle_xor(y, 2u);
    out[tid] = z;
}
""",
    ),
    "simd_red_diff": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = a[tid];
    uint y = b[tid];
    uint s0 = simd_sum(x);
    uint s1 = simd_sum(y);
    out[tid] = s0 + s1;
}
""",
    ),
}
