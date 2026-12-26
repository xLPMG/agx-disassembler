"""Differential probes isolating scoreboard, wait, and barrier bitfields on applegpu_g15s."""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""

PROBES: Dict[str, Tuple[str, str]] = {
    "ld_use_dist_0": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = in0[tid];
    out[tid] = x * 1.5f;
}
""",
    ),
    "ld_use_dist_1": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  device float* out2 [[buffer(2)]],
                  constant float& c [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = in0[tid];
    float t = float(tid) * c + 1.0f;
    out2[tid] = t;
    out[tid] = x * 1.5f;
}
""",
    ),
    "ld_use_dist_2": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  device float* out2 [[buffer(2)]],
                  constant float& c [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = in0[tid];
    float t = float(tid) * c + 1.0f;
    t = max(t, 0.5f) * c + 2.0f;
    out2[tid] = t;
    out[tid] = x * 1.5f;
}
""",
    ),
    "ld_use_dist_4": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  device float* out2 [[buffer(2)]],
                  constant float& c [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = in0[tid];
    float t = float(tid) * c + 1.0f;
    t = max(t, 0.5f) * c + 2.0f;
    t = min(t, 9.0f) * c + 3.0f;
    t = max(t, 1.0f) * c + 4.0f;
    out2[tid] = t;
    out[tid] = x * 1.5f;
}
""",
    ),
    "ld_use_dist_8": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  device float* out2 [[buffer(2)]],
                  constant float& c [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = in0[tid];
    float t = float(tid) * c + 1.0f;
    t = max(t, 0.5f) * c + 2.0f;
    t = min(t, 9.0f) * c + 3.0f;
    t = max(t, 1.0f) * c + 4.0f;
    t = min(t, 8.0f) * c + 5.0f;
    t = max(t, 2.0f) * c + 6.0f;
    t = min(t, 7.0f) * c + 7.0f;
    t = max(t, 3.0f) * c + 8.0f;
    out2[tid] = t;
    out[tid] = x * 1.5f;
}
""",
    ),
    "ld2_fifo": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = a[tid];
    float y = b[tid];
    float s = x + 1.0f;
    s = s * y;
    out[tid] = s;
}
""",
    ),
    "ld2_lifo": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = a[tid];
    float y = b[tid];
    float s = y + 1.0f;
    s = s * x;
    out[tid] = s;
}
""",
    ),
    "ld3_fifo": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device const float* c [[buffer(2)]],
                  device float* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = a[tid];
    float y = b[tid];
    float z = c[tid];
    float s = (x + 1.0f) * y + z;
    out[tid] = s;
}
""",
    ),
    "ld3_lifo": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device const float* c [[buffer(2)]],
                  device float* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = a[tid];
    float y = b[tid];
    float z = c[tid];
    float s = (z + 1.0f) * y + x;
    out[tid] = s;
}
""",
    ),
    "ld_to_fadd": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = in0[tid];
    out[tid] = x + 2.0f;
}
""",
    ),
    "ld_to_f16": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* in0 [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    half x = in0[tid];
    out[tid] = x + half(2.0h);
}
""",
    ),
    "ld_to_iadd": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* in0 [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = in0[tid];
    out[tid] = x + tid;
}
""",
    ),
    "ld_to_imad": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* in0 [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = in0[tid];
    out[tid] = x * 3u + tid;
}
""",
    ),
    "ld_to_shl": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* in0 [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = in0[tid];
    out[tid] = x << 3u;
}
""",
    ),
    "ld_to_bitop": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* in0 [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = in0[tid];
    out[tid] = x ^ 0x55u;
}
""",
    ),
    "ld_to_mov": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* in0 [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = in0[tid];
    out[tid] = x;
}
""",
    ),
    "ld_to_dev_st": (
        "probe",
        _HEADER
        + """kernel void probe(device const float4* in0 [[buffer(0)]],
                  device float4* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float4 x = in0[tid];
    out[tid] = x;
}
""",
    ),
    "ld_to_tg_st": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tgit [[thread_index_in_threadgroup]],
                  uint tid [[thread_position_in_grid]]) {
    threadgroup float tg[64];
    float x = in0[tid];
    tg[tgit & 63] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tid] = tg[(tgit ^ 1) & 63];
}
""",
    ),
    "ld_to_mma": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint lane [[thread_index_in_simdgroup]]) {
    simdgroup_half8x8 ma;
    simdgroup_half8x8 mb;
    simdgroup_float8x8 mc = simdgroup_float8x8(0.0f);
    simdgroup_load(ma, a, 8);
    simdgroup_load(mb, b, 8);
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    simdgroup_store(mc, out, 8);
    (void)lane;
}
""",
    ),
    "ld_to_sfu": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = in0[tid];
    out[tid] = rsqrt(x);
}
""",
    ),
    "ld_to_conv": (
        "probe",
        _HEADER
        + """kernel void probe(device const int* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    int x = in0[tid];
    out[tid] = float(x);
}
""",
    ),
    "tg_ld_use": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tgit [[thread_index_in_threadgroup]],
                  uint tid [[thread_position_in_grid]]) {
    threadgroup float tg[64];
    tg[tgit & 63] = in0[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y = tg[(tgit ^ 1) & 63];
    out[tid] = y * 2.0f + 1.0f;
}
""",
    ),
    "local_ld_use": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  device const uint* idx [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float buf[112];
    for (uint i = 0; i < 112; ++i) {
        buf[i] = in0[tid + i];
    }
    uint j = idx[tid] & 111u;
    float y = buf[j];
    out[tid] = y * 3.0f + 1.0f;
}
""",
    ),
    "atomic_ld_use": (
        "probe",
        _HEADER
        + """kernel void probe(device atomic_uint* acc [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    uint prev = atomic_fetch_add_explicit(acc, 1u, memory_order_relaxed);
    out[tid] = prev + 7u;
}
""",
    ),
    "mma_chain_indep": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device float* out0 [[buffer(2)]],
                  device float* out1 [[buffer(3)]]) {
    simdgroup_half8x8 ma, mb;
    simdgroup_float8x8 mc0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 mc1 = simdgroup_float8x8(0.0f);
    simdgroup_load(ma, a, 8);
    simdgroup_load(mb, b, 8);
    simdgroup_multiply_accumulate(mc0, ma, mb, mc0);
    simdgroup_multiply_accumulate(mc1, mb, ma, mc1);
    simdgroup_store(mc0, out0, 8);
    simdgroup_store(mc1, out1, 8);
}
""",
    ),
    "mma_chain_dep": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device float* out0 [[buffer(2)]]) {
    simdgroup_half8x8 ma, mb;
    simdgroup_float8x8 mc = simdgroup_float8x8(0.0f);
    simdgroup_load(ma, a, 8);
    simdgroup_load(mb, b, 8);
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    simdgroup_multiply_accumulate(mc, mb, ma, mc);
    simdgroup_store(mc, out0, 8);
}
""",
    ),
    "barrier_none": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tgit [[thread_index_in_threadgroup]],
                  uint tid [[thread_position_in_grid]]) {
    threadgroup float tg[64];
    tg[tgit & 63] = in0[tid];
    threadgroup_barrier(mem_flags::mem_none);
    out[tid] = tg[tgit & 63];
}
""",
    ),
    "barrier_tg": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tgit [[thread_index_in_threadgroup]],
                  uint tid [[thread_position_in_grid]]) {
    threadgroup float tg[64];
    tg[tgit & 63] = in0[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tid] = tg[(tgit ^ 1) & 63];
}
""",
    ),
    "barrier_dev": (
        "probe",
        _HEADER
        + """kernel void probe(device float* buf [[buffer(0)]],
                  uint tid [[thread_position_in_grid]]) {
    buf[tid] = buf[tid] + 1.0f;
    threadgroup_barrier(mem_flags::mem_device);
    buf[tid] = buf[tid] * 2.0f;
}
""",
    ),
    "barrier_dev_tg": (
        "probe",
        _HEADER
        + """kernel void probe(device float* buf [[buffer(0)]],
                  uint tgit [[thread_index_in_threadgroup]],
                  uint tid [[thread_position_in_grid]]) {
    threadgroup float tg[64];
    buf[tid] = buf[tid] + 1.0f;
    tg[tgit & 63] = buf[tid];
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    buf[tid] = tg[(tgit ^ 1) & 63] * 2.0f;
}
""",
    ),
    "simd_barrier_none": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tgit [[thread_index_in_threadgroup]],
                  uint tid [[thread_position_in_grid]]) {
    threadgroup float tg[64];
    tg[tgit & 63] = in0[tid];
    simdgroup_barrier(mem_flags::mem_none);
    out[tid] = tg[tgit & 63];
}
""",
    ),
    "simd_barrier_tg": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tgit [[thread_index_in_threadgroup]],
                  uint tid [[thread_position_in_grid]]) {
    threadgroup float tg[64];
    tg[tgit & 63] = in0[tid];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    out[tid] = tg[(tgit ^ 1) & 63];
}
""",
    ),
    "simd_barrier_dev": (
        "probe",
        _HEADER
        + """kernel void probe(device float* buf [[buffer(0)]],
                  uint tid [[thread_position_in_grid]]) {
    buf[tid] = buf[tid] + 1.0f;
    simdgroup_barrier(mem_flags::mem_device);
    buf[tid] = buf[tid] * 2.0f;
}
""",
    ),
    "loop_load_compute": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& n [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float acc = 0.0f;
    float cur = in0[tid];
    for (uint i = 1u; i < n; ++i) {
        float nxt = in0[tid + i];
        acc = fma(cur, 1.5f, acc);
        cur = nxt;
    }
    out[tid] = acc + cur;
}
""",
    ),
    "wait_sfu_slots": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float a = in[tid];
    float b = in[tid + 1u];
    float c = in[tid + 2u];
    float d = in[tid + 3u];
    out[tid + 0u] = rsqrt(a);
    out[tid + 1u] = log2(b);
    out[tid + 2u] = exp2(c);
    out[tid + 3u] = 1.0f / d;
}
""",
    ),
    "wait_simd_reduce_slots": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float a = in[tid];
    float b = in[tid + 1u];
    float s0 = simd_sum(a);
    float s1 = simd_sum(b);
    out[tid] = s0 + s1;
}
""",
    ),
    "wait_tg_atomic_slots": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* in [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  threadgroup atomic_uint* tg [[threadgroup(0)]],
                  uint tgit [[thread_position_in_threadgroup]]) {
    uint v = in[tgit];
    uint old = atomic_fetch_add_explicit(&tg[tgit & 3u], v, memory_order_relaxed);
    out[tgit] = old;
}
""",
    ),
}
