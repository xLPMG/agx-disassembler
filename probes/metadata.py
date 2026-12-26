"""Differential probes isolating pipeline metadata sections and constant preambles."""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""

PROBES: Dict[str, Tuple[str, str]] = {
    "gpr_low": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in[tid] + 1.0f;
}
""",
    ),
    "gpr_mid": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float v0 = in[tid + 0];
    float v1 = in[tid + 1];
    float v2 = in[tid + 2];
    float v3 = in[tid + 3];
    float v4 = in[tid + 4];
    float v5 = in[tid + 5];
    float v6 = in[tid + 6];
    float v7 = in[tid + 7];
    float s = (v0 * 1.1f + v1 * 1.2f) + (v2 * 1.3f + v3 * 1.4f);
    s += (v4 * 1.5f + v5 * 1.6f) + (v6 * 1.7f + v7 * 1.8f);
    out[tid] = s;
}
""",
    ),
    "gpr_high": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float a0 = in[tid + 0],  a1 = in[tid + 1],  a2 = in[tid + 2],  a3 = in[tid + 3];
    float a4 = in[tid + 4],  a5 = in[tid + 5],  a6 = in[tid + 6],  a7 = in[tid + 7];
    float a8 = in[tid + 8],  a9 = in[tid + 9],  a10 = in[tid + 10], a11 = in[tid + 11];
    float a12 = in[tid + 12], a13 = in[tid + 13], a14 = in[tid + 14], a15 = in[tid + 15];
    float b0 = a0 * a8 + a1,  b1 = a1 * a9 + a2,  b2 = a2 * a10 + a3, b3 = a3 * a11 + a4;
    float b4 = a4 * a12 + a5, b5 = a5 * a13 + a6, b6 = a6 * a14 + a7, b7 = a7 * a15 + a0;
    float c0 = b0 + b1 + b2 + b3 + a0 + a2 + a4 + a6;
    float c1 = b4 + b5 + b6 + b7 + a8 + a10 + a12 + a14;
    out[tid] = c0 * 0.5f + c1 * 0.25f + a1 + a3 + a5 + a7 + a9 + a11 + a13 + a15;
}
""",
    ),
    "buf_1": (
        "probe",
        _HEADER
        + """kernel void probe(device float* out [[buffer(0)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = float(tid);
}
""",
    ),
    "buf_2": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in0[tid];
}
""",
    ),
    "buf_4": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device const float* c [[buffer(2)]],
                  device float* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] + b[tid] * c[tid];
}
""",
    ),
    "buf_with_const_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& scale [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in0[tid] * float(scale);
}
""",
    ),
    "buf_with_const_struct": (
        "probe",
        _HEADER
        + """struct Params {
    uint stride;
    uint offset;
    float alpha;
    float beta;
};

kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant Params& params [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in0[tid * params.stride + params.offset] * params.alpha + params.beta;
}
""",
    ),
    "tg_none": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tgit [[thread_index_in_threadgroup]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in0[tid] + float(tgit);
}
""",
    ),
    "tg_128b": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* in0 [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  uint tgit [[thread_index_in_threadgroup]],
                  uint tid [[thread_position_in_grid]]) {
    threadgroup half scratch[64];
    scratch[tgit & 63] = in0[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tid] = scratch[(tgit ^ 1) & 63];
}
""",
    ),
    "tg_1024b": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tgit [[thread_index_in_threadgroup]],
                  uint tid [[thread_position_in_grid]]) {
    threadgroup float scratch[256];
    scratch[tgit & 255] = in0[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tid] = scratch[(tgit ^ 1) & 255];
}
""",
    ),
    "tg_4096b": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tgit [[thread_index_in_threadgroup]],
                  uint tid [[thread_position_in_grid]]) {
    threadgroup float scratch[1024];
    scratch[tgit & 1023] = in0[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tid] = scratch[(tgit ^ 1) & 1023];
}
""",
    ),
    "tg_dynamic": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  threadgroup float* scratch [[threadgroup(0)]],
                  uint tgit [[thread_index_in_threadgroup]],
                  uint tid [[thread_position_in_grid]]) {
    scratch[tgit] = in0[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tid] = scratch[tgit ^ 1];
}
""",
    ),
    "tg_with_barrier": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tgit [[thread_index_in_threadgroup]],
                  uint tid [[thread_position_in_grid]]) {
    threadgroup float scratch[64];
    scratch[tgit & 63] = in0[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tid] = scratch[(tgit ^ 1) & 63];
}
""",
    ),
    "tg_no_barrier": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tgit [[thread_index_in_threadgroup]],
                  uint tid [[thread_position_in_grid]]) {
    threadgroup float scratch[64];
    scratch[tgit & 63] = in0[tid];
    out[tid] = scratch[tgit & 63] * 2.0f;
}
""",
    ),
    "spill_none": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in0[tid] * 2.0f;
}
""",
    ),
    "spill_small": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  device const uint* idx [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float buf[16];
    for (uint i = 0; i < 16; ++i) {
        buf[i] = in0[tid + i];
    }
    uint j = idx[tid] & 15u;
    buf[j] = buf[j] * 2.0f + 1.0f;
    out[tid] = buf[(j + 3u) & 15u];
}
""",
    ),
    "spill_large": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  device const uint* idx [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float buf[128];
    for (uint i = 0; i < 128; ++i) {
        buf[i] = in0[tid + i];
    }
    uint j = idx[tid] & 127u;
    buf[j] = buf[j] * 2.0f + 1.0f;
    out[tid] = buf[(j + 7u) & 127u];
}
""",
    ),
    "custom_entry_name": (
        "my_custom_kernel",
        _HEADER
        + """kernel void my_custom_kernel(device const float* in0 [[buffer(0)]],
                             device float* out [[buffer(1)]],
                             uint tid [[thread_position_in_grid]]) {
    out[tid] = in0[tid] + 3.0f;
}
""",
    ),
    "max_threads_256": (
        "probe",
        _HEADER
        + """[[max_total_threads_per_threadgroup(256)]]
kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in0[tid] + 4.0f;
}
""",
    ),
    "preamble_empty": (
        "probe",
        _HEADER
        + """kernel void probe(device float* out [[buffer(0)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = 0.0f;
}
""",
    ),
    "preamble_const_load_1": (
        "probe",
        _HEADER
        + """kernel void probe(device float* out [[buffer(0)]],
                  constant float& c0 [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = c0 + float(tid);
}
""",
    ),
    "preamble_const_load_2": (
        "probe",
        _HEADER
        + """kernel void probe(device float* out [[buffer(0)]],
                  constant float& c0 [[buffer(1)]],
                  constant float& c1 [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = c0 * float(tid) + c1;
}
""",
    ),
    "preamble_const_expr": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& n [[buffer(2)]],
                  constant uint& m [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    uint stride = (n + 1u) * 4u + m;
    out[tid] = in0[tid + stride];
}
""",
    ),
    "buf_sparse_bindings": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(3)]],
                  device float* out [[buffer(5)]],
                  constant float& alpha [[buffer(7)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] * alpha + b[tid];
}
""",
    ),
    "preamble_f32_mul_u": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* d0 [[buffer(0)]],
                  constant uint& c [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = d0[tid] + float(c) * 3.0f;
}
""",
    ),
    "preamble_f32_add_u": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* d0 [[buffer(0)]],
                  constant uint& c [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = d0[tid] + (float(c) + 3.0f);
}
""",
    ),
    "preamble_select_u": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* d0 [[buffer(0)]],
                  constant uint& a [[buffer(1)]],
                  constant uint& b [[buffer(2)]],
                  device uint* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    uint m = (a > b) ? (a + 7u) : (b + 11u);
    out[tid] = uint(d0[tid]) + m;
}
""",
    ),
    "preamble_mov4_u": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* d0 [[buffer(0)]],
                  constant uint& a [[buffer(1)]],
                  constant uint& b [[buffer(2)]],
                  device uint* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = a + b;
    uint y = x * 3u;
    uint z = x ^ 0x55u;
    out[tid] = d0[tid] + x + y + z;
}
""",
    ),
}
