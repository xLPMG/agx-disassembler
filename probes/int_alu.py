"""Differential probes for integer ALU, multiply-add, shifts, bitwise ops, and address math."""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""

PROBES: Dict[str, Tuple[str, str]] = {
    "iadd_u32_rr": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] + b[tid];
}
""",
    ),
    "iadd_u32_imm": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] + 17u;
}
""",
    ),
    "isub_u32_rr": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] - b[tid];
}
""",
    ),
    "iadd_u64_rr": (
        "probe",
        _HEADER
        + """kernel void probe(device const ulong* a [[buffer(0)]],
                  device const ulong* b [[buffer(1)]],
                  device ulong* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] + b[tid];
}
""",
    ),
    "iadd_shl": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] + (b[tid] << 3);
}
""",
    ),
    "imul_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] * b[tid];
}
""",
    ),
    "imad_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device const uint* c [[buffer(2)]],
                  device uint* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] * b[tid] + c[tid];
}
""",
    ),
    "imad_u16": (
        "probe",
        _HEADER
        + """kernel void probe(device const ushort* a [[buffer(0)]],
                  device const ushort* b [[buffer(1)]],
                  device const ushort* c [[buffer(2)]],
                  device ushort* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] * b[tid] + c[tid];
}
""",
    ),
    "imad_ptr_offset": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& stride [[buffer(2)]],
                  uint tid [[thread_position_in_grid]],
                  uint tgid [[threadgroup_position_in_grid]]) {
    out[tid] = in[tgid * stride + tid];
}
""",
    ),
    "imad_u64": (
        "probe",
        _HEADER
        + """kernel void probe(device const ulong* a [[buffer(0)]],
                  device const ulong* b [[buffer(1)]],
                  device const ulong* c [[buffer(2)]],
                  device ulong* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] * b[tid] + c[tid];
}
""",
    ),
    "shl_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] << (b[tid] & 31u);
}
""",
    ),
    "shr_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] >> (b[tid] & 31u);
}
""",
    ),
    "shr_u32_imm": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] >> 5;
}
""",
    ),
    "asr_i32": (
        "probe",
        _HEADER
        + """kernel void probe(device const int* a [[buffer(0)]],
                  device const int* b [[buffer(1)]],
                  device int* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] >> (b[tid] & 31);
}
""",
    ),
    "and_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] & b[tid];
}
""",
    ),
    "and_u32_imm": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] & 0x1fu;
}
""",
    ),
    "or_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] | b[tid];
}
""",
    ),
    "xor_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] ^ b[tid];
}
""",
    ),
    "bfe_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = extract_bits(a[tid], 4u, 7u);
}
""",
    ),
    "min_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = min(a[tid], b[tid]);
}
""",
    ),
    "max_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = max(a[tid], b[tid]);
}
""",
    ),
    "select_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device const uint* c [[buffer(2)]],
                  device uint* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = select(a[tid], b[tid], c[tid] > 10u);
}
""",
    ),
    "const_buf_u32": (
        "probe",
        _HEADER
        + """struct Params { uint M; uint N; uint K; uint lda; };
kernel void probe(constant Params& p [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = p.M * p.N + p.K + p.lda + tid;
}
""",
    ),
    "zext_loaded_u16": (
        "probe",
        _HEADER
        + """kernel void probe(device const ushort* a [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = uint(a[tid]);
}
""",
    ),
    "not_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = ~a[tid];
}
""",
    ),
    "neg_i32": (
        "probe",
        _HEADER
        + """kernel void probe(device const int* a [[buffer(0)]],
                  device int* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = -a[tid];
}
""",
    ),
    "clz_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = clz(a[tid]);
}
""",
    ),
    "popcount_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = popcount(a[tid]);
}
""",
    ),
    "iadd_high_regs": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    uint v[20];
    for (uint i = 0; i < 20; ++i) {
        v[i] = a[tid + i];
    }
    uint acc = 0;
    for (uint i = 0; i < 20; ++i) {
        acc += v[i];
    }
    out[tid] = acc;
}
""",
    ),
    "u64_add_const": (
        "probe",
        _HEADER
        + """kernel void probe(device const ulong* a [[buffer(0)]],
                  device ulong* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] + 0x100000001ul;
}
""",
    ),
    "icmp_eq_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = (a[tid] == b[tid]) ? 10u : 20u;
}
""",
    ),
    "loop_step_1": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& K [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float acc = 0.0f;
    uint k = 0u;
    do {
        acc += in[tid + k];
        k += 1u;
    } while (k < K);
    out[tid] = acc;
}
""",
    ),
    "loop_step_32": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& K [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float acc = 0.0f;
    uint k = 0u;
    do {
        acc += in[tid + k];
        k += 32u;
    } while (k < K);
    out[tid] = acc;
}
""",
    ),
    "u16_idx_load": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* in [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  constant uint& ld [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    ushort idx0 = ushort(tid * ld + 3u);
    ushort idx1 = ushort((tid ^ 1u) * ld + 7u);
    out[tid] = in[idx0] + in[idx1];
}
""",
    ),
    "u16_sat_math": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device ushort* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = a[tid];
    uint y = b[tid];
    out[tid] = ushort(min(x + y, 65535u));
}
""",
    ),
    "i32_to_u16_clamp": (
        "probe",
        _HEADER
        + """kernel void probe(device const int* a [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  device const half* src [[buffer(2)]],
                  constant int& bound [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    int idx = clamp(int(tid) - 4, 0, bound - 1);
    out[tid] = src[idx];
}
""",
    ),
    "u32_mul_hi_add": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = mulhi(a[tid], b[tid]);
}
""",
    ),
    "short_loop_u16_step": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& K [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float acc = 0.0f;
    for (uint k = 0; k < K; k += 32u) {
        acc += in[tid + k];
        acc += in[tid + k + 1u];
    }
    out[tid] = acc;
}
""",
    ),
    "int_reg_diff": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device const uint* c [[buffer(2)]],
                  constant uint& ua [[buffer(3)]],
                  device uint* out [[buffer(4)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = a[tid];
    uint y = b[tid];
    uint z = c[tid];
    out[tid + 0u] = x + y;
    out[tid + 1u] = x - y;
    out[tid + 2u] = x + ua;
    out[tid + 3u] = x * y;
    out[tid + 4u] = x * y + z;
    out[tid + 5u] = x * ua + z;
    out[tid + 6u] = x << (y & 31u);
    out[tid + 7u] = x >> (y & 31u);
    out[tid + 8u] = uint(int(x) >> (int(y) & 31));
    out[tid + 9u] = x & y;
    out[tid + 10u] = x | y;
    out[tid + 11u] = x ^ y;
    out[tid + 12u] = ~x;
    out[tid + 13u] = clz(x);
    out[tid + 14u] = popcount(x);
    out[tid + 15u] = extract_bits(x, 3u, 5u);
}
""",
    ),
    "int_u16_diff": (
        "probe",
        _HEADER
        + """kernel void probe(device const ushort* a [[buffer(0)]],
                  device const ushort* b [[buffer(1)]],
                  device const ushort* c [[buffer(2)]],
                  device ushort* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    ushort x = a[tid];
    ushort y = b[tid];
    ushort z = c[tid];
    out[tid + 0u] = x + y;
    out[tid + 1u] = x - y;
    out[tid + 2u] = x * y + z;
    out[tid + 3u] = x & y;
    out[tid + 4u] = x | y;
    out[tid + 5u] = x << (y & 15u);
}
""",
    ),
    "bitop_imm_vals": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = a[tid];
    out[tid + 0u] = x & 0x07u;
    out[tid + 1u] = x & 0x1fu;
    out[tid + 2u] = x & 0x7fu;
    out[tid + 3u] = x & 0xffu;
    out[tid + 4u] = x & 0x1234u;
    out[tid + 5u] = x | 0x0fu;
    out[tid + 6u] = x ^ 0x55u;
}
""",
    ),
    "int_u_and_imm": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  constant uint& k [[buffer(1)]],
                  constant uint& k2 [[buffer(2)]],
                  device uint* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = a[tid];
    out[tid + 0u] = x + k;
    out[tid + 1u] = x - k;
    out[tid + 2u] = k - x;
    out[tid + 3u] = x * k + k2;
    out[tid + 4u] = min(x, k);
    out[tid + 5u] = max(x, 123u);
    out[tid + 6u] = (x < k) ? x : k2;
    out[tid + 7u] = (x == 42u) ? 7u : 9u;
}
""",
    ),
}
