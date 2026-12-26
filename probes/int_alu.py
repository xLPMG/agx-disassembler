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
    "u16_idx_load_store": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* in [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  device const ushort2* idx [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    ushort2 i = idx[tid];
    half a = in[i.x];
    half b = in[i.y];
    out[i.x] = a + b;
    out[i.y] = a * b;
}
""",
    ),
    "u16_idx_dead": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* in [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  device const ushort2* idx [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    ushort2 i = idx[tid];
    half a = in[i.x];
    half b = in[i.y];
    out[tid] = a + b;
}
""",
    ),
    "i16_idx_load_store": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* in [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  device const short2* idx [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    short2 i = idx[tid];
    half a = in[i.x];
    half b = in[i.y];
    out[i.x] = a + b;
    out[i.y] = a - b;
}
""",
    ),
    "gpr_base_u16_idx": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* in0 [[buffer(0)]],
                  device const half* in1 [[buffer(1)]],
                  device half* out0 [[buffer(2)]],
                  device half* out1 [[buffer(3)]],
                  device const ushort2* idx [[buffer(4)]],
                  uint tid [[thread_position_in_grid]]) {
    device const half* p = ((tid & 1u) != 0u) ? in0 : in1;
    device half* q = ((tid & 1u) != 0u) ? out0 : out1;
    ushort2 i = idx[tid];
    half a = p[i.x];
    half b = p[i.y];
    q[i.x] = a + b;
    q[i.y] = a * b;
}
""",
    ),
    "gpr_base_imm": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in0 [[buffer(0)]],
                  device const float* in1 [[buffer(1)]],
                  device float* out0 [[buffer(2)]],
                  device float* out1 [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    device const float* p = ((tid & 1u) != 0u) ? (in0 + tid * 13u + 1u) : (in1 + (tid ^ 5u) * 17u + 3u);
    device float* q = ((tid & 1u) != 0u) ? (out0 + tid * 13u + 1u) : (out1 + (tid ^ 5u) * 17u + 3u);
    float s = p[0] + p[1] + p[2] + p[3] + p[4] + p[5] + p[7] + p[8];
    q[0] = s;
    q[1] = s + 1.0f;
    q[2] = s + 2.0f;
    q[3] = s + 3.0f;
    q[4] = s + 4.0f;
    q[5] = s + 5.0f;
    q[7] = s + 7.0f;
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
    "bitop_even_imm": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = a[tid];
    out[tid + 0u] = x & 0x02u;
    out[tid + 1u] = x & 0x04u;
    out[tid + 2u] = x & 0x1cu;
    out[tid + 3u] = x | 0x80u;
    out[tid + 4u] = x ^ 0xfeu;
}
""",
    ),
    "iadd_shl_variants": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = a[tid];
    uint y = b[tid];
    out[tid + 0u] = x + (y << 1);
    out[tid + 1u] = x + (y << 2);
    out[tid + 2u] = x + (y << 3);
    out[tid + 3u] = x + (y << 4);
}
""",
    ),
    "iadd_mixed_sext": (
        "probe",
        _HEADER
        + """kernel void probe(device const short* s [[buffer(0)]],
                  device const ushort* u [[buffer(1)]],
                  device const int* b [[buffer(2)]],
                  device int* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid + 0u] = int(s[tid]) + b[tid];
    out[tid + 1u] = int(u[tid]) + b[tid];
    out[tid + 2u] = int(s[tid]) + 5;
    out[tid + 3u] = int(u[tid]) + 5;
    out[tid + 4u] = int(s[tid]);
    out[tid + 5u] = int(u[tid]);
}
""",
    ),
    "iadd_u64_variants": (
        "probe",
        _HEADER
        + """kernel void probe(device const ulong* a [[buffer(0)]],
                  device const ulong* b [[buffer(1)]],
                  constant ulong& k [[buffer(2)]],
                  device ulong* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid + 0u] = a[tid] + b[tid];
    out[tid + 1u] = a[tid] - b[tid];
    out[tid + 2u] = a[tid] + k;
    out[tid + 3u] = a[tid] + ulong(tid);
    out[tid + 4u] = a[tid] + ulong(int(tid));
    out[tid + 5u] = a[tid] + 13ul;
}
""",
    ),
    "imad_imm_and_mulhi": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  constant uint& u0 [[buffer(2)]],
                  constant uint& u1 [[buffer(3)]],
                  device uint* out [[buffer(4)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = a[tid];
    uint y = b[tid];
    out[tid + 0u] = x * 3u;
    out[tid + 1u] = x * 17u + y;
    out[tid + 2u] = x * 96u + y;
    out[tid + 3u] = x * 127u + y;
    out[tid + 4u] = x * 254u + y;
    out[tid + 5u] = x * u0 + y;
    out[tid + 6u] = x * y + u0;
    out[tid + 7u] = x * u0 + u1;
    out[tid + 8u] = x * 19u + u0;
    out[tid + 9u] = uint(mulhi(int(x), int(y)));
    out[tid + 10u] = mulhi(x, y);
}
""",
    ),
    "bitop_unary_all": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const ushort* b [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    uint x = a[tid];
    ushort y = b[tid];
    out[tid + 0u] = clz(x);
    out[tid + 1u] = ctz(x);
    out[tid + 2u] = popcount(x);
    out[tid + 3u] = reverse_bits(x);
    out[tid + 4u] = clz(y);
    out[tid + 5u] = ctz(y);
    out[tid + 6u] = popcount(y);
    out[tid + 7u] = reverse_bits(y);
}
""",
    ),
    "bitop4_u32_ops": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint4* in [[buffer(0)]],
                  device uint4* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    uint4 v = in[tid];
    uint a = v.x;
    uint b = v.y;
    uint c = v.z;
    uint d = v.w;
    uint r0 = a & b;
    uint r1 = a | b;
    uint r2 = a ^ b;
    uint r3 = c & d;
    out[tid] = uint4(r0, r1, r2, r3);
}
""",
    ),
    "bitop4_u16_ops": (
        "probe",
        _HEADER
        + """kernel void probe(device const ushort4* in [[buffer(0)]],
                  device ushort4* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    ushort4 v = in[tid];
    ushort a = v.x, b = v.y, c = v.z, d = v.w;
    ushort r0 = (a & b) | (c ^ d);
    ushort r1 = (a | c) & (b ^ d);
    ushort r2 = (a ^ d) | (b & c);
    ushort r3 = (r0 ^ r1) & (r2 | a);
    out[tid] = ushort4(r0, r1, r2, r3);
}
""",
    ),
    "imad_signed_vs_unsigned": (
        "probe",
        _HEADER
        + """kernel void probe(device const int2* sin [[buffer(0)]],
                  device const uint2* uin [[buffer(1)]],
                  device const short2* s16in [[buffer(2)]],
                  device const ushort2* u16in [[buffer(3)]],
                  device long* sout [[buffer(4)]],
                  device ulong* uout [[buffer(5)]],
                  device int* m32out [[buffer(6)]],
                  uint tid [[thread_position_in_grid]]) {
    int2 s = sin[tid];
    uint2 u = uin[tid];
    short2 s16 = s16in[tid];
    ushort2 u16 = u16in[tid];
    sout[tid + 0u] = long(s.x) * long(s.y);
    uout[tid + 0u] = ulong(u.x) * ulong(u.y);
    sout[tid + 1u] = long(s.x) * long(s.y) + long(s.x);
    uout[tid + 1u] = ulong(u.x) * ulong(u.y) + ulong(u.x);
    m32out[tid + 0u] = int(s16.x) * int(s16.y) + s.x;
    m32out[tid + 1u] = int(uint(u16.x) * uint(u16.y) + u.x);
    m32out[tid + 2u] = int(s16.x) * int(u16.y) + s.x;
    m32out[tid + 3u] = mulhi(s.x, s.y);
    m32out[tid + 4u] = int(mulhi(u.x, u.y));
}
""",
    ),
}
