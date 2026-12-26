"""Differential probes for special registers, moves/immediates, device load/store, and float ALU."""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""

PROBES: Dict[str, Tuple[str, str]] = {
    # Special registers (get_sr)
    "sr_tid_x": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint tid [[thread_position_in_grid]]) {
    out[0] = tid;
}
""",
    ),
    "sr_tid_y": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint2 tid [[thread_position_in_grid]]) {
    out[0] = tid.y;
}
""",
    ),
    "sr_tid_z": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint3 tid [[thread_position_in_grid]]) {
    out[0] = tid.z;
}
""",
    ),
    "sr_tgit_x": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint tgit [[thread_position_in_threadgroup]]) {
    out[0] = tgit;
}
""",
    ),
    "sr_tgid_x": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint tgid [[threadgroup_position_in_grid]]) {
    out[0] = tgid;
}
""",
    ),
    "sr_tgid_y": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint2 tgid [[threadgroup_position_in_grid]]) {
    out[0] = tgid.y;
}
""",
    ),
    "sr_sg_id": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint sg [[simdgroup_index_in_threadgroup]]) {
    out[0] = sg;
}
""",
    ),
    "sr_lane_id": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint lane [[thread_index_in_simdgroup]]) {
    out[0] = lane;
}
""",
    ),
    "sr_tptg_x": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint tptg [[threads_per_threadgroup]]) {
    out[0] = tptg;
}
""",
    ),
    "sr_tgit_u16": (
        "probe",
        _HEADER
        + """kernel void probe(device ushort* out [[buffer(0)]],
                  ushort tgit [[thread_position_in_threadgroup]]) {
    out[0] = tgit;
}
""",
    ),
    "sr_multi": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint tid [[thread_position_in_grid]],
                  uint tgit [[thread_position_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]],
                  uint tgid [[threadgroup_position_in_grid]]) {
    out[0] = tid;
    out[1] = tgit;
    out[2] = sg;
    out[3] = lane;
    out[4] = tgid;
}
""",
    ),
    # Immediates and moves
    "mov_imm_0": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = 0u;
}
""",
    ),
    "mov_imm_1": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = 1u;
}
""",
    ),
    "mov_imm_42": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = 42u;
}
""",
    ),
    "mov_imm_127": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = 127u;
}
""",
    ),
    "mov_imm_128": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = 128u;
}
""",
    ),
    "mov_imm_255": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = 255u;
}
""",
    ),
    "mov_imm_256": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = 256u;
}
""",
    ),
    "mov_imm_0xffff": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = 0xffffu;
}
""",
    ),
    "mov_imm_0x12345678": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = 0x12345678u;
}
""",
    ),
    "mov_imm_neg1": (
        "probe",
        _HEADER
        + """kernel void probe(device int* out [[buffer(0)]]) {
    out[0] = -1;
}
""",
    ),
    "mov_imm_multi_regs": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = 0x1111u;
    out[1] = 0x2222u;
    out[2] = 0x3333u;
    out[3] = 0x4444u;
}
""",
    ),
    "mov_imm_f16_multi": (
        "probe",
        _HEADER
        + """kernel void probe(device ushort* out [[buffer(0)]]) {
    out[0] = 0x1111u;
    out[1] = 0x2222u;
    out[2] = 0x3333u;
    out[3] = 0x4444u;
    out[4] = 0x5555u;
    out[5] = 0x6666u;
}
""",
    ),
    "mov_imm_8_regs": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = 1u;
    out[1] = 2u;
    out[2] = 3u;
    out[3] = 4u;
    out[4] = 5u;
    out[5] = 6u;
    out[6] = 7u;
    out[7] = 8u;
    out[8] = 9u;
}
""",
    ),
    "mov_imm32_high_regs": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* in [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    uint a[18];
    for (uint i = 0; i < 18; ++i) {
        a[i] = in[tid + i];
    }
    a[16] += 0x12345u;
    a[17] += 0xfe0u;
    uint sum = 0;
    for (uint i = 0; i < 18; ++i) {
        sum += a[i];
    }
    out[tid] = sum + 0x20u;
}
""",
    ),
    "mov_imm32_high_regs_2": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = 0x101u; out[1] = 0x202u; out[2] = 0x303u; out[3] = 0x404u;
    out[4] = 0x505u; out[5] = 0x606u; out[6] = 0x707u; out[7] = 0x808u;
    out[8] = 0x909u; out[9] = 0xa0au; out[10] = 0xb0bu; out[11] = 0xc0cu;
    out[12] = 0xd0du; out[13] = 0xe0eu; out[14] = 0xf0fu; out[15] = 0x1010u;
    out[16] = 0x20u; out[17] = 0xfe0u; out[18] = 0x12345u;
}
""",
    ),
    # Device loads and stores
    "ld_f32_const0": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]]) {
    out[0] = in[0];
}
""",
    ),
    "ld_f32_tid": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in[tid];
}
""",
    ),
    "ld_f32_buf1": (
        "probe",
        _HEADER
        + """kernel void probe(device float* out [[buffer(0)]],
                  device const float* in [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in[tid];
}
""",
    ),
    "ld_f32_two_loads": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float a = in[tid];
    float b = in[tid + 1];
    out[tid] = a + b;
}
""",
    ),
    "ld_f16_tid": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* in [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in[tid];
}
""",
    ),
    "ld_u16_tid": (
        "probe",
        _HEADER
        + """kernel void probe(device const ushort* in [[buffer(0)]],
                  device ushort* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in[tid];
}
""",
    ),
    "ld_u32_tid": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* in [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in[tid];
}
""",
    ),
    "ld_f32x2_tid": (
        "probe",
        _HEADER
        + """kernel void probe(device const float2* in [[buffer(0)]],
                  device float2* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in[tid];
}
""",
    ),
    "ld_f32x4_tid": (
        "probe",
        _HEADER
        + """kernel void probe(device const float4* in [[buffer(0)]],
                  device float4* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in[tid];
}
""",
    ),
    "st_f32_const0": (
        "probe",
        _HEADER
        + """kernel void probe(device float* out [[buffer(0)]]) {
    out[0] = 1.5f;
}
""",
    ),
    "st_f32_two_stores": (
        "probe",
        _HEADER
        + """kernel void probe(device float* out [[buffer(0)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid * 2] = 1.0f;
    out[tid * 2 + 1] = 2.0f;
}
""",
    ),
    "st_f16_tid": (
        "probe",
        _HEADER
        + """kernel void probe(device half* out [[buffer(0)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = half(1.0h);
}
""",
    ),
    "st_f32x4_tid": (
        "probe",
        _HEADER
        + """kernel void probe(device float4* out [[buffer(0)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = float4(1.0f, 2.0f, 3.0f, 4.0f);
}
""",
    ),
    # Float ALU
    "fadd_rr": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] + b[tid];
}
""",
    ),
    "fmul_rr": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] * b[tid];
}
""",
    ),
    "ffma_rrr": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device const float* c [[buffer(2)]],
                  device float* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = fma(a[tid], b[tid], c[tid]);
}
""",
    ),
    "fadd_imm_1": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] + 1.0f;
}
""",
    ),
    "fadd_imm_2": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] + 2.0f;
}
""",
    ),
    "f16_add_rr": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device half* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] + b[tid];
}
""",
    ),
    "f16_fma_rrr": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device const half* c [[buffer(2)]],
                  device half* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = fma(a[tid], b[tid], c[tid]);
}
""",
    ),
    "fsub_rr": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = a[tid] - b[tid];
}
""",
    ),
    "fadd_diff_regs": (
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
    float s0 = x + y;
    float s1 = y + z;
    float s2 = x + z;
    out[tid] = s0 + s1 + s2;
}
""",
    ),
    "ld_st_offset": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid + 4] = in[tid + 8];
}
""",
    ),
    "sr_tgit_yz": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint3 tid [[thread_position_in_grid]],
                  uint3 tgit [[thread_position_in_threadgroup]],
                  uint3 tgid [[threadgroup_position_in_grid]],
                  uint3 tptg [[threads_per_threadgroup]]) {
    out[0] = tid.x; out[1] = tid.y; out[2] = tid.z;
    out[3] = tgit.x; out[4] = tgit.y; out[5] = tgit.z;
    out[6] = tgid.x; out[7] = tgid.y; out[8] = tgid.z;
    out[9] = tptg.x; out[10] = tptg.y; out[11] = tptg.z;
}
""",
    ),
    "mov_uniform_scalars": (
        "probe",
        _HEADER
        + """kernel void probe(constant uint& u0 [[buffer(0)]],
                  constant uint& u1 [[buffer(1)]],
                  constant uint& u2 [[buffer(2)]],
                  constant ushort& uh [[buffer(3)]],
                  device uint* out [[buffer(4)]],
                  device ushort* outh [[buffer(5)]]) {
    out[0] = u0;
    out[1] = u1;
    out[2] = u2;
    outh[0] = uh;
}
""",
    ),
    "mem_base_r_diff": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* b0 [[buffer(0)]],
                  device const float* b1 [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  constant ulong& off0 [[buffer(3)]],
                  constant ulong& off1 [[buffer(4)]],
                  uint tid [[thread_position_in_grid]]) {
    device const float* p0 = b0 + off0;
    device const float* p1 = b1 + off1;
    out[tid] = p0[tid] + p1[tid];
}
""",
    ),
    "f32_ops_diff": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device const float* c [[buffer(2)]],
                  constant float& ua [[buffer(3)]],
                  device float* out [[buffer(4)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = a[tid];
    float y = b[tid];
    float z = c[tid];
    out[tid + 0u] = x + y;
    out[tid + 1u] = x - y;
    out[tid + 2u] = x * y;
    out[tid + 3u] = fma(x, y, z);
    out[tid + 4u] = fma(x, y, x);
    out[tid + 5u] = x + ua;
    out[tid + 6u] = x * ua;
    out[tid + 7u] = abs(x) + (-y);
}
""",
    ),
    "f16_ops_diff": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device const half* c [[buffer(2)]],
                  constant half& ua [[buffer(3)]],
                  device half* out [[buffer(4)]],
                  uint tid [[thread_position_in_grid]]) {
    half x = a[tid];
    half y = b[tid];
    half z = c[tid];
    out[tid + 0u] = x + y;
    out[tid + 1u] = x - y;
    out[tid + 2u] = x * y;
    out[tid + 3u] = fma(x, y, z);
    out[tid + 4u] = x + ua;
    out[tid + 5u] = x + half(2.0h);
    out[tid + 6u] = abs(x) * (-y);
}
""",
    ),
    "sr_tgit_linear": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint tgit [[thread_index_in_threadgroup]]) {
    out[0] = tgit;
}
""",
    ),
    "sr_dispatch_tptg": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint3 v [[dispatch_threads_per_threadgroup]]) {
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
}
""",
    ),
    "sr_quad_is_first": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = quad_is_first() ? 1u : 0u;
}
""",
    ),
    "sr_simd_is_first": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = simd_is_first() ? 1u : 0u;
}
""",
    ),
    "sr_simd_is_first_div": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* in [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    if (in[tid] != 0u) {
        out[tid] = simd_is_first() ? 1u : 0u;
    }
}
""",
    ),
    "sr_active_count_add1": (
        "probe",
        _HEADER
        + """kernel void probe(device atomic_uint* acc [[buffer(0)]]) {
    atomic_fetch_add_explicit(acc, 1u, memory_order_relaxed);
}
""",
    ),
    "sr_active_count_div": (
        "probe",
        _HEADER
        + """kernel void probe(device atomic_uint* acc [[buffer(0)]],
                  device const uint* in [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    if (in[tid] != 0u) {
        out[tid] = atomic_fetch_add_explicit(acc, 1u, memory_order_relaxed);
    }
}
""",
    ),
    "sr_slots_1_6": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint3 tid [[thread_position_in_grid]],
                  uint3 tgid [[threadgroup_position_in_grid]],
                  uint3 tgit [[thread_position_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]]) {
    out[tid.x * 32u + 0u] = tid.x;
    out[tid.x * 32u + 3u] = tid.y;
    out[tid.x * 32u + 6u] = tid.z;
    out[tid.x * 32u + 9u] = tgid.x;
    out[tid.x * 32u + 12u] = tgid.y;
    out[tid.x * 32u + 15u] = tgid.z;
    out[tid.x * 32u + 18u] = tgit.x;
    out[tid.x * 32u + 21u] = lane;
    out[tid.x * 32u + 24u] = sg;
}
""",
    ),
    "sr_all6_slots": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint3 tid [[thread_position_in_grid]],
                  uint3 tgit [[thread_position_in_threadgroup]],
                  uint3 tgid [[threadgroup_position_in_grid]],
                  uint3 tptg [[threads_per_threadgroup]],
                  uint3 dtptg [[dispatch_threads_per_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]],
                  uint tgitl [[thread_index_in_threadgroup]]) {
    out[0] = tid.x;
    out[1] = tid.y;
    out[2] = tid.z;
    out[3] = tgit.x;
    out[4] = tgit.y;
    out[5] = tgit.z;
    out[6] = tgid.x;
    out[7] = tgid.y;
    out[8] = tgid.z;
    out[9] = tptg.x;
    out[10] = tptg.y;
    out[11] = tptg.z;
    out[12] = dtptg.x;
    out[13] = dtptg.y;
    out[14] = dtptg.z;
    out[15] = lane;
    out[16] = sg;
    out[17] = tgitl;
    out[18] = simd_is_first() ? 1u : 0u;
    out[19] = quad_is_first() ? 1u : 0u;
}
""",
    ),
    "sr_half_pack_lo": (
        "probe",
        _HEADER
        + """kernel void probe(device ushort2* out [[buffer(0)]],
                  uint tid [[thread_position_in_grid]],
                  uint lane [[thread_index_in_simdgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]]) {
    out[tid] = ushort2((ushort)lane, (ushort)sg);
}
""",
    ),
    "sr_half_pack_hi": (
        "probe",
        _HEADER
        + """kernel void probe(device ushort2* out [[buffer(0)]],
                  uint tid [[thread_position_in_grid]],
                  uint lane [[thread_index_in_simdgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]]) {
    out[tid] = ushort2((ushort)sg, (ushort)lane);
}
""",
    ),
    "sr_icmp_6b": (
        "probe",
        _HEADER
        + """kernel void probe(device uint* out [[buffer(0)]],
                  uint3 tid [[thread_position_in_grid]],
                  uint3 tgit [[thread_position_in_threadgroup]],
                  uint3 tgid [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_simdgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]]) {
    uint s = 0u;
    if (tgit.x < 16u) { out[tid.x * 8u + 0u] = 1u; s += 1u; }
    if (tgit.y < 16u) { out[tid.x * 8u + 1u] = 2u; s += 2u; }
    if (lane < 8u)    { out[tid.x * 8u + 2u] = 3u; s += 4u; }
    if (sg < 2u)      { out[tid.x * 8u + 3u] = 4u; s += 8u; }
    if (tgid.x < 4u)  { out[tid.x * 8u + 4u] = 5u; s += 16u; }
    if (tgid.y < 4u)  { out[tid.x * 8u + 5u] = 6u; s += 32u; }
    out[tid.x * 8u + 6u] = s;
}
""",
    ),
    "fimm_values": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = in[tid];
    out[tid + 0u] = x + 0.015625f;
    out[tid + 1u] = x + 0.0625f;
    out[tid + 2u] = x + 0.125f;
    out[tid + 3u] = x + 0.5f;
    out[tid + 4u] = x + 1.0f;
    out[tid + 5u] = x + 1.0625f;
    out[tid + 6u] = x + 1.5f;
    out[tid + 7u] = x + 2.0f;
    out[tid + 8u] = x + 3.0f;
    out[tid + 9u] = x + 31.0f;
    out[tid + 10u] = x + (-1.0f);
    out[tid + 11u] = x * (-2.0f);
}
""",
    ),
    "fimm_f16_values": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* in [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    half x = in[tid];
    out[tid + 0u] = x + 0.5h;
    out[tid + 1u] = x + 1.0h;
    out[tid + 2u] = x + 1.5h;
    out[tid + 3u] = x + (-2.0h);
}
""",
    ),
    "fimm_s1s2_modifiers": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  constant float& uf [[buffer(2)]],
                  device float* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = in[tid];
    float y = b[tid];
    out[tid + 0u] = fma(x, 2.0f, 1.0f);
    out[tid + 1u] = fma(x, -2.0f, -1.0f);
    out[tid + 2u] = fma(x, 1.0625f, 1.0625f);
    out[tid + 3u] = fma(x, uf, -y);
    out[tid + 4u] = abs(x) + (-abs(y));
    out[tid + 5u] = saturate(x + y);
}
""",
    ),
    "mem_const_off": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]],
                  uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float s[128];
    s[lid] = in[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float* p = in + tid;
    float a = p[0] + p[1] + p[2] + p[4] + p[16] + p[64] + p[128];
    float b = s[lid] + s[lid + 1] + s[lid + 4] + s[lid + 16] + s[lid + 64];
    out[tid] = a + b;
}
""",
    ),
    "ffma_10b_12b_mods": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    float a = in[tid + 0u];
    float b = in[tid + 1u];
    float c = in[tid + 2u];
    float d = in[tid + 3u];
    float e = in[tid + 4u];
    float f = in[tid + 5u];
    out[tid + 0u] = saturate(fma(a, b, c));
    out[tid + 1u] = fma(fabs(d), -e, f);
    out[tid + 2u] = saturate(fma(fabs(b), fabs(e), -a));
    out[tid + 3u] = fma(a, d, fabs(c));
    out[tid + 4u] = fabs(a) + fabs(d);
}
""",
    ),
    "ffma_f16_12b_mods": (
        "probe",
        _HEADER
        + """kernel void probe(device const half4* in [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    half4 v = in[tid];
    half x = v.x, y = v.y, z = v.z;
    out[tid] = fma(fabs(x), -y, z) + saturate(fma(x, fabs(y), -fabs(z))) + x + y + z;
}
""",
    ),
    "f32_alu_half_hi": (
        "probe",
        _HEADER
        + """kernel void probe(device const half2* hin [[buffer(0)]],
                  device const float2* fin [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    half2 h = hin[tid];
    float2 f = fin[tid];
    out[tid + 0u] = float(h.x) + f.x;
    out[tid + 1u] = float(h.y) + f.x;
    out[tid + 2u] = float(h.y) * float(h.x);
    out[tid + 3u] = fma(float(h.y), f.x, f.y);
    out[tid + 4u] = fma(f.x, float(h.y), f.y);
    out[tid + 5u] = fma(f.x, f.y, float(h.y));
    out[tid + 6u] = fma(float(h.x), float(h.y), float(h.y));
}
""",
    ),
    "f32_alu_fimm_and_neg": (
        "probe",
        _HEADER
        + """kernel void probe(device const float2* fin [[buffer(0)]],
                  constant float& u0 [[buffer(1)]],
                  constant float& u1 [[buffer(2)]],
                  device float* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    float2 f = fin[tid];
    out[tid + 0u] = fma(f.x, 1.0f, f.y);
    out[tid + 1u] = fma(f.x, 1.0625f, f.y);
    out[tid + 2u] = fma(f.x, -1.0625f, f.y);
    out[tid + 3u] = fma(1.0625f, u0, f.y);
    out[tid + 4u] = (-u0) + f.x;
    out[tid + 5u] = (-f.x) + (-f.y);
    out[tid + 6u] = (-u0) + (-f.x);
    out[tid + 7u] = fma(-u0, f.x, -u1);
    out[tid + 8u] = fma(fabs(u0), fabs(f.x), fabs(u1));
}
""",
    ),
    "fmul32_ext12_mods": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float x = a[tid];
    float y = b[tid];
    out[tid + 0u] = fabs(x) * fabs(y);
    out[tid + 1u] = 3.0f * fabs(x);
    out[tid + 2u] = saturate(fabs(x) * y);
    out[tid + 3u] = saturate(x * y);
}
""",
    ),
    "fmul16_ext10_mods": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device half* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    half x = a[tid];
    half y = b[tid];
    out[tid + 0u] = fabs(x) * fabs(y);
    out[tid + 1u] = saturate(fabs(x) * y);
    out[tid + 2u] = saturate(x * y);
}
""",
    ),
}
