"""Differential probes for threadgroup memory, simdgroup matrix ops, and MMA."""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""

PROBES: Dict[str, Tuple[str, str]] = {
    "tg_ld_f16": (
        "probe",
        _HEADER
        + """kernel void probe(device half* out [[buffer(0)]],
                  threadgroup half* tg [[threadgroup(0)]],
                  uint tgit [[thread_position_in_threadgroup]]) {
    out[tgit] = tg[tgit];
}
""",
    ),
    "tg_st_f16": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* in [[buffer(0)]],
                  threadgroup half* tg [[threadgroup(0)]],
                  uint tgit [[thread_position_in_threadgroup]]) {
    tg[tgit] = in[tgit];
}
""",
    ),
    "tg_ld_f32": (
        "probe",
        _HEADER
        + """kernel void probe(device float* out [[buffer(0)]],
                  threadgroup float* tg [[threadgroup(0)]],
                  uint tgit [[thread_position_in_threadgroup]]) {
    out[tgit] = tg[tgit];
}
""",
    ),
    "tg_st_f32": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  threadgroup float* tg [[threadgroup(0)]],
                  uint tgit [[thread_position_in_threadgroup]]) {
    tg[tgit] = in[tgit];
}
""",
    ),
    "tg_ld_f16x4": (
        "probe",
        _HEADER
        + """kernel void probe(device half4* out [[buffer(0)]],
                  threadgroup half4* tg [[threadgroup(0)]],
                  uint tgit [[thread_position_in_threadgroup]]) {
    out[tgit] = tg[tgit];
}
""",
    ),
    "tg_st_f16x4": (
        "probe",
        _HEADER
        + """kernel void probe(device const half4* in [[buffer(0)]],
                  threadgroup half4* tg [[threadgroup(0)]],
                  uint tgit [[thread_position_in_threadgroup]]) {
    tg[tgit] = in[tgit];
}
""",
    ),
    "tg_ld_st_barrier": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* in [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  uint tgit [[thread_position_in_threadgroup]]) {
    threadgroup half tile[64];
    tile[tgit] = in[tgit];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tgit] = tile[tgit ^ 1u];
}
""",
    ),
    "sg_load_f16_dev": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  constant uint& ld [[buffer(2)]]) {
    simdgroup_half8x8 ma;
    simdgroup_load(ma, a, ld);
    simdgroup_store(ma, out, ld);
}
""",
    ),
    "sg_load_f16_tg": (
        "probe",
        _HEADER
        + """kernel void probe(threadgroup const half* a [[threadgroup(0)]],
                  device half* out [[buffer(0)]],
                  constant uint& ld [[buffer(1)]]) {
    simdgroup_half8x8 ma;
    simdgroup_load(ma, a, ld);
    simdgroup_store(ma, out, ld);
}
""",
    ),
    "sg_store_f32_dev": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& ld [[buffer(2)]]) {
    simdgroup_float8x8 mc;
    simdgroup_load(mc, a, ld);
    simdgroup_store(mc, out, ld);
}
""",
    ),
    "sg_store_f16_tg": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  threadgroup half* out [[threadgroup(0)]],
                  constant uint& ld [[buffer(1)]]) {
    simdgroup_half8x8 ma;
    simdgroup_load(ma, a, ld);
    simdgroup_store(ma, out, ld);
}
""",
    ),
    "sg_mma_f16_f32_acc": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device float* c [[buffer(2)]],
                  constant uint& ld [[buffer(3)]]) {
    simdgroup_half8x8 ma;
    simdgroup_half8x8 mb;
    simdgroup_float8x8 mc;
    simdgroup_load(ma, a, ld);
    simdgroup_load(mb, b, ld);
    simdgroup_load(mc, c, ld);
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    simdgroup_store(mc, c, ld);
}
""",
    ),
    "sg_mma_f16_f16_acc": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device half* c [[buffer(2)]],
                  constant uint& ld [[buffer(3)]]) {
    simdgroup_half8x8 ma;
    simdgroup_half8x8 mb;
    simdgroup_half8x8 mc;
    simdgroup_load(ma, a, ld);
    simdgroup_load(mb, b, ld);
    simdgroup_load(mc, c, ld);
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    simdgroup_store(mc, c, ld);
}
""",
    ),
    "sg_mma_f32_f32_acc": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device float* c [[buffer(2)]],
                  constant uint& ld [[buffer(3)]]) {
    simdgroup_float8x8 ma;
    simdgroup_float8x8 mb;
    simdgroup_float8x8 mc;
    simdgroup_load(ma, a, ld);
    simdgroup_load(mb, b, ld);
    simdgroup_load(mc, c, ld);
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    simdgroup_store(mc, c, ld);
}
""",
    ),
    "sg_mma_mul_no_acc": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device float* c [[buffer(2)]],
                  constant uint& ld [[buffer(3)]]) {
    simdgroup_half8x8 ma;
    simdgroup_half8x8 mb;
    simdgroup_float8x8 mc;
    simdgroup_load(ma, a, ld);
    simdgroup_load(mb, b, ld);
    simdgroup_multiply(mc, ma, mb);
    simdgroup_store(mc, c, ld);
}
""",
    ),
    "sg_mma_2tiles_diff_d": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device float* c0 [[buffer(2)]],
                  device float* c1 [[buffer(3)]],
                  constant uint& ld [[buffer(4)]]) {
    simdgroup_half8x8 ma;
    simdgroup_half8x8 mb;
    simdgroup_float8x8 mc0(0.0f);
    simdgroup_float8x8 mc1(0.0f);
    simdgroup_load(ma, a, ld);
    simdgroup_load(mb, b, ld);
    simdgroup_multiply_accumulate(mc0, ma, mb, mc0);
    simdgroup_multiply_accumulate(mc1, mb, ma, mc1);
    simdgroup_store(mc0, c0, ld);
    simdgroup_store(mc1, c1, ld);
}
""",
    ),
    "sg_mma_diff_ab": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device float* c [[buffer(2)]],
                  constant uint& ld [[buffer(3)]]) {
    simdgroup_half8x8 ma0;
    simdgroup_half8x8 ma1;
    simdgroup_half8x8 mb0;
    simdgroup_half8x8 mb1;
    simdgroup_float8x8 mc(0.0f);
    simdgroup_load(ma0, a, ld);
    simdgroup_load(ma1, a + 64, ld);
    simdgroup_load(mb0, b, ld);
    simdgroup_load(mb1, b + 64, ld);
    simdgroup_multiply_accumulate(mc, ma0, mb0, mc);
    simdgroup_multiply_accumulate(mc, ma1, mb0, mc);
    simdgroup_multiply_accumulate(mc, ma0, mb1, mc);
    simdgroup_multiply_accumulate(mc, ma1, mb1, mc);
    simdgroup_store(mc, c, ld);
}
""",
    ),
    "sg_load_transposed": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device float* c [[buffer(2)]],
                  constant uint& ld [[buffer(3)]]) {
    simdgroup_half8x8 ma;
    simdgroup_half8x8 mb;
    simdgroup_float8x8 mc(0.0f);
    simdgroup_load(ma, a, ld, ulong2(0, 0), true);
    simdgroup_load(mb, b, ld, ulong2(0, 0), false);
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    simdgroup_store(mc, c, ld);
}
""",
    ),
    "sg_mma_diff_c": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device const float* c [[buffer(2)]],
                  device float* out [[buffer(3)]],
                  constant uint& ld [[buffer(4)]]) {
    simdgroup_half8x8 ma;
    simdgroup_half8x8 mb;
    simdgroup_float8x8 mc0, mc1, mc2, mc3;
    simdgroup_float8x8 md0, md1, md2, md3;
    simdgroup_load(ma, a, ld);
    simdgroup_load(mb, b, ld);
    simdgroup_load(mc0, c, ld);
    simdgroup_load(mc1, c + 64, ld);
    simdgroup_load(mc2, c + 128, ld);
    simdgroup_load(mc3, c + 192, ld);
    simdgroup_multiply_accumulate(md0, ma, mb, mc0);
    simdgroup_multiply_accumulate(md1, ma, mb, mc1);
    simdgroup_multiply_accumulate(md2, ma, mb, mc2);
    simdgroup_multiply_accumulate(md3, ma, mb, mc3);
    simdgroup_store(md0, out, ld);
    simdgroup_store(md1, out + 64, ld);
    simdgroup_store(md2, out + 128, ld);
    simdgroup_store(md3, out + 192, ld);
}
""",
    ),
    "mpp_matmul_f16_f32": (
        "probe",
        """#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void probe(tensor<device half, dextents<int, 2>> A [[buffer(0)]],
                  tensor<device half, dextents<int, 2>> B [[buffer(1)]],
                  tensor<device float, dextents<int, 2>> C [[buffer(2)]],
                  uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr auto desc = matmul2d_descriptor(32, 32, dynamic_extent, false, false, false,
                                            matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto mA = A.slice(0, tgid.y * 32);
    auto mB = B.slice(tgid.x * 32, 0);
    auto mC = C.slice(tgid.x * 32, tgid.y * 32);
    mm.run(mA, mB, mC);
}
""",
    ),
    "mpp_matmul_8_32_direct": (
        "probe",
        """#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void probe(tensor<device half, dextents<int, 2>> A [[buffer(0)]],
                  tensor<device half, dextents<int, 2>> B [[buffer(1)]],
                  tensor<device float, dextents<int, 2>> C [[buffer(2)]],
                  uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr auto desc = matmul2d_descriptor(32, 64, dynamic_extent, false, false, false,
                                            matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> mm;
    auto mA = A.slice(0, tgid.y * 32);
    auto mB = B.slice(tgid.x * 64, 0);
    auto mC = C.slice(tgid.x * 64, tgid.y * 32);
    mm.run(mA, mB, mC);
}
""",
    ),
    "mpp_tensor_load_only": (
        "probe",
        """#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

kernel void probe(tensor<device half, dextents<int, 2>> A [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  uint2 tid [[thread_position_in_grid]]) {
    out[tid.y * 32 + tid.x] = A[tid.x, tid.y];
}
""",
    ),
    "u16_ops_mix": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* a [[buffer(0)]],
                  device const uint* b [[buffer(1)]],
                  device ushort* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    ushort x = ushort(a[tid] & 0xffffu);
    ushort y = ushort(b[tid] >> 16);
    out[tid] = (x < y) ? (x + 1u) : (y - 1u);
}
""",
    ),
    "coop_8": (
        "probe",
        """#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void probe(tensor<device half, dextents<int, 2>> A [[buffer(0)]],
                  tensor<device float, dextents<int, 2>> C [[buffer(1)]]) {
    constexpr auto desc = matmul2d_descriptor(8, 8, 8, false, false, false,
                                            matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(A), decltype(A), float>();
    cT.load(C);
    cT.store(C);
}
""",
    ),
    "mem_tg_variants": (
        "probe",
        _HEADER
        + """kernel void probe(threadgroup ushort* tg0 [[threadgroup(0)]],
                  threadgroup uint* tg1 [[threadgroup(1)]],
                  threadgroup float4* tg2 [[threadgroup(2)]],
                  device float4* out [[buffer(0)]],
                  uint tgit [[thread_position_in_threadgroup]]) {
    uint a = tg0[tgit];
    uint b = tg1[tgit + 2];
    float4 c = tg2[tgit];
    out[tgit] = c + float(a + b);
}
""",
    ),
    "mma_footprint": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device float* c [[buffer(2)]],
                  device float* extra [[buffer(3)]],
                  constant uint& ld [[buffer(4)]],
                  uint tid [[thread_position_in_grid]]) {
    simdgroup_half8x8 ma, mb;
    simdgroup_float8x8 mc0(0.0f), mc1(0.0f);
    float ex = extra[tid];
    simdgroup_load(ma, a, ld);
    simdgroup_load(mb, b, ld);
    simdgroup_multiply_accumulate(mc0, ma, mb, mc0);
    simdgroup_multiply_accumulate(mc1, mb, ma, mc1);
    simdgroup_store(mc0, c, ld);
    simdgroup_store(mc1, c + 64, ld);
    extra[tid] = ex + 1.0f;
}
""",
    ),
    "mma_f16_acc_diff_c": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* a [[buffer(0)]],
                  device const half* b [[buffer(1)]],
                  device const half* c [[buffer(2)]],
                  device half* out [[buffer(3)]],
                  constant uint& ld [[buffer(4)]]) {
    simdgroup_half8x8 ma, mb, mc0, mc1, md0, md1;
    simdgroup_load(ma, a, ld);
    simdgroup_load(mb, b, ld);
    simdgroup_load(mc0, c, ld);
    simdgroup_load(mc1, c + 64, ld);
    simdgroup_multiply_accumulate(md0, ma, mb, mc0);
    simdgroup_multiply_accumulate(md1, ma, mb, mc1);
    simdgroup_store(md0, out, ld);
    simdgroup_store(md1, out + 64, ld);
}
""",
    ),
    "tg_store_const_off": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  threadgroup float* tg [[threadgroup(0)]],
                  uint tgit [[thread_position_in_threadgroup]]) {
    float v = in[tgit];
    tg[tgit] = v;
    tg[tgit + 4u] = v + 1.0f;
    tg[tgit + 17u] = v + 2.0f;
    tg[4096u] = v + 3.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tgit] = tg[tgit + 4u] + tg[tgit + 17u] + tg[4096u];
}
""",
    ),
    "tg_base_and_idx_modes": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& off [[buffer(2)]],
                  constant uint& idx [[buffer(3)]],
                  uint tgit [[thread_position_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float a[64];
    threadgroup float b[64];
    threadgroup float* p = (tgit & 1u) ? (a + (off & 15u)) : (b + (off & 15u));
    float v = in[tgit];
    a[idx] = v;
    p[0] = v + 1.0f;
    p[3] = v + 2.0f;
    p[idx] = v + 3.0f;
    p[(tgit ^ 1u) + (sg & 3u)] = v + 4.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tgit] = a[idx] + p[0] + p[3] + p[idx] + p[(tgit ^ 1u) + (sg & 3u)];
}
""",
    ),
}
