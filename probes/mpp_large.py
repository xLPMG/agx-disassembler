"""Differential probes for large-tile MPP matmul2d kernels (high register pressure, real GEMM shapes).

The 128x64 / execution_simdgroups<4> tile is compiled for f32, f16, and bf16 operands; the
cooperative-destination variant mirrors generated 64x128 schedules. Together they exercise
r32+ destinations, the long ``get_sr`` forms, ``icmp`` length variants, exec-compare register
fields, and the 2-byte ``wait`` encoding found in real MPP GEMM kernels. The degenerate
K=0 tile (``k0_64x32_sg4_f16``) zero-fills C and exercises ``exec_ctrl`` and flagged ``mov_imm32``.
"""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

"""

_TILE_128X64 = """template <typename E>
kernel void matmul_t(device E* A_ptr [[buffer(0)]],
                     device E* B_ptr [[buffer(1)]],
                     device E* C_ptr [[buffer(2)]],
                     constant uint& M [[buffer(3)]],
                     constant uint& N [[buffer(4)]],
                     constant uint& K [[buffer(5)]],
                     uint2 tgid [[threadgroup_position_in_grid]]) {
    auto A = tensor(A_ptr, dextents<int, 2>{(int)K, (int)M}, array<int, 2>{1, (int)K});
    auto B = tensor(B_ptr, dextents<int, 2>{(int)N, (int)K}, array<int, 2>{1, (int)N});
    auto C = tensor(C_ptr, dextents<int, 2>{(int)N, (int)M}, array<int, 2>{1, (int)N});
    constexpr auto desc = matmul2d_descriptor(128, 64, static_cast<int>(metal::dynamic_extent));
    matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto mA = A.slice(0, (int)tgid.y * 128);
    auto mB = B.slice((int)tgid.x * 64, 0);
    auto mC = C.slice((int)tgid.x * 64, (int)tgid.y * 128);
    op.run(mA, mB, mC);
}
template [[host_name("probe")]] kernel decltype(matmul_t<ELEM>) matmul_t<ELEM>;
"""

_COOP_64X128 = """kernel void probe(device half* in0 [[buffer(0)]],
                  device half* in1 [[buffer(1)]],
                  device half* out [[buffer(2)]],
                  uint tgid [[threadgroup_position_in_grid]]) {
    int m0 = (tgid / 8u) * 64;
    int n0 = (tgid % 8u) * 128;
    auto in0_view = tensor(in0, dextents<int, 2>{1024, 1024}, array<int, 2>{1, 1024});
    auto in1_view = tensor(in1, dextents<int, 2>{1024, 1024}, array<int, 2>{1, 1024});
    auto out_view = tensor(out, dextents<int, 2>{1024, 1024}, array<int, 2>{1, 1024});
    constexpr auto descriptor = matmul2d_descriptor(128, 64, dynamic_length_v<int>, false, false, false,
                                                    matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(in1_view), decltype(in0_view), half>();
    auto t1 = in1_view.slice<1024, 128>(0, n0);
    auto t0 = in0_view.slice<64, 1024>(m0, 0);
    auto to = out_view.slice<64, 128>(m0, n0);
    op.run(t1, t0, acc);
    acc.store(to);
}
"""

_K0_64X32 = """kernel void probe(device half* A [[buffer(0)]],
                  device half* B [[buffer(1)]],
                  device half* C [[buffer(2)]],
                  constant uint3& dims [[buffer(3)]],
                  uint2 group [[threadgroup_position_in_grid]]) {
    auto ta = tensor(A, dextents<int, 2>{(int)dims.z, (int)dims.x}, array<int, 2>{1, (int)dims.z});
    auto tb = tensor(B, dextents<int, 2>{(int)dims.y, (int)dims.z}, array<int, 2>{1, (int)dims.y});
    auto tc = tensor(C, dextents<int, 2>{(int)dims.y, (int)dims.x}, array<int, 2>{1, (int)dims.y});
    auto a = ta.slice(0, (int)group.y * 64);
    auto b = tb.slice((int)group.x * 32, 0);
    auto c = tc.slice((int)group.x * 32, (int)group.y * 64);
    constexpr auto desc = matmul2d_descriptor(64, 32, 0);
    matmul2d<desc, execution_simdgroups<4>> op;
    op.run(a, b, c);
}
"""

PROBES: Dict[str, Tuple[str, str]] = {
    "mm128x64_sg4_f32": ("probe", _HEADER + _TILE_128X64.replace("ELEM", "float")),
    "mm64x128_sg4_f32": (
        "probe",
        _HEADER + _TILE_128X64.replace("128, 64", "64, 128").replace("ELEM", "float"),
    ),
    "mm128x64_sg4_f16": ("probe", _HEADER + _TILE_128X64.replace("ELEM", "half")),
    "mm128x64_sg4_bf16": ("probe", _HEADER + _TILE_128X64.replace("ELEM", "bfloat")),
    "coop_64x128_sg4_f16": ("probe", _HEADER + _COOP_64X128),
    "k0_64x32_sg4_f16": ("probe", _HEADER + _K0_64X32),
}
