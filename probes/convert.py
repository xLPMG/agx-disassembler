"""Differential probes for scalar/vector type conversions."""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""

PROBES: Dict[str, Tuple[str, str]] = {
    "f32_to_f16": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = half(in[tid]);
}
""",
    ),
    "f16_to_f32": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = float(in[tid]);
}
""",
    ),
    "f32_to_i32": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device int* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = int(in[tid]);
}
""",
    ),
    "f32_to_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = uint(in[tid]);
}
""",
    ),
    "i32_to_f32": (
        "probe",
        _HEADER
        + """kernel void probe(device const int* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = float(in[tid]);
}
""",
    ),
    "u32_to_f32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = float(in[tid]);
}
""",
    ),
    "f16_to_i16": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* in [[buffer(0)]],
                  device short* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = short(in[tid]);
}
""",
    ),
    "f16_to_u16": (
        "probe",
        _HEADER
        + """kernel void probe(device const half* in [[buffer(0)]],
                  device ushort* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = ushort(in[tid]);
}
""",
    ),
    "i16_to_f16": (
        "probe",
        _HEADER
        + """kernel void probe(device const short* in [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = half(in[tid]);
}
""",
    ),
    "u16_to_f16": (
        "probe",
        _HEADER
        + """kernel void probe(device const ushort* in [[buffer(0)]],
                  device half* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = half(in[tid]);
}
""",
    ),
    "i16_to_i32": (
        "probe",
        _HEADER
        + """kernel void probe(device const short* in [[buffer(0)]],
                  device int* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = int(in[tid]);
}
""",
    ),
    "i32_to_i16": (
        "probe",
        _HEADER
        + """kernel void probe(device const int* in [[buffer(0)]],
                  device short* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = short(in[tid]);
}
""",
    ),
    "bf16_to_f32": (
        "probe",
        _HEADER
        + """kernel void probe(device const bfloat* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = float(in[tid]);
}
""",
    ),
    "f32_to_bf16": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device bfloat* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = bfloat(in[tid]);
}
""",
    ),
    "conv_cross_width": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* f32 [[buffer(0)]],
                  device const half* f16 [[buffer(1)]],
                  device const int* i32 [[buffer(2)]],
                  device const uint* u32 [[buffer(3)]],
                  device const short* i16 [[buffer(4)]],
                  device const ushort* u16 [[buffer(5)]],
                  device float* of32 [[buffer(6)]],
                  device half* of16 [[buffer(7)]],
                  device int* oi32 [[buffer(8)]],
                  device uint* ou32 [[buffer(9)]],
                  device short* oi16 [[buffer(10)]],
                  device ushort* ou16 [[buffer(11)]],
                  uint tid [[thread_position_in_grid]]) {
    of32[tid + 0u] = float(i16[tid]);
    of32[tid + 1u] = float(u16[tid]);
    of16[tid + 0u] = half(i32[tid]);
    of16[tid + 1u] = half(u32[tid]);
    oi32[tid + 0u] = int(f16[tid]);
    ou32[tid + 0u] = uint(f16[tid]);
    oi16[tid + 0u] = short(f32[tid]);
    ou16[tid + 0u] = ushort(f32[tid]);
}
""",
    ),
}
