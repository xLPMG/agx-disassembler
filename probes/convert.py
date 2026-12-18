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
}
