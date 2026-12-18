"""Minimal smoke probes to verify compilation, Mach-O extraction, and bit diffs."""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""

PROBES: Dict[str, Tuple[str, str]] = {
    "empty": (
        "probe",
        _HEADER
        + """kernel void probe(device float* out [[buffer(0)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = 0.0f;
}
""",
    ),
    "add_const_1": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in[tid] + 1.0f;
}
""",
    ),
    "add_const_2": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in[tid] + 2.0f;
}
""",
    ),
    "add_const_3": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = in[tid] + 3.0f;
}
""",
    ),
}
