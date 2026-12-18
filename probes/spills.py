"""Differential probes for high register pressure and thread-local stack spills."""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""

PROBES: Dict[str, Tuple[str, str]] = {
    "high_pressure_loop": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& K [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float acc[112];
    for (uint i = 0; i < 112; ++i) {
        acc[i] = in[tid + i];
    }
    for (uint k = 0; k < K; ++k) {
        for (uint i = 0; i < 112; ++i) {
            acc[i] = fma(acc[i], in[tid + k + i], float(i) * 0.01f);
        }
    }
    float s = 0.0f;
    for (uint i = 0; i < 112; ++i) {
        s += acc[i];
    }
    out[tid] = s;
}
""",
    ),
    "dynamic_local_array": (
        "probe",
        _HEADER
        + """kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  device const uint* idx [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float buf[32];
    for (uint i = 0; i < 32; ++i) {
        buf[i] = in[tid + i];
    }
    uint j = idx[tid] & 31u;
    buf[j] = buf[j] * 2.0f + 1.0f;
    uint k = (j + 5u) & 31u;
    out[tid] = buf[k];
}
""",
    ),
}
