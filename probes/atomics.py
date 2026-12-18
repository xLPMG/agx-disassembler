"""Differential probes for device and threadgroup atomic operations."""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""

PROBES: Dict[str, Tuple[str, str]] = {
    "dev_atomic_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device atomic_uint* buf [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  device const uint* val [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    uint v = val[tid];
    uint r0 = atomic_fetch_add_explicit(&buf[0], v, memory_order_relaxed);
    uint r1 = atomic_fetch_sub_explicit(&buf[1], v, memory_order_relaxed);
    uint r2 = atomic_fetch_min_explicit(&buf[2], v, memory_order_relaxed);
    uint r3 = atomic_fetch_max_explicit(&buf[3], v, memory_order_relaxed);
    uint r4 = atomic_fetch_and_explicit(&buf[4], v, memory_order_relaxed);
    uint r5 = atomic_fetch_or_explicit(&buf[5], v, memory_order_relaxed);
    uint r6 = atomic_exchange_explicit(&buf[6], v, memory_order_relaxed);
    out[tid] = r0 + r1 + r2 + r3 + r4 + r5 + r6;
}
""",
    ),
    "dev_atomic_cas_i32": (
        "probe",
        _HEADER
        + """kernel void probe(device atomic_int* buf [[buffer(0)]],
                  device int* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    int expected = 0;
    bool ok = atomic_compare_exchange_weak_explicit(
        &buf[tid & 7u], &expected, 1, memory_order_relaxed, memory_order_relaxed);
    int r1 = atomic_fetch_min_explicit(&buf[0], int(tid), memory_order_relaxed);
    out[tid] = ok ? expected : r1;
}
""",
    ),
    "tg_atomic_u32": (
        "probe",
        _HEADER
        + """kernel void probe(device const uint* in [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]],
                  uint tgit [[thread_position_in_threadgroup]]) {
    threadgroup atomic_uint tg[16];
    if (tgit < 16u) {
        atomic_store_explicit(&tg[tgit], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint old = atomic_fetch_add_explicit(&tg[tgit & 15u], in[tid], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tid] = old + atomic_load_explicit(&tg[tgit & 15u], memory_order_relaxed);
}
""",
    ),
    "dev_atomic_f32": (
        "probe",
        _HEADER
        + """kernel void probe(device atomic_float* buf [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  device const float* val [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = atomic_fetch_add_explicit(&buf[0], val[tid], memory_order_relaxed);
}
""",
    ),
    "atomic_simple": (
        "probe",
        _HEADER
        + """kernel void probe(device atomic_uint* buf [[buffer(0)]],
                  device const uint* val [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    uint v = val[tid];
    uint old = atomic_fetch_add_explicit(&buf[0], v, memory_order_relaxed);
    out[tid] = old;
}
""",
    ),
    "atomic_idx_reg": (
        "probe",
        _HEADER
        + """kernel void probe(device atomic_uint* buf [[buffer(0)]],
                  device const uint* val [[buffer(1)]],
                  device const uint* idx [[buffer(2)]],
                  device uint* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    uint v = val[tid];
    uint i = idx[tid];
    uint old = atomic_fetch_add_explicit(&buf[i], v, memory_order_relaxed);
    out[tid] = old;
}
""",
    ),
}
