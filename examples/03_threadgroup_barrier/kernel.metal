#include <metal_stdlib>
using namespace metal;

kernel void probe(device const float* in0 [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  uint tgit [[thread_index_in_threadgroup]],
                  uint tid [[thread_position_in_grid]]) {
    threadgroup float tg[64];
    tg[tgit & 63] = in0[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tid] = tg[(tgit ^ 1) & 63];
}
