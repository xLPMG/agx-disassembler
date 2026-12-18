#include <metal_stdlib>
using namespace metal;

kernel void probe(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant uint& count [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    float acc = 0.0f;
    for (uint i = 0; i < count; ++i) {
        acc += in[tid + i];
    }
    out[tid] = acc;
}
