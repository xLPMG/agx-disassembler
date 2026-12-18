#include <metal_stdlib>
using namespace metal;

kernel void probe(device const half* a [[buffer(0)]],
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
