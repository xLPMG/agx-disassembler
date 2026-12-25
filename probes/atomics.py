"""Differential probes for device and threadgroup atomic operations.

The ``atomic_ret_hp*`` probes keep ``N`` loaded values live across device atomics so the compiler
moves the atomic's return register (byte 3) off r64; the fetched old value is then read back from
a different r64+ register, which isolates the return-register encoding.

The per-thread-address probes defeat the simdgroup-reduction rewrite of uniform-address atomics so
each lane issues its own atomic: ``atomic_op_*`` differ only in the operation, ``atomic_val_lane_*``
only in which ``uint4`` lane (r0..r3) is the value, ``atomic_imm_off_*`` only in the immediate byte
offset, and ``atomic_wait_hp*`` keep atomic results parked in r64+ across ``pop_exec`` so the
compiler emits explicit scoreboard waits for every producer slot. ``atomic_noret_hp96`` keeps ``r64``
live across a no-return (slot 0) atomic to confirm that register is not clobbered.

The ``mov_slot_*`` probes isolate the scoreboard slots of the GPR ``mov`` that copies an atomic's
return register: ``mov_slot_chain_aN`` issue ``N`` straight-line atomics that all reuse ``r64``, so
each copy's source-release slot is waited on by the instruction that zeroes ``r64`` for the next
atomic, and ``mov_slot_icmp`` compares the copied value so ``icmp`` names the copy's result slot.
``mov_local_off``/``mov_local_on`` differ only in a dynamically indexed local array, which gives the
kernel spill space and moves the atomic return register into register bank 1, and
``atomic_bank_hp127``/``atomic_bank_hp254`` keep enough values live to reach banks 2 and 3.
"""

from typing import Dict, Tuple

_HEADER = """#include <metal_stdlib>
using namespace metal;

"""


def _per_thread_atomic(elem: str, op: str) -> str:
    if op == "compare_exchange":
        body = f"""    {elem} expected = e[tid];
    bool ok = atomic_compare_exchange_weak_explicit(&buf[tid], &expected, v, memory_order_relaxed,
                                                    memory_order_relaxed);
    out[tid] = expected + ({elem})(ok ? 1 : 0);"""
    else:
        body = f"    out[tid] = atomic_{op}_explicit(&buf[tid], v, memory_order_relaxed);"
    return (
        _HEADER
        + f"""kernel void probe(device atomic<{elem}>* buf [[buffer(0)]],
                  device const {elem}* val [[buffer(1)]],
                  device const {elem}* e [[buffer(2)]],
                  device {elem}* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {{
    {elem} v = val[tid];
{body}
}}
"""
    )


def _lane_atomic(value: str, index: str) -> str:
    return (
        _HEADER
        + f"""kernel void probe(device atomic_uint* acc [[buffer(0)]],
                  device const uint4* in [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {{
    uint4 q = in[tid];
    uint a = atomic_fetch_add_explicit(&acc[{index}], {value}, memory_order_relaxed);
    out[tid] = a + q.x * 3u + q.y * 5u + q.z * 7u + q.w * 11u;
}}
"""
    )


def _imm_offset_atomic(element: int, op: str = "fetch_add") -> str:
    return (
        _HEADER
        + f"""kernel void probe(device atomic_uint* acc [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  device const uint* in [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {{
    uint v = in[tid];
    out[tid] = atomic_{op}_explicit(&acc[{element}], v, memory_order_relaxed) * 3u + v;
}}
"""
    )


def _atomic_pressure_probe(count: int, atomics: int, discard: bool = False) -> str:
    fetches = []
    uses = []
    for index in range(atomics):
        if discard:
            fetches.append(
                f"    atomic_fetch_add_explicit(&acc[{index}], v[{index}], memory_order_relaxed);"
            )
        else:
            fetches.append(
                f"    uint a{index} = atomic_fetch_add_explicit(&acc[{index}], v[{index}], memory_order_relaxed);"
            )
            uses.append(f"a{index} * {index + 3}u")
    init_sum = " + ".join(uses) if uses else "0u"
    return (
        _HEADER
        + f"""kernel void probe(device atomic_uint* acc [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  device const uint* in [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {{
    uint v[{count}];
    for (int i = 0; i < {count}; i++) v[i] = in[tid * {count} + i];
{chr(10).join(fetches)}
    uint s = {init_sum};
    for (int i = 0; i < {count}; i++) s += v[i] * (0x1001u + i * 0x111u);
    out[tid] = s;
}}
"""
    )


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
    "atomic_ret_hp92": ("probe", _atomic_pressure_probe(92, 3)),
    "atomic_ret_hp96": ("probe", _atomic_pressure_probe(96, 1)),
    "atomic_ret_hp100": ("probe", _atomic_pressure_probe(100, 1)),
    "atomic_noret": (
        "probe",
        _HEADER
        + """kernel void probe(device atomic_uint* buf [[buffer(0)]],
                  device const uint* val [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    atomic_fetch_add_explicit(&buf[tid], val[tid], memory_order_relaxed);
}
""",
    ),
    "atomic_self_idx": (
        "probe",
        _HEADER
        + """kernel void probe(device atomic_uint* acc [[buffer(0)]],
                  device const uint4* in [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    uint4 q = in[tid];
    uint x = q.x & 1023u;
    uint a = atomic_fetch_add_explicit(&acc[x], x, memory_order_relaxed);
    out[tid] = a + q.x * 3u + q.y * 5u + q.z * 7u + q.w * 11u;
}
""",
    ),
    "atomic_val_exception": (
        "probe",
        _HEADER
        + """kernel void probe(device atomic_uint* buf [[buffer(0)]],
                  device const uint* val [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    uint v = val[tid];
    uint w = val[tid + 100u];
    uint a = atomic_fetch_add_explicit(&buf[tid], v, memory_order_relaxed);
    uint b = atomic_fetch_add_explicit(&buf[tid + 7u], w, memory_order_relaxed);
    out[tid] = a ^ (b * 3u);
}
""",
    ),
    "atomic_wait_hp90_a4": ("probe", _atomic_pressure_probe(90, 4)),
    "atomic_wait_hp90_a5": ("probe", _atomic_pressure_probe(90, 5)),
    "atomic_wait_hp90_a6": ("probe", _atomic_pressure_probe(90, 6)),
    "atomic_wait_hp92_a5": ("probe", _atomic_pressure_probe(92, 5)),
    "atomic_wait_hp94_a3": ("probe", _atomic_pressure_probe(94, 3)),
    "atomic_noret_hp96": ("probe", _atomic_pressure_probe(96, 1, discard=True)),
}

_OP_PROBES = (
    ("add_u32", "uint", "fetch_add"),
    ("sub_u32", "uint", "fetch_sub"),
    ("min_u32", "uint", "fetch_min"),
    ("max_u32", "uint", "fetch_max"),
    ("min_i32", "int", "fetch_min"),
    ("max_i32", "int", "fetch_max"),
    ("and_u32", "uint", "fetch_and"),
    ("or_u32", "uint", "fetch_or"),
    ("xor_u32", "uint", "fetch_xor"),
    ("xchg_u32", "uint", "exchange"),
    ("cas_u32", "uint", "compare_exchange"),
    ("add_f32", "float", "fetch_add"),
)
for _name, _elem, _op in _OP_PROBES:
    PROBES[f"atomic_op_{_name}"] = ("probe", _per_thread_atomic(_elem, _op))

for _lane in ("x", "y", "z", "w"):
    PROBES[f"atomic_val_lane_{_lane}"] = ("probe", _lane_atomic(f"q.{_lane}", "tid + 7u"))

for _element in (1, 63, 1000, 20000):
    PROBES[f"atomic_imm_off_{_element}"] = ("probe", _imm_offset_atomic(_element))


def _atomic_u16_old_probe(out_ty: str, expr: str) -> str:
    return (
        _HEADER
        + f"""kernel void probe(device atomic_uint* buf [[buffer(0)]],
                  device {out_ty}* out [[buffer(1)]],
                  device const ushort* lo [[buffer(2)]],
                  device const uint* in [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {{
    uint old = atomic_fetch_add_explicit(&buf[tid], in[tid], memory_order_relaxed);
    (void)lo;
    {expr}
}}
"""
    )


PROBES["atomic_old_u16_ll"] = ("probe", _atomic_u16_old_probe("ushort", "out[tid] = (ushort)old;"))
PROBES["atomic_old_u16_hh"] = ("probe", _atomic_u16_old_probe("ushort", "out[tid] = (ushort)(old >> 16);"))
PROBES["atomic_old_u16_lh"] = ("probe", _atomic_u16_old_probe("ushort2", "out[tid] = ushort2((ushort)(old >> 16), lo[tid]);"))
PROBES["atomic_old_u16_hl"] = ("probe", _atomic_u16_old_probe("ushort2", "out[tid] = ushort2(lo[tid], (ushort)old);"))
PROBES["atomic_old_u16_pack_hh"] = ("probe", _atomic_u16_old_probe("ushort2", "out[tid] = ushort2(lo[tid], (ushort)(old >> 16));"))
PROBES["atomic_bool_xchg"] = (
    "probe",
    _HEADER
    + """kernel void probe(device atomic<bool>* acc [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = atomic_exchange_explicit(acc + tid, true, memory_order_relaxed);
}
""",
)


def _mov_slot_chain_probe(count: int) -> str:
    lines = []
    for i in range(count):
        lines.append(
            f"    uint v{i} = atomic_fetch_add_explicit(&acc[tid * 16 + {i}], {i + 1}u, memory_order_relaxed);"
        )
    result = " ^ ".join(f"v{i}" for i in range(count))
    return (
        _HEADER
        + f"""kernel void probe(device atomic_uint* acc [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {{
{chr(10).join(lines)}
    out[tid] = {result};
}}
"""
    )


def _mov_local_probe(use_local: bool) -> str:
    local_decl = ""
    local_use = ""
    if use_local:
        local_decl = """    uint arr[64];
    for (uint i = 0; i < 64; ++i) arr[i] = in[tid * 64 + i];
    arr[in[tid] & 63u] = tid;
"""
        local_use = " + arr[in[tid + 1] & 63u]"
    return (
        _HEADER
        + f"""kernel void probe(device atomic_uint* acc [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  device const uint* in [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {{
    uint v0 = atomic_fetch_add_explicit(&acc[tid * 16 + 0], 1u, memory_order_relaxed);
    uint v1 = atomic_fetch_add_explicit(&acc[tid * 16 + 1], 2u, memory_order_relaxed);
    uint v2 = atomic_fetch_add_explicit(&acc[tid * 16 + 2], 3u, memory_order_relaxed);
{local_decl}    out[tid] = (v0 ^ v1 ^ v2){local_use};
}}
"""
    )


for _count in (2, 3, 4, 5, 6, 7):
    PROBES[f"mov_slot_chain_a{_count}"] = ("probe", _mov_slot_chain_probe(_count))
PROBES["mov_slot_icmp"] = (
    "probe",
    _HEADER
    + """kernel void probe(device atomic_uint* acc [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    uint v = atomic_fetch_add_explicit(&acc[tid * 4], 1u, memory_order_relaxed);
    if (v == 5u) out[tid] = 1u;
}
""",
)
PROBES["mov_local_off"] = ("probe", _mov_local_probe(False))
PROBES["mov_local_on"] = ("probe", _mov_local_probe(True))
PROBES["atomic_bank_hp127"] = ("probe", _atomic_pressure_probe(127, 2))
PROBES["atomic_bank_hp254"] = ("probe", _atomic_pressure_probe(254, 1))


def _bank_sweep_probe(arr_len: int) -> str:
    return (
        _HEADER
        + f"""kernel void probe(device atomic_uint* acc [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  device const uint* in [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {{
    uint v0 = atomic_fetch_add_explicit(&acc[tid * 16u + 0u], 1u, memory_order_relaxed);
    uint v1 = atomic_fetch_add_explicit(&acc[tid * 16u + 1u], 2u, memory_order_relaxed);
    uint arr[{arr_len}];
    for (uint i = 0; i < {arr_len}u; ++i) arr[i] = in[tid + i];
    arr[in[tid] & {arr_len - 1}u] = tid ^ v0;
    out[tid] = (v0 ^ v1) + arr[in[tid + 1u] & {arr_len - 1}u];
}}
"""
    )


for _arr_len in (256, 1024, 2048, 4096):
    PROBES[f"atomic_bank_arr{_arr_len}"] = ("probe", _bank_sweep_probe(_arr_len))

for _off in (16383, 16384, 16385, 16386, 20001, 20002, 65535, 131072):
    PROBES[f"atomic_imm_off_{_off}"] = ("probe", _imm_offset_atomic(_off))

PROBES["atomic_off_65537"] = ("probe", _imm_offset_atomic(65537))
PROBES["atomic_off20000_sub"] = ("probe", _imm_offset_atomic(20000, op="fetch_sub"))
PROBES["atomic_off20000_xchg"] = ("probe", _imm_offset_atomic(20000, op="exchange"))

PROBES["atomic_base_u1"] = (
    "probe",
    _HEADER
    + """kernel void probe(device const uint* val [[buffer(0)]],
                  device atomic_uint* buf [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = atomic_fetch_add_explicit(&buf[tid], val[tid], memory_order_relaxed);
}
""",
)
PROBES["atomic_base_u3"] = (
    "probe",
    _HEADER
    + """kernel void probe(device const uint* val [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  device const uint* dummy [[buffer(2)]],
                  device atomic_uint* buf [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = atomic_fetch_add_explicit(&buf[tid], val[tid] + dummy[tid], memory_order_relaxed);
}
""",
)
PROBES["atomic_gpr_base_multi"] = (
    "probe",
    _HEADER
    + """kernel void probe(device atomic_uint* b0 [[buffer(0)]],
                  device atomic_uint* b1 [[buffer(1)]],
                  device atomic_uint* b2 [[buffer(2)]],
                  device atomic_uint* b3 [[buffer(3)]],
                  device const uint* val [[buffer(4)]],
                  device uint* out [[buffer(5)]],
                  uint tid [[thread_position_in_grid]]) {
    device atomic_uint* p0 = ((tid & 1u) != 0u) ? (b0 + tid) : (b1 + tid);
    device atomic_uint* p1 = ((tid & 2u) != 0u) ? (b2 + tid) : (b3 + tid);
    uint v = val[tid];
    uint a0 = atomic_fetch_add_explicit(&p0[0], v, memory_order_relaxed);
    uint b0v = atomic_fetch_add_explicit(&p1[0], v + 1u, memory_order_relaxed);
    uint a1 = atomic_fetch_add_explicit(&p0[1], v + 2u, memory_order_relaxed);
    uint b1v = atomic_fetch_add_explicit(&p1[1], v + 3u, memory_order_relaxed);
    out[tid] = a0 ^ b0v ^ a1 ^ b1v;
}
""",
)
PROBES["atomic_u_idx"] = (
    "probe",
    _HEADER
    + """kernel void probe(device atomic_uint* buf [[buffer(0)]],
                  device const uint* val [[buffer(1)]],
                  device uint* out [[buffer(2)]],
                  constant uint& idx [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = atomic_fetch_add_explicit(&buf[idx], val[tid], memory_order_relaxed);
}
""",
)
PROBES["atomic_idx_u16"] = (
    "probe",
    _HEADER
    + """kernel void probe(device atomic_uint* buf [[buffer(0)]],
                  device const uint* val [[buffer(1)]],
                  device const ushort* idx [[buffer(2)]],
                  device uint* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    ushort i0 = idx[tid * 2u];
    ushort i1 = idx[tid * 2u + 1u];
    uint a = atomic_fetch_add_explicit(&buf[i0], val[tid], memory_order_relaxed);
    uint b = atomic_fetch_add_explicit(&buf[i1], val[tid + 1u], memory_order_relaxed);
    out[tid] = a ^ b;
}
""",
)
PROBES["atomic_idx_i16"] = (
    "probe",
    _HEADER
    + """kernel void probe(device atomic_uint* buf [[buffer(0)]],
                  device const uint* val [[buffer(1)]],
                  device const short* idx [[buffer(2)]],
                  device uint* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    short i0 = idx[tid * 2u];
    short i1 = idx[tid * 2u + 1u];
    uint a = atomic_fetch_add_explicit(&buf[i0], val[tid], memory_order_relaxed);
    uint b = atomic_fetch_add_explicit(&buf[i1], val[tid + 1u], memory_order_relaxed);
    out[tid] = a ^ b;
}
""",
)
PROBES["atomic_idx_i32"] = (
    "probe",
    _HEADER
    + """kernel void probe(device atomic_uint* buf [[buffer(0)]],
                  device const uint* val [[buffer(1)]],
                  device const int* idx [[buffer(2)]],
                  device uint* out [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    int i = idx[tid];
    out[tid] = atomic_fetch_add_explicit(&buf[i], val[tid], memory_order_relaxed);
}
""",
)
PROBES["atomic_b64_dead"] = (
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
)
PROBES["atomic_b64_live"] = (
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
    out[tid] = old + i * 3u;
}
""",
)
