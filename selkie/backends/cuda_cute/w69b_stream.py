"""CUDA source fragments for full, aligned 16-byte cold vectors."""


from selkie.representation_contracts import resolve_cache_policy


def check_policy(policy):
    policy = resolve_cache_policy(policy, "cuda")
    if policy not in ("default", "stream_cs", "stream_cs_nc"):
        raise ValueError(f"unknown cache policy {policy!r}")
    return policy


# Mutable KV always uses coherent loads, including in the policy that
# retains .nc for immutable weights.
KV_HELPERS = r"""
__device__ __forceinline__ unsigned load_streaming_word(const unsigned* p) {
    unsigned v;
    asm volatile("ld.global.cs.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint4 load_streaming(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void store_streaming(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0],{%1,%2,%3,%4};"
        :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
"""
