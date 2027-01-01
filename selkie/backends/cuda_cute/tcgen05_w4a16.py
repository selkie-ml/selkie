"""Blackwell-only FP16 G128 projections. Compiled separately from portable decode."""

from __future__ import annotations

from dataclasses import dataclass
from .w69b_stream import KV_HELPERS, check_policy

SUPPORTED_CC = ((10, 0), (10, 3))
SUPPORTED_BATCHES = (16, 64)
_EPILOGUES = ("qkv", "residual", "gate_up_swiglu")


@dataclass(frozen=True)
class Tcgen05Plan:
    name: str
    reduce_name: str | None
    batch: int
    epilogue: str
    threads: int
    smem_bytes: int
    grid_x: int
    sk: int
    reduce_grid_x: int
    partial_bytes: int


def dynamic_smem_bytes(batch, bk, dual=False):
    # Two stages of uint4 vectors followed by Control<2> (five barriers and base).
    vectors = 2 * (128 * (2 if dual else 1) + batch) * (bk // 8)
    return 16 * vectors + 48


def _specializations():
    for batch in SUPPORTED_BATCHES:
        for op in _EPILOGUES:
            fused = op == "gate_up_swiglu"
            if batch == 16:
                yield batch, op, 128, "seq_s2_bk128" if fused else "s2_bk128"
            elif fused:
                yield batch, op, 64, "s2_bk64_dual_p8"
            else:
                for bk in (64, 128):
                    yield batch, op, bk, f"s2_bk{bk}_p8"


_NAMES = {(m, op, bk): f"tcgen05_w4a16_m{m}_{op}_{suffix}"
          for m, op, bk, suffix in _specializations()}
_REDUCTIONS = {op: f"tcgen05_w4a16_reduce_{op}" for op in _EPILOGUES}
KERNEL_SMEM = {name: dynamic_smem_bytes(m, bk, m == 64 and op == "gate_up_swiglu")
               for (m, op, bk), name in _NAMES.items()}
MAX_DYNAMIC_SMEM_BYTES = max(KERNEL_SMEM.values())
KERNELS = ("repack_pair_to_tcgen05", "repack_meta_to_tcgen05", *KERNEL_SMEM, *_REDUCTIONS.values())


def supports_driver(driver):
    cc = (getattr(driver, "compute_major", None), getattr(driver, "compute_minor", None))
    return cc in SUPPORTED_CC and getattr(driver, "max_smem_per_block_optin", 0) >= MAX_DYNAMIC_SMEM_BYTES


def supports_model(driver, cfg, *, bf16, pair_packed):
    return (supports_driver(driver) and not bf16 and pair_packed and cfg.group_size == 128
            and cfg.head_dim == 128 and cfg.width % 128 == 0
            and (cfg.heads * cfg.head_dim) % 128 == (cfg.kv_heads * cfg.head_dim) % 128 == 0
            and (bool(cfg.moe_experts) or cfg.ffn % 128 == 0))


def has_kernels(driver):
    functions = getattr(driver, "tcgen05_functions", {})
    return supports_driver(driver) and all(name in functions for name in KERNELS)


def select_plan(batch, epilogue, n, k, kv=0, *, sm_count=18) -> Tcgen05Plan | None:
    if (batch not in SUPPORTED_BATCHES or epilogue not in _EPILOGUES
            or n <= 0 or k <= 0 or n % 128 or k % 128
            or (epilogue == "qkv" and (kv <= 0 or kv % 128))):
        return None
    total_n = n + 2 * kv if epilogue == "qkv" else n
    max_n = max(n, kv) if epilogue == "qkv" else n
    # Keep 1D repack grids and all flattened kernel offsets within signed 32-bit int.
    planes = 2 if epilogue == "gate_up_swiglu" else 1
    if (max(total_n, k) >= 2**31
            or max_n * (k // 32) >= 2**31
            or batch * k >= 2**31
            or batch * 3 * total_n * planes >= 2**31):
        return None
    ctas = total_n // 128
    bk = 128
    if batch == 64 and (epilogue == "gate_up_swiglu" or ctas > 2 * sm_count):
        bk = 64
    split = batch == 16 and epilogue == "residual" and k // 128 >= 3 and ctas < 2 * sm_count
    sk = 3 if split else 1
    if ctas * sk >= 2**31:
        return None
    name = _NAMES[batch, epilogue, bk]
    return Tcgen05Plan(name, _REDUCTIONS[epilogue] if split else None, batch, epilogue,
                       160 if batch == 16 else 288, KERNEL_SMEM[name], ctas * sk, sk,
                       (batch * total_n + 255) // 256 if split else 0,
                       4 * batch * sk * total_n if split else 0)


def tensor_sizes(n, k):
    """Aligned bytes for one projection in a persistent allocation or episode arena."""
    meta = n * (k // 128)
    return {key: (size + 255) // 256 * 256 for key, size in
            (("w_tc", n * k // 2), ("z_tc", meta), ("s_tc", 2 * meta))}


def repack(driver, weights, key, n, k):
    groups = k // 128
    driver.launch("repack_pair_to_tcgen05", (n * k // 32 + 255) // 256, 256,
                  (weights[key+"qweight"], weights[key+"w_tc"]), (n, k))
    driver.launch("repack_meta_to_tcgen05", (n * groups + 255) // 256, 256,
                  (weights[key+"qzeros"], weights[key+"scales"], weights[key+"z_tc"], weights[key+"s_tc"]),
                  (n, groups))


def source(*, cache_policy: str = "default"):
    cuda = _CUDA
    if check_policy(cache_policy) == "stream_cs":
        cuda = KV_HELPERS + cuda.replace("ld.global.cs.nc.v4.u32", "ld.global.cs.v4.u32")
        cuda = cuda.replace("dst_tc[i]=make_uint4(words[0],words[1],words[2],words[3]);",
                            "store_streaming(dst_tc+i,make_uint4(words[0],words[1],words[2],words[3]));")
    entries = [cuda]
    for (m, op, bk), name in _NAMES.items():
        fused = op == "gate_up_swiglu"
        seq = fused and m == 16
        pw = 4 if m == 16 else 8
        plan = f"Plan<{m}, {str(fused).lower()}, {bk}, 2, {pw}, true, {str(seq).lower()}>"
        entries.append(f"""
extern "C" __global__ __launch_bounds__({32*(pw+1)}, {6 if pw == 4 else 4})
void {name}(TC_ARGS) {{
    using P = {plan};
    static_assert(P::bytes == {KERNEL_SMEM[name]});
    tcgen05_w4a16<P, {op.upper()}>(TC_INPUTS);
}}""")
    for op, name in _REDUCTIONS.items():
        entries.append(f"""
extern "C" __global__ void {name}(TC_ARGS) {{
    reduce_split<{op.upper()}>(TC_INPUTS);
}}""")
    return "\n".join(entries)


_CUDA = r"""
#include <cuda_fp16.h>
#define DEVICE __device__ __forceinline__

extern "C" __global__ void repack_pair_to_tcgen05(const uint4* src_panel, uint4* dst_tc, int N, int K) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    size_t total=size_t(K/32)*size_t(N);
    if(i>=total) return;
    size_t n=i%size_t(N), k_blk=i/size_t(N), p=n>>2, cols=size_t(K>>3);
    int r=int(n&3);
    unsigned words[4];
    #pragma unroll
    for(int t=0;t<4;++t)
        words[t]=reinterpret_cast<const unsigned*>(src_panel+p*cols+k_blk*4+t)[r];
    dst_tc[i]=make_uint4(words[0],words[1],words[2],words[3]);
}

extern "C" __global__ void repack_meta_to_tcgen05(const unsigned* src_z, const __half* src_s,
        unsigned char* dst_z, __half* dst_s, int N, int groups) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    size_t total=size_t(groups)*size_t(N);
    if(i>=total) return;
    size_t g=i/size_t(N), n=i%size_t(N), panel=(n>>2)*size_t(groups)+g;
    int r=int(n&3);
    dst_z[i]=(src_z[panel]>>(8*r))&15u;
    dst_s[i]=src_s[4*panel+r];
}

enum { QKV, RESIDUAL, GATE_UP_SWIGLU };
struct Matrix {
    const uint4* w;
    const unsigned char* z;
    const __half *s,*bias;
};
struct Args {
    const uint4* x;
    Matrix a,b,c;
    __half *y0,*y1,*y2;
    float* partial;
    int M,N,K,KV,sk;
};
#define TC_ARGS const uint4* x, \
    const uint4* w0, const unsigned char* z0, const __half* s0, const __half* b0, \
    const uint4* w1, const unsigned char* z1, const __half* s1, const __half* b1, \
    const uint4* w2, const unsigned char* z2, const __half* s2, const __half* b2, \
    __half* y0, __half* y1, __half* y2, float* partial, int M, int N, int K, int KV, int sk
#define TC_INPUTS Args{x,{w0,z0,s0,b0},{w1,z1,s1,b1},{w2,z2,s2,b2},y0,y1,y2,partial,M,N,K,KV,sk}

// Q, K and V have independent weights, biases and output strides. Only the
// split buffer has a single row stride covering all three projections.
struct Tile {
    Matrix mat;
    __half* out;
    int mat_n,offset,width;
};
template<int OP>
DEVICE Tile select_tile(const Args& a,int col) {
    if constexpr(OP==QKV) {
        int width=a.N+2*a.KV;
        if(col>=a.N+a.KV) return {a.c,a.y2,a.KV,a.N+a.KV,width};
        if(col>=a.N) return {a.b,a.y1,a.KV,a.N,width};
        return {a.a,a.y0,a.N,0,width};
    }
    return {a.a,a.y0,a.N,0,a.N};
}

DEVICE float biased(float v,const __half* bias,int col) {
    return bias ? float(__half(float(__half(v))+float(bias[col]))) : float(__half(v));
}
template<int OP>
DEVICE void store_result(__half* out,int dst,int col,float y,float u,
                         const __half* bias,const __half* up_bias) {
    if constexpr(OP==RESIDUAL)
        out[dst]=__half(float(out[dst])+(float(__half(y))+(bias ? float(bias[col]) : 0.f)));
    else if constexpr(OP==GATE_UP_SWIGLU) {
        float g=biased(y,bias,col);
#ifdef __CUDA_ARCH__
        out[dst]=__half((g/(1.f+__expf(-g)))*biased(u,up_bias,col));
#else
        out[dst]=__half((g/(1.f+expf(-g)))*biased(u,up_bias,col));
#endif
    } else out[dst]=__half(biased(y,bias,col));
}

DEVICE uint4 stream_weight(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3},[%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
DEVICE __half2 half_bits(unsigned bits) {
    return *reinterpret_cast<__half2*>(&bits);
}
DEVICE __half2 biased_digits(unsigned word) {
    unsigned bits;
    asm("lop3.b32 %0,%1,0x000f000f,0x64006400,0xea;" : "=r"(bits) : "r"(word));
    return half_bits(bits);
}

struct Bias { __half2 lo,hi; };
DEVICE Bias make_bias(unsigned z) {
    // 1024 + z, -(64 + z). The ULP at 64 is 1/16.
    return {half_bits(0x64006400u+z*0x10001u),half_bits(0xd400d400u+z*0x100010u)};
}

DEVICE uint2 scaled4(unsigned word,Bias z,__half2 s) {
    unsigned upper;
    asm("lop3.b32 %0,%1,0x00f000f0,0x64006400,0xea;" : "=r"(upper) : "r"(word));
    __half2 lo=__hsub2_rn(biased_digits(word),z.lo);
    __half2 hi=__hfma2(half_bits(upper),half_bits(0x2c002c00u),z.hi);
    lo=__hmul2_rn(lo,s);
    hi=__hmul2_rn(hi,s);
    return make_uint2(*(unsigned*)&lo,*(unsigned*)&hi);
}
DEVICE uint4 scaled8(unsigned word,Bias z,__half2 s) {
    uint2 a=scaled4(word,z,s),b=scaled4(word>>8,z,s);
    return make_uint4(a.x,a.y,b.x,b.y);
}

// PTX register widths: CTA addresses, TMEM and instruction descriptors
// are u32. Matrix descriptors and generic global pointers are u64.
using U64=unsigned long long;
DEVICE unsigned smaddr(const void* p) { return unsigned(__cvta_generic_to_shared(p)); }
DEVICE void store16(uint4* dst,uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "r"(smaddr(dst)),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w) : "memory");
}
DEVICE void proxy() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEVICE void after_sync() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
DEVICE void before_sync() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
DEVICE void alloc(unsigned* dst,unsigned cols) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n\t"
                 "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                 :: "r"(smaddr(dst)), "r"(cols) : "memory");
}
DEVICE void release_tmem(unsigned base,unsigned cols) {
    before_sync();
    __syncthreads();
    after_sync();
    if(threadIdx.x<32)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                     :: "r"(base),"r"(cols) : "memory");
}
DEVICE void init_bar(U64* bar,unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(smaddr(bar)),"r"(count) : "memory");
}
DEVICE void arrive(U64* bar) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
                 :: "r"(smaddr(bar)) : "memory");
}
DEVICE void commit(U64* bar) {
    // A singleton cluster uses the local CTA address.
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(smaddr(bar)) : "memory");
}
DEVICE void wait_bar(U64* bar,int phase) {
    unsigned ready;
    do {
        asm volatile("{ .reg .pred p;\n\t"
                     "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2, %3;\n\t"
                     "selp.u32 %0, 1, 0, p; }"
                     : "=r"(ready) : "r"(smaddr(bar)),"r"(phase),"r"(10000000) : "memory");
    } while(!ready);
}

// Each SW128 slab starts on a 1024-byte boundary, so base_offset=0.
DEVICE U64 make_smem_desc(const uint4* p) {
    constexpr U64 fields=(1ull<<16) | (64ull<<32) | (1ull<<46) | (2ull<<61);
    return fields | ((smaddr(p)>>4)&0x3fffu);
}
template<int M>
DEVICE void mma(unsigned d,U64 a,U64 b,int accumulate) {
    constexpr unsigned idesc=(1u<<4) | ((M>>3)<<17) | ((128u>>4)<<24);
    static_assert((M==16 && idesc==0x08040010u) || (M==64 && idesc==0x08100010u));
    asm volatile("{ .reg .pred p;\n\t"
                 "setp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
                 :: "r"(d),"l"(a),"l"(b),"r"(idesc),"r"(accumulate) : "memory");
}
DEVICE void read16(unsigned addr,float (&v)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n\t"
                 "tcgen05.wait::ld.sync.aligned;"
                 : "=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),
                   "=f"(v[4]),"=f"(v[5]),"=f"(v[6]),"=f"(v[7]),
                   "=f"(v[8]),"=f"(v[9]),"=f"(v[10]),"=f"(v[11]),
                   "=f"(v[12]),"=f"(v[13]),"=f"(v[14]),"=f"(v[15])
                 : "r"(addr) : "memory");
}
DEVICE unsigned warp_row() { return (threadIdx.x & ~31u)<<16; }

template<int S> struct alignas(16) Control {
    U64 full[S],empty[S],done;
    unsigned base;
};
static_assert(sizeof(Control<2>) == 48);
template<int S>
DEVICE unsigned setup(Control<S>* c,int cols,int producers) {
    if(threadIdx.x==0) {
        #pragma unroll
        for(int s=0;s<S;++s) {
            init_bar(c->full+s,producers);
            init_bar(c->empty+s,1);
        }
        init_bar(&c->done,1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        proxy();
    }
    __syncwarp();
    if(threadIdx.x<32) alloc(&c->base,cols);
    __syncthreads();
    return c->base;
}

template<int M_,bool F,int BK_,int S_,int PW=4,bool Dedicated=true,bool Seq=false>
struct Plan {
    static constexpr int M=M_,BK=BK_,S=S_,producers=PW*32;
    static constexpr bool fused=F,dedicated=Dedicated,seq=Seq,dual=F && !Seq;
    static_assert(!Seq || F);
    static constexpr int passes=Seq ? 2 : 1;
    static constexpr int threads=producers+(Dedicated ? 32 : 0);
    static constexpr int cols=(M<32 ? 32 : M)*(F ? 2 : 1);
    // Dual stages hold two weight tiles sharing X. Sequential stages
    // recycle a single tile, keeping both FP32 results live in TMEM.
    static constexpr int A=128*(BK/8)*(dual ? 2 : 1),X=M*(BK/8); // uint4 units
    static constexpr int vectors=S*(A+X),bytes=16*vectors+sizeof(Control<S>);
    static_assert(bytes<=232448 && (PW==4 || PW==8) && (BK==64 || BK==128));
    static_assert(Dedicated || PW==4);
};

DEVICE int swz(int row,int chunk) { return row*8+((row&7)^chunk); }

// For a single weight tile with eight producer warps, two threads share
// each channel and load disjoint halves of the K range.
// A warp's 8-lane store subtransaction visits each of the 32 banks once.
template<int BK,bool Dual,int Threads>
DEVICE void weights(Matrix a,Matrix up,int width,uint4* dst,int n0,int k0) {
    constexpr int rows=Dual ? 256 : 128, parts=Threads>rows ? Threads/rows : 1;
    constexpr int V_COUNT=BK/32/parts;
    static_assert(V_COUNT==1 || V_COUNT==2 || V_COUNT==4);
    int tid=threadIdx.x;
    #pragma unroll
    for(int j=0;j<rows;j+=Threads) {
        int row=j+tid%rows;
        Matrix mat=Dual && row>=128 ? up : a;
        int n=n0+(row%128);
        int meta=(k0/128)*width+n;
        int first_vec=(tid/rows)*V_COUNT;
        uint4 q_buf[V_COUNT];
        #pragma unroll
        for(int v=0;v<V_COUNT;++v)
            q_buf[v]=stream_weight(mat.w+(k0/32+first_vec+v)*width+n);
        Bias z=make_bias(mat.z[meta]);
        __half2 scale=__half2half2(mat.s[meta]);
        #pragma unroll
        for(int v=0;v<V_COUNT;++v) {
            int c=first_vec+v;
            uint4 q=q_buf[v];
            uint4* p=dst+(row/128)*(128*BK/8)+(c/2)*1024;
            int r=row%128, b=4*(c%2);
            store16(p+swz(r,b),scaled8(q.x,z,scale));
            store16(p+swz(r,b+1),scaled8(q.y,z,scale));
            store16(p+swz(r,b+2),scaled8(q.z,z,scale));
            store16(p+swz(r,b+3),scaled8(q.w,z,scale));
        }
    }
}
template<class P>
DEVICE void copy_x(const Args& a,uint4* dst,int k0) {
    #pragma unroll
    for(int i=threadIdx.x;i<P::X;i+=P::producers) {
        int atom=i/(P::M*8),m=(i/8)%P::M;
        uint4* to=dst+atom*P::M*8+swz(m,i%8);
        const uint4* from=a.x+(m*a.K+k0)/8+atom*8+i%8;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(smaddr(to)),"l"(from) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<class P>
DEVICE void produce(const Args& a,const Tile& tile,uint4* sm,Control<P::S>* c,
                    int t,int count,int n0,int first) {
    // t remains monotonic through the gate/up boundary, even when count
    // is odd or not divisible by S. Only the operand coordinates restart.
    int prev=t-P::S,s=t%P::S;
    uint4* w=sm+s*P::A;
    uint4* x=sm+P::S*P::A+s*P::X;
    if(prev>=0) wait_bar(c->empty+s,(prev/P::S)&1);
    bool up=P::seq && t>=count;
    int k0=first+(up ? t-count : t)*P::BK;
    copy_x<P>(a,x,k0);
    weights<P::BK,P::dual,P::producers>(up ? a.b : tile.mat,a.b,tile.mat_n,w,n0,k0);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    proxy();
    arrive(c->full+s);
}

template<int M,int BK,bool F>
DEVICE void issue_tile(unsigned d,const uint4* w,const uint4* x,int t) {
    U64 a=make_smem_desc(w), b=make_smem_desc(x);
    #pragma unroll
    for(int k=0;k<BK;k+=16) {
        constexpr int plane=128*BK/8;
        int da=(k/64)*1024+(k%64)/8;
        int db=(k/64)*M*8+(k%64)/8;
        mma<M>(d,a+da,b+db,t!=0 || k!=0);
        if constexpr(F) mma<M>(d+M,a+plane+da,b+db,t!=0 || k!=0);
    }
}
template<class P>
DEVICE void consume(uint4* sm,Control<P::S>* c,unsigned d,int t,int count) {
    int s=t%P::S;
    wait_bar(c->full+s,(t/P::S)&1);
    after_sync();
    bool up=P::seq && t>=count;
    // The first k16 in each plane initializes its own TMEM accumulator.
    issue_tile<P::M,P::BK,P::dual>(d+(up ? P::M : 0),sm+s*P::A,
                                    sm+P::S*P::A+s*P::X,up ? t-count : t);
    // The last stage cannot be reused. Its commit drains the entire
    // single-issuer sequence, including both gate and up, for the readers.
    commit(t+1==P::passes*count ? &c->done : c->empty+s);
}

template<class P,int OP>
DEVICE void epilogue(const Args& a,const Tile& tile,unsigned d,int n0,int split) {
    int n=n0+threadIdx.x;
    #pragma unroll 1
    for(int m=0;m<P::M;m+=16) {
        float y[16],u[16];
        read16(d+warp_row()+m,y);
        if constexpr(P::fused) read16(d+warp_row()+P::M+m,u);
        if constexpr(OP==RESIDUAL) {
            if(a.sk==1) {
                float bval=tile.mat.bias ? float(tile.mat.bias[n]) : 0.f;
                int stride=tile.mat_n;
                __half* base=tile.out+m*stride+n;
                #pragma unroll
                for(int i=0;i<16;i+=4) {
                    __half r0=base[(i+0)*stride], r1=base[(i+1)*stride];
                    __half r2=base[(i+2)*stride], r3=base[(i+3)*stride];
                    base[(i+0)*stride]=__half(float(r0)+(float(__half(y[i+0]))+bval));
                    base[(i+1)*stride]=__half(float(r1)+(float(__half(y[i+1]))+bval));
                    base[(i+2)*stride]=__half(float(r2)+(float(__half(y[i+2]))+bval));
                    base[(i+3)*stride]=__half(float(r3)+(float(__half(y[i+3]))+bval));
                }
            } else {
                #pragma unroll
                for(int i=0;i<16;++i)
                    a.partial[(split*P::M+m+i)*tile.width+tile.offset+n]=y[i];
            }
        } else {
            #pragma unroll
            for(int i=0;i<16;++i) {
                if(a.sk==1) {
                    store_result<OP>(tile.out,(m+i)*tile.mat_n+n,n,y[i],P::fused ? u[i] : 0.f,
                                     tile.mat.bias,a.b.bias);
                } else {
                    int p=(split*P::M+m+i)*tile.width+tile.offset+n;
                    a.partial[p]=y[i];
                    if constexpr(P::fused) a.partial[p+a.sk*P::M*tile.width]=u[i];
                }
            }
        }
    }
}

template<class P,int OP>
DEVICE void tcgen05_w4a16(const Args& a) {
    extern __shared__ __align__(1024) uint4 sm[];
    auto c=reinterpret_cast<Control<P::S>*>(sm+P::vectors);
    int split=blockIdx.x%a.sk, col=(blockIdx.x/a.sk)*128;
    Tile tile=select_tile<OP>(a,col);
    int n0=col-tile.offset;
    // Split only between complete quantization groups. Empty splits have
    // no issuer commit, so handle them before allocating TMEM or barriers.
    int groups=a.K/128, first=(groups*split/a.sk)*128;
    int count=((groups*(split+1)/a.sk)*128-first)/P::BK;
    if(count<=0) {
        if(a.sk>1 && threadIdx.x<128) {
            for(int m=0;m<P::M;++m) {
                int p=(split*P::M+m)*tile.width+col+threadIdx.x;
                a.partial[p]=0.f;
                if constexpr(P::fused) a.partial[p+a.sk*P::M*tile.width]=0.f;
            }
        }
        return;
    }
    unsigned d=setup(c,P::cols,P::producers);
    int total=P::passes*count;
    if(threadIdx.x<P::producers) {
        #pragma unroll 1
        for(int t=0;t<total;++t) produce<P>(a,tile,sm,c,t,count,n0,first);
    } else if(threadIdx.x==P::producers) {
        #pragma unroll 1
        for(int t=0;t<total;++t) consume<P>(sm,c,d,t,count);
    }
    before_sync();
    __syncthreads();
    wait_bar(&c->done,0);
    __syncthreads();
    if(threadIdx.x<128) {
        after_sync();
        epilogue<P,OP>(a,tile,d,n0,split);
    }
    release_tmem(d,P::cols);
}

template<int OP>
DEVICE void reduce_split(const Args& a) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    size_t width=size_t(OP==QKV ? a.N+2*a.KV : a.N);
    size_t stride=size_t(a.M)*width;
    if(i>=stride) return;
    float y=0.f,u=0.f;
    for(int s=0;s<a.sk;++s) {
        y+=a.partial[size_t(s)*stride+i];
        if constexpr(OP==GATE_UP_SWIGLU) u+=a.partial[size_t(a.sk+s)*stride+i];
    }
    int col=int(i%width);
    Tile tile=select_tile<OP>(a,col);
    int n=col-tile.offset;
    store_result<OP>(tile.out,(i/width)*size_t(tile.mat_n)+size_t(n),n,y,u,tile.mat.bias,a.b.bias);
}
"""
