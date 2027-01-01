"""Stage 3 suffix-mask witnesses and matching CUDA dW contractions."""
from selkie.models.llama import decoder_fixture
from selkie.algebra.fidelity import FidelityTier
from selkie.dsl import AlgebraicExposurePolicy, ObservableContract
from selkie.lower.algebraic_exposure import expose_algebraic_dead_work, masked_dw_avoided_input_bytes
from selkie.lower.causal_slice import specialize_causal_slice
from .kernel_utils import BF16_MMA


def masked_plan(batch=16, length=2048):
    spec = decoder_fixture(width=512, max_batch=batch, max_len=length+1)
    contract = ObservableContract("train_fwd_bwd", length, streams=batch, finite_scope="declared",
                                  labels=(1 << length) - (1 << (length//2)),
                                  safety=((spec.ops[0].outputs[0].name, (1 << length)-1),))
    plan = specialize_causal_slice(spec, contract)
    policy = AlgebraicExposurePolicy(2, FidelityTier.REAL_EXACT_BOUNDED_FP, "gradients",
                                     0.02, finite_vjp=True)
    cert = expose_algebraic_dead_work(spec, plan, policy, allow_real_exact_bounded_fp=True)
    rows = []
    for w in cert.rewrites:
        mask, (n, k) = w.dimensions
        if mask != contract.labels:
            raise ValueError("unexpected active rows")
        size = batch*length*(2*k+4*n)
        rows.append(dict(operand=w.operand, m=batch*length, n=n, k=k, length=length,
                         input_bytes=size, avoided_bytes=size//2, bound=w.envelope))
    avoided = masked_dw_avoided_input_bytes(cert, plan)
    if not cert.verified or not rows or avoided != sum(r["avoided_bytes"] for r in rows):
        raise ValueError("missing verified masked weight gradients")
    return dict(allow_real_exact_bounded_fp=True, avoided_bytes=avoided,
                input_bytes=sum(r["input_bytes"] for r in rows), shapes=rows)


SOURCE = BF16_MMA + r"""
// 64x64x16, four 32x32 warps. Each 128B copy group permutes its
// eight 16B sectors. X is transposed in registers by ldmatrix.
struct __align__(16) Panel {
    float a[16][64];
    unsigned short b[16][64];
};
template<bool compact>
__device__ __forceinline__ void dw(const unsigned short* x,const float* dy,float* y,
                                  int M,int N,int K,int T) {
    __shared__ Panel sm[2];
    int tid=threadIdx.x, lane=tid&31, g=lane>>2, j=lane&3;
    int n=blockIdx.y*64, k=blockIdx.x*64;
    int nr=(tid>>6)*32, kc=((tid>>5)&1)*32;
    int steps=(compact ? M/2 : M)/16;
    auto issue=[&](int step) {
        int start=16*step;
        if constexpr(compact) start+=(start/(T/2)+1)*(T/2);
        Panel& p=sm[step&1];
        #pragma unroll
        for(int i=tid;i<256;i+=128) {
            int r=i/16, c=i%16*4;
            bool ok=n+c<N;
            copy16(&p.a[r][c^((r>>1&3)*8)],ok ? dy+(start+r)*N+n+c : dy,ok);
        }
        int r=tid/8, c=tid%8;
        bool ok=k+c*8<K;
        copy16(&p.b[r][(c^(r&7))*8],ok ? x+(start+r)*K+k+c*8 : x,ok);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // Periodically fold into FP32 totals to bound MMA truncation drift
    // on long reductions, especially near cancellation.
    float sum[2][4][4]={};
    issue(0);
    for(int base=0;base<steps;base+=32) {
        float tmp[2][4][4]={};
        #pragma unroll 1
        for(int s=base;s<min(base+32,steps);s++) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if(s+1<steps) issue(s+1);
            Panel& p=sm[s&1];
            unsigned b[4][2];
            #pragma unroll
            for(int f=0;f<4;f++)
                trans16(&p.b[lane&15][((kc/8+f)^(lane&7))*8],b[f]);
            #pragma unroll
            for(int i=0;i<2;i++) {
                unsigned hi[4],lo[4];
                #pragma unroll
                for(int t=0;t<4;t++) {
                    // Four j values select disjoint groups of eight banks.
                    int c=(nr+16*i+g+8*(t&1))^(j*8), r=2*j+8*(t/2);
                    split16(p.a[r][c],p.a[r+1][c],hi[t],lo[t]);
                }
                #pragma unroll
                for(int f=0;f<4;f++) {
                    mma16(tmp[i][f],hi,b[f]);
                    mma16(tmp[i][f],lo,b[f]);
                }
            }
        }
        #pragma unroll
        for(int i=0;i<2;i++)
            #pragma unroll
            for(int f=0;f<4;f++)
                #pragma unroll
                for(int t=0;t<4;t++) sum[i][f][t]+=tmp[i][f][t];
    }
    #pragma unroll
    for(int i=0;i<2;i++)
        #pragma unroll
        for(int f=0;f<4;f++)
            #pragma unroll
            for(int t=0;t<4;t++) {
                int r=n+nr+i*16+g+t/2*8, c=k+kc+f*8+j*2+t%2;
                if(r<N && c<K) y[r*K+c]=sum[i][f][t];
            }
}
extern "C" __global__ void dense_dw(const unsigned short* x,const float* dy,float* y,int m,int n,int k,int t){
    dw<false>(x,dy,y,m,n,k,t);
}
extern "C" __global__ void masked_dw(const unsigned short* x,const float* dy,float* y,int m,int n,int k,int t){
    dw<true>(x,dy,y,m,n,k,t);
}
"""
