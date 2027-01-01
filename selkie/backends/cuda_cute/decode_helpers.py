"""Fixed-input decode planning, CUDA sources and packed weight layouts."""
import ctypes as ct
from functools import lru_cache
import os
from threading import Lock
from types import SimpleNamespace


from selkie.models.llama import llama3_8b
from selkie.models.qwen4 import qwen4_speculative_pair, Qwen4Config
from selkie.models.qwen3 import qwen3_30b_a3b
from selkie.dsl import weight_spec_nbytes, codec_weight_nbytes
from selkie.weight_residency import direct_packed
from . import emit
from .graph_runner import (CudaGraphSession, LiveCudaGraphDriver,
                           MockCudaGraphDriver, _native_api, build_cuda_graph_plan,
                           graph_cuda_source, compile_cuda_library)
from .ops_cuh import pack_round_control_block
from .kernel_utils import DEFAULT_ARCH, compile_kernels
from .sm103_kernels import pack_panel

LIMIT = 19 << 30


def models():
    pair = qwen4_speculative_pair(Qwen4Config())
    return (llama3_8b(codec="q4_g64"), qwen3_30b_a3b(), pair.target, pair.draft)


def _bytes(w, codec):
    # Compare all aligned matrix weights, retaining small unquantized vectors,
    # convolution kernels and checkpoint-specific parameters.
    if len(w.shape)<2 or w.shape[-1]%64 or w.tied_to:
        return weight_spec_nbytes(w)
    return codec_weight_nbytes(w.shape,codec,"float16" if codec=="q4_g64" else "float32")


def inventory(spec):
    head = next(dict(o.attrs) for o in spec.ops if o.op.value in ('GQAAttention','SparseIndexerAttention'))
    weights = [w for p in spec.weight_packs for w in p.weights]
    device = [w for w in weights if w.placement=='device']
    total = sum(map(weight_spec_nbytes,device))
    moe = next((dict(o.attrs) for o in spec.ops if o.op.value=='GroupedMoE'),{})
    delta = next((dict(o.attrs) for o in spec.ops if o.op.value=='GatedDeltaNet'),{})
    # Count one read per called matrix, selected expert and embedding row.
    sizes = {w.name:weight_spec_nbytes(w) for w in device}
    traffic = 0
    for o in spec.ops:
        for name in o.weights:
            size = sizes.get(name,0)
            if o.op.value=='GroupedMoE':
                size = size*moe['K']//moe['E']
            if o.op.value=='EmbeddingLookup':
                size //= spec.vocab
            traffic += size
    return dict(name=spec.name,d_model=spec.d_model,vocab=spec.vocab,n_heads=head['H'],
                kv_heads=head['KV'],head_dim=head['HD'],layers=len({v.shared_pack_id for v in spec.visits}),
                visits=len(spec.visits),experts=moe.get('E'),top_k=moe.get('K'),expert_dim=moe.get('f'),
                delta={k:delta[k] for k in ('H_k','H_v','D_k','D_v') if k in delta},
                ffn_dim=next((o.outputs[0].shape[-1] for o in spec.ops if o.op_id.endswith('.gate_proj')),None),
                weight_bytes_by_pack=[sum(weight_spec_nbytes(w) for w in p.weights if w.placement=='device')
                                      for p in spec.weight_packs],
                weight_bytes_full_native=total,
                weight_bytes_full_q4=sum(_bytes(w,'q4_g64') for w in device),
                weight_bytes_full_w8a8=sum(_bytes(w,'w8a8') for w in device),
                weight_bytes_full_fp8=sum(_bytes(w,'fp8_e4m3fn') for w in device),
                host_table_bytes=sum(weight_spec_nbytes(w) for w in weights if w.placement!='device'),
                logical_weight_read_bytes=traffic, fits_vram=total<=LIMIT)


_CHILD = r"""
extern "C" int selkie_graph_add_child(Session* s, cudaGraph_t child) {
    if(!s || !child) return cudaErrorInvalidValue;
    return s->append(Node{}, [&](cudaGraphNode_t* out) {
        return cudaGraphAddChildGraphNode(out,s->graph,nullptr,0,child);
    });
}
"""


@lru_cache(maxsize=6)
def _driver_library(arch=DEFAULT_ARCH):
    lib = _native_api(compile_cuda_library(graph_cuda_source()+_CHILD, arch))
    lib.selkie_graph_add_child.restype = ct.c_int
    lib.selkie_graph_add_child.argtypes = [ct.c_void_p,ct.c_void_p]
    return lib


class ChildDriver(LiveCudaGraphDriver):
    def __init__(self, arch=DEFAULT_ARCH):
        self.arch = arch
        self.lease = Lock()
        self.active = self.quarantined = False
        self._handle = ct.c_void_p()
        self.lib = _driver_library(arch)

    def create(self, plan, buffers):
        if plan.has_pdl or any(node.conditional is not None or node.cuda is not None
                               for node in plan.nodes):
            raise ValueError("opaque child graphs cannot certify PDL, conditional or CUDA resources")
        super().create(plan, buffers)

    def add_kernel_node(self,node,binding=None):
        child = binding(node,self._slot_pointer)
        self._call('add_child',self._handle,child.raw_cuda_graph())


def graph_plan(m, *, arch=DEFAULT_ARCH):
    op = SimpleNamespace(op_id="decode",threads=(32,1,1),grid=(1,1,1))
    epoch = SimpleNamespace(ops=(op,),concurrent=False)
    return build_cuda_graph_plan(SimpleNamespace(slots=(),wipe_slots=(),bucket_m=m,epochs=(epoch,)),
                                 arch=arch, explicit_dag=True)


def controls(m):
    return pack_round_control_block(bucket_m=m,active_m=m,tree_depth=m,anc=tuple(range(-1,m-1)),
        row_pos=tuple(range(m)),tree_mask=tuple((2<<i)-1 for i in range(m)),max_ctx=4096)


def mock_soak(m):
    with CudaGraphSession(graph_plan(m),driver=MockCudaGraphDriver()) as session:
        for _ in range(100):
            session.launch_round(controls(m))
    wipe = session.wipe_receipt
    driver = session.driver
    return dict(recaptures=session.recaptures,verify_zero_u64=wipe.verify_zero_status,
                allocation_count=len(session.episode_buffers),leaked_bytes=wipe.leaked_bytes,
                residency_detached=wipe.graph_destroyed and not driver.active,nonfinite_count=0)


@lru_cache(maxsize=64)
def projection(m,n,k,codec):
    if codec=='q4_g64':
        if m >= 2 and k % 64 == 0:
            # The dynamic emitter owns the template. Explicit instantiation
            # also makes the specialization visible in standalone NVRTC builds.
            source = emit._source(DEFAULT_ARCH,False,emit._q4()) + """
template __global__ void selkie_q4_g64_linear_mr<4>(
    const float*, const uint32_t*, const __half*, const __half*, float*, int, int, int);
"""
            name = 'selkie_q4_g64_linear_mr<4>'
        else:
            source = emit.emit_q4_g64_linear_kernel(DEFAULT_ARCH,m,n,k)
            name = 'selkie_q4_g64_linear'
    elif codec=='w8a8':
        # The merged kernel zero-fills short M and N tiles, but copies
        # entire 16-byte K vectors. Use it for full-width projections.
        if n >= 128 and k >= 128 and k % 16 == 0:
            source = emit._source(DEFAULT_ARCH,False,emit._dense_w8a8_tiled(DEFAULT_ARCH))
            name = 'selkie_dense_w8a8_tiled'
        else:
            source = emit.emit_dense_w8a8_kernel(DEFAULT_ARCH,m,n,k)
            name = 'selkie_dense_w8a8'
    else:
        source = emit.emit_dense_fp8_kernel(DEFAULT_ARCH,m,n,k)
        name = 'selkie_dense_fp8'
    return source,projection_residency(n, k, codec, name).kernel_key


def projection_residency(n, k, codec, name):
    if codec == "q4_g64":
        return direct_packed(name, codec=codec, layout="affine_fp16", align_k=64,
                             packed_bytes=n*k//2, metadata_bytes=n*k//16,
                             tile_m=4 if name.endswith("_mr<4>") else 1, elem_bytes=4)
    return direct_packed(name, codec=codec, layout="row_scale_fp32",
                         packed_bytes=(n+63)//64*64*k, metadata_bytes=4*n,
                         tile_m=64 if name.endswith("_tiled") else 16, elem_bytes=4)

_VERIFY_SPLITS = {(4,8192):192, (32,2048):96, (128,2048):96, (256,2048):64}

@lru_cache(maxsize=2)
def _router_projection(n):
    source = f"constexpr int N={n}, Chunk={_VERIFY_SPLITS[n,2048]};\n" + r"""
constexpr int K=2048, Parts=(K+Chunk-1)/Chunk;
extern "C" __global__ void selkie_router_partial(
        const float4* __restrict__ x, const float4* __restrict__ w, float* part) {
    int col=blockIdx.x*32+threadIdx.x;
    int start=blockIdx.y*(Chunk/4);
    float s[4]={};
    #pragma unroll
    for (int i=0;i<Chunk/4;++i) {
        int j=start+i;
        if (j>=K/4) break;
        float4 b=w[j*N+col];
        #pragma unroll
        for (int r=0;r<4;++r) {
            float4 a=x[r*(K/4)+j];
            s[r]=fmaf(a.x,b.x,s[r]);
            s[r]=fmaf(a.y,b.y,s[r]);
            s[r]=fmaf(a.z,b.z,s[r]);
            s[r]=fmaf(a.w,b.w,s[r]);
        }
    }
    #pragma unroll
    for (int r=0;r<4;++r) part[(blockIdx.y*4+r)*N+col]=s[r];
}
extern "C" __global__ void selkie_router_sum(const float* part,float* y) {
    int i=blockIdx.x*32+threadIdx.x;
    float s=0;
    #pragma unroll
    for(int j=0;j<Parts;++j) s+=part[j*4*N+i];
    y[i]=s;
}
"""
    return compile_kernels(source, ('selkie_router_partial','selkie_router_sum'))


@lru_cache(maxsize=3)
def _split_projection(chunk,k):
    # One CTA per dot. Keep each lane's FMA chain and the final FP32 sum
    # in the order measured by the four-row split-K diagnostic.
    source = f"constexpr int Chunk={chunk}, K={k}, Parts=(K+Chunk-1)/Chunk;\n" + r"""
extern "C" __global__ void selkie_split_projection(
        const float4* __restrict__ x, const float4* __restrict__ w,
        float* __restrict__ y) {
    __shared__ float sums[Parts];
    int begin=threadIdx.x*(Chunk/4);
    x+=blockIdx.y*(K/4);
    w+=blockIdx.x*(K/4);
    float s=0;
    #pragma unroll
    for(int i=0;i<Chunk/4;++i) {
        int j=begin+i;
        if(j>=K/4) break;
        float4 a=x[j], b=w[j];
        s=fmaf(a.x,b.x,s);
        s=fmaf(a.y,b.y,s);
        s=fmaf(a.z,b.z,s);
        s=fmaf(a.w,b.w,s);
    }
    if(threadIdx.x<Parts) sums[threadIdx.x]=s;
    __syncthreads();
    if(!threadIdx.x) {
        float total=0;
        #pragma unroll
        for(int j=0;j<Parts;++j)
            total+=sums[j];
        y[blockIdx.y*gridDim.x+blockIdx.x]=total;
    }
}
"""
    return compile_kernels(source, ('selkie_split_projection',))


def rotate_append_source(bf16):
    """Round every product and sum to FP32, then narrow once at the store."""
    scalar = "__nv_bfloat16" if bf16 else "__half"
    return r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
using T = @scalar;
extern "C" __global__ void rotate_append(const T* q, const T* k, const T* v,
        const float* cs, const float* sn, T* out, T* keys, T* values,
        int H, int KV, int D, int length, int start, int count) {
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    int half_d = D/2;
    size_t row = i/half_d, token = row/(H+KV);
    if (token >= count) return;
    int h = row%(H+KV), j = i%half_d;
    bool query = h < H;
    size_t src = (query ? token*H+h : token*KV+(h-H))*D+j;
    size_t dst = query ? src : (size_t(h-H)*length+start+token)*D+j;
    const T* x = query ? q : k;
    T* y = query ? out : keys;
    float a = float(x[src]), b = float(x[src+half_d]);
    float c = cs[token*half_d+j], s = sn[token*half_d+j];
    y[dst] = T(__fsub_rn(__fmul_rn(a,c), __fmul_rn(b,s)));
    y[dst+half_d] = T(__fadd_rn(__fmul_rn(a,s), __fmul_rn(b,c)));
    if (!query) {
        values[dst] = v[src];
        values[dst+half_d] = v[src+half_d];
    }
}
""".replace("@scalar", scalar)


@lru_cache(maxsize=1)
def flash_source(h=32,kv=8,d=128):
    return emit.emit_flash_decoding_kernel(DEFAULT_ARCH,h,kv,d,kv_codec='bf16')


@lru_cache(maxsize=16)
def _singleton_source(arch,h,kv):
    return emit.emit_flash_singletons(arch,h,kv)


def _prepare_q4(spec, weights, m, capability):
    """Choose the immutable ABI before capture. Never repack on replay."""
    from . import sm103_kernels
    ada = (capability == (8,9) and 1 <= m <= 4
           and os.getenv("SELKIE_CUDA_ADA_PANEL", "1") != "0")
    # Paired builds also stage this caller with a pinned, older kernel module.
    expert = (capability == (10,3) and 1 <= m <= 8 and hasattr(sm103_kernels, "pack_expert_lanes")
              and os.getenv("SELKIE_CUDA_EXPERT_LANES", "1") != "0")
    if not (ada or expert):
        return
    embeddings = {name for op in spec.ops if op.op.value == "EmbeddingLookup" for name in op.weights}
    for op in spec.ops:
        a = dict(op.attrs)
        if a.get("codec") != "q4_g64":
            continue
        if ada and op.op.value == "Linear":
            name = op.weights[0]
            w = weights.get(name, ())
            if name not in embeddings and len(w) == 3 and w[0].ndim == 2:
                n = w[0].shape[0]
                half_k = w[0].nbytes // n
                if n % 4 == 0 and half_k % 128 == 0:
                    weights[name] = pack_panel(w)
        if expert and op.op.value == "GroupedMoE" and m*a["K"] <= 64:
            gate, down = op.weights[:2]
            if any(len(weights.get(name, ())) != 3 for name in (gate,down)):
                continue
            f = a["f"]
            d = weights[gate][0].nbytes // (a["E"]*f)
            if d % 256 == f % 256 == 0:
                weights[gate] = sm103_kernels.pack_expert_lanes(weights[gate],2*f,d)
                weights[down] = sm103_kernels.pack_expert_lanes(weights[down],d,f)
