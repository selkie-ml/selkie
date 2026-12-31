"""ModelSpec-driven fixed-input decode and causal chain verification.

Capture the linked projections and their pointwise operations as a CUDA child
graph. A LiveCudaGraphDriver owns the explicit outer graph, RCB and replay.
No logits or selections are fed into a subsequent round.
"""
import ctypes as ct
from functools import lru_cache
import math
import os
import statistics
import subprocess
from threading import Lock
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from selkie.models.llama import llama3_8b
from selkie.models.qwen4 import qwen4_speculative_pair, Qwen4Config
from selkie.models.qwen3 import qwen3_30b_a3b
from selkie.dsl import weight_spec_nbytes, codec_weight_nbytes
from selkie.lower.execution_plan import resolve_index_budget_window
from selkie.weight_residency import direct_packed
from . import emit
from .graph_runner import (CudaGraphSession, CudaKernelBinding, LiveCudaGraphDriver,
                           MockCudaGraphDriver, _native_api, build_cuda_graph_plan,
                           graph_cuda_source, compile_cuda_library)
from .ops_cuh import pack_round_control_block
from .real_cuda import DEFAULT_ARCH, compile_kernels, profile_call, reject_tensor_dispatch
from .sm103_kernels import (POINTWISE, q4_dense_source, q4_expert_source, q4_config, q4_grid,
                            expert_config, pack_panel, panel_source, panel_plan,
                            factored_panel_source, pack_mma_panel, stream_config)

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


class Bank(ct.Structure):
    _fields_ = [(k,ct.c_void_p) for k in ('codes','scales','biases','gain')]+[('stride',ct.c_int)]


def _weights(w,rng,dense_fp8=False):
    """Materialize unique physical storage. MoE consumes swizzled codes and SfAtom.
    Dense Q4 consumes row-major words, so undo the panel permutation at its ABI.
    """
    import torch
    def empty(*shape,dtype=torch.float32):
        return torch.empty(*shape,dtype=dtype,device='cuda')
    shape = w.shape
    k = shape[-1]
    if w.codec in ('bf16','f32'):
        x = empty(*shape,dtype=torch.float32 if w.codec=='f32' else torch.bfloat16)
        if 'norm' in w.name:
            x.fill_(1.)
        else:
            x.normal_(0,.25/math.sqrt(k))
        return (x,)
    if w.codec=='w8a8':
        n = shape[0]
        if dense_fp8:
            # Same one-scale-per-row storage as W8. Keep finite E4M3 codes,
            # including both signs. No large FP32 staging buffer is needed.
            codes = empty((n+63)//64*64,k,dtype=torch.uint8).random_(0,256)
            codes.bitwise_and_(0xbf)
            return codes,empty(n).fill_(.5/math.sqrt(k))
        return (empty((n+63)//64*64,k,dtype=torch.int8).random_(-64,64),
                empty(n).fill_(.01/math.sqrt(k)))
    if len(shape)==2:
        n = shape[0]
        codes = empty(n,k//2,dtype=torch.uint8)
        scale = empty(n,k//64,dtype=torch.float16)
        bias = empty(n,k//64,dtype=torch.float16)
        for start in range(0,n,4096):
            end = min(n,start+4096)
            raw = rng.integers(0,256,(end-start,k//2),dtype=np.uint8)
            factor = np.full((end-start,k//64),.08/math.sqrt(k),np.float16)
            packed = emit.repack_weights_cuda((raw,factor,-7.5*factor),'q4_g64')
            for dst,src in zip((codes,scale,bias),emit.unpack_weights_cuda(packed)):
                dst[start:end].copy_(torch.from_numpy(src))
                src.fill(0)
            raw.fill(0)
            for key in ('codes','scales','biases'):
                packed[key].fill(0)
        return codes,scale,bias
    e,n,k = shape
    # Pack one expert at a time to bound host storage. Every panel is a whole
    # number of swizzle tiles. The expert axis is outside the SfAtom.
    outputs = None
    for i in range(e):
        width = k if w.codec=='mxfp8' else k//2
        codes = rng.integers(0,256,(n,width),dtype=np.uint8)
        if w.codec=='mxfp8':
            codes &= 0xbf
            factors = np.full((n,k//32),121,np.uint8)
            items = (codes,factors)
        elif w.codec=='nvfp4':
            factors = np.full((n,k//16),8,np.uint8)
            items = (codes,factors,np.array([2688.],np.float32))
        else:
            factors = np.full((n,k//64),.08/math.sqrt(k),np.float16)
            items = (codes,factors,-7.5*factors)
        packed = emit.repack_weights_cuda(items,w.codec)
        arrays = [torch.from_numpy(packed[key]) for key in packed['fields']]
        if outputs is None:
            outputs = tuple(empty(e,*x.shape,dtype=x.dtype) for x in arrays)
        for dst,x in zip(outputs,arrays):
            dst[i].copy_(x)
            x.zero_()
        codes.fill(0)
    return outputs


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


@lru_cache(maxsize=16)
def _dense_q4(rows,lanes,ilp,hint,aligned,split):
    return compile_kernels(q4_dense_source(rows,lanes,ilp,hint,aligned=aligned,split=split),
                           ('selkie_pack_x','selkie_q4_dense'))


def prepare_panels(spec,weights,m):
    """Pack only called projections. Embedding and expert storage stay unchanged."""
    prepared = weights.copy()
    for op in spec.ops:
        if op.op.value=='TopKRouter' and m==4:
            name = op.weights[0]
            prepared[name] = (pack_router(weights[name][0]),)
            continue
        if op.op.value not in ('Linear','HyperConnection'):
            continue
        for name in op.weights:
            w=weights.get(name,())
            if len(w)!=3 or w[0].ndim!=2:
                continue
            n,k=w[0].shape
            plan = panel_plan(m,n,2*k)
            if plan:
                prepared[name]=pack_mma_panel(w) if plan[0]=='tf32x2' else pack_panel(w)
    return prepared


@lru_cache(maxsize=8)
def _ada_panel(rows, ilp):
    return compile_kernels(panel_source(rows,ilp,arch="sm89"), ("selkie_q4_panel",), arch="sm89")


@lru_cache(maxsize=24)
def _panel(rows,kind,ilp,hint,cols,split):
    mma = kind=='tf32x2'
    src = (panel_source(rows,ilp,hint) if kind=='stream' else
           factored_panel_source(rows,ilp,hint,cols,split,mma))
    names = ('selkie_q4_panel','selkie_pack_tf32') if mma else ('selkie_q4_panel',)
    return compile_kernels(src,names)


_VERIFY_SPLITS = {(4,8192):192, (32,2048):96, (128,2048):96, (256,2048):64}


def pack_router(w):
    """One vector per output channel, reused across the four verification rows."""
    import torch
    if (w.is_cuda and w.dtype==torch.float32 and tuple(w.shape) in ((128,2048),(256,2048))
            and torch.cuda.get_device_capability(w.device)==(10,3)):
        return w.view(w.size(0),-1,4).transpose(0,1).contiguous()
    return w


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


def _small_projection(x, weight):
    import torch
    if weight.ndim==3:
        n = weight.size(1)
        if (weight.shape!=(512,n,4) or n not in (128,256) or x.shape!=(4,2048)
                or not weight.is_contiguous() or x.dtype!=weight.dtype
                or weight.dtype!=torch.float32 or x.device!=weight.device or not x.is_cuda):
            raise ValueError("invalid packed router projection")
        x = x.contiguous()
        if x.data_ptr()%16:
            x = x.clone()
        chunk = _VERIFY_SPLITS[n,2048]
        parts = (2048+chunk-1)//chunk
        tmp,y = x.new_empty(parts,4,n),x.new_empty(4,n)
        launch = _router_projection(n)
        launch('selkie_router_partial',(n//32,parts),32,x,weight,tmp)
        launch('selkie_router_sum',4*n//32,32,tmp,y)
        return y
    if (x.ndim==weight.ndim==2 and x.size(0)==4 and x.is_cuda
            and x.size(1)==weight.size(1) and x.dtype==weight.dtype==torch.float32
            and x.is_contiguous() and weight.is_contiguous()
            and x.data_ptr()%16==weight.data_ptr()%16==0
            and (chunk := _VERIFY_SPLITS.get(tuple(weight.shape)))
            and torch.cuda.get_device_capability(x.device)==(10,3)):
        n,k = weight.shape
        y = x.new_empty(4,n)
        _split_projection(chunk,k)('selkie_split_projection',(n,4),64 if k>32*chunk else 32,
                                   x,weight,y)
        return y
    return x@weight.float().T


def linear(x,w,codec):
    import torch
    if codec=='bf16':
        return _small_projection(x,w[0])
    if codec=='q4_g64' and len(w)==2:
        mma = w[0].ndim==6
        n,k = (w[0].size(0)*16,w[0].size(1)*64) if mma else (w[0].size(0)*4,w[0].size(1)*8)
        x = x.contiguous().view(-1,k)
        m = len(x)
        rows = min(8,m)
        if m%rows:
            raise ValueError("invalid packed Q4 activation")
        if x.is_cuda and torch.cuda.get_device_capability(x.device)==(8,9):
            if mma or k%256 or x.dtype != torch.float32:
                raise ValueError("Ada requires a stream panel and FP32 activations")
            # Two warps gave the lowest L4 median for the double-load panel.
            ilp, warps = (2, 2) if k%512==0 else (1, 4)
            y = x.new_empty(m,n)
            grid = ((n+4*warps-1)//(4*warps),m//rows)
            _ada_panel(rows,ilp)("selkie_q4_panel",grid,32*warps,
                                 x.clone() if x.data_ptr()%16 else x,*w,y,n,k)
            return y
        if x.data_ptr()%32:
            x = x.clone()
        kind,ilp,hint,cols,warps,splits = panel_plan(rows,n,k)
        if mma and (kind!='tf32x2' or m!=4):
            raise ValueError("packed TF32 projection requires four verification rows")
        if not mma and kind=='tf32x2':
            ilp,hint,warps = stream_config(rows,n,k)
            kind,cols,splits = 'stream',4,1
        launch = _panel(rows,kind,ilp,hint,cols,splits>1)
        if mma:
            packed = x.new_empty(8*k+k//16)
            launch('selkie_pack_tf32',k//64,32,x,packed,k)
            x = packed
        y = x.new_empty(m,n)
        width = cols*(warps//splits)
        grid = ((n+width-1)//width,m//rows)
        launch('selkie_q4_panel',grid,32*warps,x,*w,y,n,k)
        return y
    n = w[1].size(0)
    k = w[0].size(-1)*(2 if codec=='q4_g64' else 1)
    x = x.contiguous().view(-1,k)
    m = len(x)
    if (codec=='q4_g64' and (1<=m<=8 or m%8==0) and k%64==0 and x.is_cuda
            and torch.cuda.get_device_capability(x.device)==(10,3)
            and x.data_ptr()%16==w[0].data_ptr()%16==0):
        rows = min(8,m)
        lanes,ilp,hint,warps,splits = q4_config(rows,n,k)
        aligned = k%(lanes*32*ilp*splits)==0 and n%(32//lanes)==0
        y,packed = x.new_empty(m,n),torch.empty_like(x)
        launch = _dense_q4(rows,lanes,ilp,hint,aligned,splits>1)
        launch('selkie_pack_x',(x.numel()+511)//512,128,x,packed,k,m)
        grid = q4_grid(m,n,rows,lanes,warps,splits)
        launch('selkie_q4_dense',grid,32*warps,packed,*w,y,n,k)
        return y
    source,name = projection(m,n,k,codec)
    launch = compile_kernels(source,(name,))
    if codec=='q4_g64':
        y = x.new_empty(m,n)
        if name.endswith('_mr<4>'):
            launch(name,(n,(m+3)//4),32,x,*w,y,m,n,k)
        else:
            launch(name,(n,m),32,x,*w,y)
        return y
    scale = x.abs().amax(-1,True).clamp_min(1e-8)/(127 if codec=='w8a8' else 448)
    if codec=='w8a8':
        quant = (x/scale).round().clamp(-127,127).to(torch.int8)
        y = x.new_empty(m,n,dtype=torch.int32)
    else:
        quant = (x/scale).clamp(-448,448).to(torch.float8_e4m3fn)
        y = x.new_empty(m,n)
    if name.endswith('_tiled'):
        launch(name,((n+127)//128,(m+63)//64),128,quant,w[0],y,m,n,k)
    else:
        launch(name,((n+7)//8,(m+15)//16),32,quant,w[0],y)
    return y.float()*scale*w[1]


def _angles(pos,d,theta,scale):
    import torch
    freq = theta**(-torch.arange(0,d,2,device=pos.device)/d)
    if isinstance(scale,tuple):
        factor,low,high,context = scale
        blend = ((context*freq/(2*math.pi)-low)/(high-low)).clamp(0,1)
        freq *= blend+(1-blend)/factor
    phase = pos[:,None,None]*freq
    return phase.cos(),phase.sin()


def rope(x,pos,d,theta,scale=1,cache=None,*,angles=None):
    import torch
    if cache is not None and x.is_contiguous() and x.dtype==torch.float32:
        key = (pos,len(pos),d,theta,scale)
        if key not in cache:
            cache[key] = _angles(pos,d,theta,scale)
        y = torch.empty_like(x)
        width = x.shape[1]*x.shape[2]
        launch = compile_kernels(POINTWISE,('rotate_pairs','gated_silu'))
        launch('rotate_pairs',((width+127)//128,len(pos)),128,x,*cache[key],y,width,x.shape[2],d//2)
        return y
    cs,sn = _angles(pos,d,theta,scale) if angles is None else angles
    lo,hi = x[...,:d//2],x[...,d//2:d]
    return torch.cat((lo*cs-hi*sn,lo*sn+hi*cs,x[...,d:]),-1)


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


@lru_cache(maxsize=8)
def _rotation_kernel(arch, bf16):
    try:
        return compile_kernels(rotate_append_source(bf16), ("rotate_append",), arch=arch)
    except (OSError, RuntimeError, subprocess.CalledProcessError):
        # Eager serving also supports installs with only a PyTorch wheel.
        return None


def rotate_append(q, k, v, keys, values, start, pos, theta, scale, angles, *, fused=True):
    import torch
    m, h, d = q.shape
    kv, length, _ = keys.shape
    end = start + m
    if (not 0 <= start < end <= length or d % 2 or len(pos) != m
            or k.shape != (m,kv,d) or v.shape != k.shape
            or keys.shape != (kv,length,d) or values.shape != keys.shape):
        raise ValueError("invalid rotary append geometry")
    if (fused and angles is not None and q.is_cuda and q.dtype in (torch.bfloat16,torch.float16)
            and all(t.is_contiguous() and t.device == q.device and t.dtype == q.dtype
                    for t in (q,k,v,keys,values))
            and all(t.is_contiguous() and t.device == q.device and t.dtype == torch.float32
                    and t.shape == (m,1,d//2) for t in angles)):
        with torch.cuda.device(q.device):
            major, minor = torch.cuda.get_device_capability(q.device)
            launch = _rotation_kernel(f"sm{major}{minor}", q.dtype == torch.bfloat16)
            if launch is not None:
                out = torch.empty_like(q)
                launch("rotate_append", (m*(h+kv)*(d//2)+127)//128, 128,
                       q,k,v,*angles,out,keys,values,h,kv,d,length,start,m)
                return out
    q,k = (rope(x,pos,d,theta,scale,angles=angles).to(q.dtype) for x in (q,k))
    keys[:,start:end].copy_(k.transpose(0,1))
    values[:,start:end].copy_(v.transpose(0,1))
    return q


@lru_cache(maxsize=8)
def grouped_source(e,k,d,f,codec,g,u):
    return emit.emit_grouped_moe_kernel(DEFAULT_ARCH,e,k,d,f,codec=codec,gate_cap=g,up_cap=u)


@lru_cache(maxsize=8)
def _expert_q4(e,k,d,f,g,u,hint,lane_packed):
    names = tuple('selkie_q4_'+s for s in ('compact','gate_up','down','reduce'))
    options = {"lane_packed": True} if lane_packed else {}
    src = q4_expert_source(e,k,d,f,g,u,hint=hint,**options)
    return compile_kernels(src,names,arch="sm103"),names


def grouped(x,ids,scores,w,a):
    import torch
    m,d = x.shape
    k,f,codec = a['K'],a['f'],a['codec']
    lane_packed = codec=='q4_g64' and len(w[0])==2
    if lane_packed and x.data_ptr()%16:
        x = x.clone()
    if (codec=='q4_g64' and 1<=m<=8 and m*k<=64 and d%256==f%256==0 and x.is_cuda
            and torch.cuda.get_device_capability(x.device)==(10,3)
            and x.data_ptr()%16==w[0][0].data_ptr()%16==w[1][0].data_ptr()%16==0):
        hint,warps = expert_config(m,f)
        launch,names = _expert_q4(a['E'],k,d,f,a['gate_cap'],a['up_cap'],hint,lane_packed)
        if lane_packed:
            # The scale pointer holds interleaved half2. No separate bias array.
            w = [(*bank,None) for bank in w]
        tiles = ids.new_empty((m*k,9))
        packed = x.new_empty((m,d),dtype=torch.bfloat16)
        mid = x.new_empty((m*k,f),dtype=torch.bfloat16)
        projected = x.new_empty((m*k,d),dtype=torch.bfloat16)
        out = x.new_empty(m,d)
        launch(names[0],m*d//256,64,ids.contiguous(),tiles,m*k,x.contiguous(),packed)
        launch(names[1],(f//(8*warps),m*k),32*warps,packed,*w[0],tiles,mid)
        launch(names[2],(d//(8*warps),m*k),32*warps,mid,*w[1],tiles,projected)
        launch(names[3],(d//128,m),128,projected,scores.contiguous(),out)
        return out
    if lane_packed:
        raise ValueError("packed expert weights require the SM103 MMA path")
    source = grouped_source(a['E'],k,d,f,codec,a['gate_cap'],a['up_cap'])
    names = tuple('selkie_grouped_moe_'+s for s in ('gate_up','down','reduce'))
    launch = compile_kernels(source,names)
    def bank(parts):
        ptr = [z.data_ptr() for z in parts]
        return Bank(*ptr[:2],ptr[2] if codec=='q4_g64' else None,ptr[2] if codec=='nvfp4' else None,1)
    mid,y,out = x.new_empty(m*k,f),x.new_empty(m*k,d),x.new_empty(m,d)
    # One live route per padded tile. IDs remain on device throughout capture.
    route = ids.new_full((m*k,16),-1)
    route[:,0] = torch.arange(m*k,device=x.device)
    launch(names[0],((f+7)//8,m*k),32,x.contiguous(),bank(w[0]),route,ids,mid)
    launch(names[1],((d+7)//8,m*k),32,mid,bank(w[1]),route,ids,y)
    launch(names[2],m,128,y,scores.contiguous(),out)
    return out


@lru_cache(maxsize=1)
def qwen_kernels():
    return emit.emit_qwen4_kernels(DEFAULT_ARCH),('selkie_delta_verify_dk128',
        'selkie_sparse_indexer_attention_d256')


def rms(x, eps=1e-6):
    import torch
    return x * torch.rsqrt(x.square().mean(-1, True) + eps)


def qwen(op,xs,w,a,state):
    import torch
    source,names = qwen_kernels()
    launch = compile_kernels(source,names)
    x = xs[0]
    m = len(x)
    pos = state['pos']
    if op.op.value=='GatedDeltaNet':
        q,k,v = [z.contiguous() for z in x.split([2048,2048,4096],-1)]
        keys,updates,gamma = torch.empty_like(k),torch.empty_like(v),torch.empty_like(xs[1])
        y = torch.empty_like(v)
        launch(names[0],4096,32,state[op.op_id],q,k,v,xs[1],xs[2],w[0][0].float(),
               w[1][0].float(),state['parents'],state['active'],y,keys,updates,gamma,m,16,32,128)
        return y,torch.cat((keys,updates,gamma),-1)
    def project(z,i,p):
        return rope(rms(z)*(1+w[i][0].float()),p,a['rope_dim'],a['theta'],cache=state.get('fixed_angles'))
    q,gate = x.view(m,16,512).chunk(2,-1)
    q = project(q,0,pos)
    k = project(xs[1].view(m,2,256),1,pos)
    # This certificate starts at an empty prefix. Only the suffix above the
    # visibility budget needs normalized, rotated queries or score scratch.
    window = resolve_index_budget_window(a['budget'], 0, m)
    start = window.active_start
    iq = None if window.zero_dispatch else project(xs[3][start:].reshape(-1,4,128),2,pos[start:])
    raw = xs[4].contiguous()
    blocks = project(raw.mean(0).reshape(1,1,128),3,pos[:1])
    out = x.new_empty(m,4096)
    for i in range(m):
        query = None if i < start else iq[i-start]
        scores = None if i < start else x.new_empty((i+1)//4)
        launch(names[1],1,emit.SPARSE_THREADS,query,blocks,q[i],k,xs[2],gate[i].contiguous(),
               scores,state['parents'].new_empty(1),state['parents'].new_empty(m),
               out[i],4,128,16,2,i+1,a['budget'])
    return out,k.flatten(1),xs[2],blocks.reshape(1,-1).expand(m,-1),raw


@lru_cache(maxsize=1)
def flash_source(h=32,kv=8,d=128):
    return emit.emit_flash_decoding_kernel(DEFAULT_ARCH,h,kv,d,kv_codec='bf16')


@lru_cache(maxsize=16)
def _singleton_source(arch,h,kv):
    return emit.emit_flash_singletons(arch,h,kv)


def attention(xs,a,state,*,singletons=True):
    import torch
    q,k,v = xs[:3]
    m,h,kv,d = len(q),a['H'],a['KV'],a['HD']
    if a['kv_codec']=='bf16':
        if (singletons and os.getenv("SELKIE_CUDA_SINGLETONS", "1") != "0"
                and 1 <= m <= 4 and d == 128 and q.dtype == torch.float32
                and k.dtype == v.dtype == torch.bfloat16 and q.is_cuda
                and q.numel() == m*h*d and k.numel() == v.numel() == m*kv*d
                and all(t.is_contiguous() and t.device == q.device for t in (q,k,v))):
            arch = "sm%d%d" % torch.cuda.get_device_capability(q.device)
            name = "selkie_flash_singletons"
            launch = compile_kernels(_singleton_source(arch,h,kv),(name,),arch=arch)
            out = torch.empty_like(q)
            launch(name,(h,m),32,q,k,v,out)
            return out
        names = ('selkie_flash_decode','selkie_flash_merge')
        launch = compile_kernels(flash_source(h,kv,d),names)
        partial = q.new_empty(h,16,d+2)
        out = torch.empty_like(q)
        for i in range(m):
            launch(names[0],(h,16),32,q[i],k,v,partial,i+1)
            launch(names[1],h,32,partial,None,out[i])
        return out
    rel,sink,gate = xs[-3:]
    lag = state['pos'][:,None]-state['pos']
    keys,vals = (z.float().view(m,kv,d).repeat_interleave(h//kv,1) for z in (k,v))
    logits = torch.einsum('mhd,thd->mht',q.view(m,h,d),keys)/math.sqrt(d)
    idx = lag.clamp_min(0)[:,None,:].expand(m,h,m)
    logits += rel.view(m,h,-1).gather(2,idx)
    prob = torch.cat((logits.masked_fill(lag[:,None]<0,-torch.inf),sink[:,:,None]),-1).softmax(-1)
    return torch.einsum('mht,thd->mhd',prob[:,:,:m],vals).flatten(1)*gate.sigmoid()


def dispatch(op,xs,w,state):
    import torch
    import torch.nn.functional as F
    kind,a,x = op.op.value,dict(op.attrs),xs[0]
    m = len(x)
    if kind=='EmbeddingLookup':
        if len(w[0])==1:
            return w[0][0][x].float()
        codes,scale,bias = (z[x] for z in w[0])
        vals = torch.stack((codes&15,codes>>4),-1).view(m,-1,64)
        return (vals.float()*scale[...,None]+bias[...,None]).flatten(1)
    if kind=='Linear':
        if a['rot128']:
            x = (x.reshape(-1,128)@state['rotation']).reshape_as(x)
        codec = 'fp8' if state.get('dense_fp8') and a['codec']=='w8a8' else a['codec']
        y = linear(x,w[0],codec).view(m,-1)
        if a['softcap']:
            y = a['softcap']*torch.tanh(y/a['softcap'])
        return y.split(a['segments'],-1) if len(op.outputs)>1 else y
    if kind=='RMSNorm':
        g = a.get('group_size') or a['dim']
        y = rms(x.view(m,-1,g),a['eps'])*(w[0][0].float().view(-1,g)+a.get('scale_offset',0))
        y = y.reshape_as(x)
        return y*xs[1].sigmoid() if a.get('gate')=='sigmoid' else y
    if kind=='KVQuantCommit':
        dtype = torch.bfloat16 if a['codec']=='bf16' else torch.float8_e4m3fn
        return tuple(z.contiguous().clamp(-448,448).to(dtype) for z in xs[:2])
    if kind=='GQAAttention':
        return attention(xs,a,state)
    if kind=='PositionalEncode':
        if a['mode']=='rel_proj':
            return (x.reshape(m,-1,16)@w[0][0].float().T).flatten(1)
        return rope(x.view(m,-1,a['head_dim']),state['pos'],a['rotary_dim'],a['theta'],a['scaling'],
                    state.get('fixed_angles')).flatten(1)
    if kind=='ElementwiseAct':
        act = a['op']
        if act=='add':
            return x+xs[1]
        if act=='mul':
            return (x[:,:,None]*xs[1][:,None,:]).flatten(1) if x.size(-1)>1 else x*xs[1]
        if act=='swiglu':
            if ('fixed_angles' in state and x.is_contiguous() and xs[1].is_contiguous()
                    and x.dtype==xs[1].dtype==torch.float32 and x.shape==xs[1].shape):
                launch = compile_kernels(POINTWISE,('rotate_pairs','gated_silu'))
                y = torch.empty_like(x)
                launch('gated_silu',(x.numel()+127)//128,128,x,xs[1],y,x.numel())
                return y
            return F.silu(x)*xs[1]
        if act=='sigmoid':
            return x.sigmoid()
        if act=='signed_sqrt':
            return x.sign()*x.abs().clamp_min(1e-6).sqrt()
    if kind=='TopKRouter':
        z = _small_projection(x,w[0][0])
        if a['norm']=='sigmoid_bias':
            z = z.sigmoid()
            ids = (z+w[1][0]).topk(a['K']).indices
            scores = z.gather(1,ids)
            scores = scores/scores.sum(-1,True)
        else:
            vals,ids = z.topk(a['K'])
            scores = vals.softmax(-1)
        return ids.int(),scores*a['scale']
    if kind=='GroupedMoE':
        return grouped(x,xs[1],xs[2],w,a)
    if kind=='CrossBlockMix':
        sources = torch.stack(xs,1)
        return (sources*(sources@w[0][0].float()).softmax(1)[:,:,None]).sum(1)
    if kind=='GatedLowRankMix':
        return x+torch.tanh((x@w[0][0].float().T)@w[1][0].float().T)*(xs[1]-x)
    if kind=='CausalConv':
        taps = w[0][0].float()
        if taps.ndim==3:
            taps = taps[:,0].T.flip(0)
        if a.get('dynamic_taps'):
            extra = xs[1].view(m,-1,4).transpose(1,2)
            taps = taps+extra.repeat_interleave(x.size(-1)//extra.size(-1),-1)
        stride = a.get('dilation',1)
        rows = torch.stack([F.pad(x,(0,0,i*stride,0))[:m] for i in range(4)],1)
        y = (rows*taps).sum(1)
        if a['bias']:
            y += w[1][0]
        if a['res']:
            y = (y+x)/math.sqrt(9 if a.get('dynamic_taps') else 5)
        return F.silu(y) if a.get('act')=='silu' else y
    if kind=='HyperConnection':
        if a['mode']=='init':
            return x.repeat(1,4)
        if a['mode']=='inject':
            return x+(xs[2][:,:,None]*xs[1][:,None]).flatten(1)
        mid = linear(x,w[0],'q4_g64')/4
        gate = linear(F.silu(mid),w[1],'q4_g64').sigmoid()
        y = (x*gate).view(m,4,-1).mean(1)
        return (y,2*torch.sigmoid(_small_projection(x,w[2][0])/4)) if len(w)==3 else y
    if kind=='RowReduce':
        return (x*xs[1]).view(m,4,-1).sum(-1)
    if kind in ('GatedDeltaNet','SparseIndexerAttention'):
        return qwen(op,xs,w,a,state)
    raise ValueError(op.op_id)


def decode(spec,weights,state):
    values = dict(state)
    for op in spec.ops:
        if op.op.value=='StochasticSelect':
            return values[op.inputs[0]]
        xs = [values[key] for key in op.inputs if key in values]
        ws = [weights[key] for key in op.weights if key in weights]
        out = dispatch(op,xs,ws,state)
        for desc,y in zip(op.outputs,out if isinstance(out,tuple) else (out,),strict=True):
            if y.shape[-1]!=desc.shape[-1]:
                raise ValueError(f"{op.op_id} shape {y.shape} vs {desc.shape}")
            values[desc.name] = y
    raise ValueError("missing logits")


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


def prepare(spec,m,dense_fp8=False):
    import torch
    rng = np.random.default_rng(42)
    weights = {w.name:_weights(w,rng,dense_fp8) for p in spec.weight_packs for w in p.weights if w.placement=='device'}
    _prepare_q4(spec, weights, m, torch.cuda.get_device_capability())
    pos = torch.arange(m,device='cuda')
    state = dict(tokens=pos+123,dense_fp8=dense_fp8,parents=(pos-1).int(),active=pos.new_full((1,),m,dtype=torch.int32),
                 pos=pos,hist=pos.new_zeros(2),channels=torch.arange(128,device='cuda'),
                 features=torch.randn(m,8192,device='cuda'))
    if any(dict(op.attrs).get('rot128') for op in spec.ops):
        from selkie.autodiff import _rotate128, _var
        state['rotation'] = torch.tensor(_rotate128(_var(np.eye(128))).data,device='cuda',dtype=torch.float32)
    for op in spec.ops:
        if op.op.value=='GatedDeltaNet':
            state[op.op_id] = torch.zeros(32,128,128,device='cuda')
    return weights,state


def benchmark(row,pool,spec,replays):
    import torch
    m = row['m']
    graph = graph_plan(m)
    driver = ChildDriver(arch=graph.arch)
    with torch.cuda.use_mem_pool(pool):
        weights,state = prepare(spec,m,row.get('dense_fp8',False))
        size = sum(t.nbytes for parts in weights.values() for t in parts)
        row.update(weight_bytes_executed=size,full_model_weights=not row['host_table_bytes'],
                   full_device_weights=True,scope='fixed causal chain to logits, empty history',
                   host_lookup='synthetic values at emitted hash addresses' if row['host_table_bytes'] else None)
        if size>LIMIT:
            raise ValueError("executed weights exceed 19 GiB")
        eager = decode(spec,weights,state)
        torch.cuda.synchronize()
    capture = torch.cuda.CUDAGraph(keep_graph=True)
    start = perf_counter()
    capture.capture_begin(pool=pool.id)
    try:
        output = decode(spec,weights,state)
    finally:
        capture.capture_end()
    node = graph.nodes[-1]
    def check(node,session):
        return torch.allclose(output,eager,atol=1e-4,rtol=1e-4)
    binding = CudaKernelBinding(node.grid,node.threads,0,lambda node,pointer:capture,check)
    rcb = controls(m)
    with CudaGraphSession(graph,driver=driver,kernel_bindings={'decode':binding}) as session:
        capture_ms = (perf_counter()-start)*1000
        session.launch_round(rcb)
        with reject_tensor_dispatch(row):
            trials = [session.launch_round(rcb) for _ in range(replays)]
        ms = statistics.median(t.gpu_us for t in trials)/1000
        wall = statistics.median(t.wall_us for t in trials)/1000
        row.update(ms_per_step=ms,graph_replay_ms=ms,graph_capture_ms=capture_ms,replays=replays,
                   recaptures=session.recaptures,tok_per_s=m*1000/ms,ms_per_token=ms/m,wall_ms=wall,
                   achieved_bw_gbs=row['logical_weight_read_bytes']/ms/1e6,
                   bandwidth_scope="logical active weights, one read per visit",
                   launch_overhead_pct_of_gpu=100*(wall-ms)/ms)
        profile_call(row,lambda:session.launch_round(rcb))
        with torch.cuda.use_mem_pool(pool):
            row['nonfinite_count'] = int((~torch.isfinite(output)).sum().item())
            if session.recaptures or not check(node,session):
                raise ValueError("graph replay mismatch or recapture")
    row.update(graph_verify_zero_u64=session.wipe_receipt.verify_zero_status,
               graph_leaked_bytes=session.wipe_receipt.leaked_bytes)
    capture.reset()
