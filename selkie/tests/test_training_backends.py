"""Portable training plan checks and optional CPU JAX derivative oracles."""
import ast
from dataclasses import replace
from functools import cache, partial
import re
import shutil
import subprocess

import numpy as np
import pytest

from selkie.models.synthetic import training_moe
from selkie import autodiff as ad
from selkie.backends.cuda_cute import train_emit as cute
from selkie.backends.tpu_pallas import train_emit as tpu
from selkie.models import Qwen4Config, build_model_spec, llama3_8b
from selkie.ops import OpKind
from selkie.schedule import load_nvidia_table


MODELS = ("training_moe", "qwen3_30b_a3b", "qwen4_35b_a3b", "llama3_8b")


@cache
def _graph(model):
    if model == "training_moe":
        return ad.build_training_graph(training_moe(d_model=128, vocab=256), seq_len=8)
    options = {}
    return ad.build_training_graph(build_model_spec(model, **options), seq_len=8)


def _remat(graph):
    projection = next(op for op in graph.forward_ops if op.op is OpKind.Linear)
    return ad.RematPlan("selective", (), (projection.op_id,), 0, 0, 0, 0.)


def test_cuda_host_failure_paths_and_ce(tmp_path):
    """Exercise emitted C++ with synchronous CPU stand-ins for CUDA runtime calls."""
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++17 compiler unavailable")
    source = cute.emit_cuda_training_source(_cuda_tied_plan())
    ce = source[source.index("__device__ float logit"):source.index('extern "C" __global__ void selkie_train_adamw')]
    host = source[source.index('extern "C" __global__ void selkie_verify_zero_u64_kernel'):]
    stub = r"""
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#define __global__
#define __device__
struct dim3 { unsigned x; dim3(unsigned x): x(x) {} };
dim3 blockIdx(0), threadIdx(0), blockDim(1), gridDim(1);
constexpr int THREADS = 1, cudaSuccess = 0, cudaErrorUnknown = 1, cudaErrorInvalidValue = 2;
constexpr int cudaErrorNotSupported = 3, cudaMemcpyDeviceToHost = 0, cudaEventDisableTiming = 0;
using cudaError_t = int;
using cudaStream_t = int;
using cudaEvent_t = void*;
enum Failure { None, MissingSupport, Invalid, Callback, Comm, Memset, Dirty, Launch, Copy, Sync };
Failure fault;
uint32_t flag;
int syncs;
void wait_dependency() {}
void trigger_dependents() {}
void __syncthreads() {}
void atomicOr(uint32_t* p, unsigned value) { *p |= value; }
void atomicAdd(float* p, float value) { *p += value; }
template<bool Max=false> float reduce_block(float x) { return x; }
int cudaMalloc(void** p, size_t) { *p = &flag; return 0; }
int cudaFree(void*) { return 0; }
int cudaEventCreateWithFlags(void** e, int) { *e = &flag; return 0; }
int cudaEventDestroy(void*) { return 0; }
int cudaEventRecord(void*, int) { return 0; }
int cudaStreamWaitEvent(int, void*, int) { return 0; }
int cudaStreamSynchronize(int stream) {
    if (stream == 2) return fault == Comm;
    return ++syncs == 2 && fault == Sync;
}
int cudaMemsetAsync(void* p, int value, size_t n, int) {
    if (p != &flag && fault == Memset) return 1;
    memset(p, value, n);
    if (p != &flag && fault == Dirty) static_cast<uint8_t*>(p)[n-1] = 1;
    return 0;
}
int cudaMemcpyAsync(void* dst, void* src, size_t n, int, int) {
    if (syncs && fault == Copy) return 1;
    memcpy(dst, src, n);
    return 0;
}
int cudaLaunchKernel(const void* kernel, dim3, dim3, void** args, int, int) {
    if (fault == Launch) return 1;
    using Scan = void (*)(const uint64_t*, uint64_t, const uint8_t*, uint32_t, uint32_t*);
    reinterpret_cast<Scan>(const_cast<void*>(kernel))(
        *static_cast<const uint64_t**>(args[0]), *static_cast<uint64_t*>(args[1]),
        *static_cast<const uint8_t**>(args[2]), *static_cast<uint32_t*>(args[3]),
        *static_cast<uint32_t**>(args[4]));
    return 0;
}
"""
    checks = r"""
int main() {
    using namespace selkie;
    for (int test = None; test <= Sync; ++test) {
        fault = Failure(test);
        syncs = 0;
        alignas(8) uint8_t bytes[11];
        memset(bytes, 255, sizeof(bytes));
        Workspace memory{bytes, sizeof(bytes)};
        int visits = 0;
        size_t transfers_seen = 0;
        auto run = [&](int i, Submission s) {
            if (fault == Invalid) *s.invalid_target = 1;
            ++visits;
            return fault == Callback ? 1 : 0;
        };
        auto collect = [&](Transfer t, int) {
            if (t.kind != Kind::AnyInvalid) {
                ++transfers_seen;
                if (t.kind != Kind::AllGather) assert(visits == t.at + 1);
            }
            return 0;
        };
        CallbackSupport support{true, true, true, true, true, true, true};
        if (fault == MissingSupport) support.transactional_updates = false;
        int result = selkie_training_step(1, 2, memory, run, collect, support);
        assert((result != 0) == (fault != None));
        assert(memory.quarantined == (fault != None));
        if (fault == None) assert(transfers_seen == transfers.size());
        if (fault == MissingSupport) assert(visits == 0 && result == cudaErrorNotSupported);
        if (fault == Invalid) assert(visits == first_opt && result == cudaErrorInvalidValue);
        if (fault != Memset && fault != Dirty) for (auto b : bytes) assert(b == 0);
        if (memory.quarantined)
            assert(selkie_training_step(1, 2, memory, run, collect, support) == cudaErrorInvalidValue);
    }
    // One CPU lane gives exact block reductions for a single-row, two-class CE.
    float h = 2, w[] = {1, 0}, bias[] = {-2, 0}, dh = 55, dw[] = {0, 0}, db[] = {0, 0}, loss;
    flag = 0;
    auto ce = [&](int target, int beta) {
        selkie_train_ce_bwd(&h, w, bias, &target, &dh, dw, db, &loss, 1, 2,
                            -100, 3.f, 1.f, beta, &flag);
    };
    ce(1, 0);
    assert(fabsf(loss - logf(2.f)) < 1e-5f && fabsf(dh - .5f) < 1e-5f);
    ce(1, 1);
    assert(fabsf(dh - 1.f) < 1e-5f && fabsf(db[0]-1.f) < 1e-5f && fabsf(db[1]+1.f) < 1e-5f);
    h = NAN;
    ce(-100, 0);
    assert(!flag && !dh && !loss);
    ce(2, 0);
    assert(flag && !dh && !loss && fabsf(dw[0] - 2.f) < 1e-5f && fabsf(db[0]-1.f) < 1e-5f);
    flag = 0;
    ce(-1, 0);
    assert(flag && !dh && !loss);
}
"""
    binary = tmp_path / "check_cuda_host"
    subprocess.run([compiler, "-std=c++17", "-x", "c++", "-", "-o", str(binary)],
                   input=stub + ce + host + checks, text=True, check=True)
    subprocess.run([str(binary)], cwd=tmp_path, check=True)


def test_cuda_activation_fanout():
    graph = _graph("llama3_8b")
    plan = cute.emit_cuda_training_plan(graph)
    writes = [d.accum_dx for d in plan.descriptors
              if d.dx_writes and d.dx_writes[0][0] == "d.l31.attention_norm"]
    assert writes == [False, True, True]
    source = cute.emit_cuda_training_source(plan)
    assert "matmul<false, true>(dy, w, dx, M, K, N, sdy*sw, beta)" in source
    # Multi-input VJPs can have a different mode for each destination.
    from selkie.tests.graphs import mixing_block
    plan = cute.emit_cuda_training_plan(ad.build_training_graph(mixing_block(), seq_len=8))
    seen = set()
    assert any(len(set(add for _, add in d.dx_writes)) > 1 for d in plan.descriptors)
    for desc in plan.descriptors:
        for name, add in desc.dx_writes:
            assert add == (name in seen)
            seen.add(name)


@cache
def _cuda_tied_plan():
    spec = _graph("training_moe").spec
    packs = tuple(replace(p, weights=tuple(
        replace(w, tied_to="l0.q_proj.weight") if w.name in {"l0.k_proj.weight", "l1.k_proj.weight"} else w
        for w in p.weights)) for p in spec.weight_packs)
    graph = ad.build_training_graph(replace(spec, weight_packs=packs), batch_size=8, seq_len=8)
    return cute.emit_cuda_training_plan(
        graph, sharding=ad.ShardingPlan(dp=2, fsdp=2, ep=2), pdl=False)


def test_cuda_tied_reductions_after_last_write():
    plan = _cuda_tied_plan()
    assert len(set(d.op_id for d in plan.descriptors)) == len(plan.descriptors)
    tied = [d for d in plan.descriptors if ".dw.l0.q_proj.weight" in d.op_id]
    assert [d.accum_dw for d in tied] == [False, True, True, True]
    events = [e for e in plan.fsdp_events if e.weight == "l0.q_proj.weight"]
    assert [(e.axis, e.kind) for e in events] == [
        ("fsdp", "AllGather"), ("fsdp", "ReduceScatter"),
        ("ep", "AllReduce"), ("dp", "AllReduce")]
    assert all(e.op_id == tied[-1].op_id for e in events[1:])
    assert all(e.axis != "ep" for e in plan.fsdp_events if e.placement == "expert")


def test_cuda_dp_and_mesh_validation():
    graph = ad.build_training_graph(_graph("llama3_8b").spec, batch_size=2, seq_len=8)
    plan = cute.emit_cuda_training_plan(graph, sharding=ad.ShardingPlan(dp=2))
    assert sorted(e.weight for e in plan.fsdp_events) == sorted(w.name for w in graph.canonical_weights)
    assert all((e.axis, e.kind) == ("dp", "AllReduce") for e in plan.fsdp_events)
    for mesh in (ad.ShardingPlan(dp=3), ad.ShardingPlan(ep=2), ad.ShardingPlan(tp=2),
                 ad.ShardingPlan(pp=2), ad.ShardingPlan(cp=2), ad.ShardingPlan(fsdp=2, zero_stage=1)):
        with pytest.raises(ValueError):
            cute.emit_cuda_training_plan(graph, sharding=mesh)


def test_cuda_expert_owner_buckets():
    spec = _graph("training_moe").spec
    graph = ad.build_training_graph(spec, batch_size=8, seq_len=8)
    mesh = ad.ShardingPlan(dp=2, fsdp=2, ep=2, zero_stage=3)
    plan = cute.emit_cuda_training_plan(graph, sharding=mesh)
    banks = {w for group in graph.optimizer_groups if group.bucket == "split256_banks"
             for w in group.weights}
    assert banks and {e.weight for e in plan.fsdp_events if e.placement == "expert"} == banks
    for w in banks:
        events = [e for e in plan.fsdp_events if e.weight == w]
        assert [(e.axis, e.kind) for e in events] == [
            ("fsdp", "AllGather"), ("fsdp", "ReduceScatter"), ("dp", "AllReduce")]
        visits = dict(graph.grad_accum_map)[w]
        assert events[0].op_id == visits[-1].removeprefix("bwd.")
        assert events[1].op_id == events[2].op_id == f"{visits[-1]}.dw.{w}"
    # EP alone divides both banks. Three FSDP ranks cannot split eight experts.
    graph = ad.build_training_graph(spec, batch_size=6, seq_len=8)
    with pytest.raises(ValueError, match="whole experts"):
        cute.emit_cuda_training_plan(graph, sharding=ad.ShardingPlan(fsdp=3, ep=2))


def test_cuda_wide_strided_indices():
    source = cute.emit_cuda_training_source(_cuda_tied_plan())
    assert "for (size_t k = 0; k < size_t(K); k += TK)" in source
    assert "size_t col = k +" in source and "size_t row = r < TM" in source
    assert source.count("for (size_t d = threadIdx.x; d < size_t(D); d += blockDim.x)") == 3
    assert source.count("for (size_t v = threadIdx.x; v < size_t(V); v += blockDim.x)") == 2
    assert "for (size_t j = t; j < size_t(c); j += stride)" in source


@pytest.mark.parametrize("steps", range(1, 7))
def test_cuda_pe6_iteration_count(steps):
    graph = replace(_graph("llama3_8b"), opt=ad.OptimizerSpec(pe6_steps=steps))
    source = cute.emit_cuda_training_source(cute.emit_cuda_training_plan(graph))
    assert f"for (int step = 0; step < {steps}; ++step)" in source


@pytest.mark.parametrize("model", MODELS[:2])
def test_pe6_sharding(model):
    graph = _graph(model)
    rules = tpu.build_jax_sharding_rules(graph, ad.ShardingPlan(fsdp=2, ep=2))
    tp = ad.ShardingPlan(tp=2, ep=2, pe6_sharding_mode="gram_allreduce")
    gram = tpu.build_jax_sharding_rules(graph, tp)
    shapes = {w.name: w.shape for w in graph.canonical_weights}
    assert rules.keys() == gram.keys() == shapes.keys()
    assert all(len(rules[name]) == len(shape) for name, shape in shapes.items())
    for group in graph.optimizer_groups:
        for name in group.weights:
            if group.bucket == "split256_banks":
                assert rules[name] == gram[name] == ("ep", None, None)
            elif group.bucket == "muon_2d":
                assert rules[name] == (None, None)
                m, n = shapes[name]
                assert gram[name] == (("tp", None) if m >= n else (None, "tp"))


@pytest.mark.parametrize("model", MODELS[:3])
@pytest.mark.parametrize("arch", ("v5e", "v6e"))
def test_jax_module(model, arch):
    graph = _graph(model)
    source = tpu.emit_jax_training_module(graph, _remat(graph), ad.ShardingPlan(), arch=arch)
    tree = ast.parse(source)
    assert "train_step" in {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    for symbol in ("custom_vjp", "remat", "NamedSharding", "PartitionSpec", "HybridOptimizer"):
        assert symbol in source


@pytest.mark.parametrize("arch,pdl", (("sm75", False), ("sm80", True), ("sm89", True)))
def test_cuda_rejects_unsupported_features(arch, pdl):
    with pytest.raises(ValueError):
        cute.emit_cuda_training_plan(_graph("llama3_8b"), arch=arch, codec="bf16", pdl=pdl)


@cache
def _cuda_training_graph(model):
    return ad.build_training_graph(_graph(model).spec, batch_size=4, seq_len=8)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("arch", ("sm80", "sm89", "sm90", "sm100"))
@pytest.mark.parametrize("codec", ("bf16", "fp8"))
def test_cuda_training_plan_and_source(model, arch, codec):
    graph = _cuda_training_graph(model)
    remat = _remat(graph)
    sharding = ad.ShardingPlan(fsdp=2, ep=1 if model == "llama3_8b" else 2)
    pdl = arch in ("sm90", "sm100")
    if arch == "sm80" and codec == "fp8":
        with pytest.raises(ValueError):
            cute.emit_cuda_training_plan(graph, arch=arch, codec=codec, pdl=False)
        return
    plan = cute.emit_cuda_training_plan(graph, remat, sharding, arch=arch, codec=codec, pdl=pdl)
    assert (plan.model_name, plan.arch, plan.codec) == (graph.spec.name, arch, codec)
    assert plan.sharding == sharding and plan.remat_ops == remat.recompute_op_ids
    assert plan.estimated_smem_peak_bytes == max(d.smem_bytes for d in plan.descriptors)
    assert 0 < plan.estimated_smem_peak_bytes <= load_nvidia_table(arch)["shared_bytes"]
    assert any(d.uses_fp8 for d in plan.descriptors) == (codec == "fp8")
    assert all(d.arch == arch and d.threads % 32 == 0 for d in plan.descriptors)
    assert any(d.uses_pdl for d in plan.descriptors) == bool(plan.pdl_edges) == pdl
    assert {d.op_id for d in plan.descriptors if d.phase == "fwd"} == {
        op.op_id for op in graph.forward_ops}
    writes = {d.op_id: d.accum_dw for d in plan.descriptors if d.phase == "dw"}
    assert writes == {f"{op.op_id}.dw.{target.canonical_weight}": target.accumulate
                      for op in graph.backward_ops for target in op.grad_weights}
    if model == "training_moe":
        assert any(writes.values())
    matrices = {name for group in graph.optimizer_groups if group.bucket == "muon_2d"
                for name in group.weights}
    for kind in ("AllGather", "ReduceScatter"):
        # Gather each entire matrix once, even when multiple visits use it.
        assert sorted(event.weight for event in plan.fsdp_events
                      if event.kind == kind and event.placement == "whole_matrix") == sorted(matrices)

    source = cute.emit_cuda_training_source(plan)
    for entry in ("fwd", "dx", "dw", "rmsnorm_bwd", "swiglu_bwd", "ce_bwd",
                  "adamw_step", "muon_pe6_step"):
        assert f"selkie_train_{entry}(" in source
    for token in ("Swizzle<3,4,3>", "cudaEventRecord(", "cudaStreamWaitEvent(",
                  "compute_stream", "comm_stream"):
        assert token in source
    assert re.search(r"~\w+\(\)[^{]*\{[^}]*cudaMemsetAsync\([^,]+,\s*0,", source)
    for intrinsic in ("cudaGridDependencySynchronize", "cudaTriggerProgrammaticLaunchCompletion"):
        assert (intrinsic + "();" in source) == pdl
    if pdl:
        assert "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900" in source


@pytest.fixture(scope="module")
def jax():
    module = pytest.importorskip("jax")
    with module.default_device(module.devices("cpu")[0]):
        yield module


def _samples(*shapes):
    rng = np.random.default_rng(38)
    return tuple(rng.normal(0., .4, shape).astype(np.float32) for shape in shapes)


def _check_relative(actual, expected):
    a, b = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
    assert a.shape == b.shape
    error = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12)
    assert error < 1e-5


def _check_vjp(jax, kernel, reference, *args):
    """Probe every differentiable input with the same nonuniform output cotangent."""
    outputs = jax.eval_shape(reference, *args)
    cotangents = _samples(*(x.shape for x in jax.tree.leaves(outputs)))

    def run(fn):
        def objective(*xs):
            y = fn(*xs)
            pairs = zip(jax.tree.leaves(y), cotangents, strict=True)
            return sum(jax.numpy.vdot(value, dy) for value, dy in pairs), y

        grad = jax.grad(objective, argnums=tuple(range(len(args))), has_aux=True)
        return jax.jit(grad)(*args)

    actual, expected = run(kernel), run(reference)
    jax.tree.map(_check_relative, actual, expected)
    return actual[0]

def test_rms_projection_gradient(jax):
    jnp = jax.numpy

    def reference(x, norm, proj):
        panel = norm * x / jnp.sqrt(jnp.mean(x**2, axis=-1, keepdims=True) + 1e-6)
        return panel @ proj.T

    args = _samples((5, 8), (8,), (6, 8))
    _check_vjp(jax, partial(tpu.rms_projection_vjp, interpret=True), reference, *args)


def test_moe_top_k_gradient(jax):
    jnp = jax.numpy
    e, k = 4, 2

    def reference(x, gu, down, router):
        logits = x @ router.T
        selected = jnp.argsort(-logits, axis=-1)[:, :k]
        mask = jax.nn.one_hot(selected, e).sum(axis=1)
        gates = jax.nn.softmax(jnp.where(mask > 0, logits, -jnp.inf))
        g, u = jnp.split(jnp.einsum("nd,efd->nef", x, gu), 2, axis=-1)
        return jnp.einsum("ne,nef,edf->nd", gates, jax.nn.silu(g) * u, down)

    args = _samples((7, 8), (e, 10, 8), (e, 8, 5), (e, 8))
    _check_vjp(jax, partial(tpu.ragged_moe_ffn_vjp, top_k=k, interpret=True), reference, *args)


@pytest.mark.parametrize("resets", [False, True])
def test_delta_shared_heads_and_chunk_tail(jax, resets):
    jnp = jax.numpy

    def reference(state, q, k, v, log_decay, beta):
        q, k = (jnp.repeat(a, 2, axis=2) for a in (q, k))

        def step(s, inputs):
            query, key, value, decay, strength = inputs
            prior = s * jnp.exp(decay)[..., None, None]
            delta = strength[..., None] * (value - jnp.einsum("bhk,bhkv->bhv", key, prior))
            s = prior + key[..., :, None] * delta[..., None, :]
            return s, jnp.einsum("bhk,bhkv->bhv", query, s)

        xs = tuple(a.swapaxes(0, 1) for a in (q, k, v, log_decay, beta))
        final, out = jax.lax.scan(step, state, xs)
        return out.swapaxes(0, 1), final

    *args, decay, beta = _samples((2, 4, 5, 3), (2, 7, 2, 5), (2, 7, 2, 5),
                                  (2, 7, 4, 3), (2, 7, 4), (2, 7, 4))
    if resets:
        decay[0, [1, 3, 4], :] = -np.inf
        decay[1, [0, 6], ::2] = -np.inf
    kernel = partial(tpu.gated_deltanet_vjp, chunk_c=3, interpret=True)
    _check_vjp(jax, kernel, reference, *args, -np.abs(decay), jax.nn.sigmoid(beta))


def test_delta_chunk_adjoint_and_reset_isolation(jax):
    state, q, k, v, decay, beta = _samples((1, 2, 5, 3), (1, 7, 2, 5), (1, 7, 2, 5),
                                           (1, 7, 2, 3), (1, 7, 2), (1, 7, 2))
    decay[:, 2] = -np.inf

    def suffix_loss(*xs):
        y, final = tpu.gated_deltanet_vjp(*xs, chunk_c=4)
        return y[:, 2:].sum() + final.sum()

    grad = jax.grad(suffix_loss, argnums=tuple(range(6)))
    with jax.enable_x64():
        args = tuple(x.astype(np.float64) for x in (state, q, k, v, -np.abs(decay), beta))
        ds, *dx = jax.jit(grad)(*args)
        np.testing.assert_allclose(ds, 0., atol=1e-12)
        for x in dx:
            np.testing.assert_allclose(x[:, :2], 0., atol=1e-12)
        np.testing.assert_allclose(dx[3][:, 2], 0., atol=1e-12)

        # Both scan bodies should solve a chunk, with no inner token scan.
        program = jax.make_jaxpr(grad)(*args).jaxpr
        scans = [eq for eq in program.eqns if eq.primitive.name == "scan"]
        assert [eq.params["reverse"] for eq in scans] == [False, True]
        for eq in scans:
            body = {e.primitive.name for e in eq.params["jaxpr"].jaxpr.eqns}
            assert "triangular_solve" in body and "scan" not in body


def test_ce_softcap_ignored_labels_and_partial_tiles(jax):
    jnp = jax.numpy
    targets = jnp.array([0, 12, 7, -100, -100, -100, 5])
    cap = .7

    def reference(h, w):
        logits = cap * jnp.tanh(h @ w.T / cap)
        live = targets != -100
        gold = jax.nn.log_softmax(logits)[jnp.arange(len(targets)), jnp.maximum(targets, 0)]
        return -jnp.sum(jnp.where(live, gold, 0.)) / live.sum()

    kernel = partial(tpu.tiled_linear_ce_vjp, targets=targets, chunk_size=3, v_tile=5,
                     softcap=cap, interpret=True)
    dh, _ = _check_vjp(jax, kernel, reference, *_samples((7, 8), (13, 8)))
    np.testing.assert_allclose(dh[3:6], 0., atol=1e-7)


def test_ce_all_ignored(jax):
    h, w, bias = _samples((5, 4), (7, 4), (7,))
    targets = jax.numpy.full((5,), -100)

    def loss(h, w, bias):
        return tpu.tiled_linear_ce_vjp(h, w, targets, bias=bias, chunk_size=2, v_tile=3)

    value, grads = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2)))(h, w, bias)
    for x in (value, *grads):
        np.testing.assert_allclose(x, 0., atol=1e-7)


@pytest.mark.parametrize("shape", ((3, 5, 13), (3, 13, 5)))
def test_pe6_matches_numpy(jax, shape):
    blocks, = _samples(shape)
    blocks[0] = 0.
    _check_relative(jax.jit(tpu.pe6_orthogonalize_jax)(blocks), ad.pe6_orthogonalize_np(blocks))


def test_pe6_gram_reduction(jax):
    devices = np.array(jax.devices("cpu")[:2])
    mesh = jax.sharding.Mesh(devices, ("tp",))
    opt = ad.OptimizerSpec()
    plan = ad.ShardingPlan(tp=len(devices), pe6_sharding_mode="gram_allreduce")
    params = dict(zip(("tall", "wide", "square"), _samples((10, 5), (3, 8), (8, 8))))
    update = partial(tpu.hybrid_optimizer_step_jax, opt_cfg=opt, sharding=plan, mesh=mesh)
    actual = jax.jit(update)(params, params, None)
    expected = ad.hybrid_optimizer_step_np(params, params, opt=opt)
    jax.tree.map(partial(np.testing.assert_allclose, atol=1e-6, rtol=1e-5), actual, expected)


def test_jax_fjepa_detached_transform_and_history(jax):
    pred, gates, target = _samples((1, 8, 32), (1, 8, 16), (1, 8, 4))
    tokens = np.arange(2, 10, dtype=np.int32)[None]
    inputs = dict(phase=1, docs=np.zeros_like(tokens), next_tags=tokens,
                  history=np.zeros_like(tokens), zca_mean=np.ones(4, np.float32))

    def loss(target, transform):
        return tpu._prediction_loss(pred, gates, target, tokens, fjepa=dict(inputs, zca_mat=transform))

    mat = np.eye(4, dtype=np.float32)
    value, grads = jax.jit(jax.value_and_grad(loss, (0, 1)))(target, mat)
    for grad in grads:
        np.testing.assert_allclose(grad, 0., atol=1e-6)
    inputs["history"] = tokens
    assert loss(target, mat) > value
    inputs["docs"] = tokens
    np.testing.assert_allclose(loss(target, mat), 0., atol=1e-6)


@pytest.mark.parametrize("counts", [None, {}])
def test_jax_expert_optimizer_requires_measured_mass(jax, counts):
    params = {"bank.gate_up": np.ones((2, 4, 8), np.float32)}
    with pytest.raises(ValueError, match="missing routing counts"):
        tpu.hybrid_optimizer_step_jax(params, params, None, ad.OptimizerSpec(), counts)


def test_hybrid_optimizer_commit_and_rollback(jax):
    shapes = {"loop.bank.gate_up": (2, 8, 12), "loop.bank.down": (2, 12, 4),
              "l0.q_proj.weight": (4, 12), "io.tok_emb.weight": (8, 12), "loop.projection.weight": (2, 12)}
    params = dict(zip(shapes, _samples(*shapes.values())))
    grads = {name: np.roll(x, 1, axis=-1) for name, x in params.items()}
    opt = ad.OptimizerSpec(fourclock_breakin=1)
    update = jax.jit(partial(tpu.hybrid_optimizer_step_jax, opt_cfg=opt))
    close = partial(np.testing.assert_allclose, rtol=1e-5, atol=1e-6)
    state = None
    ref_params, ref_state = params, state
    # Swap the active expert at break-in, including the exact activity threshold.
    for counts in (np.array([.25, .249], np.float32), np.array([0., 1.], np.float32)):
        ref_params, ref_state, expected = ad.hybrid_optimizer_step_np(
            ref_params, grads, ref_state, opt=opt, counts=counts)
        params, state, metrics = update(params, grads, state, counts=counts, loss=1.)
        assert metrics["finite"]
        jax.tree.map(close, (params, state, metrics), (ref_params, ref_state, expected))

    bad = {**grads, "l0.q_proj.weight": np.full_like(grads["l0.q_proj.weight"], np.nan)}
    for g, c, loss in ((bad, counts, 1.), (grads, counts, np.inf), (grads, counts * np.nan, 1.)):
        rejected, rollback, metrics = update(params, g, state, counts=c, loss=loss)
        assert not metrics["finite"]
        jax.tree.map(close, (rejected, rollback), (params, state))


def test_rematerialized_training_step(jax):
    spec = llama3_8b(layers=1, d_model=16, vocab=32, head_dim=8, n_heads=2, kv_heads=1, ffn_dim=32)
    devices = np.array(jax.devices("cpu")[:2])
    graph = ad.build_training_graph(spec, batch_size=len(devices), seq_len=6,
                                    loss=ad.LossSpec(chunk_size=3, v_tile=8))
    mesh = jax.sharding.Mesh(devices, ("fsdp",))
    plan = ad.ShardingPlan(fsdp=len(devices), zero_stage=3 if len(devices) > 1 else 0)
    step = tpu.build_jax_training_step(graph, _remat(graph), plan, interpret=True, mesh=mesh)
    rng = np.random.default_rng(17)
    params = {w.name: (np.ones(w.shape) if len(w.shape) == 1 else
                       rng.normal(0., .05, w.shape)).astype(np.float32) for w in graph.canonical_weights}
    tokens = np.array([[3, 4, 5, 6, 4, 5]], np.int32) + np.arange(len(devices), dtype=np.int32)[:, None]
    labels = np.array([[4, 5, 6, 4, 5, 6]], np.int32) + np.arange(len(devices), dtype=np.int32)[:, None]
    assert "remat" in str(jax.make_jaxpr(step)(params, tokens, labels))
    reference = ad.eval_training_step_numpy(graph, params, tokens, labels)
    losses = []
    for i in range(5):
        loss, grads = step(params, tokens, labels)
        if i == 0:
            assert all(isinstance(g.sharding, jax.sharding.NamedSharding) for g in grads.values())
            close = partial(np.testing.assert_allclose, rtol=1e-4, atol=1e-5)
            jax.tree.map(close, (loss, grads), reference)
        losses.append(float(loss))
        params = jax.tree.map(lambda w, g: w - .02 * g, params, grads)
    assert np.all(np.diff(losses) < 0), losses


def test_standalone_training_module(jax):
    spec = llama3_8b(layers=1, d_model=8, vocab=16, head_dim=4, n_heads=2, kv_heads=1, ffn_dim=16)
    graph = ad.build_training_graph(spec, seq_len=4)
    source = tpu.emit_jax_training_module(graph, _remat(graph), ad.ShardingPlan(), arch="v5e")
    assert "selkie" not in source.lower()
    module = {}
    exec(compile(source, "<training module>", "exec"), module)
    keys = [w.name for w in graph.canonical_weights]
    params = dict(zip(keys, _samples(*(w.shape for w in graph.canonical_weights))))
    tokens = np.array([[2, 3, 4, 5]], np.int32)
    labels = np.array([[3, 4, 5, -100]], np.int32)
    loss, grads = ad.eval_training_step_numpy(graph, params, tokens, labels)
    expected = ad.hybrid_optimizer_step_np(params, grads, graph=graph, loss=loss)
    result = jax.jit(module["train_step"])(params, tokens, labels)
    jax.tree.map(partial(np.testing.assert_allclose, atol=1e-5, rtol=1e-4), result, (loss, *expected))


@pytest.mark.parametrize("model", MODELS[:3])
def test_emitted_graph_gradients(jax, model):
    options = {
        "training_moe": dict(d_model=64, vocab=128),
        "qwen3_30b_a3b": dict(layers=2, d_model=64, n_heads=2, kv_heads=1, head_dim=32,
                              experts=4, top_k=2, expert_dim=64, vocab=128, codec="bf16"),
        "qwen4_35b_a3b": dict(config=Qwen4Config.tiny()),
    }
    graph = ad.build_training_graph(build_model_spec(model, **options[model]), seq_len=8)
    source = tpu.emit_jax_training_module(graph, _remat(graph), ad.ShardingPlan())
    module = {}
    exec(compile(source, "<training module>", "exec"), module)
    step = jax.jit(module["build_jax_training_step"]())
    rng = np.random.default_rng(42)
    params = {w.name: (np.ones(w.shape) if len(w.shape) == 1 else
                       rng.normal(0., .06, w.shape)).astype(np.float32) for w in graph.canonical_weights}
    tokens = np.array([[2, 3, 4, 3, 1, 5, 6, 7]], np.int32)
    labels = tokens + 1
    loss, grads = step(params, tokens, labels)
    ref_loss, ref_grads = ad.eval_training_step_numpy(graph, params, tokens, labels)
    assert grads.keys() == ref_grads.keys() == params.keys()
    np.testing.assert_allclose(loss, ref_loss, rtol=1e-5)
    # Check the full gradient as a vector, then guard each FP32 tensor
    # against localized errors, including coordinates near zero.
    def vector(tree):
        return np.concatenate([np.asarray(tree[key]).ravel() for key in params])
    _check_relative(vector(grads), vector(ref_grads))
    for key, grad in grads.items():
        np.testing.assert_allclose(grad, ref_grads[key], rtol=1e-4, atol=1e-4, err_msg=key)


def test_ce_ignored_nonfinite_hidden_rows(jax):
    h, w, bias = _samples((4, 4), (7, 4), (7,))
    targets = jax.numpy.array([0, -100, 6, -100])
    h[1], h[3] = np.nan, np.inf

    def loss(h, w, bias):
        return tpu.tiled_linear_ce_vjp(h, w, targets, bias=bias, chunk_size=3, v_tile=2)

    def reference(h, w, bias):
        logits = h[::2] @ w.T + bias
        return -jax.nn.log_softmax(logits)[jax.numpy.arange(2), targets[::2]].mean()

    _check_vjp(jax, jax.remat(loss), reference, h, w, bias)


def _tiny_jax_graph():
    spec = llama3_8b(layers=1, d_model=8, vocab=16, head_dim=4, n_heads=2, kv_heads=1, ffn_dim=16)
    return ad.build_training_graph(spec, seq_len=4)


def _jax_test_params(graph):
    rng = np.random.default_rng(19)
    return {w.name: rng.normal(0., .05, w.shape).astype(np.float32) if len(w.shape) > 1
            else np.ones(w.shape, np.float32) for w in graph.canonical_weights}


def test_jax_rejects_incomplete_tape_and_unsupported_meshes():
    from dataclasses import replace

    graph = _tiny_jax_graph()
    with pytest.raises(ValueError, match="reverse"):
        tpu.emit_jax_training_module(replace(graph, backward_ops=()), None, ad.ShardingPlan())
    for plan in (ad.ShardingPlan(dp=2), ad.ShardingPlan(offload_ema_to_host=True),
                 ad.ShardingPlan(pp=2), ad.ShardingPlan(fsdp=2, zero_stage=1),
                 ad.ShardingPlan(fsdp=2, zero_stage=3, hoist_loop_fsdp=False)):
        with pytest.raises(ValueError):
            tpu.emit_jax_training_module(graph, None, plan)


def test_jax_replay_regions(jax):
    from dataclasses import replace
    from selkie.lower.checkpointing import solve_remat

    graph = _tiny_jax_graph()
    plan = solve_remat(graph, "v6e", policy="per_layer")
    ranges = dict(plan.segments)["ranges"]
    assert len(ranges) == 1 and len(plan.recompute_op_ids) > 1
    module = {}
    exec(tpu.emit_jax_training_module(graph, plan, ad.ShardingPlan()), module)
    step = module["build_jax_training_step"]()
    tokens = np.array([[2, 3, 4, 5]], np.int32)
    params = _jax_test_params(graph)
    traced = jax.make_jaxpr(step)(params, tokens, tokens)
    assert sum(eq.primitive.name.startswith("remat") for eq in traced.jaxpr.eqns) == 1
    actual = jax.jit(step)(params, tokens, tokens)
    expected = ad.eval_training_step_numpy(graph, params, tokens, tokens)
    jax.tree.map(partial(np.testing.assert_allclose, atol=1e-5, rtol=1e-4), actual, expected)
    with pytest.raises(ValueError, match="region"):
        invalid = replace(plan, segments=(("ranges", ((1, 1000),)),))
        tpu.emit_jax_training_module(graph, invalid, ad.ShardingPlan())
    with pytest.raises(ValueError, match="checkpoint plan"):
        tpu.emit_jax_training_module(graph, replace(plan, seq_len=77), ad.ShardingPlan())


def test_jax_invalid_tokens_reject_update_even_with_ignored_labels(jax):
    graph = _tiny_jax_graph()
    module = {}
    exec(tpu.emit_jax_training_module(graph, None, ad.ShardingPlan()), module)
    params = _jax_test_params(graph)
    step = jax.jit(module["train_step"])
    labels = np.array([[3, 4, 5, -100]], np.int32)
    for invalid in (-1, graph.spec.vocab):
        tokens = np.array([[2, 3, 4, invalid]], np.int32)
        loss, updated, state, metrics = step(params, tokens, labels)
        assert np.isnan(loss) and not metrics["finite"] and int(state["step"]) == 0
        jax.tree.map(partial(np.testing.assert_allclose, atol=1e-6, rtol=1e-5), updated, params)
    with pytest.raises(ValueError, match="integer token"):
        step(params, tokens.astype(np.float32), labels)


@pytest.mark.parametrize("model", ("shortlist_decoder", "qwen4_mtp", "training_moe"))
def test_jax_draft_features_and_optional_operands(jax, model):
    from selkie.lower.checkpointing import solve_remat

    options = {
        "shortlist_decoder": dict(tiny=True),
        "qwen4_mtp": dict(config=Qwen4Config.tiny()),
        "training_moe": dict(d_model=64, vocab=128),
    }
    experts = min(2, len(jax.devices("cpu"))) if model == "training_moe" else 1
    graph = ad.build_training_graph(build_model_spec(model, **options[model]), batch_size=experts, seq_len=6)
    placement = ad.ShardingPlan(ep=experts)
    plan = solve_remat(graph, "v6e", policy="selective", sharding=placement)
    module = {}
    exec(tpu.emit_jax_training_module(graph, plan, placement), module)
    step = jax.jit(module["build_jax_training_step"]())
    tokens = np.array([[2, 3, 4, 3, 5, 6]], np.int32) + np.arange(experts, dtype=np.int32)[:, None]
    labels = tokens + 1
    params = _jax_test_params(graph)
    features = None
    if model == "qwen4_mtp":
        with pytest.raises(ValueError, match="external features"):
            step(params, tokens, labels)
        features, = _samples((1, 6, graph.spec.d_model * 4))
    actual = step(params, tokens, labels, features=features)
    expected = ad.eval_training_step_numpy(graph, params, tokens, labels, features=features)
    jax.tree.map(partial(np.testing.assert_allclose, atol=1e-4, rtol=1e-4), actual, expected)


def test_jax_fourclock_eos_masked_and_swiglu_caps_and_lowrank_attrs(jax):
    from selkie.lower.checkpointing import solve_remat

    # 1. EOS token contributes zero FourClock routing mass and zero expert drift (with & without remat).
    graph = ad.build_training_graph(training_moe(d_model=64, vocab=128, layers=2), seq_len=1)
    for remat in (None, solve_remat(graph, "v6e", policy="per_layer")):
        module = {}
        exec(tpu.emit_jax_training_module(graph, remat, ad.ShardingPlan()), module)
        params = _jax_test_params(graph)
        tokens = np.array([[1]], np.int32)
        labels = np.array([[-100]], np.int32)
        step = jax.jit(module["build_jax_training_step"](return_counts=True))
        loss, grads, counts = step(params, tokens, labels)
        assert float(loss) == 0. and all(not np.any(g) for g in grads.values())
        assert counts and all(not np.any(c) for c in counts.values())
        loss2, updated, _, metrics = jax.jit(module["train_step"])(params, tokens, labels)
        assert float(loss2) == 0. and metrics["finite"]
        for name in counts:
            np.testing.assert_allclose(updated[name], params[name], atol=0., rtol=0.)

    # 2. ElementwiseAct SwiGLU honors gate_cap and up_cap (exact derivative 0.05999051 at g=u=2, cap=1).
    x = jax.numpy.full((1, 1, 2), 2., jax.numpy.float32)
    attrs = dict(op="swiglu", gate_cap=1., up_cap=1., width=1)
    val, dx = jax.value_and_grad(lambda z: tpu._run_op("ElementwiseAct", attrs, ("x",), ("y",), True, (z,), (), None).sum())(x)
    ref_val, (ref_dx,) = ad.vjp_numpy(lambda z: ad.kernel_numpy(OpKind.ElementwiseAct, (z,), attrs=attrs)[0].sum(),
                                      np.asarray(x, np.float64))
    np.testing.assert_allclose(val, ref_val, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(dx, ref_dx, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(dx[0, 0, 1], 0.05999051, rtol=1e-5, atol=1e-6)

    # 3. GatedLowRankMix honors act and residual_blend=False/True.
    a_in, b_in, w0, w1 = _samples((1, 3, 6), (1, 3, 6), (2, 6), (6, 2))
    for act in ("tanh", "sigmoid", "silu", "signed_sqrt"):
        for blend in (False, True):
            glr = dict(rank=2, act=act, residual_blend=blend, width=6)
            j_fn = lambda x0, x1, u0, u1: tpu._run_op(
                "GatedLowRankMix", glr, ("x", "y"), ("z",), True, (x0, x1), (u0, u1), None).sum()
            j_val, j_grads = jax.value_and_grad(j_fn, argnums=(0, 1, 2, 3))(a_in, b_in, w0, w1)
            r_val, r_grads = ad.vjp_numpy(
                lambda x0, x1, u0, u1: ad.kernel_numpy(OpKind.GatedLowRankMix, (x0, x1), (u0, u1), glr)[0].sum(),
                *(np.asarray(t, np.float64) for t in (a_in, b_in, w0, w1)))
            np.testing.assert_allclose(j_val, r_val, rtol=1e-5, atol=1e-5)
            for jg, rg in zip(j_grads, r_grads):
                np.testing.assert_allclose(jg, rg, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError, match="GatedLowRankMix"):
        tpu._run_op("GatedLowRankMix", dict(rank=2, act="add", residual_blend=False, width=6),
                    ("x", "y"), ("z",), True, (a_in, b_in), (w0, w1), None)
