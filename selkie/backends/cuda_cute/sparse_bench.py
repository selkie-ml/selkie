"""Sparse decode ABBA certification and descriptor-only algebraic binding checks."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import statistics

import numpy as np

import selkie.models as models
from selkie.models.synthetic import shortlist_decoder
from selkie.dsl import AlgebraicExposurePolicy, AlgebraicRuleId as Rule, ObservableContract, weight_spec_nbytes
from selkie.ir import AccessMode
from selkie.lower import execution_plan as ep
from selkie.lower.algebraic_exposure import expose_algebraic_dead_work
from selkie.lower.causal_slice import specialize_causal_slice
from selkie.lower.plan import lower

from . import emit
from .cert_parity import device_arrays
from .graph_runner import compile_cuda_library


def _binding(spec, rule, n, *, prefix=0, values=()):
    """Build a metadata probe with full weight ownership and one scratch slot.

    Only algebraic_plan_bindings inspects these read descriptors. They are never
    submitted for execution or used to authorize deleting a model allocation.
    """
    contract = ObservableContract("prefill_for_decode", n, prefix=prefix, values=values,
                                  finite_scope="declared")
    sliced = specialize_causal_slice(spec, contract)
    policy = AlgebraicExposurePolicy(stage=2, chain_only=rule is Rule.FINAL_STATE, indexed_loads=True)
    cert = expose_algebraic_dead_work(spec, sliced, policy)
    witness, = (w for w in cert.rewrites if w.rule_id is rule)
    physical = lower(spec)
    storage = ep.StorageClass
    slots, epochs = [], []

    def slot(name, kind, size):
        slots.append(ep.BufferSlot(len(slots), name, kind, size, wipe_on_exit=kind is not storage.WEIGHT_RO))

    slot("rcb", storage.CTRL_IO, ep.RCB_SIZE)
    slot("out", storage.CTRL_IO, 256)
    for name, _, size in physical.wipe_manifest:
        slot(name, storage.EPISODE_RW, size)
    weights = {w.name: w for pack in spec.weight_packs for w in pack.weights}
    for w in weights.values():
        if not w.tied_to:
            slot(w.name, storage.WEIGHT_RO, weight_spec_nbytes(w))
    ids = {s.name: s.slot_id for s in slots}
    kernel = ep.KernelArtifactRef("read_weights", "read_weights", "read_weights")
    for op in spec.ops:
        if op.weights:
            reads = tuple(ep.BufferBinding(i, ids[weights[key].tied_to or key], 0, AccessMode.READ)
                          for i, key in enumerate(op.weights))
            launch = ep.LaunchNode(f"read{len(epochs)}", kernel.kernel_id, (1, 1, 1), (1, 1, 1), 0, reads)
            epochs.append(ep.EpochStep(len(epochs), False, ep.BarrierKind.NONE, (), (launch,)))

    def tape(capacity):
        scratch = [ep.BufferSlot(len(slots), witness.slot, storage.SCRATCH_TEMP, capacity,
                                 wipe_on_exit=True)] if capacity else []
        return ep.build_execution_plan(1, slots + scratch, epochs, (kernel,), rcb_slot=0,
                                       out_slot=1, physical=physical)

    dense = tape(dict(sliced.allocations)[witness.slot])
    # The index query retains its full original addressing and wipe extent.
    emitted = dense if rule is Rule.INDEX_BUDGET else tape(witness.capacity)
    binding, = ep.algebraic_plan_bindings(dense, sliced, cert, emitted)
    return binding


@lru_cache(maxsize=1)
def _index_binding():
    cfg = models.Qwen4Config()
    return _binding(models.qwen4_mtp(cfg), Rule.INDEX_BUDGET, 4, prefix=cfg.budget-2,
                    values=(("l0.attention", 15),))


def binding_report():
    state = _binding(models.qwen4_35b_a3b(models.Qwen4Config.tiny(layers=1, max_len=128)),
                     Rule.FINAL_STATE, 64)
    head = _binding(shortlist_decoder(max_len=32), Rule.SHORTLIST_DOT, 4)
    index = _index_binding()
    return {
        state.rule_id: dict(state.to_dict(), use="chain-only descriptor check", executed=False),
        head.rule_id: dict(head.to_dict(), use="shortlist bucket descriptor check", executed=False),
        index.rule_id: dict(index.to_dict(), use="sparse kernel budget and dispatch window",
                            retained_query_allocation=True),
    }


def cases():
    budget = _index_binding().budget
    for batch in (1, 4):
        grid, threads, _ = emit.sparse_launch_geometry(batch)
        for length, ties in ((budget//2+3, False), (budget, False), (budget+1, False),
                             (budget+128, False), (budget+131, True)):
            window = ep.resolve_index_budget_window(budget, length-1, 1)
            yield dict(batch=batch, length=length, budget=budget, ties=ties, grid=grid,
                       baseline_threads=32, threads=threads[0], warps=threads[0]//32,
                       full_visibility=window.zero_dispatch, ranking_rows=window.active_rows,
                       order="ABBA", max_abs_err_limit=1e-4)


def _ids(scores, length, budget):
    """Stable score selection followed by chronological expansion of each row."""
    count = length//4
    if length <= budget:
        chosen = np.tile(np.arange(count), (len(scores), 1))
    else:
        finite = np.where(np.isfinite(scores), scores, -np.inf)
        chosen = np.sort(np.argsort(-finite, kind="stable")[:, :budget//4], axis=1)
    full = (4*chosen[..., None] + np.arange(4)).reshape(len(scores), -1)
    tail = np.tile(np.arange(4*count, length), (len(scores), 1))
    return chosen, np.concatenate((full, tail), axis=1)


def _reference(q, k, v, gate, positions):
    """Independent dense FP64 softmax over the selected causal tokens."""
    out = np.empty_like(q, dtype=np.float64)
    for batch, ids in enumerate(positions):
        for head in range(q.shape[1]):
            group = head // (q.shape[1] // k.shape[2])
            scores = np.einsum('d,td->t', q[batch, head], k[batch, ids, group],
                               dtype=np.float64) / np.sqrt(q.shape[-1])
            weights = np.exp(scores - scores.max())
            out[batch, head] = np.einsum('t,td->d', weights/weights.sum(), v[batch, ids, group])
    return out / (1 + np.exp(-gate.astype(np.float64)))


_HOST = r"""
#ifndef __CUDACC_RTC__
extern "C" int run_sparse_abba(cudaStream_t stream, void** a, void** b, int batch,
                               int threads, int repeats, float* ms) {
    const void* kernels[2] = {(const void*)selkie_sparse_indexer_attention_baseline_d256,
                              (const void*)selkie_sparse_indexer_attention_d256};
    cudaEvent_t begin = nullptr, end = nullptr;
    auto issue = [&](int arm) {
        return cudaLaunchKernel(kernels[arm], dim3(batch), dim3(arm ? threads : 32),
                                arm ? b : a, 0, stream);
    };
    cudaError_t err = cudaEventCreate(&begin);
    if (!err) err = cudaEventCreate(&end);
    if (!err) err = issue(0);
    if (!err) err = issue(1);
    for (int i = 0; !err && i < 4*repeats; ++i) {
        err = cudaEventRecord(begin, stream);
        if (!err) err = issue(i%4 == 1 || i%4 == 2);
        if (!err) err = cudaEventRecord(end, stream);
        if (!err) err = cudaEventSynchronize(end);
        if (!err) err = cudaEventElapsedTime(ms+i, begin, end);
    }
    if (end) cudaEventDestroy(end);
    if (begin) cudaEventDestroy(begin);
    return err;
}
#endif
"""


@lru_cache(maxsize=1)
def _library():
    lib = compile_cuda_library(emit.emit_qwen4_kernels("sm89") + _HOST, "sm89")
    lib.run_sparse_abba.restype = ct.c_int
    lib.run_sparse_abba.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p),
                                    ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_float)]
    return lib


def benchmark(row, quick):
    """Upload once, benchmark both arms, then verify the erased allocation."""
    row["safety_checked"] = False
    batch, length, budget = row["batch"], row["length"], row["budget"]
    h, kv, d, ih, dim = 16, 2, 256, 4, 128
    rng = np.random.default_rng(28 + 4*length + batch)
    # Signed integers give exactly representable index dot products, including ties.
    iq = rng.integers(-2, 3, (batch, ih, dim)).astype(np.float32)
    blocks = rng.integers(-2, 3, (batch, length//4, dim)).astype(np.float32)
    if row["ties"]:
        blocks.fill(0)
    scores = np.maximum(0., np.einsum('bhd,btd->bth', iq, blocks)).sum(-1)
    expected, positions = _ids(scores, length, budget)
    q, k, v, gate = (rng.standard_normal(shape, dtype=np.float32) for shape in
                     ((batch,h,d), (batch,length,kv,d), (batch,length,kv,d), (batch,h,d)))
    inputs = [iq, blocks, q, k, v, gate]
    outputs = [[np.full(scores.shape, -1., np.float32), np.full(expected.shape, -1, np.int32),
                np.full(positions.shape, -1, np.int32), np.full_like(q, np.nan)] for _ in range(2)]
    repeats = 1 if quick else 5
    times = (ct.c_float * (4*repeats))()
    lib = _library()
    arrays = inputs + outputs[0] + outputs[1]
    with device_arrays("sm89", arrays) as pointers:
        dims = list(map(ct.c_int, (ih, dim, h, kv, length, budget)))
        params = []
        for offset in (6, 10):
            args = pointers[:6] + pointers[offset:offset+4] + dims
            params.append((ct.c_void_p * len(args))(*(ct.addressof(x) for x in args)))
        code = lib.run_sparse_abba(None, *params, batch, row["threads"], repeats, times)
        if code:
            raise RuntimeError(f"sparse ABBA CUDA error {code}")
    # Successful device_arrays exit verifies the entire allocation and status
    # word, then checks cudaFree. No device pointers remain in the receipt.
    row.update(safety_checked=True, allocation_count=0, leaked_bytes=0,
               residency_detached=True, verify_zero_u64=0,
               wiped_bytes=sum((x.nbytes+255)//256*256 for x in arrays)+4)
    trials = np.asarray(times).reshape(-1, 4)
    a = statistics.median(trials[:, (0,3)].ravel().tolist())
    b = statistics.median(trials[:, (1,2)].ravel().tolist())
    row.update(trials_ms=trials.tolist(), baseline_ms=a, multi_warp_ms=b, speedup=a/b,
               torch_ops_in_timed_step=0)
    ref = _reference(q, k, v, gate, positions)
    ids_ok, scratch_ok, nf, errors = True, True, 0, []
    for i, (scratch, ids, pos, y) in enumerate(outputs):
        ids_ok &= np.array_equal(ids, expected) and np.array_equal(pos, positions)
        nf += int((~np.isfinite(y)).sum() + (~np.isfinite(scratch)).sum())
        if i and row["full_visibility"]:
            scratch_ok = bool(np.all(scratch == -1.))
        errors.append(float(np.max(np.abs(y-ref))))
    delta = float(np.max(np.abs(outputs[0][-1] - outputs[1][-1])))
    row.update(selected_ids_match=ids_ok, score_scratch_ok=scratch_ok, nonfinite_count=nf,
               nonfinite_checked=True, fp64_reference_errors=errors, max_abs_err=delta)
    if nf or not ids_ok or not scratch_ok or max(*errors, delta) > row["max_abs_err_limit"]:
        raise ValueError("sparse selection, scratch or numerical parity failed")
