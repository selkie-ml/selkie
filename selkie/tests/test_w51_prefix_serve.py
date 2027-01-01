"""Memory-backed driver contracts for the native prefix serving path."""
from contextlib import ExitStack, closing
import ctypes as ct
from dataclasses import replace
import math
import subprocess
import sys
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.cuda_cute import (
    cascade_attn, emit, pure_prefix, pure_serve_engine as native, serve_adapter,
)
from selkie.backends.cuda_cute.pure_prefix import PrefixArena, PrefixEpisode, PrefixSessionSpec
from selkie.lower import gqa_flash_decode as gqa, prefix_tree as pt


class Driver:
    compute_major, compute_minor, sm_count, device = 10, 3, 18, 0
    kernel_profile, pair_packed, bf16 = "p48_mig", True, False
    blas, stream = None, 1

    def __init__(self):
        self.stack, self.lock = ExitStack(), RLock()
        self.functions, self.buffers = {}, {}
        self.events, self.ops = [], []
        self.capturing = False
        self.lib = SimpleNamespace(cuMemcpyDtoDAsync_v2=self.copy)
        self.fail_wipe = self.fail_sync = False

    def bind(self):
        assert not self.capturing

    def alloc(self, size, owner):
        assert not self.capturing
        data = ct.create_string_buffer(size+255)
        ptr = (ct.addressof(data)+255) & ~255
        self.buffers[ptr] = data
        owner.callback(self.buffers.pop, ptr)
        return ptr

    pinned = alloc

    def _module(self, source, names):
        assert not self.capturing
        assert all(name in source for name in names)
        self.events.append(("compile", tuple(names)))
        return {name: object() for name in names}

    def kernel_attributes(self, name, threads, smem):
        assert not self.capturing and name in self.functions
        return dict(local_size_bytes=0, shared_bytes=128, num_regs=32, active_blocks_per_sm=4)

    def sync(self):
        assert not self.capturing
        self.events.append(("sync",))
        if self.fail_sync:
            raise RuntimeError("sync failed")

    def wipe(self, ptr, size):
        assert not self.capturing
        self.events.append(("wipe", ptr, size))
        if self.fail_wipe:
            raise RuntimeError("wipe failed")
        ct.memset(ptr, 0, size)

    def read(self, dst, src, size):
        assert not self.capturing
        self.events.append(("read", src, size))
        ct.memmove(dst, src, size)
        self.sync()

    def write(self, dst, src, size):
        assert not self.capturing
        self.events.append(("write", dst, ct.string_at(src, size)))
        ct.memmove(dst, src, size)

    def copy(self, dst, src, size, stream):
        assert not self.capturing and stream == self.stream
        self.events.append(("copy", dst.value, src.value, size.value))
        ct.memmove(dst.value, src.value, size.value)
        return 0

    def upload(self, *args):
        raise AssertionError("unexpected upload")

    def launch(self, name, blocks, threads, pointers, dims=()):
        self.launch_grid(name, (blocks,), (threads,), pointers, dims)

    def launch_grid(self, name, grid, block, pointers, dims=(), dynamic_smem=0):
        assert name in native._BASE_KERNELS or name in native.pure_decode.kernel_names(
            self.kernel_profile) or name in self.functions
        self.ops.append((name, pointers, dims, grid, block, dynamic_smem))
        if self.capturing:
            return
        if name == "embed_lookup":
            self.ids = pointers[1]
        if name == "prefix_qknorm_rope_append":
            h, kv, offset, _ = dims
            width = kv*128*2
            for i in range(grid[0]//(h+kv)):
                token = ct.c_int32.from_address(self.ids+4*i).value
                for plane in pointers[3:5]:
                    ct.memset(plane+(offset+i)*width, token, width)
        if name == "prefix_commit_gather":
            sk, sv, idx, tmp = pointers
            width, count = dims
            for j in range(count//width):
                row = ct.c_int32.from_address(idx+4*j).value
                for v, ptr in enumerate((sk, sv)):
                    ct.memmove(tmp+2*(v*count+j*width), ptr+2*row*width, 2*width)
        if name == "prefix_commit_scatter":
            sk, sv, tmp = pointers
            for v, ptr in enumerate((sk, sv)):
                ct.memmove(ptr, tmp+2*v*dims[0], 2*dims[0])
        if name == "prefix_wipe_range":
            for ptr in pointers:
                ct.memset(ptr, 0, 2*dims[0])
        if name == "gemv" and pointers[3]:
            ct.c_float.from_address(pointers[3]).value = 3.5

    def capture(self, record, owner):
        self.events.append(("capture",))
        start = len(self.ops)
        self.capturing = True
        try:
            record()
        finally:
            self.capturing = False
        owner.callback(self.events.append, ("destroy",))
        return tuple(self.ops[start:])

    def replay(self, graph):
        assert not self.capturing
        self.events.append(("replay", graph))


def model():
    d = Driver()
    c = serve_adapter._layout(dict(
        model_type="qwen3", num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1,
        hidden_size=512, intermediate_size=768, head_dim=128, rms_norm_eps=1e-6, vocab_size=37,
        quantization_config=dict(quant_method="awq", version="gemm", group_size=128,
                                 bits=4, zero_point=True)))
    weights = dict.fromkeys(c.shapes, 256) | {"freq": 512}
    for name in c.shapes:
        if name.endswith("qweight"):
            weights[name.removesuffix("qweight")+"w_mma"] = 768
    return d, c, weights, 37


def plan(m=4, p=4, dtype="fp16"):
    return pt.plan_tree([-1]+[0]*(m-1), [0]*m, [0]+[1]*(m-1), p, None, 4,
                        profile=pt.B300_MIG1G, H=4, KV=1, D=128, batch_size=2, suffix_len=12,
                        policy=pt.CascadePolicy(dtype+"_tc", "verify" if m > 1 else "decode"))


def session(arena, handle, m=4, p=4, projection=None, **kwargs):
    spec = PrefixSessionSpec(plan(m, p), (handle,), 12, projection or 2*m)
    return PrefixEpisode(arena.driver, arena.cfg, arena.weights, arena.vocab, arena, spec, **kwargs)


def test_fresh_imports():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from selkie.backends.cuda_cute import pure_prefix, pure_prefix_kernels, serve_adapter, emit
assert 'torch' not in sys.modules and 'mlx' not in sys.modules
"""], check=True)


def test_cache_parent_and_generation():
    args = model()
    d = args[0]
    with closing(PrefixArena(*args, max_prefix_len=5)) as a:
        parent = a.build([1, 2], namespace="a")
        before = a.prefix_digest(parent)
        assert a.build(np.array([1, 2]), namespace="a") == parent
        child = a.build([3, 4], namespace="a", parent=parent)
        assert a.prefix_digest(parent) == before
        assert a.build([1, 2, 3, 4], namespace="a") == child
        assert len([e for e in d.events if e[0] == "copy"]) == 2*a.cfg.layers
        for layer in range(a.cfg.layers):
            for ptr in a.prefix_ptrs(child, layer):
                assert ct.string_at(ptr, 4*a.row_bytes) == b"".join(bytes([i])*a.row_bytes for i in range(1, 5))
        assert a.build([1, 3], namespace="a") != parent
        assert a.build([1, 2], namespace="b") != parent
        for bad in (replace(parent, dtype="bf16"), replace(parent, namespace="x"),
                    replace(parent, length=3), replace(parent, model_epoch=1)):
            with pytest.raises(ValueError):
                a.prefix_ptrs(bad, 0)
        with pytest.raises(ValueError):
            a.build([1], namespace="b", parent=parent)
        for bad in ([], [True], [-1], [37], [2.5], [0]*6):
            with pytest.raises(ValueError):
                a.build(bad, namespace="a")
        with pytest.raises(ValueError):
            a.build([2], namespace="")
        a.evict(parent)
        again = a.build([1, 2], namespace="a")
        assert again.generation > parent.generation
        with pytest.raises(ValueError):
            a.acquire(parent)
        a.model_epoch += 1
        epoch = a.build([1, 2], namespace="a")
        a.adapter_id = "other"
        assert a.build([1, 2], namespace="a") != epoch != again
        with pytest.raises(ValueError):
            a.prefix_ptrs(epoch, 0)
        with pytest.raises(ValueError):
            PrefixArena(*args, dtype="bf16")
    assert not d.buffers


def test_failed_build_never_publishes(monkeypatch):
    d, c, w, v = model()
    a = PrefixArena(d, c, w, v)
    with monkeypatch.context() as patch:
        patch.setattr(d, "launch", Mock(side_effect=RuntimeError("launch failed")))
        d.fail_wipe = True
        with pytest.raises(RuntimeError, match="wipe"):
            a.build([1], namespace="test")
        assert a._device_quarantined and not a._cache and d.buffers
    d.fail_wipe = False
    a.close()
    assert not d.buffers and a._device_wiped


def test_arena_leases_and_wipe_retry():
    a = PrefixArena(*model())
    h = a.build([2], namespace="a")
    a.acquire(h)
    with pytest.raises(RuntimeError, match="leased"):
        a.evict(h)
    with pytest.raises(RuntimeError, match="leases"):
        a.close()
    a.release(h)
    a.driver.fail_wipe = True
    with pytest.raises(RuntimeError, match="wipe"):
        a.close()
    assert a._device_quarantined and a.driver.buffers
    with pytest.raises(RuntimeError):
        a.prefix_ptrs(h, 0)
    a.driver.fail_wipe = False
    a.close()
    assert a.closed and not a.driver.buffers


def test_driver_launch_grid():
    d = object.__new__(native.Driver)
    d.functions, d.lib, d.stream = {"test": 7}, SimpleNamespace(cuLaunchKernel=Mock(return_value=0)), 5
    d.launch_grid("test", (1, 3, 4), (16, 2), (256, None), (3, .1), 2048)
    assert d.lib.cuLaunchKernel.call_args.args[:9] == (7, 1, 3, 4, 16, 2, 1, 2048, 5)
    for shape in ((), (1, 2, 3, 4), (0,), (-1,), (1.2,), (True,)):
        for g, b in ((shape, (1,)), ((1,), shape)):
            with pytest.raises(ValueError):
                d.launch_grid("test", g, b, ())
    for grid, smem in (((1, 65536), 0), ((1, 1, 65536), 0), ((1,), -1)):
        with pytest.raises(ValueError):
            d.launch_grid("test", grid, (1,), (), dynamic_smem=smem)
    for scalar in (True, 2**31, -2**31-1):
        with pytest.raises(ValueError, match="invalid CUDA kernel scalar argument"):
            d.launch_grid("test", (1,), (1,), (), (scalar,))


def test_engine_eager_decode_and_prefill():
    d, c, w, v = model()
    engine = serve_adapter._CudaEngine(SimpleNamespace(vocab_size=v, eos_token_ids=()), ".", d, c, w,
                                       d.stack, max_model_len=128, quant="awq")
    with closing(engine):
        a = engine.prefix_arena()
        h = a.build([1, 2, 3], namespace="a")
        original = a.prefix_digest(h)
        spec = PrefixSessionSpec(plan(1), (h,), 12, 2)
        with pytest.raises(ValueError, match="prefix_arena"):
            with engine.episode(1, 16, prefix_spec=spec):
                pass
        with engine.episode(1, 16, prefix_spec=spec, prefix_arena=a, awq_mode="mma") as ep:
            assert ep in engine._episodes and ep.prefix_runtime is ep
            assert ep.buf["cache"] == ep.buf["x"] and ep.buf["parts"] == ep.buf["logits"]
            assert ep.awq_mode == "mma" and "prefix_context_fp32" not in ep.buf
            pre = ep.prefill_suffix([[7, 8], []])
            assert pre.shape == (2, v) and pre[0, 0] == 3.5 and not pre[1].any()
            assert ep.committed_lengths == [2, 0]
            d.ops.clear()
            controls = pt.PrefixTreeControlIO(1, (3, 3), (2, 0), (1, 1), (1, 1))
            assert ep.step([2, 1], controls=controls, positions=[5, 3], eager=True).shape == (2,)
            assert ep.committed_lengths == [3, 1]
            names = [op[0] for op in d.ops]
            assert names.count("prefix_qknorm_rope_private_append") == c.layers
            assert names.count("tmma_qkv_b2") == c.layers
            assert not any(name.startswith("attention_decode") for name in names)
            assert a.prefix_digest(h) == original
            assert ep.step([2, 1], controls=controls, positions=[5, 3], greedy=False).shape == (2, v)
        assert ep.closed and ep not in engine._episodes
        with engine.episode(1, 16, batch_size=2) as dense:
            d.ops.clear()
            dense._record()
            assert dense.prefix_runtime is None
            assert sum(op[0] == "qknorm_rope_kv_append" for op in d.ops) == c.layers
            assert not any(op[0].startswith("prefix_") for op in d.ops)
    assert a.closed and not d.buffers


def verify(ep):
    controls = dict(plen=[2, 2], slen_committed=[0, 0], active_m=[4, 3],
                    tree_mask=[[1, 3, 5, 13], [1, 3, 5, 0]])
    return ep.verify([[1]*4]*2, controls=controls, positions=[[2, 3, 3, 4]]*2)


def test_prefill_wipe_failure_invalidates_batch(monkeypatch):
    with closing(PrefixArena(*model())) as a, closing(session(a, a.build([1, 2], namespace="a"))) as ep:
        ep.prefill_suffix([[3], [4]])
        verify(ep)
        with monkeypatch.context() as patch:
            patch.setattr(a.driver, "fail_wipe", True)
            with pytest.raises(RuntimeError, match="wipe failed"):
                ep.prefill_suffix([[], []])
        assert ep._last_verify is None and ep.committed_lengths == [0, 0]
        assert ep._host_busy


def test_prefill_second_stream_failure_stays_busy(monkeypatch):
    prefill = pure_prefix._prefill

    def fail_second(ep, ids, *args):
        if ids == (4,):
            raise RuntimeError("second stream")
        return prefill(ep, ids, *args)

    with closing(PrefixArena(*model())) as a, closing(session(a, a.build([1, 2], namespace="a"))) as ep:
        monkeypatch.setattr(pure_prefix, "_prefill", fail_second)
        with pytest.raises(RuntimeError, match="second stream"):
            ep.prefill_suffix([[3], [4]])
        assert ep._host_busy and ep.committed_lengths == [0, 0]


def test_ready_rejects_stale_second_handle():
    with closing(PrefixArena(*model())) as a:
        h = a.build([1, 2], namespace="a")
        with closing(session(a, h)) as ep:
            ep.handles = (h, replace(h, generation=h.generation+1))
            with pytest.raises(ValueError, match="stale"):
                ep._ready()


def test_verify_commit_compacts_both_planes():
    with closing(PrefixArena(*model())) as a:
        h = a.build([2, 1], namespace="a")
        with closing(session(a, h)) as ep:
            d = a.driver
            with pytest.raises(RuntimeError):
                ep.commit(((), ()))
            assert verify(ep).shape == (2, 4, 37) and ep.committed_lengths == [0, 0]
            for invalid in ((), ((1,), ()), ((0, 3), ()), ((0, 1, 2), ()), ((0, 0), ()),
                            ((0, 2, 1), ()), ((), (0, 3)), ((-1,), ()), ((True,), ())):
                with pytest.raises(ValueError):
                    ep.commit(invalid)
            for i in range(ep.cfg.layers):
                for b in range(2):
                    for ptr in ep._private(i, b):
                        for j in range(4):
                            ct.memset(ptr+j*a.row_bytes, 10+j, a.row_bytes)
            d.ops.clear()
            ep.commit(((0, 2, 3), ()))
            assert ep.committed_lengths == [3, 0] and ep._last_verify is None
            assert [op[0] for op in d.ops] == [
                "prefix_commit_gather", "prefix_commit_scatter", "prefix_wipe_range"
            ]*ep.cfg.layers + ["prefix_wipe_range"]*ep.cfg.layers
            for i in range(ep.cfg.layers):
                for ptr in ep._private(i):
                    assert [ct.c_ubyte.from_address(ptr+j*a.row_bytes).value for j in range(4)] == [10, 12, 13, 0]
                for ptr in ep._private(i, 1):
                    assert not any(ct.string_at(ptr, 3*a.row_bytes))
            for key, size in (("prefix_commit_scratch", 8*a.row_bytes), ("prefix_commit_idx", 16)):
                assert not any(ct.string_at(ep.buf[key], size))


def test_failed_commit_and_close_retain_leases():
    with closing(PrefixArena(*model())) as a:
        h = a.build([1, 2], namespace="test")
        ep = session(a, h)
        verify(ep)
        a.driver.fail_sync = True
        with pytest.raises(RuntimeError, match="sync"):
            ep.commit(((0,), ()))
        assert ep.committed_lengths == [0, 0] and ep._last_verify is not None
        a.driver.fail_sync, a.driver.fail_wipe = False, True
        with pytest.raises(RuntimeError, match="wipe"):
            ep.close()
        assert ep._device_quarantined and not ep.closed and ep.base in a.driver.buffers
        assert ("destroy",) not in a.driver.events
        with pytest.raises(RuntimeError, match="leased"):
            a.evict(h)
        a.driver.fail_wipe = False
        ep.close()
        assert ep._device_wiped and ep._host_wiped and ("destroy",) in a.driver.events
        a.evict(h)


def test_constructor_quarantine_retries_before_engine_teardown():
    d, c, w, v = model()
    engine = serve_adapter._CudaEngine(SimpleNamespace(vocab_size=v, eos_token_ids=()), ".", d, c, w,
                                       d.stack, max_model_len=128, quant="awq")
    a = engine.prefix_arena()
    h = a.build([1], namespace="test")
    d.fail_wipe = True
    with pytest.raises(RuntimeError, match="wipe"):
        with engine.episode(1, 16, prefix_spec=PrefixSessionSpec(plan(), (h,), 12, 8), prefix_arena=a):
            pass
    assert a._device_quarantined and not engine._episodes and a._entries[h].leases == 1
    d.fail_wipe = False
    engine.close()
    assert a.closed and not d.buffers


def test_bf16_episode():
    d, c, w, v = model()
    d.bf16, d.pair_packed, d.kernel_profile = True, False, "p4"
    with closing(PrefixArena(d, c, w, v)) as a:
        h = a.build([2, 4], namespace="bf")
        spec = PrefixSessionSpec(plan(1, 4096, "bf16"), (h,), 12, 4)
        with closing(PrefixEpisode(d, c, w, v, a, spec)) as ep:
            ctrl = dict(plen=[2, 2], slen_committed=[0, 0], active_m=[1, 1], tree_mask=[1, 1])
            assert ep.step([2, 4], controls=ctrl, positions=[2, 2], greedy=False).shape == (2, v)
            assert ep.desc["input_dtype"] == ep.desc["output_dtype"] == "bf16"
            assert "prefix_context_fp32" not in ep.buf


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_v3_padded_record(dtype, monkeypatch):
    p = plan(1, 4096, dtype)
    ir = gqa.GQAFlashDecodeIR(2, 1, 1, 4, 128, 128, gqa.Disjoint(None, None), gqa.KVCodec(dtype),
                              capacity=4096, prefix_plan=p, q_dtype=dtype)
    schedule = gqa.select_split_kv(ir, gqa.b300_mig_resources())
    desc = emit.lower_grouped_prefix_decode(ir, schedule, arch="sm103")
    assert desc["partial_stride"] == 132
    assert desc["partial_bytes"] == 4*math.prod(desc["partial_shape"]) == p.prefix_partial_bytes//130*132
    for bad in (dict(partial_stride=131), dict(partial_bytes=p.prefix_partial_bytes), dict(partial_shape=(1,))):
        def wrong(plan, *, arch, abi, input_dtype):
            return desc | bad
        monkeypatch.setattr(cascade_attn, "lower_prefix_tree_plan", wrong)
        with pytest.raises(ValueError, match="inconsistent"):
            emit.lower_grouped_prefix_decode(ir, schedule, arch="sm103")
