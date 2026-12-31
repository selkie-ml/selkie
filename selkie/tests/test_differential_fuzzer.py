"""Seeded differential tests for Selkie graphs, training and backend kernels.

Each parameter is independently replayable. On failure, _check prints a
constructor for the reduced grammar case, including its data seed.
"""
from dataclasses import dataclass, replace
import re

import numpy as np
import pytest

_SEEDS = range(100)


@pytest.fixture(scope="module")
def _tiny_tensor_threads():
    torch = pytest.importorskip("torch")
    # On small tensors a thread pool barrier costs more than the actual work.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield torch
    finally:
        torch.set_num_threads(previous)


class _Mismatch(AssertionError):
    def __init__(self, label, detail):
        super().__init__(f"{label} — {detail}")
        self.label = label


def _close(actual, expected, label, *, atol=1e-5, rtol=1e-5):
    """Never accept matching NaNs, infinities or broadcastable shape errors."""
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape:
        raise _Mismatch(label, f"shapes {a.shape} != {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise _Mismatch(label, "nonfinite value")
    if a.dtype.kind in "iub" or b.dtype.kind in "iub":
        # Token IDs, expert indices, packed state and integer sums are exact.
        atol = rtol = 0
    try:
        np.testing.assert_allclose(a, b, atol=atol, rtol=rtol, equal_nan=False)
    except AssertionError as error:
        raise _Mismatch(label, error) from error


def _failure_key(error):
    # A verifier rejection while shrinking must never replace a numeric error.
    frame = error.__traceback__.tb_next  # Skip the _check or _shrink call site.
    if frame is None:
        return type(error), str(error)
    caller = None
    while frame.tb_next:
        caller = (frame.tb_frame.f_code, frame.tb_lineno)
        frame = frame.tb_next
    return type(error), caller, frame.tb_frame.f_code, frame.tb_lineno, getattr(error, "label", None)


def _shrink_sizes(case, **floors):
    """Keep dimensions above a threshold shrinkable even if the minimum passes."""
    for axis, floor in floors.items():
        size = getattr(case, axis)
        for smaller in dict.fromkeys((floor, (size + floor) // 2, size - 1)):
            if floor <= smaller < size:
                yield replace(case, **{axis: smaller})


def _shrink(case, run, error):
    """Greedy fixed point over valid grammar reductions preserving the failure."""
    key = _failure_key(error)
    seen = {case}
    while True:
        for smaller in case.shrinks():
            if smaller in seen:
                continue
            seen.add(smaller)
            try:
                run(smaller)
            except Exception as candidate:
                if _failure_key(candidate) == key:
                    case = smaller
                    break
        else:
            return case


def _check(case, run):
    try:
        run(case)
    except Exception as error:
        reduced = _shrink(case, run, error)
        error.add_note(f"Shrunk repro for {run.__name__}: {reduced!r}\nOriginal: {case!r}")
        raise


def _cpu_runner():
    from selkie.backends.cpu_sme import CpuSmeRunner, load_cpu_sme_ext

    runner = CpuSmeRunner(workers=1)
    # Construction alone can silently fall back to NumPy on a build error.
    assert runner.ext is not None and runner.ext is load_cpu_sme_ext()
    return runner


def _compare_cpu_projection(model, weights, inputs, outputs):
    """Replay plain projections with the very same operands as the IR round."""
    from selkie import numpy_ref
    from selkie.ops import OpKind

    runner = _cpu_runner()
    values = {**inputs, **outputs}
    checked = 0
    for node in model.ops:
        if node.op is not OpKind.Linear:
            continue
        attrs = dict(node.attrs)
        if (len(node.weights) != 1 or len(node.outputs) != 1
                or attrs.get("rot128") or attrs.get("softcap")):
            continue
        x = values[node.inputs[0]]
        w = numpy_ref._weight(weights[node.weights[0]], attrs["codec"])
        out, = node.outputs
        # Use the unrounded native accumulator. The IR may store its output
        # rounded to BF16, with up to half an ULP of relative error.
        product = runner.fp32_gemm(x.reshape(-1, w.shape[1]), w.T)
        rounded = out.dtype in ("bfloat16", "bf16")
        _close(product.reshape(out.shape), outputs[out.name], f"CPU projection {out.name}",
               rtol=5e-3 if rounded else 1e-5)
        checked += 1
    assert checked, "expected at least one plain linear projection"


# Native CPU kernels. Include each side of every packing boundary, and the
# 256-element K reduction tile separately from the much smaller M/N panels.
_PANEL_EDGES = (1,) + tuple(t + delta for t in (4, 8, 16, 32, 64) for delta in (-1, 0, 1))
_K_EDGES = _PANEL_EDGES + (255, 256, 257)


@dataclass(frozen=True)
class _CpuCase:
    seed: int
    m: int
    n: int
    k: int

    def shrinks(self):
        yield from _shrink_sizes(self, m=1, n=1, k=1)


@pytest.fixture(scope="module")
def _native_cpu():
    return _cpu_runner()


def _run_cpu(case, cpu):
    from selkie import numpy_ref as ref
    from selkie.numeric import bf16_fence_np
    from selkie.rope import RoPESpec, compute_inv_freq_f32

    rng = np.random.default_rng(case.seed)
    m, n, k = case.m, case.n, case.k

    def floats(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    a, b = floats(m, k) * .5, floats(k, n) * .5
    expected = ref.blocked_matmul(a, b)
    _close(cpu.fp32_gemm(a, b), expected, "fp32_gemm", atol=1e-4, rtol=0)
    expected = ref.blocked_matmul(bf16_fence_np(a), bf16_fence_np(b))
    _close(cpu.bf16_gemm(a, b), expected, "bf16_gemm", atol=5e-5, rtol=0)
    ai = rng.integers(-128, 128, a.shape, dtype=np.int8)
    bi = rng.integers(-128, 128, b.shape, dtype=np.int8)
    integer = cpu.int8_gemm(ai, bi)
    assert integer.dtype == np.int32
    _close(integer, ref.blocked_matmul(ai, bi), "int8_gemm", atol=0, rtol=0)

    x, gate = floats(m, n), floats(m, n)
    group = int(rng.choice([d for d in range(1, n + 1) if n % d == 0]))
    weight = floats(group) if rng.integers(2) else floats(n)
    opts = dict(group_size=group, scale_offset=.5, gate=gate if rng.integers(2) else None)
    _close(cpu.rmsnorm(x, weight, **opts), ref.ref_rmsnorm(x, weight, **opts),
           "rmsnorm", atol=5e-6, rtol=0)
    caps = dict(gate_cap=1.25, up_cap=.75) if rng.integers(2) else {}
    _close(cpu.swiglu(gate, x, **caps), ref._act((gate, x), dict(op="swiglu", **caps)),
           "swiglu", atol=5e-6, rtol=0)

    width = max(2, n)
    rotary = 2 * int(rng.integers(1, width // 2 + 1))
    freq = compute_inv_freq_f32(RoPESpec("neox", rotary, rotary))
    seq = floats(m, int(rng.integers(1, 4)), width)
    boundary = int(rng.choice((16, 64, 256, 4096)))
    pos = np.arange(m, dtype=np.int32) + boundary - 1
    rotated = cpu.rope(seq, freq, pos, rotary)
    _close(rotated, ref._rope(seq, pos, rotary, 10000.), "rope", atol=5e-6, rtol=0)
    _close(rotated[..., rotary:], seq[..., rotary:], "rope tail", atol=0, rtol=0)

    # NVFP4 needs whole groups. Keep at least one expert empty, with repeated
    # routes allowed among the others, including a nonzero expert index.
    packed_k = ((k + 15) // 16) * 16
    experts = int(rng.integers(2, 7))
    active = rng.permutation(experts).astype(np.int32)[:-1]
    ids = rng.choice(active, size=(m, int(rng.integers(1, min(4, experts)))))
    rows = floats(m, packed_k) * .25
    words = rng.integers(2**32, size=(experts, n, packed_k // 8), dtype=np.uint32)
    scales = rng.integers(127, size=(experts, n, packed_k // 16), dtype=np.uint8)
    gain = rng.uniform(.5, 2.5, experts).astype(np.float32) if rng.integers(2) else 1.75
    weights = ref._weight((words, scales, gain), "nvfp4")
    expected = ref.blocked_matmul(rows[:, None, None], weights[ids].swapaxes(-1, -2))
    _close(cpu.moe_gemv_nvfp4(rows, ids, words, scales, gain), expected.squeeze(-2),
           "moe_gemv_nvfp4", atol=1e-4, rtol=0)


def _check_cpu(case, cpu):
    def run_cpu(candidate):
        _run_cpu(candidate, cpu)

    _check(case, run_cpu)


@pytest.mark.parametrize("seed", _SEEDS)
def test_cpu_kernels(seed, _native_cpu):
    rng = np.random.default_rng([seed, 1])
    k = _K_EDGES[seed] if seed < len(_K_EDGES) else int(rng.choice(_PANEL_EDGES))
    m, n = rng.choice(_PANEL_EDGES, size=2)
    _check_cpu(_CpuCase(seed, int(m), int(n), k), _native_cpu)


def test_cpu_detects_scale_error_and_shrinks(monkeypatch, _native_cpu):
    original = _native_cpu.fp32_gemm

    def wrong_scale(a, b):
        result = original(a, b)
        result[:, -1] *= 2
        return result

    monkeypatch.setattr(_native_cpu, "fp32_gemm", wrong_scale)
    with pytest.raises(_Mismatch, match="fp32_gemm") as caught:
        _check_cpu(_CpuCase(7, 17, 9, 33), _native_cpu)
    minimal = _CpuCase(7, 1, 1, 1)
    assert any(note.splitlines()[0].endswith(repr(minimal)) for note in caught.value.__notes__)


# The portable ANE interpreter consumes the emitted package. Its independent
# oracle only sees the original matrices, with FP16 rounding between operations.
@dataclass(frozen=True)
class _AneCase:
    seed: int
    swiglu: bool
    spatial: int
    channels: tuple[int, ...]
    bias: bool

    def shrinks(self):
        if self.bias:
            yield replace(self, bias=False)
        if self.spatial > 32:
            yield replace(self, spatial=self.spatial - 32)
        if not self.swiglu and len(self.channels) > 2:
            yield replace(self, channels=self.channels[:-1])
        for i, width in enumerate(self.channels):
            if width > 16:
                yield replace(self, channels=(*self.channels[:i], width - 16, *self.channels[i+1:]))


def _run_ane(case):
    from selkie.backends.apple_ane.mil_emit import emit_linear_chain, emit_swiglu_block
    from selkie.backends.apple_ane.mil_verify import eval_mil_numpy, verify_package

    rng = np.random.default_rng(case.seed)
    dims = case.channels
    x = (rng.standard_normal((dims[0], case.spatial), dtype=np.float32) * .25).astype(np.float16)

    def weight(cin, cout):
        return (rng.standard_normal((cout, cin), dtype=np.float32) * cin**-.5).astype(np.float16)

    def linear(w, values, bias=None):
        y = w.astype(np.float32) @ values.astype(np.float32)
        if bias is not None:
            y += bias[:, None]
        return y.astype(np.float16)

    if case.swiglu:
        gate, up = weight(*dims[:2]), weight(*dims[:2])
        down = weight(*dims[1:])
        package = emit_swiglu_block(gate, up, down, spatial=case.spatial)
        g = linear(gate, x).astype(np.float32)
        silu = (g / (1 + np.exp(-g))).astype(np.float16)
        expected = linear(down, silu * linear(up, x))
    else:
        weights = [weight(i, o) for i, o in zip(dims, dims[1:])]
        biases = [(rng.standard_normal(o) * .125).astype(np.float16) if case.bias else None
                  for o in dims[1:]]
        package = emit_linear_chain(weights, spatial=case.spatial, biases=biases)
        expected = x
        for w, bias in zip(weights, biases, strict=True):
            expected = linear(w, expected, bias)

    report = verify_package(package)
    assert report["input_shape"] == (1, dims[0], 1, case.spatial)
    assert report["output_shape"] == (1, dims[-1], 1, case.spatial)
    actual = eval_mil_numpy(package, x[None, :, None, :])
    assert actual.dtype == np.float16
    _close(actual, expected[None, :, None, :], "ANE SwiGLU" if case.swiglu else "ANE linear",
           atol=5e-4, rtol=5e-3)


@pytest.mark.parametrize("seed", _SEEDS)
@pytest.mark.parametrize("swiglu", [False, True], ids=["linear", "swiglu"])
def test_ane_mil(seed, swiglu):
    rng = np.random.default_rng([seed, 2])
    count = 3 if swiglu else int(rng.integers(2, 6))
    channels = tuple(int(d) for d in rng.choice((16, 32, 48, 64), size=count))
    spatial = 32 * int(rng.integers(1, 4))
    _check(_AneCase(seed, swiglu, spatial, channels, not swiglu and bool(rng.integers(2))), _run_ane)


# Training. Compare every component with PyTorch, then project the very same
# returned gradients onto independent directions through Selkie's FP64 primal.
@dataclass(frozen=True)
class _TrainingCase:
    seed: int
    blocks: tuple
    batch: int
    length: int
    head_dim: int
    offset: int
    split: int = 0
    top_k: int = 2

    def shrinks(self):
        if len(self.blocks) > 1:
            for i in range(len(self.blocks)):
                yield replace(self, blocks=self.blocks[:i] + self.blocks[i + 1:])
        yield from _shrink_sizes(self, batch=1, length=1, split=0, top_k=1)
        if self.offset:
            yield replace(self, offset=0)
        for hd in range(2, self.head_dim, 2):
            yield replace(self, head_dim=hd)


def _training_case(seed, *, graph):
    rng = np.random.default_rng(seed)
    choices = ("attention", "window", "moe", "delta", "swiglu") if graph else ("relu", "gelu", "silu")
    blocks = tuple(rng.choice(choices, size=rng.integers(1, 4)).tolist())
    return _TrainingCase(seed, blocks, int(rng.integers(1, 3)), int(rng.integers(2, 7)),
                         int(rng.choice([2, 4, 6])), int(rng.choice([-1024, 0, 1024])),
                         int(rng.integers(0, 9)) if graph else 0, int(rng.integers(1, 4)) if graph else 1)


def _training_gradients(rng, params, evaluate, reference):
    import torch

    actual, grads = evaluate(params)
    weights = {k: torch.tensor(x, dtype=torch.float64, requires_grad=True) for k, x in params.items()}
    expected = reference(weights)
    _close(actual, expected.detach().numpy(), "training primal", atol=1e-10, rtol=1e-10)
    assert grads.keys() == weights.keys()
    derivatives = torch.autograd.grad(expected, tuple(weights.values()))
    for name, gradient in zip(weights, derivatives, strict=True):
        _close(grads[name], gradient.detach().numpy(), f"torch gradient {name}", atol=1e-10, rtol=1e-9)

    # Per-tensor normalization lets small biases contribute alongside large banks.
    eps = 1e-5
    for _ in range(2):
        direction = {k: rng.normal(size=x.shape) / np.sqrt(x.size) for k, x in params.items()}

        def primal(h):
            return evaluate({k: x + h * direction[k] for k, x in params.items()})[0]

        fd = (primal(eps) - primal(-eps)) / (2 * eps)
        projected = sum(np.vdot(grads[k], direction[k]) for k in params)
        _close(projected, fd, "central difference", atol=2e-7, rtol=1e-5)
    return grads


def _training_activation(name, x):
    from selkie import autodiff as ad

    # Only SiLU is a native ElementwiseAct. Compose the other expressions
    # from real tape primitives so no test code supplies a derivative.
    if name == "relu":
        return ad._where(x.data > 0, x, 0.)
    if name == "gelu":
        return .5 * x * (1 + (np.sqrt(2 / np.pi) * (x + .044715 * x**3)).tanh())
    return ad.kernel_numpy("ElementwiseAct", (x,), attrs={"op": name})[0]


def _run_training_vjp(case):
    import torch
    from selkie import autodiff as ad
    from torch.nn import functional as F

    rng = np.random.default_rng(case.seed)
    shape = (case.batch, case.length, 2 * case.head_dim)
    x = rng.normal(size=shape)
    x.flat[:2] = [-1e-3, 1e-3]  # Probe both sides of zero without crossing it.
    params = dict(x=x, matrix=rng.normal(scale=.2, size=(shape[-1], shape[-1])))
    cotangent = rng.normal(size=shape)

    def expression(x, matrix):
        for name in case.blocks:
            x = x + _training_activation(name, x) @ matrix
        return (x + case.offset).softmax()

    def evaluate(values):
        out, grads = ad.vjp_numpy(expression, values["x"], values["matrix"], cotangent=cotangent)
        return np.vdot(out, cotangent), dict(zip(("x", "matrix"), grads, strict=True))

    def reference(weights):
        x = weights["x"]
        for name in case.blocks:
            y = F.gelu(x, approximate="tanh") if name == "gelu" else getattr(F, name)(x)
            x = x + F.linear(y, weights["matrix"].T)
        return ((x + case.offset).softmax(-1) * torch.from_numpy(cotangent)).sum()

    _training_gradients(rng, params, evaluate, reference)


def test_training_relu_at_kink(_tiny_tensor_threads):
    from selkie import autodiff as ad

    torch = _tiny_tensor_threads

    # A centered secant at zero is not the derivative chosen by autograd.
    x = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    _, (grad,) = ad.vjp_numpy(lambda a: _training_activation("relu", a), x.detach().numpy())
    _close(grad, torch.autograd.grad(x.relu().sum(), x)[0].numpy(), "ReLU subgradient", atol=1e-12)


def _training_graph(case):
    from selkie import autodiff as ad
    from selkie.models.llama import _Decoder
    from selkie.models.qwen3 import _moe
    from selkie.models.qwen4 import Qwen4Config, _delta

    hd = case.head_dim
    d = 2 * hd
    g = _Decoder(d, 9, case.batch, case.length, case.length, "bf16", "bf16", 1e-6)
    x = g.embed()
    for i, block in enumerate(case.blocks):
        with g.layer(i):
            y = g.norm("norm", x, d)
            if block in ("attention", "window"):
                y = g.gqa(y, 2, 1, hd, 10000., 1.)
                if block == "window":
                    attn = g.ops[-2]
                    attrs = dict(attn.attrs, window=max(1, case.length // 2))
                    g.ops[-2] = replace(attn, attrs=tuple(sorted(attrs.items())))
            elif block == "moe":
                # More experts than distinct routes guarantees unused weights.
                y = _moe(g, y, case.batch * case.length * case.top_k + 1, case.top_k, hd, norm="softmax_topk")
            elif block == "delta":
                y = _delta(g, Qwen4Config.tiny(H_k=1, H_v=2, D_k=hd, D_v=hd + 1), y)
            else:
                y = g.swiglu(y, hd + 1)
            x = g.act("out", "add", d, x, y)
    spec = g.finish("TrainingFuzz", g.norm("final_norm", x, d))
    pack = spec.weight_packs[-1]
    matrix = pack.weights[-1]
    segments = (case.split, 9 - case.split) if case.split else (9,)
    parts = tuple(replace(matrix, name=f"head{i}", shape=(n, d)) for i, n in enumerate(segments))
    parts += (replace(matrix, name="bias", shape=(9,), repack_role="none"),)
    pack = replace(pack, weights=pack.weights[:-1] + parts)
    norm, head, *tail = spec.post_ops
    head = replace(head, weights=tuple(p.name for p in parts),
                   attrs=tuple(sorted(dict(head.attrs, segments=segments, bias=True).items())))
    spec = replace(spec, post_ops=(norm, head, *tail), weight_packs=(*spec.weight_packs[:-1], pack))
    return ad.build_training_graph(spec, batch_size=case.batch, loss=ad.LossSpec(chunk_size=3, v_tile=4))


def _torch_training_attention(x, w, hd, window):
    import torch
    from torch.nn import functional as F

    pos = torch.arange(x.shape[1], dtype=x.dtype)
    phase = torch.outer(pos, 10000. ** (-torch.arange(0, hd, 2, dtype=x.dtype) / hd))
    rotation = torch.polar(torch.ones_like(phase), phase)

    def project(name):
        return F.linear(x, w[name + "_proj.weight"]).unflatten(-1, (-1, hd)).transpose(1, 2)

    def rotate(t):
        z = torch.complex(*t.chunk(2, -1)) * rotation
        return torch.cat((z.real, z.imag), -1)

    mask = (pos[:, None] - pos).ge(0) & (pos[:, None] - pos).lt(window)
    y = F.scaled_dot_product_attention(rotate(project("q")), rotate(project("k")), project("v"), attn_mask=mask)
    return F.linear(y.transpose(1, 2).flatten(2), w["o_proj.weight"])


def _torch_training_delta(x, w, hd):
    import torch
    from torch.nn import functional as F

    qkv = F.linear(x, w["qkv.weight"]).transpose(1, 2)
    conv = F.conv1d(F.pad(qkv, (3, 0)), w["delta_conv.weight"], groups=qkv.shape[1])
    q, k, v = F.silu(conv.transpose(1, 2)).split((hd, hd, 2 * (hd + 1)), -1)
    q, k = (t / (t.square().sum(-1, keepdim=True) + 1e-6).sqrt() for t in (q, k))
    v = v.unflatten(-1, (2, hd + 1))
    decay = (-w["A_log"].exp() * F.softplus(F.linear(x, w["a.weight"]) + w["dt_bias"])).exp()
    beta = F.linear(x, w["b.weight"]).sigmoid()
    # Transposed state and explicit transition matrix, independent of the
    # production recurrence's residual-vector update and journal.
    state = x.new_zeros(x.shape[0], 2, hd, hd + 1)
    rows = []
    for i in range(x.shape[1]):
        key = k[:, i, None, :, None]
        write = key * beta[:, i, :, None, None]
        transition = torch.eye(hd, dtype=x.dtype) - write @ key.mT
        state = decay[:, i, :, None, None] * (transition @ state) + write @ v[:, i, :, None]
        rows.append((q[:, i, None, None] @ state).flatten(1) / np.sqrt(hd))
    y = torch.stack(rows, 1).unflatten(-1, (2, hd + 1))
    norm = F.rms_norm(y, (hd + 1,), w["delta_norm.weight"], 1e-6).flatten(2)
    return F.linear(norm * F.linear(x, w["z.weight"]).sigmoid(), w["o_proj.weight"])


def _torch_training_loss(case, weights, tokens, labels):
    import torch
    from torch.nn import functional as F

    x = F.embedding(torch.from_numpy(tokens), weights["embed_tokens"])
    for i, block in enumerate(case.blocks):
        prefix = f"l{i}."
        w = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
        y = F.rms_norm(x, (x.shape[-1],), w["norm.weight"], 1e-6)
        if block in ("attention", "window"):
            window = case.length if block == "attention" else max(1, case.length // 2)
            y = _torch_training_attention(y, w, case.head_dim, window)
        elif block == "moe":
            logits = F.linear(y, w["router.weight"])
            scores, idx = logits.topk(case.top_k)
            mix = torch.zeros_like(logits).scatter(-1, idx, scores.softmax(-1))
            # Dense evaluation includes unselected experts with zero mass.
            gu = torch.einsum("btd,efd->btef", y, w["experts.gate_up_proj"])
            gate, up = gu.chunk(2, -1)
            y = torch.einsum("bte,btef,edf->btd", mix, F.silu(gate) * up, w["experts.down_proj"])
        elif block == "delta":
            y = _torch_training_delta(y, w, case.head_dim)
        else:
            gate = F.silu(F.linear(y, w["gate_proj.weight"]))
            y = F.linear(gate * F.linear(y, w["up_proj.weight"]), w["down_proj.weight"])
        x = x + y
    x = F.rms_norm(x, (x.shape[-1],), weights["final_norm.weight"], 1e-6)
    head = torch.cat((weights["head0"], weights["head1"])) if case.split else weights["head0"]
    return F.cross_entropy(F.linear(x, head, weights["bias"]).flatten(0, 1), torch.from_numpy(labels.ravel()))


def _run_training_graph(case):
    from selkie import autodiff as ad

    rng = np.random.default_rng(case.seed)
    graph = _training_graph(case)
    params = {w.name: rng.normal(scale=.3, size=w.shape) for w in graph.canonical_weights}
    params["bias"] += case.offset
    tokens, labels = rng.integers(0, 9, size=(2, case.batch, case.length))
    tokens[:, -1] = tokens[:, 0]  # repeated embedding scatter-add
    if case.length > 2:
        labels[0, 1] = -100
    _training_gradients(rng, params,
                        lambda p: ad.eval_training_step_numpy(graph, p, tokens, labels),
                        lambda p: _torch_training_loss(case, p, tokens, labels))


@pytest.mark.parametrize("seed", _SEEDS)
def test_training_vjp_fuzz(seed, _tiny_tensor_threads):
    _check(_training_case(seed, graph=False), _run_training_vjp)


@pytest.mark.parametrize("seed", _SEEDS)
def test_training_graph_fuzz(seed, _tiny_tensor_threads):
    _check(_training_case(seed, graph=True), _run_training_graph)


def test_training_rejects_wrong_gradient(monkeypatch, _tiny_tensor_threads):
    from selkie import autodiff as ad

    evaluate = ad.eval_training_step_numpy

    def wrong_sign(*args):
        value, grads = evaluate(*args)
        grads["bias"] *= -1
        return value, grads

    monkeypatch.setattr(ad, "eval_training_step_numpy", wrong_sign)
    with pytest.raises(_Mismatch, match="torch gradient bias"):
        _check(_training_case(0, graph=True), _run_training_graph)


@dataclass(frozen=True)
class _AttentionCase:
    seed: int
    length: int
    window: int
    row: int
    kv: int
    ratio: int
    width: int

    def shrinks(self):
        yield from _shrink_sizes(self, row=0, window=0, length=self.row + 1, kv=1, ratio=1, width=1)


def _run_attention(c):
    """Use a single query's cotangent to expose any off-mask Jacobian entries."""
    import torch
    from selkie import autodiff as ad
    from torch.nn.functional import scaled_dot_product_attention

    rng = np.random.default_rng(c.seed)
    h = c.kv * c.ratio
    attrs = dict(H=h, KV=c.kv, HD=c.width, window=c.window)
    params = {k: rng.normal(size=(1, c.length, heads * c.width))
              for k, heads in (("q", h), ("k", c.kv), ("v", c.kv))}
    cotangent = np.zeros_like(params["q"])
    cotangent[:, c.row] = rng.normal(size=h * c.width)
    first = max(0, c.row + 1 - c.window) if c.window else 0

    def attention(q, k, v):
        return ad.kernel_numpy("GQAAttention", (q, k, v), attrs=attrs)[0]

    def evaluate(values):
        y, grads = ad.vjp_numpy(attention, *values.values(), cotangent=cotangent)
        return np.vdot(y, cotangent), dict(zip(values, grads, strict=True))

    def reference(values):
        # Physically slice the visible keys and values, so the oracle never
        # needs a mask or a full sequence of attention scores.
        def heads(name, start):
            t = values[name][:, start:c.row + 1].unflatten(-1, (-1, c.width))
            return t.transpose(1, 2).repeat_interleave(1 if name == "q" else c.ratio, dim=1)

        y = scaled_dot_product_attention(heads("q", c.row), heads("k", first), heads("v", first))
        return y.flatten() @ torch.from_numpy(cotangent[0, c.row])

    grads = _training_gradients(rng, params, evaluate, reference)
    for key, grad in grads.items():
        start = c.row if key == "q" else first
        hidden = np.r_[0:start, c.row + 1:c.length]
        _close(grad[:, hidden], np.zeros_like(grad[:, hidden]), f"masked {key} gradient",
               atol=1e-12, rtol=0)


@pytest.mark.parametrize("seed", _SEEDS)
def test_attention_vjp(seed, _tiny_tensor_threads):
    rng = np.random.default_rng([seed, 3])
    length = _PANEL_EDGES[seed % len(_PANEL_EDGES)]
    window = int(rng.integers(1, length + 1)) if seed % 3 else 0
    row = int(rng.integers(length))
    _check(_AttentionCase(seed, length, window, row, int(rng.integers(1, 4)),
                          int(rng.integers(1, 5)), int(rng.choice((1, 3, 4, 7, 8)))), _run_attention)


# Exercise ambiguous layouts where NumPy can silently exchange two equal-sized
# axes. Each malformed case has a working counterpart with the same payload.
@pytest.mark.parametrize("seed", range(3))
def test_join_batch_independence(seed):
    from selkie.ir import TensorSpec
    from selkie.numpy_ref import eval_op
    from selkie.ops import OpKind
    from selkie.tests.test_hardening_r2_core import _row_op

    rng = np.random.default_rng([seed, 4])
    n = seed + 2
    shape = (n, n, int(rng.integers(2, 10)))
    parts = rng.normal(size=(n + 1, *shape)).astype("f")
    unary = _row_op(OpKind.JoinReduce, ("x",), (TensorSpec("y", "f32", shape),),
                    mode="tree", fanin=2 + seed % 2, slots=1)
    multi = replace(unary, inputs=("x", "q", "k", "v", "features")[:len(parts)])

    def check(values, expected):
        _close(eval_op(unary, {"x": values})["y"], expected, "stacked join")
        operands = dict(zip(multi.inputs, values, strict=True))
        _close(eval_op(multi, operands)["y"], expected, "multi-input join")

    expected = parts.sum(axis=0, dtype=np.float64)
    check(parts, expected)
    # Perturb one batch in one partial. No other batch or row can inherit it.
    index = tuple(rng.integers(parts.shape[:3]))
    parts[index] += 8
    expected[index[1:]] += 8
    check(parts, expected)
    # The leading dimensions now also describe an ordinary [B,M,...] tensor.
    with pytest.raises(ValueError, match="stacked join"):
        eval_op(unary, {"x": parts[:n]})


@pytest.mark.parametrize("kind", ["GatedLowRankMix", "RMSNorm", "GQAAttention"])
@pytest.mark.parametrize("seed", range(3))
def test_gate_rank_mismatch(kind, seed):
    from selkie.ir import TensorSpec
    from selkie.numpy_ref import eval_op
    from selkie.ops import OpKind
    from selkie.tests.test_hardening_r2_core import _row_op

    rng = np.random.default_rng([seed, 5])
    n, d = seed + 2, int(rng.integers(1, 6))
    x, gate = rng.normal(size=(2, n, n, n, d)).astype("f")
    out = (TensorSpec("y", "f32", x.shape),)
    inputs = dict(x=x, q=gate)
    weights = {}
    if kind == "GatedLowRankMix":
        node = _row_op(OpKind.GatedLowRankMix, ("x", "q"), out, ("down", "up"),
                       rank=1, act="sigmoid", residual_blend=False)
        weights = dict(down=np.zeros((1, d), "f"), up=np.zeros((d, 1), "f"))
        expected = gate / 2
    elif kind == "RMSNorm":
        node = _row_op(OpKind.RMSNorm, ("x", "q"), out, dim=d, eps=1e-6, per_head=False,
                       rot128=False, defer_peak=False, scale_offset=0., group_size=0,
                       gate="sigmoid", bf16_before_scale=False)
        expected = x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-6) / (1 + np.exp(-gate))
    else:
        node = _row_op(OpKind.GQAAttention, ("x", "k", "v", "position", "ancestors", "active_M", "q"),
                       out, H=n, KV=1, HD=d, window=0, rel=False, sinks=False, o_gate=True,
                       tree=True, kv_codec="bf16")
        # Zero keys give uniform attention over each causal prefix.
        v = rng.normal(size=(n, n, d)).astype("f")
        inputs.update(k=np.zeros_like(v), v=v, position=0, ancestors=np.arange(n)-1, active_M=n)
        means = v.cumsum(axis=1) / np.arange(1, n+1)[None, :, None]
        expected = means[:, :, None, :] / (1 + np.exp(-gate))
    _close(eval_op(node, inputs, weights)["y"], expected, kind)
    shorter = gate[:, :, 0]
    assert np.broadcast_shapes(shorter.shape, x.shape) == x.shape
    with pytest.raises(ValueError, match="shape"):
        eval_op(node, dict(inputs, q=shorter), weights)


@pytest.mark.parametrize("batch,rows", [(1, 2), (2, 1), (2, 2)])
@pytest.mark.parametrize("width", [32, 64, 127, 128, 129, 192, 256])
def test_rotated_rmsnorm_width(batch, rows, width):
    from selkie import autodiff as ad
    from selkie.ir import TensorSpec
    from selkie.numpy_ref import eval_op
    from selkie.ops import OpKind
    from selkie.tests.test_hardening_r2_core import _row_op

    rng = np.random.default_rng([batch, rows, width])
    x = rng.normal(size=(batch, rows, width))
    attrs = dict(dim=width, eps=1e-6, per_head=False, rot128=True, defer_peak=False)
    node = _row_op(OpKind.RMSNorm, ("x",), (TensorSpec("y", "f32", x.shape),), **attrs)
    if width % 128:
        # Even a multiple of 128 elements in total cannot justify spanning rows.
        with pytest.raises(ValueError, match="128"):
            eval_op(node, {"x": x})
        with pytest.raises(ValueError, match="128"):
            ad.kernel_numpy("RMSNorm", (x,), attrs=attrs)
        return
    rotated = ad.kernel_numpy("RMSNorm", (x,), attrs=attrs)[0].data
    normalized = x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + attrs["eps"])
    _close(np.linalg.norm(rotated, axis=-1), np.linalg.norm(normalized, axis=-1),
           "orthogonal rotation per row", atol=1e-12, rtol=0)
    _close(eval_op(node, {"x": x})["y"], rotated, "rounded rotation", atol=1e-2, rtol=5e-3)


# Inference graphs. Generate legal layer fragments with the production decoder
# builder so that state reads, pending tensors and commit bindings stay coupled.
@dataclass(frozen=True)
class _Inference:
    seed: int
    m: int
    active: int
    length: int
    d: int
    f: int
    vocab: int
    codec: str
    kv: int
    ratio: int
    k: int
    blocks: tuple
    rules: tuple

    def shrinks(self):
        for field in ("blocks", "rules"):
            items = getattr(self, field)
            for i in range(len(items)):
                yield replace(self, **{field: items[:i] + items[i+1:]})
        yield from _shrink_sizes(self, active=1, m=self.active, length=self.m,
                                 d=64 if self.codec == "q4_g64" else 8,
                                 f=1, vocab=17, ratio=1, kv=1, k=1)


def _inference_case(seed):
    from selkie.lower.fusion import DEFAULT_FUSION_RULES

    rng = np.random.default_rng(seed)
    m = int(rng.choice((1, 2, 3, 4, 7, 8)))
    active = m if rng.integers(2) else int(rng.integers(1, m + 1))
    length = max(m, int(rng.choice((4, 8, 16, 32, 64)) + rng.choice((-1, 0, 1))))
    codec = str(rng.choice(("f32", "bf16", "fp16", "q4_g64", "fp8_e4m3fn")))
    d = 64 if codec == "q4_g64" else int(rng.choice((9, 11, 15, 16, 17, 31, 33)))
    blocks = ["conv", "gqa", "dot", "dense", "moe"]
    rng.shuffle(blocks)
    return _Inference(seed, m, active, length, d, int(rng.choice((3, 7, 9, 15, 17, 33, 65))),
                      int(rng.choice((17, 31, 33, 63, 65))), codec, int(rng.integers(1, 3)),
                      int(rng.integers(1, 5)), int(rng.integers(1, 4)),
                      tuple(blocks[:rng.integers(1, 5)]),
                      tuple(rule.name for rule in DEFAULT_FUSION_RULES if rng.integers(2)))


def _inference_model(c):
    from selkie.models.llama import _Decoder
    from selkie.models.qwen3 import _moe
    from selkie.models.qwen4 import _conv

    g = _Decoder(c.d, c.vocab, 1, c.length, c.m, "bf16", "fp8" if c.seed % 2 else "bf16", 1e-5)
    x = g.embed()
    with g.layer(0):
        y = g.linear("project", g.norm("norm", x, c.d), c.d, codec=c.codec)
        for block in c.blocks:
            if block == "conv":
                y = _conv(g, "local", y, c.d, 1 + c.seed % 2)
            elif block == "gqa":
                y = g.gqa(y, c.kv * c.ratio, c.kv, 4, 10000., 1., qk_norm=bool(c.seed % 2))
            elif block == "dot":
                score, = g.op("RowReduce", (x, y), (("score", 1, "f32"),),
                              monoid="dot", order="ordered")
                gate = g.act("gate", "sigmoid", 1, score, dtype="f32")
                y = g.act("gated", "mul", c.d, y, gate)
            elif block == "dense":
                y = g.swiglu(y, c.f)
            else:
                y = _moe(g, y, 4, c.k, c.f)
        x = g.act("residual", "add", c.d, x, y)
    return g.finish("fuzz", g.norm("final", x, c.d))


def _inference_data(c, model):
    from selkie.numeric import swar_e4m3fn_pack
    from selkie.pack import pack_q4_g64

    rng = np.random.default_rng(c.seed)
    weights = {}
    for pack in model.weight_packs:
        for w in pack.weights:
            data = rng.normal(0., .04, w.shape).astype("f4")
            if data.ndim == 1:
                data += 1.
            if w.codec == "q4_g64":
                data = pack_q4_g64(data)
            elif w.codec == "fp8_e4m3fn":
                data = swar_e4m3fn_pack(data)
            elif w.codec == "fp16":
                data = data.astype("f2")
            weights[w.name] = data

    # The host extension models control flow with a fixed successor prediction.
    # Give distinct tokens distinct residual features. Keep the random weights
    # so the logits (including nonwinning classes) still depend on the body.
    first = int(rng.integers(c.vocab - 2*c.m))
    tokens = first + np.arange(c.m, dtype=np.int32)
    columns = rng.choice(c.d, c.m, replace=False)
    weights["embed_tokens"][tokens, columns] += 4.
    weights["lm_head"][tokens + 1, columns] += 2.
    parents = np.arange(c.m) - 1
    if c.seed % 2:
        parents[1:] = rng.integers(np.arange(1, c.m))
    inputs = dict(tokens=tokens[None], active_M=c.active, position=c.length - c.m, ancestors=parents)
    return weights, inputs


def _bound_weights(compiled):
    """Read the real compiler bindings, including multi-plane and fused packs."""
    slices = {}
    for transform in compiled.graph.weight_transforms:
        start = 0
        for key, n in zip(transform.sources, transform.slice_extents, strict=True):
            slices[key] = slice(start, start + n)
            start += n
        assert start == transform.shape[0]

    result = {}
    views = set()
    types = {"bf16": "u2", "f32": "f4", "fp16": "f2", "fp8_e4m3fn": "u1"}
    for name, desc in compiled.weight_descs.items():
        planes = []
        for key in desc.slot_names:
            i = compiled.slot_ids[key]
            slot = compiled.slots[i]
            data = np.frombuffer(compiled.bindings[i][2], dtype=types.get(slot.dtype, slot.dtype))
            rows = data.reshape(slot.shape)
            extent = slices.get(name, slice(0, None))
            views.add((i, extent.start * rows.strides[0]))
            planes.append(rows[extent])
        result[name] = planes[0] if len(planes) == 1 else tuple(planes)
    # Every compute tape must consume these exact planes and fused row offsets.
    for kind, plans in compiled.named_plans.items():
        if kind != "target_commit":
            for plan in plans:
                assert views == {(b.slot_id, b.byte_offset) for e in plan.epochs for op in e.ops
                                 for b in getattr(op, "bindings", ()) if b.slot_id in compiled.bindings}
    return result


def _fused_outputs(graph, weights, inputs, state):
    """Evaluate each region through eval_op, exposing only its declared edges."""
    from selkie.numpy_ref import eval_op

    slots = {s.name: s for s in graph.model.state_slots}
    env = dict(inputs)
    observed = {}
    for region in graph.ops:
        local = {key: env[key] for key in region.inputs}
        bound = {key: weights[key] for key in region.weights}
        for node in region.ops:
            outputs = eval_op(node, local, bound, state, slots=slots,
                              schema_version=graph.model.schema_version)
            local.update(outputs)
            observed.update(outputs)
        env.update({t.name: local[t.name] for t in region.outputs})
    return observed


def _row_changes(inputs):
    # The second token range misses every proposed child of the root.
    tokens = inputs["tokens"]
    active = inputs["active_M"]
    for label, start, stop in (("future", 1, active), ("inactive", active, tokens.shape[1])):
        if start == stop:
            continue
        changed = tokens.copy()
        changed[:, start:stop] += tokens.shape[1]
        yield label, dict(inputs, tokens=changed)


def _inference_causality(inputs, evaluate, baseline):
    # Include intermediates so the readout cannot hide a leak. Future changes
    # reject all children, hence the committed state must match a root-only run.
    for label, data in _row_changes(inputs):
        outputs, state = evaluate(data)
        for key, value in baseline[0].items():
            rows = 1 if label == "future" else inputs["active_M"]
            if label == "inactive" and key == "output_ids":
                rows = value.shape[1]
            _close(outputs[key][:, :rows], value[:, :rows], f"{label} leaked into root {key}")
        if state and label == "future":
            committed = evaluate(dict(inputs, active_M=1))[1]
        else:
            committed = baseline[1]
        for key, value in committed.items():
            _close(state[key], value, f"{label} changed committed {key}")


# Computation required in each entry point exercised by the inference grammar.
# Exclude helper definitions, declarations and comments from these checks.
_METAL_MATH = {
    "embedding": ("rcb.tokens[", "table["), "rmsnorm": ("sqrt(simd_sum(",),
    "linear": ("fma(",), "fanout_linear": ("fma(",), "causal_conv": ("rcb.anc[", "fma("),
    "position_encode": ("rcb.row_pos[", "cos(", "sin("),
    "post_qkv_glue": ("float2(float(q_in[base+i]),float(q_in[base+j]))",
                      "float2(float(k_in[base+i]),float(k_in[base+j]))",
                      "q_out[base+i]=bfloat(bf16_fence(ab.x))", "q_out[base+j]=bfloat(bf16_fence(ab.y))"),
    "residual_rmsnorm": ("bf16_fence(float(x_in[base+i])+float(proj[base+i]))", "x_new[base+i]=r",
                         "ss+=float(r)*float(r)", "ss=simd_sum(ss)", "total=simd_sum(",
                         "rrms=rsqrt(total/float(D)+", "*rrms", "bf16_fence(v*(float(gamma[",
                         "y_norm[base+i]=y"),
    "quantize_pending_kv": ("float(k[i])", "float(v[i])"),
    "gqa": ("rcb.anc[", "fma(float(q[", "flash_weight(prob[", "simd_sum(mass)",
            "fma(prob[", "y+=acc;", "out[qbase+c]=bfloat(y);"),
    "reduce_dot": ("total+=float(src[", "*float(rhs["), "sigmoid": ("selkie_sigmoid(",),
    "mul": ("x*y",), "add": ("x+y",), "swiglu": ("selkie_glu(",),
    "dense_swiglu": ("fma(", "selkie_glu("), "router_logits": ("fma(",),
    "router": ("rank_score>", "exp("), "expert_swiglu": ("fma(", "selkie_glu("),
    "expert_reduce": ("fma(", "*float(probs["),
    "lm_head_panel": ("fma(", "simd_max("), "select_panel": ("simd_max(",),
    "lm_head_reduce": ("simd_min(", "simd_sum("), "select_reduce": ("simd_min(", "simd_sum("),
    "publish_predictions": ("ctrl->verify_preds[li]=predictions[li]",),
    "q4_accept_resolve": ("rcb.anc[", "ctrl->emitted_tokens["),
    "q4_validate_commit": ("ctrl->accept_path[", "rcb.anc["),
    "commit_conv_hist": ("ctrl->accept_path[", "rows0["),
    "commit_kv_linear": ("ctrl->accept_path[", "rows0[", "rows1["),
}


def _check_metal_kernel(kernel, bindings):
    name = kernel["name"]
    source = re.sub(r"//[^\n]*|/\*.*?\*/", "", kernel["source"], flags=re.S)
    _, entry, definition = source.partition(f"kernel void {name}(")
    signature, brace, body = definition.partition("{")
    assert entry and brace and "&rcb [[buffer(30)]]" in signature, name
    # Tape emits one entry at the end. A sibling or helper after its closing
    # brace must never supply a missing load, computation or store.
    depth = 1
    for match in re.finditer(r"[{}]", body):
        depth += 1 if match[0] == "{" else -1
        if depth == 0:
            assert not body[match.end():].strip(), name
            break
    assert depth == 0 and source.count("kernel void ") == 1, name
    code = "".join(body.split())
    op = name.removeprefix("selkie_")
    required = _METAL_MATH[op]
    if op == "post_qkv_glue":
        # Q and K must each rotate. The shared helper alone cannot prove either call.
        if code.count("if(p<R/2)ab=rotate_pair(ab,rcb.row_pos[row],p);") != 2:
            raise _Mismatch(f"Metal {name}", "missing Q or K rotation")
        if "uchar *pending_k" in signature:
            required += ("pending_k[dst+i]=pack_e4m3fn(bf16_fence(ab.x)*16.f)",
                         "pending_k[dst+j]=pack_e4m3fn(bf16_fence(ab.y)*16.f)",
                         "pending_v[dst+i]=pack_e4m3fn(float(v_in[base+i])*32.f)")
        else:
            required += ("pending_k[dst+i]=bfloat(bf16_fence(ab.x))",
                         "pending_k[dst+j]=bfloat(bf16_fence(ab.y))",
                         "pending_v[dst+i]=bfloat(bf16_fence(float(v_in[base+i])))")
    for fragment in required:
        if fragment not in code:
            raise _Mismatch(f"Metal {name}", f"missing computation {fragment}")

    params = re.findall(r"device (const )?\w+ \*(\w+) \[\[buffer\((\d+)\)\]\]", signature)
    words = set(re.findall(r"\b\w+\b", body))
    for (const, var, index), binding in zip(params, bindings, strict=True):
        assert int(index) == binding["arg_index"]
        assert bool(const) == (binding["access"] == "read")
        if var == "ctrl" and const:  # implicit ABI parameter even when unused
            continue
        assert var in words, (name, var)
        if not const and var != "ctrl":
            # Commit kernels first cast the byte slab to a typed state pointer.
            dst = "state" if var == "slab" else var
            stores = re.findall(rf"\b{dst}\s*\[[^;]+?\]\s*=(?!=)\s*([^;]+);", body)
            assert stores, (name, var)
            for rhs in stores:
                # A numeric literal inside a cast has no operand identifier.
                if not re.search(r"(?<![.\w])[A-Za-z_]\w*\b(?!\s*\()", rhs):
                    raise _Mismatch(f"Metal {name}", f"constant store to {var}: {rhs}")


def _check_metal_tape(tape, kernels, bucket):
    """Replay the logical arguments against the serialized Metal launch ABI."""
    launches = (op for epoch in bucket["epochs"] for op in epoch["ops"] if op["kind"] == "launch")
    assert tape.bucket == bucket["bucket_m"]
    for launch, (name, kid, grid, threads, args) in zip(launches, tape.ops, strict=True):
        assert (launch["kernel_id"], launch["grid"], launch["threads"]) == (kid, grid, threads)
        assert kernels[kid]["name"] == name and kernels[kid]["threads"] == threads
        bindings = launch["bindings"]
        _check_metal_kernel(kernels[kid], bindings)
        for index, (binding, (key, offset, access)) in enumerate(zip(bindings, args, strict=True)):
            slot = bucket["slots"][binding["slot_id"]]
            if key in tape.sizes:
                offset += tape.offsets[key]
                assert tape.offsets[key] + tape.sizes[key] <= slot["nbytes"]
                key = tape.scratch_slot(key)
            assert slot["name"] == key
            expected = dict(arg_index=index, slot_id=tape.ids[key], byte_offset=offset, access=access.value)
            if binding != expected:
                raise _Mismatch(f"Metal {name} binding {index}", f"{binding} != {expected}")


def _host_rounds(compiled, inputs, expected, tapes):
    from selkie.lower.execution_plan import make_rcb
    from selkie.tests.test_qwen4_direct_m4 import _HostOracle

    class CheckingHost(_HostOracle):
        def compile_program(self, kernels, buckets, mode):
            assert buckets.keys() == tapes.keys()
            for key, bucket in buckets.items():
                _check_metal_tape(tapes[key], kernels, bucket)
            return super().compile_program(kernels, buckets, mode)

    runner = compiled.runner(ext=CheckingHost())
    width = compiled.execution_plan.bucket_m
    active = inputs["active_M"]

    def submit(data):
        # Exercise the real ABI's stale-tail discard before dispatch. The live
        # runner accepts only active tokens, and rejects noncanonical padding.
        control = make_rcb(active_M=active, bucket_M=width, tokens=tuple(map(int, data["tokens"][0])),
                           anc=tuple(map(int, data["ancestors"])))
        with runner.open_episode() as ep:
            if data["position"]:
                ep.prefill([0] * data["position"])
            result = (ep.step_ar(control.tokens[0]) if width == 1 else
                      ep.step_vacr(control.tokens[:active], parents=control.anc[:active]))
            assert ep.pos == data["position"] + len(result.emitted_tokens)
        assert runner.wipe_receipt.verified_zero
        return result.emitted_tokens, control

    emitted, control = submit(inputs)
    accepted = expected["output_ids"][0]
    assert emitted == tuple(accepted[accepted >= 0])
    assert submit(inputs) == (emitted, control)
    for label, data in _row_changes(inputs):
        changed, other = submit(data)
        if label == "inactive":
            assert (changed, other) == (emitted, control)
        else:
            assert changed == emitted[:1]


def _run_inference(c):
    from selkie import (compile_model_metal4, eval_numpy_outputs, fuse_model, lower_model,
                        verify_static_isolation, verify_fused_graph, verify_model_spec, verify_plan)
    from selkie.backends.metal4.registry import register_epoch_pass
    from selkie.tests.test_models_m2 import _empty

    tapes = {}

    def capture(epochs, ctx):
        # Journaled AR uses the verify-and-commit emitter with a single row.
        tapes["target_ar" if ctx.bucket == 1 else ctx.kind, ctx.bucket] = ctx.tape
        return epochs

    model = _inference_model(c)
    verify_model_spec(model)
    plan = lower_model(model)
    verify_plan(plan)
    verify_static_isolation(model, plan)
    graph = fuse_model(model, enabled_rules=c.rules)
    verify_fused_graph(graph)
    weights, inputs = _inference_data(c, model)
    compiled = compile_model_metal4(model, enabled_rules=c.rules, ar_inplace=False,
                                    weights=weights, buckets=(1 if c.m == 1 else 4 if c.m <= 4 else 8,),
                                    registry=register_epoch_pass("capture", capture))
    assert compiled.graph.ops == graph.ops
    names = tuple(t.name for op in model.ops for t in op.outputs)

    def evaluate(data):
        state = _empty(model)
        _, outputs = eval_numpy_outputs(model, weights, data, state, extra_outputs=names)
        return outputs, state

    bound = _bound_weights(compiled)

    def fused(data):
        state = _empty(model)
        return _fused_outputs(graph, bound, data, state), state

    expected, state = evaluate(inputs)
    _compare_cpu_projection(model, weights, inputs, expected)
    for label, execute in (("replay", evaluate), ("fused", fused)):
        actual, actual_state = execute(inputs)
        # eval_op computes each region's unmasked intermediate rows. Only
        # active rows may contribute to exported predictions and the commit.
        rows = c.active if label == "fused" else c.m
        for key in names:
            _close(actual[key][:, :rows], expected[key][:, :rows], f"{label} {key}")
        for key, value in state.items():
            _close(actual_state[key], value, f"{label} state {key}")
        _inference_causality(inputs, execute, (actual, actual_state))

    _host_rounds(compiled, inputs, expected, tapes)


@pytest.mark.parametrize("seed", _SEEDS)
def test_inference_graph(seed):
    _check(_inference_case(seed), _run_inference)


@pytest.mark.parametrize("whole_body", (True, False))
def test_inference_rejects_constant_metal_attention(monkeypatch, whole_body):
    from selkie.backends.metal4.qwen4_kernels import Tape

    emit = Tape.emit

    def corrupt(tape, name, grid, threads, args, body, *rest, **kwargs):
        if name == "selkie_gqa":
            body = ("out[li]=bfloat(42.f);" if whole_body else
                    body.replace("out[qbase+c]=bfloat(y);", "out[qbase+c]=bfloat(42.f);"))
        return emit(tape, name, grid, threads, args, body, *rest, **kwargs)

    # Corrupt before hashing, so all artifact and plan digests remain valid.
    monkeypatch.setattr(Tape, "emit", corrupt)
    c = _Inference(0, 3, 2, 3, 8, 1, 17, "f32", 1, 1, 1, ("gqa",), ())
    with pytest.raises(_Mismatch, match="Metal selkie_gqa"):
        _check(c, _run_inference)


@pytest.mark.parametrize("kernel,expr", [
    ("post_qkv_glue", "rotate_pair(ab, rcb.row_pos[row], p)"),
    ("residual_rmsnorm", "float(r)*float(r)"),
])
def test_inference_rejects_broken_metal_glue(monkeypatch, kernel, expr):
    from selkie.backends.metal4.qwen4_kernels import Tape

    emit = Tape.emit

    def corrupt(tape, name, grid, threads, args, body, *rest, **kwargs):
        if name == kernel:
            body = body.replace(expr, "0.f", 1)
        return emit(tape, name, grid, threads, args, body, *rest, **kwargs)

    monkeypatch.setattr(Tape, "emit", corrupt)
    c = _Inference(0, 3, 2, 3, 8, 1, 17, "f32", 1, 1, 1, ("gqa",), ())
    with pytest.raises(_Mismatch, match=f"Metal {kernel}"):
        _run_inference(c)


def test_inference_rejects_wrong_metal_offset(monkeypatch):
    from selkie.backends.metal4 import runner

    serialize = runner._op_spec

    def wrong_offset(op, *args, **kwargs):
        spec = serialize(op, *args, **kwargs)
        if op.op_id.startswith("selkie_gqa_"):
            # Redirect the query to the beginning of the same scratch arena
            # after plan verification. The resulting range is still in bounds.
            assert spec["bindings"][0]["byte_offset"] > 0
            spec["bindings"][0]["byte_offset"] = 0
        return spec

    monkeypatch.setattr(runner, "_op_spec", wrong_offset)
    c = _Inference(0, 3, 2, 3, 8, 1, 17, "f32", 1, 1, 1, ("gqa",), ())
    with pytest.raises(_Mismatch, match="Metal selkie_gqa binding 0"):
        _check(c, _run_inference)


def test_inference_future_leak_control(monkeypatch):
    from selkie import numpy_ref

    attention = numpy_ref._attention

    def leaky(*args):
        out = attention(*args)
        if out.shape[1] > 1:
            out[:, 0] += out[:, 1]
        return out

    monkeypatch.setattr(numpy_ref, "_attention", leaky)
    c = _Inference(0, 3, 2, 3, 8, 1, 17, "f32", 1, 1, 1, ("gqa",), ())
    with pytest.raises(_Mismatch, match="future leaked into root l0.attn"):
        _check(c, _run_inference)
