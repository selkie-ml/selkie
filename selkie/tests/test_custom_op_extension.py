"""A third-party projection plugin implemented using only public APIs."""
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from selkie import (
    CustomOpCost, CustomOpExtension, ModelRegistry, OpKind, OpNode,
    StaticIsolationPolicy, StaticIsolationProof, VerificationError, cli, emit_custom_op,
    lower_model, registry, verify_plan, verify_static_isolation,
)
from selkie.autodiff import kernel_numpy, vjp_numpy
from selkie.model_sim import simulate_model
from selkie.models.llama import decoder_fixture
from selkie.numcheck import AtomicPolicy, CaseSpec, default_registry
from selkie.numcheck.runner import run_suite
from selkie.numpy_ref import eval_op
from selkie.sim import SelkieSim
from selkie.target import SYNTHETIC_M5U_PROFILE
from selkie.train_sim import TrainingConfig, simulate_training

NAME = "demo.gated_proj"
BACKENDS = ("metal4", "cuda_cute", "tpu_pallas", "cpu_sme", "apple_ane", "rocm_hip")


def model(gate=.5, layers=1):
    spec = decoder_fixture(width=64, layers=layers, max_len=16, max_verify_m=2)
    visits = []
    for visit in spec.visits:
        first, linear, *rest = visit.ops
        node = OpNode.custom(linear.op_id, NAME, linear.inputs, linear.outputs,
                             weights=linear.weights, attrs={"gate": gate})
        visits.append(replace(visit, ops=(first, node, *rest)))
    return replace(spec, visits=tuple(visits)), visits[0].ops[1]


def forward(xs, ws, attrs):
    return attrs["gate"] * (xs[0] @ ws[0].T)


def vjp(xs, ws, attrs, seeds):
    dy = attrs["gate"] * seeds[0]
    x, w = xs[0], ws[0]
    return dy @ w, dy.reshape(-1, len(w)).T @ x.reshape(-1, w.shape[1])


def numerical_case():
    def inputs(seed, shape, lanes):
        rng = np.random.default_rng(seed)
        return {"x": rng.normal(size=(3, 4)), "w": rng.normal(size=(2, 4))}, {}

    return CaseSpec(NAME, "dense", AtomicPolicy.DETERMINISTIC, ("forward", "poison"), (),
                    inputs, lambda: lambda a: {"y": forward((a["x"],), (a["w"],), {"gate": .5})},
                    lambda: lambda a: {"y": np.einsum("ij,kj->ik", a["x"], a["w"]) / 2})


def plugin(log, latency=1000.):
    def schema(node, spec):
        attrs = dict(node.attrs)
        return (attrs.keys() == {"gate", "op_type"} and type(attrs["gate"]) is float
                and len(node.outputs) == len(node.inputs) == len(node.weights) == 1
                and node.outputs[0].shape[-1] == spec.d_model)

    def verify(node, spec):
        if not 0 < dict(node.attrs)["gate"] <= 1:
            raise VerificationError("invalid gate")

    def cost(node, *, rows, context, backward, profile):
        log.append((rows, context, backward))
        return CustomOpCost(rows * (16384 if backward else 8192), 8192, rows * 128, latency)

    return CustomOpExtension(NAME, schema, verify, cost, forward, vjp, numerical_case,
                             {b: lambda node, *, b=b: (b, node.op_id) for b in BACKENDS})


def test_discovery_and_immutable_registration(monkeypatch, capsys):
    ext = plugin([])
    base = ModelRegistry()

    def points(*, group):
        assert group == "selkie.plugins"
        return [SimpleNamespace(name="demo", load=lambda: lambda r: r.register_custom_op(ext))]

    monkeypatch.setattr(registry.metadata, "entry_points", points)
    loaded = base.load_entry_point_plugins()
    assert base.list_custom_ops() == () and loaded.list_custom_ops() == (NAME,)
    assert loaded.get_custom_op(NAME) is ext
    with pytest.raises(ValueError, match="Duplicate"):
        loaded.register_custom_op(ext)
    mutable = dict(ext.emitters)
    frozen = replace(ext, emitters=mutable)
    mutable.clear()
    assert tuple(frozen.emitters) == BACKENDS
    with pytest.raises(TypeError):
        ext.emitters["metal4"] = None
    with pytest.raises(TypeError):
        replace(ext, schema=None)
    with pytest.raises(ValueError):
        replace(ext, op_type=" ")
    with pytest.raises(TypeError):
        replace(ext, verify=123)
    assert cli.main(["numcheck", "--list", "--plugins"]) == 0
    assert NAME in capsys.readouterr().out


def test_custom_isolation():
    spec, node = model()
    registered = ModelRegistry().register_custom_op(plugin([]))
    assert node.attrs == (("gate", .5), ("op_type", NAME))
    with pytest.raises(VerificationError, match="Unregistered"):
        verify_static_isolation(spec)
    with pytest.raises(VerificationError, match="rejected"):
        verify_static_isolation(model("bad")[0], registry=registered)
    with pytest.raises(VerificationError, match="invalid gate"):
        verify_static_isolation(model(-1.)[0], registry=registered)
    visit, = spec.visits
    first, _, *rest = visit.ops
    for bad in (replace(node, attrs=(("gate", .5),)),
                replace(node, attrs=node.attrs[::-1]),
                replace(node, attrs=node.attrs + (("callback", forward),)),
                replace(node, state_reads=(spec.state_slots[0].name,))):
        unsafe = replace(spec, visits=(replace(visit, ops=(first, bad, *rest)),))
        with pytest.raises(VerificationError):
            verify_static_isolation(unsafe, registry=registered)
    with pytest.raises(VerificationError, match="excluded"):
        verify_static_isolation(spec, registry=registered, policy=StaticIsolationPolicy(frozenset()))
    policy = StaticIsolationPolicy(frozenset({NAME}))
    plan = lower_model(spec, registry=registered)
    proof = verify_static_isolation(spec, plan, registry=registered, policy=policy)
    assert isinstance(proof, StaticIsolationProof) and proof.causal_active_m_closed
    assert proof == verify_plan(plan, registry=registered)
    with pytest.raises(VerificationError, match="wipe"):
        verify_static_isolation(spec, replace(plan, wipe_manifest=()), registry=registered)


def test_custom_costs():
    calls = []
    spec, node = model()
    profile = SYNTHETIC_M5U_PROFILE
    registered = ModelRegistry().register_custom_op(plugin(calls))
    other = ModelRegistry().register_custom_op(plugin([], latency=2000.))
    sim = SelkieSim(profile)
    priced = sim.op_cost(node, rows=2, context=8, registry=registered)
    assert priced.dram_bytes == 8448 and priced.serial_us == 1000
    report = simulate_model(spec, profile, m=2, ctx=8, registry=registered)
    slow = simulate_model(spec, profile, m=2, ctx=8, registry=other)
    assert slow.gpu_ms_per_round - report.gpu_ms_per_round == pytest.approx(1.)
    assert calls.count((2, 8, False)) == 2
    cfg = TrainingConfig(seq_len=8, remat_policy="none")
    train = simulate_training(spec, profile, cfg, registry=registered)
    assert (8, 8, False) in calls and (8, 8, True) in calls
    assert train.fwd_flops >= 8 * 8192 and train.bwd_flops >= 8 * 16384
    assert min(train.fwd_ms, train.bwd_ms) >= 1.
    missing = ModelRegistry().register_custom_op(replace(plugin([]), cost_model=None))
    with pytest.raises(ValueError, match="cost_model"):
        simulate_model(spec, profile, ctx=8, registry=missing)
    with pytest.raises(ValueError, match="cost_model"):
        simulate_training(spec, profile, cfg, registry=missing)
    with pytest.raises(ValueError, match="cost_model"):
        sim.op_cost(node, registry=missing)


def test_reference_vjp_and_numerical_runner():
    _, node = model()
    registered = ModelRegistry().register_custom_op(plugin([]))
    rng = np.random.default_rng(4)
    x = rng.normal(size=(1, 2, 64))
    w = rng.normal(size=(64, 64))
    out = eval_op(node, {node.inputs[0]: x}, {node.weights[0]: w}, registry=registered)
    np.testing.assert_allclose(out[node.outputs[0].name], .5 * (x @ w.T), rtol=.005)

    def project(x, w):
        return kernel_numpy(OpKind.CustomOp, (x,), (w,), node.attrs, registry=registered)[0]

    seed = rng.normal(size=x.shape)
    y, grads = vjp_numpy(project, x, w, cotangent=seed)
    np.testing.assert_allclose(y, .5 * (x @ w.T))
    for i, grad in enumerate(grads):
        direction = rng.normal(size=grad.shape)
        def objective(step):
            args = [x, w]
            args[i] = args[i] + step * direction
            return np.sum(project(*args).data * seed)
        numerical = (objective(1e-5) - objective(-1e-5)) / 2e-5
        assert np.sum(direction * grad) == pytest.approx(numerical, abs=1e-7)
    assert NAME not in default_registry().list_cases()
    result = run_suite(registry=registered, ops=(NAME,))
    assert result.ok and result.cases[0]["name"] == NAME


@pytest.mark.parametrize("backend", BACKENDS)
def test_backend_dispatch(backend):
    _, node = model()
    registered = ModelRegistry().register_custom_op(plugin([]))
    if backend == "rocm_hip":
        emitted = emit_custom_op(node, backend, registry=registered)
    else:
        module = import_module("selkie.backends." + backend)
        emitted = module.emit_custom_op(node, registry=registered)
    assert emitted == (backend, node.op_id)
    with pytest.raises(ValueError, match="missing_backend"):
        emit_custom_op(node, "missing_backend", registry=registered)


def test_full_decoder_and_training():
    from selkie.autodiff import build_training_graph, eval_training_step_numpy
    from selkie.dsl import ObservableContract
    from selkie.lower.causal_slice import specialize_causal_slice
    from selkie.lower.fusion import fuse_model, verify_fused_graph
    from selkie.numpy_ref import eval_numpy_outputs
    from selkie.verifier import verify_causal_slice_soundness

    spec, node = model()
    registered = ModelRegistry().register_custom_op(plugin([]))
    graph = fuse_model(spec, registry=registered)
    verify_fused_graph(graph, registry=registered)
    contract = ObservableContract("prefill_for_decode", 2)
    plan = specialize_causal_slice(spec, contract, registry=registered)
    verify_causal_slice_soundness(spec, plan, contract, plan.certificate, registry=registered)
    rng = np.random.default_rng(51)
    weights = {w.name: rng.normal(0., .045, w.shape).astype("f4")
               for pack in spec.weight_packs for w in pack.weights}
    inputs = dict(tokens=np.array([[4, 6]], np.int32), position=0, ancestors=np.array([-1, 0]), active_M=2)
    state = {slot.name: np.zeros(slot.shape, np.float32 if slot.dtype == "bf16" else slot.dtype)
             for slot in spec.state_slots if slot.lifetime == "episode"}
    _, extra = eval_numpy_outputs(spec, weights, inputs, state, registry=registered,
                                  extra_outputs=("logits",))
    assert np.isfinite(extra["logits"]).all()
    tape = build_training_graph(spec, seq_len=2, registry=registered)
    loss, grads = eval_training_step_numpy(tape, weights, np.array([[4, 6]]), np.array([[5, 3]]),
                                           registry=registered)
    assert np.isfinite(loss) and np.linalg.norm(grads[node.weights[0]]) > 0


def test_metal_tape_and_execution_plan_policy():
    from selkie import verify_execution_plan_static_isolation
    from selkie.backends.metal4 import compile_model_metal4
    from selkie.dsl import DeploymentOverlay
    from selkie.lower.dsl import lower_overlay_to_target

    def metal(node, ctx):
        weight, = ctx.weight_args(node.weights[0])
        ctx.tape.emit("demo_projection", (1, ctx.bucket, 1), (64, 1, 1),
                      [("x", "bfloat", node.inputs[0]), ("w", "bfloat", weight),
                       ("y", "bfloat", node.outputs[0].name, True)], f"""
            if (tg.y >= M) return;
            float acc = 0;
            for (uint i = 0; i < 64; i++)
                acc += float(x[tg.y * 64 + i]) * float(w[li * 64 + i]);
            y[tg.y * 64 + li] = bfloat(acc * {ctx.attrs(node)['gate']}f);
        """)

    spec, _ = model()
    ext = replace(plugin([]), emitters={"metal4": metal})
    registered = ModelRegistry().register_custom_op(ext)
    compiled = compile_model_metal4(spec, custom_registry=registered)
    assert any(k.entry_name == "demo_projection" for k in compiled.execution_plan.kernels)
    symbolic = lower_overlay_to_target(spec, DeploymentOverlay(), SYNTHETIC_M5U_PROFILE,
                                       ctx=8, registry=registered).execution_plan
    verify_execution_plan_static_isolation(symbolic, registry=registered)
    with pytest.raises(VerificationError, match="excluded"):
        verify_execution_plan_static_isolation(symbolic, registry=registered,
                                               policy=StaticIsolationPolicy(frozenset()))


def test_missing_execution_hooks():
    _, node = model()
    x, w = np.ones((1, 2, 64)), np.eye(64)
    for hook in ("numpy_ref", "autodiff_vjp"):
        registered = ModelRegistry().register_custom_op(replace(plugin([]), **{hook: None}))
        with pytest.raises(ValueError, match=hook):
            kernel_numpy(node.op, (x,), (w,), node.attrs, registry=registered)


@pytest.mark.parametrize("target", [SYNTHETIC_M5U_PROFILE, "tpu_v6e_1"], ids=["gpu", "tpu"])
def test_custom_costs_respect_call_site(target):
    spec, first = model(layers=2)
    ext = plugin([])

    def cost(node, **kwargs):
        base = ext.cost_model(node, **kwargs)
        return base if node.op_id == first.op_id else replace(base, latency_us=3000.)

    uniform = ModelRegistry().register_custom_op(ext)
    per_site = ModelRegistry().register_custom_op(replace(ext, cost_model=cost))
    baseline = simulate_model(spec, target, m=2, ctx=8, registry=uniform)
    changed = simulate_model(spec, target, m=2, ctx=8, registry=per_site)
    assert changed.gpu_ms_per_round - baseline.gpu_ms_per_round == pytest.approx(2.)
