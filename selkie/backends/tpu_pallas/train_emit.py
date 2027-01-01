"""Lower immutable training tapes to JAX. Planning needs no accelerator SDK."""
import ast
from dataclasses import asdict
import inspect
import sys

from selkie.autodiff import (
    RematPlan, ShardingPlan, TrainingGraph, _CONTROLS, _PE6_COEFFS, _weight_roots,
    _validate_remat_receipt, _verify_commit_inputs, default_protected_remat_ops, verify_training_graph,
)
from selkie.lower.sharding import valid as valid_sharding
from selkie.ops import OpKind
from selkie.train_sim import _graph_fingerprint, _layout, _Ref
from .kernels.flash_attn_train import flash_attn_train, flash_train_live_bytes


def _partition(shape, bucket, plan):
    """Keep single PE6 matrices whole unless TP reduces the short Gram."""
    if min(plan.tp, plan.ep, plan.fsdp, plan.dp, plan.pp, plan.cp) < 1:
        raise ValueError("mesh dimensions must be positive")
    axes = [None] * len(shape)
    if bucket == "split256_banks":
        if shape[0] % plan.ep:
            raise ValueError("expert count must be divisible by ep")
        if plan.ep > 1:
            axes[0] = "ep"
    elif bucket == "muon_2d":
        # The global contraction on the long axis reduces partial Grams.
        if plan.tp > 1 and plan.pe6_sharding_mode == "gram_allreduce":
            long = int(shape[1] > shape[0])
            if shape[long] % plan.tp:
                raise ValueError("PE6 long axis must be divisible by tp")
            axes[long] = "tp"
    elif len(shape) == 2:
        if plan.fsdp > 1 and shape[0] % plan.fsdp == 0:
            axes[0] = "fsdp"
        if plan.tp > 1 and shape[1] % plan.tp == 0:
            axes[1] = "tp"
    return tuple(axes)


def sharding_spec_for_param(name, shape, sharding: ShardingPlan) -> tuple[str | None, ...]:
    if name.split(".")[-1] in ("embedding", "embed_tokens", "lm_head", "logits") or ".ple.table." in name:
        return _partition(shape, "adam_nowd", sharding)
    return _partition(shape, _default_bucket(name, shape, "four_clock"), sharding)


def build_jax_sharding_rules(graph: TrainingGraph, sharding: ShardingPlan) -> dict[str, tuple[str | None, ...]]:
    """Use canonical optimizer membership even for aliased or repacked weights."""
    groups = {k: g.bucket for g in graph.optimizer_groups for k in g.weights}
    return {w.name: _partition(w.shape, groups[w.name], sharding) for w in graph.canonical_weights}


def _inventory(graph):
    roots = _weight_roots(graph.spec)
    down = {roots[op.weights[1]] for op in graph.forward_ops if op.op.value == "GroupedMoE"}
    buckets = {key: group.bucket for group in graph.optimizer_groups for key in group.weights}
    return {w.name: (w.shape, buckets[w.name], w.name in down, w.repack_role == "embedding")
            for w in graph.canonical_weights}


_VALID_REMAT_ACTIONS = frozenset({"keep", "remat_once_transient", "revolve_drop"})


def _normalize_remat_action(action) -> str:
    raw = action.value if hasattr(action, "value") else action
    if not isinstance(raw, str):
        raise ValueError(f"unsupported JAX RematAction {action!r}")
    norm = raw.lower()
    if norm == "offload_staged" or norm not in _VALID_REMAT_ACTIONS:
        raise ValueError(f"unsupported JAX RematAction {action!r}")
    return norm


def _validate_op_actions(remat, protected, selected, owners):
    raw_actions = getattr(remat, "op_actions", None)
    if not raw_actions:
        return
    items = raw_actions.items() if hasattr(raw_actions, "items") else raw_actions
    seen = set()
    for target, action in items:
        norm = _normalize_remat_action(action)
        if target not in owners or target in seen:
            raise ValueError(f"unknown or duplicate remat owner {target!r}")
        seen.add(target)
        if target in protected and norm in ("remat_once_transient", "revolve_drop"):
            raise ValueError(f"cannot replay protected training operation {target!r} via {norm}")
        if target in selected and norm == "keep":
            raise ValueError(f"conflicting remat action 'keep' for recomputed operation {target!r}")
        if norm == "revolve_drop" or (norm != "keep" and target not in selected):
            raise ValueError(f"unsupported or unselected replay for {target!r}")


def _replay_ranges(graph, remat, sharding):
    if not remat:
        return (), ()
    if getattr(remat, "revolve_actions", ()):
        raise ValueError("JAX training does not support Revolve schedules")
    fingerprint = getattr(remat, "graph_fingerprint", "")
    if fingerprint and (
        remat.graph_fingerprint != _graph_fingerprint(_Ref(graph))
        or (remat.batch_size, remat.seq_len) != (graph.batch_size, graph.seq_len)
        or remat.sharding != sharding
    ):
        raise ValueError("checkpoint plan does not match the training graph, dimensions or sharding")
    selected = set(getattr(remat, "recompute_op_ids", ()))
    metadata = dict(getattr(remat, "segments", ()))
    protected = set(default_protected_remat_ops(graph))
    commits = [op for op in graph.forward_ops if op.op is OpKind.KVQuantCommit]
    _verify_commit_inputs(graph, [op for op in commits if op.op_id in selected], metadata)
    protected.update(op.op_id for op in commits if op.op_id not in selected)
    if selected & protected:
        raise ValueError("cannot replay protected training operations")
    _validate_op_actions(remat, protected, selected, {op.op_id for op in graph.forward_ops})
    indices = {i for i, op in enumerate(graph.forward_ops) if op.op_id in selected}
    if len(indices) != len(selected):
        raise ValueError("remat plan references an unknown operation")
    # Explicit op-only plans predate the planner's half-open replay ranges.
    ranges = metadata.get("ranges", tuple((i, i + 1) for i in sorted(indices)))
    end = 0
    safe = []
    for start, stop in ranges:
        if not end <= start < stop <= len(graph.forward_ops) or indices.isdisjoint(range(start, stop)):
            raise ValueError("invalid remat region")
        # JAX rematerializes whole regions, including unnamed private residuals.
        left = start
        for i in range(start, stop + 1):
            if i == stop or graph.forward_ops[i].op_id in protected:
                if not indices.isdisjoint(range(left, i)):
                    safe.append((left, i))
                left = i + 1
        indices.difference_update(range(start, stop))
        end = stop
    if indices:
        raise ValueError("recomputed operation outside remat regions")
    _validate_remat_receipt(graph, remat)
    if fingerprint:
        producers = {t.name: i for i, op in enumerate(graph.forward_ops) for t in op.outputs}
        for i, op in enumerate(graph.forward_ops):
            if op.op is OpKind.GroupedMoE and op.inputs[0] not in remat.checkpoint_tensors:
                if not any(left <= producers[op.inputs[0]] < i < right for left, right in safe):
                    raise ValueError("missing MoE input checkpoint across protected region")
    return tuple(safe), getattr(remat, "checkpoint_tensors", ())


def _validate_placement(plan):
    if plan.pp != 1 or plan.offload_ema_to_host:
        raise ValueError("pipeline parallelism and EMA host offload are unsupported by the JAX step")
    if plan.fsdp > 1 and (plan.zero_stage != 3 or not plan.hoist_loop_fsdp):
        raise ValueError("JAX FSDP requires ZeRO stage 3 with hoisted gathers")


def _program(graph, remat, sharding, arch):
    verify_training_graph(graph)
    sharding = _layout(graph, sharding)
    _validate_placement(sharding)
    if not valid_sharding(graph, sharding):
        raise ValueError("invalid training graph sharding")
    if arch not in ("v5e", "v6e"):
        raise ValueError("expected v5e or v6e")
    roots = _weight_roots(graph.spec)
    ranges, checkpoints = _replay_ranges(graph, remat, sharding)
    recompute_pair_raw = getattr(remat, "recompute_pair_ops", None) if remat else None
    recompute_pair_ops = frozenset(recompute_pair_raw) if recompute_pair_raw is not None else None
    features = None
    available = {"tokens", "labels", "position", "ancestors", "active_M", "features"}
    shapes = {t.name: t.shape for op in graph.forward_ops for t in op.outputs}
    tape = []
    for op in graph.forward_ops:
        attrs = dict(op.attrs)
        if op.op.value == "GQAAttention" and sharding.cp > 1:
            attrs["context_parallel"] = True
        if op.op.value == "GroupedMoE" and recompute_pair_ops is not None:
            attrs["recompute_pair"] = op.op_id in recompute_pair_ops
            if getattr(remat, "graph_fingerprint", "") and not attrs["recompute_pair"]:
                attrs.setdefault("pair_dtype", "bf16")
        if not available.issuperset(op.inputs):
            raise ValueError(f"unsupported JAX training input for {op.op.value}")
        if "features" in op.inputs:
            if op.op.value != "RMSNorm":
                raise ValueError("unsupported external feature consumer")
            features = (graph.batch_size, graph.seq_len, attrs["dim"])
        if op.op.value == "RecurrentCell" and attrs["kind"] != "gru":
            raise ValueError("JAX recurrent training requires GRU")
        if op.op.value == "GatedLowRankMix" and attrs["act"] not in ("sigmoid", "silu", "tanh", "signed_sqrt"):
            raise ValueError(f"unsupported JAX GatedLowRankMix activation {attrs['act']!r}")
        outputs = tuple(t.name for t in op.outputs)
        available.update(outputs)
        shape = op.outputs[0].shape
        if op.op.value == "RowReduce":
            if attrs["monoid"] != "dot":
                raise ValueError(f"unsupported JAX RowReduce monoid {attrs['monoid']!r}")
            row = shapes.get(op.inputs[0])
            if not row or row != shapes.get(op.inputs[1]):
                raise ValueError("RowReduce dot requires matching feature rows")
            if shape != row[:-1]:
                if shape[:-1] != row[:-1] or row[-1] % shape[-1]:
                    raise ValueError("invalid RowReduce dot grouping")
                attrs["width"] = shape[-1]
        elif shape:
            attrs["width"] = shape[-1]
        tape.append((op.op.value, op.inputs, tuple(roots[k] for k in op.weights), outputs, attrs))
    return dict(arch=arch, model=graph.spec.name, shape=(graph.batch_size, graph.seq_len),
                vocab=graph.spec.vocab, features=features, fjepa="fjepa" in graph.loss.aux_losses,
                ignore_index=graph.loss.ignore_index, routing_eos=graph.spec.eos_token_id,
                ranges=ranges, checkpoints=checkpoints,
                tape=tape, inventory=_inventory(graph), optimizer=asdict(graph.opt),
                axes=build_jax_sharding_rules(graph, sharding),
                mesh={k: getattr(sharding, k) for k in ("dp", "fsdp", "tp", "ep", "pp", "cp")})


def build_jax_training_step(graph: TrainingGraph, remat: RematPlan, sharding: ShardingPlan,
                            *, arch="v6e", interpret=True, mesh=None, return_counts=False,
                            router_prices=None, use_flash_train="auto"):
    """Build step(params, tokens, labels, features=None, *, fjepa=None).

    The step returns loss and gradients, plus detached expert mass when
    return_counts=True. Pass FJEPAStep or a mapping of its fields (for JIT).
    Pass router_prices as a mapping of checkpoint balancer.bias names to
    frozen expert vectors. Omitting the mapping initializes prices to zero.
    Auto selects fast 512x512 attention for eligible v6e device steps.
    use_flash_train=True selects compensated BF16. Pass "bf16_fast" for
    single-pass BF16 or "fp32" for the strict dot path.
    """
    return _build_step(_program(graph, remat, sharding, arch), interpret, mesh, return_counts,
                       router_prices, use_flash_train=use_flash_train)


def hybrid_optimizer_step_jax(params, grads, opt_state, opt_cfg, counts=None, *,
                                graph=None, loss=0., lr=None, mesh=None, sharding=None):
    """Functional FP32 master update. Supply graph for exact repack roles and ties."""
    if graph is not None:
        verify_training_graph(graph)
    inventory = _inventory(graph) if graph is not None else None
    axes = {}
    if sharding is not None:
        if graph is not None:
            sharding = _layout(graph, sharding)
        _validate_placement(sharding)
        mesh = _resolve_mesh(asdict(sharding), mesh)
        axes = (build_jax_sharding_rules(graph, sharding) if graph is not None else
                {k: sharding_spec_for_param(k, w.shape, sharding) for k, w in params.items()})
    return _optimizer(params, grads, opt_state, opt_cfg, counts, inventory, loss, lr, mesh, axes)


def emit_jax_training_module(graph: TrainingGraph, remat: RematPlan, sharding: ShardingPlan,
                             *, arch="v6e") -> str:
    """Freeze only primitive tape data and the runtime, with no Selkie dependency."""
    program = _program(graph, remat, sharding, arch)
    module = inspect.getsource(sys.modules[__name__])
    runtime = module[module.index("\n# Standalone runtime\n"):]
    source = f'''"""Standalone JAX training module."""
_PE6_COEFFS = {_PE6_COEFFS!r}
_CONTROLS = {_CONTROLS!r}
PROGRAM = {program!r}
{inspect.getsource(flash_train_live_bytes)}
{inspect.getsource(flash_attn_train)}
{runtime}

def build_jax_training_step(*, interpret=True, mesh=None, return_counts=False, router_prices=None,
                            use_flash_train="auto"):
    return _build_step(PROGRAM, interpret, mesh, return_counts, router_prices,
                       use_flash_train=use_flash_train)


def HybridOptimizer(params, grads, opt_state=None, counts=None, *, loss=0., lr=None, mesh=None):
    return _optimizer(params, grads, opt_state, SimpleNamespace(**PROGRAM["optimizer"]),
                      counts, PROGRAM["inventory"], loss, lr,
                      _resolve_mesh(PROGRAM["mesh"], mesh), PROGRAM["axes"])


def train_step(params, tokens, labels, opt_state=None, counts=None, *, features=None,
               fjepa=None, interpret=True, mesh=None, router_prices=None, use_flash_train="auto"):
    """Use the last accepted update for phase and caller-supplied lagged whitening."""
    if PROGRAM["fjepa"]:
        fjepa = _fjepa_inputs(fjepa)
        fjepa.setdefault("completed", (opt_state or {{}}).get("step", 0))
    step = build_jax_training_step(interpret=interpret, mesh=mesh, return_counts=counts is None,
                                   router_prices=router_prices, use_flash_train=use_flash_train)
    loss, grads, *measured = step(params, tokens, labels, features, fjepa=fjepa)
    if counts is None:
        counts = measured[0]
    updated, state, metrics = HybridOptimizer(params, grads, opt_state, counts, loss=loss, mesh=mesh)
    return loss, updated, state, metrics
'''
    ast.parse(source)
    return source


# Standalone runtime
from dataclasses import fields, is_dataclass
from functools import partial
import math
from types import SimpleNamespace

import numpy as np


def _default_bucket(name, shape, kind, tower=False):
    key = "." + name
    nowd = len(shape) < 2 or key.endswith((".tok_emb.weight", ".lm_head.weight", ".bias",
                                          ".z_jepa", "_dz_q", "_dz_k", "_dz_v"))
    if kind != "adamw":
        if len(shape) == 3 and key.endswith((".gate_up", ".gu", ".down", ".gate_up_proj", ".down_proj")):
            return "split256_banks"
        if len(shape) == 2 and 1 not in shape and not nowd and not (
                kind == "four_clock" and (tower or key.endswith(_CONTROLS))):
            return "muon_2d"
    return "adam_nowd" if nowd else "adam_decay"


def pe6_orthogonalize_jax(x, *, steps=6):
    """Evaluate the quintic on the short Gram in FP32, independently per block."""
    import jax.numpy as jnp

    x = jnp.asarray(x, jnp.float32)
    if x.ndim < 2 or steps not in range(1, 7):
        raise ValueError("invalid PE6 dimensions or steps")
    tall = x.shape[-2] >= x.shape[-1]
    if tall:
        x = x.swapaxes(-1, -2)
    x = _pe6_short_gram(x, steps, lambda value: value)
    return x.swapaxes(-1, -2) if tall else x


def _pe6_short_gram(x, steps, reduce):
    import jax.numpy as jnp

    norm = jnp.sqrt(reduce(jnp.sum(x*x, axis=(-2, -1), keepdims=True)))
    x = jnp.where(jnp.isfinite(norm), x / (1.01 * norm + 1e-7), 0.)
    for a, b, c in _PE6_COEFFS[:steps]:
        gram = reduce(x @ x.swapaxes(-1, -2))
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x


def _tp_pe6(x, steps, mesh, axes):
    """Sum the global norm and every short Gram before applying the polynomial."""
    import jax
    from jax.sharding import PartitionSpec

    spec = PartitionSpec(*axes)

    @jax.shard_map(mesh=mesh, in_specs=spec, out_specs=spec)
    def local(panel):
        transpose = axes[0] == "tp"
        y = _pe6_short_gram(panel.T if transpose else panel, steps, lambda z: jax.lax.psum(z, "tp"))
        return y.T if transpose else y

    return local(x)


def _optimizer(params, grads, state, opt, counts, inventory, loss, lr, mesh, axes):
    import jax
    import jax.numpy as jnp

    if isinstance(opt, dict):
        opt = SimpleNamespace(**opt)
    if inventory is None:
        tower = any("byte_tower." in k for k in params)
        inventory = {k: (x.shape, _default_bucket(k, x.shape, opt.kind, tower and k.startswith("io.")),
                         k.endswith(("down", "down_proj")), k.endswith("tok_emb.weight"))
                     for k, x in params.items()}
    shapes = {k: meta[0] for k, meta in inventory.items()}
    if any({k: x.shape for k, x in tree.items()} != shapes for tree in (params, grads)):
        raise ValueError("parameter or gradient inventory mismatch")
    state = state or {}
    step = jnp.asarray(state.get("step", 0))
    if step.ndim or not jnp.issubdtype(step.dtype, jnp.integer):
        raise ValueError("expected a scalar integer optimizer step")
    lr = jnp.asarray(opt.lr if lr is None else lr, jnp.float32)
    norm = jnp.sqrt(sum(jnp.sum(jnp.square(jnp.asarray(g, jnp.float32))) for g in grads.values()))
    scale = jnp.minimum(1., opt.max_norm / jnp.maximum(norm, 1e-6))
    finite = jnp.isfinite(norm) & jnp.isfinite(loss) & jnp.isfinite(lr) & (step >= 0)
    finite &= step < jnp.asarray(jnp.iinfo(step.dtype).max, step.dtype)
    alpha = 5 * jnp.sqrt(jnp.clip(opt.lr / jnp.maximum(lr, 1e-8), 1., 10.)) / (step + 11.)
    phase = jnp.minimum(1., step / opt.fourclock_breakin) if opt.fourclock_breakin else 1.
    phi = .5 * (1 + jnp.cos(jnp.pi * phase))
    ema = tuple({} for _ in range(opt.ema_poles))
    old_ema = state.get("ema", (params,) * opt.ema_poles)
    result, moments, variance = {}, {}, {}
    old_m, old_v = {}, {}
    for key, (shape, bucket, down, embedding) in inventory.items():
        w = jnp.asarray(params[key], jnp.float32)
        g = jnp.asarray(grads[key], jnp.float32) * scale
        m = old_m[key] = state.get("m", {}).get(key, jnp.zeros_like(w))
        rate = lr / math.sqrt(3) if key.startswith("loop.") else lr
        if embedding:
            rate *= opt.emb_lr_scale
        if opt.mup_width_scale and key.endswith(".query.weight"):
            rate *= math.sqrt(512 / shape[-1])
        if opt.mup_width_scale and key.endswith((".gate_proj.weight", ".gate_proj.bias")):
            rate *= 512 / shapes[key.rsplit(".", 1)[0] + ".weight"][-1]
        active = True
        if bucket == "split256_banks":
            c = counts
            if isinstance(c, dict):
                c = c.get(key, c.get(key.rpartition(".")[0]))
            if c is None:
                raise ValueError(f"missing routing counts for {key}")
            c = jnp.asarray(c)
            if c.shape != (shape[0],):
                raise ValueError("expected one count per expert")
            finite &= jnp.all(jnp.isfinite(c))
            active = (c >= .25)[:, None, None]
            rate *= 1 - .75 * phi
            g = g * active
            m = m * jnp.where(active, opt.beta_muon, 1 - .1 * phi) + g
            u = g + opt.beta_muon * m
            blocks = u.swapaxes(1, 2) if down else u.reshape(2 * shape[0], shape[1] // 2, shape[2])
            u = pe6_orthogonalize_jax(blocks, steps=opt.pe6_steps)
            u = u.swapaxes(1, 2) if down else u.reshape(shape)
            width = shape[1] if down else shape[2]
            factor = math.sqrt(width / 512) if opt.mup_width_scale else 1.
            new = w * (1 - rate * opt.weight_decay) - rate * (factor if down else 1 / factor) * u
            new = jnp.where(active, new, w)
        elif bucket == "muon_2d":
            m = opt.beta_muon * m + g
            direction = g + opt.beta_muon * m
            if "tp" in axes.get(key, ()):
                u = _tp_pe6(direction, opt.pe6_steps, mesh, axes[key])
            else:
                u = pe6_orthogonalize_jax(direction, steps=opt.pe6_steps)
            axis = -1 if shape[0] >= shape[1] else -2
            v = old_v[key] = state.get("v", {}).get(key, jnp.zeros(max(shape), w.dtype))
            variance[key] = .95 * v + .05 * jnp.mean(u * u, axis=axis)
            u /= jnp.expand_dims(jnp.sqrt(variance[key]) + opt.eps, axis)
            u *= math.sqrt(shape[0]) / jnp.maximum(jnp.linalg.norm(u), opt.eps)
            new = w * (1 - rate * opt.weight_decay) - rate * u
        else:
            v = old_v[key] = state.get("v", {}).get(key, jnp.zeros_like(w))
            m = opt.beta1 * m + (1 - opt.beta1) * g
            variance[key] = opt.beta2 * v + (1 - opt.beta2) * g**2
            u = (m / (1 - opt.beta1**(step + 1))) / (
                jnp.sqrt(variance[key] / (1 - opt.beta2**(step + 1))) + opt.eps)
            wd = 0. if bucket == "adam_nowd" else opt.weight_decay
            new = w * (1 - rate * wd) - rate * u
        result[key], moments[key] = new, m
        for i, pole in enumerate(ema):
            prev = old_ema[i][key]
            pole[key] = prev + jnp.minimum(1., alpha / (1 + 2 * i)) * active * (new - prev)
    candidate = dict(step=step + 1, m=moments, v=variance, ema=ema)
    prior = dict(step=step, m=old_m, v=old_v, ema=old_ema)
    for x in jax.tree.leaves((result, candidate)):
        finite &= jnp.all(jnp.isfinite(x))
    # Even the initial rejected step has a complete, JIT-stable state tree.
    updated, committed = jax.tree.map(lambda new, old: jnp.where(finite, new, old),
                                      (result, candidate), (params, prior))
    return updated, committed, dict(finite=finite, grad_norm=norm, grad_scale=scale)


def _resolve_mesh(config, mesh):
    import jax
    from jax.sharding import Mesh

    dims = {k: config[k] for k in ("dp", "fsdp", "tp", "ep", "pp", "cp") if config[k] > 1}
    if mesh is None and dims:
        size = math.prod(dims.values())
        if len(jax.devices()) < size:
            raise ValueError("insufficient devices for the requested mesh")
        mesh = Mesh(np.array(jax.devices()[:size]).reshape(tuple(dims.values())), tuple(dims))
    if mesh is not None and {k: size for k, size in mesh.shape.items() if size > 1} != dims:
        raise ValueError("mesh and sharding plan disagree")
    return mesh


def _fjepa_inputs(step):
    """Copy step metadata without mutating or retaining any caller state."""
    if step is None:
        return {}
    if is_dataclass(step):
        step = {f.name: getattr(step, f.name) for f in fields(step)}
    allowed = {"completed", "phase", "basis", "zca_mean", "zca_mat", "next_tags", "history", "docs", "scale"}
    if set(step) - allowed:
        raise ValueError("unknown F-JEPA step input")
    return {k: v for k, v in step.items() if v is not None}


def _can_fuse_rms_norm(entry):
    kind, args, params, names, attrs = entry
    if kind != "RMSNorm" or len(args) != 1 or len(params) != 1 or len(names) != 1:
        return False
    if (attrs.get("rot128", False) or attrs.get("gate") not in (None, "", "none")
            or attrs.get("scale_offset", 0.) != 0. or attrs.get("bf16_before_scale", False)
            or attrs.get("defer_peak", False) or attrs.get("per_head", False)
            or attrs.get("protected", False)):
        return False
    group_size = attrs.get("group_size")
    if group_size not in (None, 0, attrs.get("dim")):
        return False
    return attrs.get("eps", 1e-6) > 0


def _can_fuse_rms_linear(rms_entry, lin_entry, use_count, outputs, keep):
    mid = rms_entry[3][0]
    kind, args, params, names, attrs = lin_entry
    if kind != "Linear" or len(args) != 1 or args[0] != mid or len(params) != 1 or len(names) != 1:
        return False
    if mid in outputs or mid in keep or use_count.get(mid, 0) != 1:
        return False
    if (attrs.get("rot128", False) or attrs.get("bias", False) or attrs.get("softcap", 0.)
            or attrs.get("protected", False) or len(attrs.get("segments", ())) > 1):
        return False
    return True


def _can_fuse_swiglu_after_linear(lin_entry, act_entry, use_count, outputs, keep):
    mid = lin_entry[3][0]
    kind, args, params, names, attrs = act_entry
    if (kind != "ElementwiseAct" or attrs.get("op") != "swiglu"
            or len(args) != 1 or args[0] != mid or len(params) != 0 or len(names) != 1):
        return False
    if mid in outputs or mid in keep or use_count.get(mid, 0) != 1:
        return False
    return not attrs.get("protected", False)


def _match_fused_region_ops(tape, outputs, keep):
    """Match contiguous single-consumer RMSNorm->Linear and RMSNorm->GateUp->SwiGLU chains."""
    use_count = {}
    for op in tape:
        for arg in op[1]:
            use_count[arg] = use_count.get(arg, 0) + 1
    out_set = set(outputs)
    keep_set = set(keep)
    items = []
    i = 0
    n = len(tape)
    while i < n:
        op = tape[i]
        if i + 1 < n and _can_fuse_rms_norm(op) and _can_fuse_rms_linear(op, tape[i + 1], use_count, out_set, keep_set):
            if i + 2 < n and _can_fuse_swiglu_after_linear(tape[i + 1], tape[i + 2], use_count, out_set, keep_set):
                items.append(("rms_gate_up_swiglu", (op, tape[i + 1], tape[i + 2])))
                i += 3
                continue
            items.append(("rms_linear", (op, tape[i + 1])))
            i += 2
            continue
        items.append(("op", op))
        i += 1
    return tuple(items)


def _region(tape, outputs, keep, interpret, remat):
    """Make just the live-ins operands so internal activations can be discarded."""
    import jax
    import jax.numpy as jnp
    from jax.ad_checkpoint import checkpoint_name

    produced = {k for op in tape for k in op[3]}
    inputs = tuple(dict.fromkeys(k for op in tape for k in op[1] if k not in produced))
    keys = tuple(dict.fromkeys(k for op in tape for k in op[2]))
    plan = _match_fused_region_ops(tape, outputs, keep)

    def _store_value(values, name, y):
        values[name] = checkpoint_name(y, name) if remat and name in keep and y is not None else y

    def _run_fused_rms_linear(values, weights, rms_op, lin_op):
        x = values[rms_op[1][0]]
        norm_w = weights[rms_op[2][0]]
        proj_w = weights[lin_op[2][0]]
        dtypes = (getattr(x, "dtype", None), getattr(norm_w, "dtype", None), getattr(proj_w, "dtype", None))
        all_bf16 = jnp.bfloat16 != jnp.float32 and all(dt == jnp.bfloat16 for dt in dtypes)
        uniform_fp = len(set(dtypes)) == 1 and dtypes[0] in (jnp.float32, jnp.float64)
        if (getattr(norm_w, "ndim", 0) != 1 or norm_w.shape[0] != x.shape[-1]
                or getattr(proj_w, "ndim", 0) != 2 or proj_w.shape[1] != x.shape[-1]
                or not (all_bf16 or uniform_fp)):
            mid = _run_op(rms_op[0], rms_op[4], rms_op[1], rms_op[3], interpret, (x,), (norm_w,))
            return _run_op(lin_op[0], lin_op[4], lin_op[1], lin_op[3], interpret, (mid,), (proj_w,))
        return rms_projection_vjp(
            x, norm_w, proj_w, eps=rms_op[4].get("eps", 1e-6), interpret=interpret,
            fused_epilogue=True, bf16_matmul=all_bf16, native_bf16=all_bf16,
        )

    def _run_fused_rms_gate_up_swiglu(values, weights, rms_op, lin_op, act_op):
        x = values[rms_op[1][0]]
        norm_w = weights[rms_op[2][0]]
        proj_w = weights[lin_op[2][0]]
        dtypes = (getattr(x, "dtype", None), getattr(norm_w, "dtype", None), getattr(proj_w, "dtype", None))
        all_bf16 = jnp.bfloat16 != jnp.float32 and all(dt == jnp.bfloat16 for dt in dtypes)
        uniform_fp = len(set(dtypes)) == 1 and dtypes[0] in (jnp.float32, jnp.float64)
        if (getattr(norm_w, "ndim", 0) != 1 or norm_w.shape[0] != x.shape[-1]
                or getattr(proj_w, "ndim", 0) != 2
                or proj_w.shape[0] % 2 or proj_w.shape[1] != x.shape[-1]
                or not (all_bf16 or uniform_fp)):
            mid = _run_op(rms_op[0], rms_op[4], rms_op[1], rms_op[3], interpret, (x,), (norm_w,))
            pair = _run_op(lin_op[0], lin_op[4], lin_op[1], lin_op[3], interpret, (mid,), (proj_w,))
            return _run_op(act_op[0], act_op[4], act_op[1], act_op[3], interpret, (pair,), ())
        return fused_rms_gate_up_swiglu_vjp(
            x, norm_w, proj_w, eps=rms_op[4].get("eps", 1e-6),
            gate_cap=act_op[4].get("gate_cap") or 0.,
            up_cap=act_op[4].get("up_cap") or 0.,
            bf16_matmul=all_bf16, recompute_pair=False, native_bf16=all_bf16,
        )

    def execute(xs, ws, fjepa, return_counts, live_tokens):
        values = dict(zip(inputs, xs))
        weights = dict(zip(keys, ws))
        counts = {}
        for tag, payload in plan:
            if tag == "rms_linear":
                rms_op, lin_op = payload
                _store_value(values, lin_op[3][0], _run_fused_rms_linear(values, weights, rms_op, lin_op))
                continue
            if tag == "rms_gate_up_swiglu":
                rms_op, lin_op, act_op = payload
                _store_value(values, act_op[3][0],
                             _run_fused_rms_gate_up_swiglu(values, weights, rms_op, lin_op, act_op))
                continue
            kind, args, params, names, attrs = payload
            operands = tuple(values[k] for k in args)
            result = _run_op(kind, attrs, args, names, interpret,
                             operands, tuple(weights[k] for k in params), fjepa, live_tokens)
            if return_counts and kind == "GroupedMoE":
                ids, gates = operands[1:3]
                weights_mass = jnp.where(
                    live_tokens[..., None],
                    jax.lax.stop_gradient(jnp.asarray(gates, jnp.float32)),
                    0.,
                )
                mass = jnp.bincount(ids.ravel(), weights=weights_mass.ravel(),
                                    length=attrs["E"])
                for key in params[:2]:
                    counts[key] = counts.get(key, 0.) + mass
            for name, y in zip(names, result if isinstance(result, tuple) else (result,), strict=True):
                _store_value(values, name, y)
        return tuple(values[k] for k in outputs), counts

    if remat:
        policy = jax.checkpoint_policies.save_only_these_names(*keep.intersection(produced))
        execute = jax.remat(execute, policy=policy, static_argnums=(3,))
    return execute, inputs, keys, outputs


def _signed_ids(ids):
    """Widen narrow IDs before comparisons, keeping oversized unsigned IDs invalid."""
    import jax.numpy as jnp

    bounds = jnp.iinfo(jnp.int32)
    source = jnp.iinfo(ids.dtype)
    # In 32-bit mode even the first JAX operation can truncate a host int64.
    if isinstance(ids, (np.ndarray, np.generic)):
        if source.max > bounds.max:
            ids = np.minimum(ids, bounds.max)
        if source.min < bounds.min:
            ids = np.maximum(ids, bounds.min)
        return jnp.asarray(ids, dtype=jnp.int32)
    if source.max > bounds.max:
        ids = jnp.minimum(ids, bounds.max)
    if source.min < bounds.min:
        ids = jnp.maximum(ids, bounds.min)
    return ids.astype(jnp.int32)


def _build_step(program, interpret, mesh, return_counts=False, router_prices=None, *,
                use_flash_train="auto"):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec

    mesh = _resolve_mesh(program["mesh"], mesh)
    placements = {}
    gathers = {}
    if mesh is not None:
        for k, axes in program["axes"].items():
            placements[k] = NamedSharding(mesh, PartitionSpec(*axes))
            if "fsdp" in axes:
                compute = tuple(None if axis == "fsdp" else axis for axis in axes)
                gathers[k] = NamedSharding(mesh, PartitionSpec(*compute))
    if router_prices:
        raise ValueError("external router prices are unsupported")
    tape = [(*op[:4], dict(op[4], use_flash_train=use_flash_train, arch=program["arch"]))
            if op[0] == "GQAAttention" else op for op in program["tape"]]
    last = {k: i for i, op in enumerate(tape) for k in op[1]}
    last["loss"] = len(tape)
    keep = set(program["checkpoints"])
    regions = []
    start = 0
    for left, right in (*program["ranges"], (len(tape), len(tape))):
        for i, j, remat in ((start, left, False), (left, right, True)):
            if i < j:
                outputs = tuple(k for op in tape[i:j] for k in op[3] if last.get(k, -1) >= j)
                regions.append(_region(tape[i:j], outputs, keep, interpret, remat))
        start = right
    b, t = program["shape"]

    def objective(params, tokens, labels, features, fjepa, collect):
        if tokens.shape != (b, t) or labels.shape != (b, t):
            raise ValueError("tokens and labels must match the training graph")
        if not jnp.issubdtype(tokens.dtype, jnp.integer):
            raise ValueError("expected integer token IDs")
        if not jnp.issubdtype(labels.dtype, jnp.integer):
            raise ValueError("expected integer labels")
        tokens, labels = _signed_ids(tokens), _signed_ids(labels)
        if getattr(features, "shape", None) != program["features"]:
            raise ValueError("external features must match the training graph")
        if {k: x.shape for k, x in params.items()} != {k: v[0] for k, v in program["inventory"].items()}:
            raise ValueError("expected all canonical parameters")
        # One gather per canonical weight, outside the rematerialized visits.
        weights = dict(params)
        for k, layout in gathers.items():
            weights[k] = jax.lax.with_sharding_constraint(weights[k], layout)
        # Use an in-bounds sentinel for every lookup, including the byte tower
        # and PLE. A poisoned loss rejects the entire update even on ignored rows.
        valid = (tokens >= 0) & (tokens < program["vocab"])
        live_tokens = valid & (labels != program["ignore_index"])
        if program["routing_eos"] is not None:
            live_tokens &= tokens != program["routing_eos"]
        values = dict(tokens=jnp.where(valid, tokens, 0), labels=labels, features=features,
                      position=jnp.zeros(b, jnp.int32),
                      ancestors=jnp.broadcast_to(jnp.arange(t) - 1, (b, t)), active_M=jnp.full((b,), t))
        counts = {}
        for execute, inputs, keys, outputs in regions:
            results, mass = execute(tuple(values[k] for k in inputs), tuple(weights[k] for k in keys),
                                    fjepa if "loss" in outputs else None, collect, live_tokens)
            values.update(zip(outputs, results, strict=True))
            for key, value in mass.items():
                counts[key] = counts.get(key, 0.) + value
        return jnp.where(jnp.all(valid), values["loss"], jnp.nan), counts

    step = jax.value_and_grad(objective, has_aux=True)
    if mesh is not None:
        data = tuple(k for k in ("dp", "fsdp", "ep") if program["mesh"][k] > 1)
        batch = NamedSharding(mesh, PartitionSpec(data or None, "cp" if program["mesh"]["cp"] > 1 else None))
        step = jax.jit(step, static_argnums=(5,),
                       in_shardings=(placements, batch, batch, batch if program["features"] else None, None),
                       out_shardings=(NamedSharding(mesh, PartitionSpec()), placements))

    def run(params, tokens, labels, features=None, *, fjepa=None, return_counts=return_counts):
        if fjepa is not None and not program["fjepa"]:
            raise ValueError("expected an F-JEPA graph")
        if isinstance(tokens, np.ndarray) and tokens.dtype.kind in "iu":
            tokens = _signed_ids(tokens)
        if isinstance(labels, np.ndarray) and labels.dtype.kind in "iu":
            labels = _signed_ids(labels)
        (loss, counts), grads = step(params, tokens, labels, features, _fjepa_inputs(fjepa), return_counts)
        return (loss, grads, counts) if return_counts else (loss, grads)

    return run


def _unit_rms(x, eps=1e-6):
    return x * ((x * x).mean(-1, keepdims=True) + eps) ** -.5


def _native_rms_linear(x, scale, weight, eps):
    # Keep the ordinary BF16 operations (including their JAX pullbacks) in
    # the fused region. Widening before the square changes the projection.
    return (_unit_rms(x, eps) * scale) @ weight.T


def _swiglu(g, u, gate_cap, up_cap):
    import jax
    import jax.numpy as jnp

    ga = gate_cap * jnp.tanh(g / gate_cap) if gate_cap else g
    ua = up_cap * jnp.tanh(u / up_cap) if up_cap else u
    return ga * jax.nn.sigmoid(g) * ua


def _rotate(x):
    import jax.numpy as jnp

    masks = np.array([0x81c3725b, 0x45ab239d, 0x0379cae5, 0x9bd10687], np.uint32)
    bits = masks >> np.arange(32, dtype=np.uint32)[:, None]
    sign = 1 - 2. * (bits.reshape(128) & 1)
    y = x
    for stride in (1, 2, 4, 8, 16, 32, 64):
        pair = y.reshape(-1, 2, stride)
        a, b = pair[:, 0], pair[:, 1]
        y = jnp.stack((a + b, a - b), 1)
    return (y.reshape(-1, 128) * jnp.asarray(sign / math.sqrt(128), x.dtype)).reshape(x.shape)


def _rope_tables(pos, d, theta, scaling):
    import jax.numpy as jnp

    freq = theta ** (-jnp.arange(0, d, 2) / d)
    if isinstance(scaling, tuple):
        factor, low, high, context = scaling
        ramp = jnp.clip((context * freq / (2 * math.pi) - low) / (high - low), 0., 1.)
        freq *= ramp + (1 - ramp) / factor
    else:
        freq /= scaling
    phase = pos[..., None] * freq
    return jnp.cos(phase), jnp.sin(phase)


def precompute_rope_tables(t, d, theta=10000., scaling=1.):
    """One [T,D/2] cosine/sine pair shared by Q, K and their transposes."""
    import jax.numpy as jnp

    if t < 1 or d < 2 or d % 2:
        raise ValueError("expected positive length and even rotary width")
    return _rope_tables(jnp.arange(t, dtype=jnp.float32), d, theta, scaling)


def _rotary(x, pos, d, theta=10000., scaling=1., interleaved=False, *, inverse=False):
    import jax.numpy as jnp

    c, s = _rope_tables(pos[..., None], d, theta, scaling)
    if inverse:
        s = -s
    if interleaved:
        u, v = x[..., :d:2], x[..., 1:d:2]
        y = jnp.stack((u*c - v*s, u*s + v*c), -1).reshape(*x.shape[:-1], d)
        return jnp.concatenate((y, x[..., d:]), -1)
    u, v = x[..., :d//2], x[..., d//2:d]
    return jnp.concatenate((u*c - v*s, u*s + v*c, x[..., d:]), -1)


def rope_neox_pallas(x, cos, sin, *, inverse=False, interpret=False,
                     interleaved=False, use_pallas=True, tile=128):
    """Rotate [...,T,H,D] or flattened [B*T,H,D] using fixed tables."""
    import jax
    import jax.numpy as jnp

    t, half = cos.shape
    d = 2*half
    if (x.ndim < 3 or sin.shape != cos.shape or not t or not half
            or d > x.shape[-1] or x.shape[-3] % t):
        raise ValueError("incompatible rotary tables, sequence or head width")
    h = x.shape[-2]
    if not (use_pallas and not interleaved and d == x.shape[-1] == 128
            and tile in (64, 128, 256) and t % tile == 0 and h in (8, 16, 32)
            and x.dtype in (jnp.float32, jnp.bfloat16)):
        a = x.reshape(-1, t, h, x.shape[-1])
        c, s = cos[:, None], sin[:, None]
        if inverse:
            s = -s
        if interleaved:
            u, v = a[..., :d:2], a[..., 1:d:2]
        else:
            u, v = a[..., :half], a[..., half:d]
        y = jnp.stack((u*c - v*s, u*s + v*c), -1 if interleaved else -2)
        y = y.reshape(*a.shape[:-1], d)
        if d < x.shape[-1]:
            y = jnp.concatenate((y, a[..., d:]), -1)
        return y.astype(x.dtype).reshape(x.shape)

    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    # Full 128-lane moves avoid materializing either 64-lane half in HBM.
    def kernel(src, cr, sr, dest):
        a = src[...].astype(jnp.float32)
        other = pltpu.roll(a, 64, axis=2)
        s = sr[...][:, None, :]
        dest[...] = (a * cr[...][:, None, :] + other * (-s if inverse else s)).astype(x.dtype)

    a = x.reshape(-1, t, h, d)
    spec = pl.BlockSpec((None, tile, h, d), lambda b, i: (b, i, 0, 0))
    trig = pl.BlockSpec((tile, d), lambda b, i: (i, 0))
    c = jnp.concatenate((cos, cos), -1).astype(jnp.float32)
    s = jnp.concatenate((-sin, sin), -1).astype(jnp.float32)
    return pl.pallas_call(
        kernel, grid=(len(a), t//tile), in_specs=(spec, trig, trig), out_specs=spec,
        out_shape=jax.ShapeDtypeStruct(a.shape, x.dtype), interpret=interpret,
        name="rope_neox_bwd" if inverse else "rope_neox_fwd",
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
    )(a, c, s).reshape(x.shape)


def fused_rope_vjp(x, cos, sin, **opts):
    """Transpose the fixed rotation by negating sine, saving no activations."""
    import jax

    def rotate(a, c, s):
        return rope_neox_pallas(a, c, s, **opts)

    def backward(tables, dy):
        return rope_neox_pallas(dy, *tables, inverse=True, **opts), None, None

    apply = jax.custom_vjp(rotate)
    apply.defvjp(lambda a, c, s: (rotate(a, c, s), (c, s)), backward)
    return apply(x, cos, sin)


def _conv_train(x, ws, a, dynamic=None):
    import jax
    import jax.numpy as jnp

    if len(ws) not in (1, 2):
        raise ValueError("expected convolution taps and optional bias")
    taps = ws[0]
    if taps.ndim == 3:
        taps = taps[:, 0, :].T
    n = a.get("taps", len(taps))
    if len(taps) != n:
        taps = taps.T
    if taps.shape != (n, x.shape[-1]):
        raise ValueError("invalid convolution tap dimensions")
    if dynamic is not None:
        extra = dynamic.reshape(*x.shape[:2], -1, n).swapaxes(-1, -2)
        groups = jnp.arange(x.shape[-1]) * extra.shape[-1] // x.shape[-1]
        taps = taps + extra[..., groups]
    lag = jnp.arange(n) * a.get("dilation", 1)
    if a.get("tap_order") == "chronological":
        lag = lag[::-1]
    i = jnp.arange(x.shape[1])[:, None] - lag
    y = (x[:, i.clip(0)] * (i >= 0)[..., None] * taps).sum(-2)
    if len(ws) > 1:
        y += ws[1]
    if a.get("res"):
        y = (x + y) / math.sqrt(1 + n * (2 if dynamic is not None else 1))
    return jax.nn.silu(y) if a.get("act") == "silu" else y


def _window_gqa(q, k, v, heads, window, tile, *, remat=True, bf16_matmul=False):
    """Map chronological queries over local KV halos, optionally replaying blocks in reverse AD."""
    import jax
    import jax.numpy as jnp

    b, h, t, d = q.shape
    tile = min(tile, t // 2)
    tail = -t % tile
    halo = window - 1
    span = tile + halo

    def pad(x, left):
        return jnp.pad(x, ((0, 0), (0, 0), (left, tail), (0, 0)))

    q, k, v = pad(q, 0), pad(k, halo), pad(v, halo)
    lane = jnp.arange(span)
    lag = jnp.arange(tile)[:, None] + halo - lane
    band = (lag >= 0) & (lag < window)

    def dot(lhs, rhs):
        if not bf16_matmul:
            return lhs @ rhs
        return jax.lax.dot_general(
            lhs.astype(jnp.bfloat16), rhs.astype(jnp.bfloat16),
            (((3,), (2,)), ((0, 1), (0, 1))),
            precision=jax.lax.Precision.DEFAULT, preferred_element_type=jnp.float32)

    def block(start):
        query = jax.lax.dynamic_slice_in_dim(q, start, tile, axis=2)
        key, value = (jax.lax.dynamic_slice_in_dim(x, start, span, axis=2)[:, heads]
                      for x in (k, v))
        live = band & (lane + start >= halo)
        # Keep both contractions and their transposes free of masked NaNs.
        # A genuinely selected bad token still poisons the corresponding row.
        valid = jnp.all(jnp.isfinite(key) & jnp.isfinite(value), axis=-1)
        bad = jnp.any(live & ~valid[..., None, :], axis=-1)
        key = jnp.where(valid[..., None], key, 0.)
        value = jnp.where(valid[..., None], value, 0.)
        scores = dot(query, key.swapaxes(-2, -1)) / math.sqrt(d)
        probs = jax.nn.softmax(jnp.where(live, scores, -jnp.inf))
        result = dot(probs, value)
        return jnp.where(bad[..., None], jnp.nan, result)

    y = jax.lax.map(jax.checkpoint(block) if remat else block, jnp.arange(0, t, tile))
    return y.transpose(1, 0, 3, 2, 4).reshape(b, t + tail, h*d)[:, :t]


def _gqa(xs, a, mask=True, *, bounded=True, q_tile=256, remat=True, bf16_matmul=False,
         use_flash_train="auto", k_tile=128, interpret=False, arch="v6e", native_bf16=False):
    import jax
    import jax.numpy as jnp

    b, t = xs[0].shape[:2]
    h, d = a["H"], a["HD"]
    q, k, v = (y.reshape(b, t, -1, d).swapaxes(1, 2) for y in xs[:3])
    heads = jnp.arange(h) // (h // a["KV"])
    window = a.get("window")
    auto = use_flash_train in (None, "auto")
    if auto:
        use_flash_train = (arch == "v6e" and not interpret and t >= 512 and bounded
                           and (not window or type(window) is int and window > 0)
                           and flash_train_live_bytes(512, 512, d) < 48 << 20)
    if (use_flash_train and mask is True and not any(a.get(key) for key in
            ("rel", "sinks", "o_gate", "context_parallel"))
            and all(x.dtype in (jnp.float32, jnp.bfloat16) for x in (q, k, v))):
        if auto:
            q_tile, k_tile, bf16_matmul = 512, 512, "bf16_fast"
        elif isinstance(use_flash_train, str):
            bf16_matmul = use_flash_train
        y = flash_attn_train(q, k, v, window=window or None, q_tile=q_tile, k_tile=k_tile,
                             interpret=interpret, bf16_matmul=bf16_matmul,
                             **({"native_bf16": True} if native_bf16 else {}))
        return y.swapaxes(1, 2).reshape(b, t, h*d)
    if (bounded and mask is True and type(window) is int and 0 < window < t
            and not any(a.get(key) for key in ("rel", "sinks", "o_gate", "context_parallel"))):
        if type(q_tile) is not int or q_tile < 1:
            raise ValueError("expected a positive query tile")
        return _window_gqa(q, k, v, heads, window, q_tile, remat=remat, bf16_matmul=bf16_matmul)
    pos = jnp.arange(t)
    lag = pos[:, None] - pos
    scores = (q @ k[:, heads].swapaxes(-2, -1)) / math.sqrt(d)
    count = sum(bool(a.get(key)) for key in ("rel", "sinks", "o_gate"))
    extra = iter(xs[len(xs)-count:])
    if a.get("rel"):
        rel = next(extra).reshape(b, t, h, -1).swapaxes(1, 2)
        scores += rel[:, :, pos[:, None], lag.clip(0, rel.shape[-1]-1)] * (lag < rel.shape[-1])
    live = (lag >= 0) & (lag < (a.get("window") or t)) & mask
    scores = jnp.where(jnp.broadcast_to(live, (b, t, t))[:, None], scores, -jnp.inf)
    if a.get("sinks"):
        scores = jnp.concatenate((scores, next(extra).swapaxes(1, 2)[..., None]), -1)
    y = (jax.nn.softmax(scores)[..., :t] @ v[:, heads]).swapaxes(1, 2).reshape(b, t, -1)
    return y * jax.nn.sigmoid(next(extra)) if a.get("o_gate") else y


# Custom derivatives

def _training_panel(name, fn, *arrays, interpret):
    """Run a pointwise expression on 8 x 128 VMEM panels with a padded tail."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    x = arrays[0]
    panels = (x.size + 1023) // 1024

    def pack(a):
        flat = jnp.broadcast_to(a, x.shape).reshape(-1)
        return jnp.pad(flat, (0, panels * 1024 - x.size)).reshape(-1, 128)

    def kernel(*refs):
        *inputs, output = refs
        output[...] = fn(*(ref[...] for ref in inputs))

    spec = pl.BlockSpec((8, 128), lambda i: (i, 0), memory_space=pltpu.VMEM)
    tile = pl.pallas_call(
        kernel, name=name, grid=(panels,), interpret=interpret,
        in_specs=(spec,) * len(arrays), out_specs=spec,
        out_shape=jax.ShapeDtypeStruct((8 * panels, 128), x.dtype),
    )
    return tile(*(pack(a) for a in arrays)).reshape(-1)[:x.size].reshape(x.shape)


def _training_arrays(*args):
    """Accumulate reduced-precision operands in FP32, preserving FP64 audit inputs."""
    import jax.numpy as jnp

    dtype = jnp.result_type(jnp.float32, *args)
    return tuple(jnp.asarray(a, dtype) for a in args)


def _softcap_slope(z, limit):
    import jax.numpy as jnp

    if not limit:
        return z, 1.
    u = jnp.tanh(z / limit)
    return limit * u, 1 - u * u


def fused_swiglu_bwd(gate, up, dh, *, gate_cap=0., up_cap=0.):
    """Differentiate cap(gate) * sigmoid(gate) * cap(up) without a saved activation."""
    import jax

    gate, up, dh = _training_arrays(gate, up, dh)
    sig = jax.nn.sigmoid(gate)
    a, da = _softcap_slope(gate, gate_cap)
    b, db = _softcap_slope(up, up_cap)
    return dh * b * sig * (da + a * (1 - sig)), dh * a * sig * db


def _swiglu_bwd_pallas(gate, up, dh, *, gate_cap=0., up_cap=0., interpret=False):
    """Optional aligned two-output epilogue for standalone large SwiGLU panels."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    if (gate.ndim != 2 or gate.shape != up.shape or up.shape != dh.shape
            or gate.shape[0] % 32 or gate.shape[1] % 256
            or jnp.result_type(gate, up, dh) == jnp.float64):
        return fused_swiglu_bwd(gate, up, dh, gate_cap=gate_cap, up_cap=up_cap)

    def kernel(a, b, g, da, db):
        da[...], db[...] = fused_swiglu_bwd(a[...], b[...], g[...],
                                           gate_cap=gate_cap, up_cap=up_cap)

    spec = pl.BlockSpec((32, 256), lambda i, j: (i, j))
    output = jax.ShapeDtypeStruct(gate.shape, jnp.float32)
    return pl.pallas_call(kernel, grid=(gate.shape[0] // 32, gate.shape[1] // 256),
                          in_specs=(spec,) * 3, out_specs=(spec, spec),
                          out_shape=(output, output), interpret=interpret)(gate, up, dh)


def _rms_stats(rows, eps):
    import jax
    import jax.numpy as jnp

    inv = jax.lax.rsqrt(jnp.mean(rows * rows, -1, keepdims=True) + eps)
    return rows * inv, inv


def fused_rmsnorm_residual_bwd(x, norm_w, dy, *, d_residual=None, eps=1e-6):
    """Recompute the normalization after widening the input, including the square."""
    x, norm_w, dy = _training_arrays(x, norm_w, dy)
    if (x.ndim < 1 or norm_w.shape != x.shape[-1:] or dy.shape != x.shape or eps <= 0
            or (d_residual is not None and d_residual.shape != x.shape)):
        raise ValueError("invalid RMSNorm gradient shape or epsilon")
    dx, ds, _ = _rms_bwd(x, norm_w, dy, eps)
    return (dx if d_residual is None else dx + d_residual), ds


def _rms_bwd(x, norm_w, dy, eps):
    import jax.numpy as jnp

    unit, inv = _rms_stats(x, eps)
    du = dy * norm_w
    dx = (du - unit * jnp.mean(du * unit, axis=-1, keepdims=True)) * inv
    return dx, jnp.sum(dy * unit, axis=tuple(range(x.ndim - 1))), unit


def fused_rope_bwd(dy, pos, head_dim=None, *, theta=10000., scaling=1., interleaved=False):
    """Transpose a fixed-angle rotation without saving the primal or trig tables."""
    dy, = _training_arrays(dy)
    d = dy.shape[-1] if head_dim is None else head_dim
    if not 0 < d <= dy.shape[-1] or d % 2:
        raise ValueError("expected an even rotary dimension within the head")
    return _rotary(dy, pos, d, theta, scaling, interleaved, inverse=True)


def can_fuse_tpu_dual_gemm(m, k, n, *, dtype_bytes=2, tile_m=256, tile_k=256, tile_n=256,
                           vmem_budget_bytes=16 << 20, arch="v6e", split_k=1,
                           allow_unverified=False):
    """Cost one K-column owner. Only the dW slab grows with problem size.

    Live Trillium v6e paired ABBA (Pass 2) falsified the shared-dY Pallas
    dual-GEMM across 512..4096 shapes (0.197x-0.924x vs XLA separate GEMMs),
    so default admission returns eligible=False unless allow_unverified=True.
    """
    tm, tk, tn = tile_m, tile_k, tile_n
    if any(type(v) is not int or v <= 0 for v in (tm, tk, tn, split_k, dtype_bytes)):
        raise ValueError("expected positive integer tiles, split count and operand width")
    # Count useful work against the full MXU blocks occupied by every tile,
    # including ragged problem edges and tiles smaller than one MXU.
    padded = math.prod(math.ceil(size / tile) * math.ceil(tile / 256) * 256
                       for size, tile in ((m, tm), (k, tk), (n, tn)))
    fill = m * n * k / padded if min(m, n, k) > 0 else 0.
    inputs = 2 * dtype_bytes * (tm * tn + tm * tk + tn * tk)
    live = inputs + 4 * (tm + n) * tk
    # Hypothetical dW partials would each be written and reread. Never emit them.
    partial = 0 if split_k == 1 else 2 * split_k * n * k * 4
    reason = "eligible"
    if arch not in ("v6e", "tpu_v6e", "tpu_v6e_1"):
        reason = "unsupported architecture"
    elif split_k != 1 or partial:
        reason = "split_k would require partials"
    elif live > vmem_budget_bytes:
        reason = "VMEM budget exceeded"
    elif fill < 1.:
        reason = "incomplete MXU tiles"
    elif dtype_bytes not in (2, 4):
        reason = "unsupported operand width"
    geometry_eligible = reason == "eligible"
    if geometry_eligible and not allow_unverified:
        reason = "xla_separate_faster_on_v6e"
    return dict(eligible=reason == "eligible", geometry_eligible=geometry_eligible,
                reason=reason, split_k=split_k,
                partial_rw_bytes=partial, live_vmem_bytes=live, mxu_fill_ratio=fill)


def fused_linear_dx_dw_pallas(dy, x, w, *, tile_m=256, tile_k=256, tile_n=256,
                              vmem_budget_bytes=16 << 20, arch="v6e", interpret=False,
                              split_k=1, allow_unverified=False):
    """Backward of X @ W.T. One program per K tile owns both complete reductions.

    Default calls fall back to separate XLA GEMMs because Pass 2 measured the
    Pallas dual-GEMM at 0.197x-0.924x on live Trillium v6e. Pass
    allow_unverified=True to invoke the Pallas path directly.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    dy, x, w = map(jnp.asarray, (dy, x, w))
    if (x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]
            or dy.shape != (x.shape[0], w.shape[0])):
        raise ValueError("expected dY[M,N], X[M,K], W[N,K]")
    m, k = x.shape
    n = w.shape[0]
    tm, tk, tn = tile_m, tile_k, tile_n
    if not (dy.dtype == x.dtype == w.dtype == jnp.bfloat16):
        dy, x, w = _training_arrays(dy, x, w)
    plan = can_fuse_tpu_dual_gemm(m, k, n, dtype_bytes=x.dtype.itemsize, arch=arch, split_k=split_k,
                                  tile_m=tm, tile_k=tk, tile_n=tn, vmem_budget_bytes=vmem_budget_bytes,
                                  allow_unverified=allow_unverified)
    precision = lax.Precision.DEFAULT if x.dtype == jnp.bfloat16 else lax.Precision.HIGHEST
    acc_dtype = jnp.result_type(x.dtype, jnp.float32)

    def dot(a, b):
        return jnp.dot(a, b, precision=precision, preferred_element_type=acc_dtype)

    if not plan["eligible"]:
        return dot(dy, w), dot(dy.T, x)

    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    mt, nt = m // tm, n // tn

    def kernel(g, a, b, dx, dw, gb, ab, bb, dx_acc, dw_acc, gs, xs, ws, out_sem):
        col = pl.ds(pl.program_id(0) * tk, tk)

        def copy_x(i):
            return pltpu.make_async_copy(a.at[pl.ds(i * tm, tm), col], ab.at[i & 1], xs.at[i & 1])

        def panel(t, wait):
            i, j = lax.div(t, jnp.int32(nt)), lax.rem(t, jnp.int32(nt))
            slot = t & 1
            rows = pl.ds(j * tn, tn)
            for op in (pltpu.make_async_copy(g.at[pl.ds(i * tm, tm), rows], gb.at[slot], gs.at[slot]),
                       pltpu.make_async_copy(b.at[rows, col], bb.at[slot], ws.at[slot])):
                op.wait() if wait else op.start()

        copy_x(jnp.int32(0)).start()
        panel(jnp.int32(0), False)

        def row(i, _):
            @pl.when(i + 1 < mt)
            def prefetch_x():
                copy_x(i + 1).start()

            copy_x(i).wait()
            dx_acc[...] = jnp.zeros((tm, tk), jnp.float32)

            def visit(j, _):
                t = i * nt + j

                @pl.when(t + 1 < mt * nt)
                def prefetch():
                    panel(t + 1, False)

                panel(t, True)
                grad = gb[t & 1]
                dx_acc[...] = dx_acc[...] + dot(grad, bb[t & 1])
                rows = pl.ds(j * tn, tn)
                old = lax.cond(i == 0, lambda: jnp.zeros((tn, tk), jnp.float32),
                               lambda: dw_acc[rows, :])
                dw_acc[rows, :] = old + dot(grad.T, ab[i & 1])

            lax.fori_loop(0, nt, visit, None)
            store = pltpu.make_async_copy(dx_acc, dx.at[pl.ds(i * tm, tm), col], out_sem)
            store.start()
            store.wait()

        lax.fori_loop(0, mt, row, None)
        store = pltpu.make_async_copy(dw_acc, dw.at[:, col], out_sem)
        store.start()
        store.wait()

    vmem, dma = pltpu.VMEM, pltpu.SemaphoreType.DMA
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    scratch = (vmem((2, tm, tn), x.dtype), vmem((2, tm, tk), x.dtype), vmem((2, tn, tk), x.dtype),
               vmem((tm, tk), jnp.float32), vmem((n, tk), jnp.float32),
               dma((2,)), dma((2,)), dma((2,)), dma)
    return pl.pallas_call(
        kernel, name="linear_dx_dw", grid=(k // tk,), interpret=interpret,
        in_specs=(hbm,) * 3, out_specs=(hbm,) * 2, scratch_shapes=scratch,
        out_shape=(jax.ShapeDtypeStruct(x.shape, jnp.float32), jax.ShapeDtypeStruct(w.shape, jnp.float32)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                              vmem_limit_bytes=vmem_budget_bytes),
    )(dy, x, w)


def _training_dot(fast):
    """Two-dimensional MXU contractions with a single rounding at each input."""
    import jax
    import jax.numpy as jnp

    if not fast:
        return lambda a, b: a @ b

    def dot(a, b):
        return jax.lax.dot_general(
            a.astype(jnp.bfloat16), b.astype(jnp.bfloat16), (((1,), (0,)), ((), ())),
            precision=jax.lax.Precision.DEFAULT, preferred_element_type=jnp.float32)
    return dot


def training_linear_vjp(x, weight, *, bf16_matmul=False):
    """Control both operands of the two gradient dots as well as the primal."""
    import jax
    import jax.numpy as jnp

    fast = (bf16_matmul in (True, "bf16_fast") and
            jnp.result_type(jnp.float32, x, weight) == jnp.float32)
    if not fast:
        x, weight = _training_arrays(x, weight)
    dot = _training_dot(fast)
    x_dtype, w_dtype = x.dtype, weight.dtype

    def forward(a, w):
        if fast:
            a, w = a.astype(jnp.bfloat16), w.astype(jnp.bfloat16)
        return dot(a, w.T), (a, w)

    def backward(saved, dy):
        a, w = saved
        dx, dw = dot(dy, w), dot(dy.T, a)
        return (dx if dx.dtype == x_dtype else dx.astype(x_dtype),
                dw if dw.dtype == w_dtype else dw.astype(w_dtype))

    @jax.custom_vjp
    def apply(a, w):
        return forward(a, w)[0]

    apply.defvjp(forward, backward)
    y = apply(x.reshape(-1, x.shape[-1]), weight)
    return y.reshape(*x.shape[:-1], weight.shape[0])


def _reconstruct_rms_lhs(rows, inv, scale):
    """Recompute BF16 RMSNorm projection input from saved (rows, inv, scale) with 0.0 ULP."""
    import jax.numpy as jnp

    unit = rows.astype(jnp.float32) * inv
    return (unit * scale).astype(jnp.bfloat16), unit


def _rms_project_inputs(x, norm_w, weight, bf16_matmul):
    """Keep native BF16 inputs and narrow weights. Master weights receive FP32 gradients."""
    import jax.numpy as jnp

    fast = (bf16_matmul in (True, "bf16_fast") and
            jnp.result_type(jnp.float32, x, norm_w, weight) == jnp.float32)
    if fast:
        x_arr = x if getattr(x, "dtype", None) == jnp.bfloat16 else jnp.asarray(x, jnp.float32)
        return (x_arr, jnp.asarray(norm_w, jnp.float32), weight, True)
    return (*_training_arrays(x, norm_w, weight), False)


def rms_projection_vjp(x, norm_w, proj_w, *, eps=1e-6, interpret=True, fused_epilogue=True,
                       bf16_matmul=False, native_bf16=False):
    """Apply RMSNorm and a shared, output-major linear projection."""
    import jax
    import jax.numpy as jnp

    if (native_bf16 and bf16_matmul and x.dtype == norm_w.dtype == proj_w.dtype == jnp.bfloat16
            and norm_w.shape == x.shape[-1:] and proj_w.ndim == 2 and eps > 0):
        return _native_rms_linear(x, norm_w, proj_w, eps)
    x, norm_w, proj_w, fast = _rms_project_inputs(x, norm_w, proj_w, bf16_matmul)
    dot = _training_dot(fast)
    x_dtype, w_dtype = x.dtype, proj_w.dtype
    if (norm_w.shape != x.shape[-1:] or proj_w.ndim != 2
            or proj_w.shape[1] != x.shape[-1] or eps <= 0):
        raise ValueError("invalid normalization or projection shape")

    def forward(rows, scale, weight):
        rows_f32 = rows.astype(jnp.float32) if fast else rows
        unit, inv = _rms_stats(rows_f32, eps)
        if fast and fused_epilogue:
            lhs = (unit * scale).astype(jnp.bfloat16)
            rhs = weight.astype(jnp.bfloat16)
            out = dot(lhs, rhs.T)
            return (out.astype(jnp.bfloat16) if native_bf16 else out), (rows, inv, scale, rhs)
        saved = (rows, scale, weight) if fused_epilogue else (unit, inv, scale, weight)
        out = dot(unit * scale, weight.T)
        return (out.astype(jnp.bfloat16) if fast and native_bf16 else out), saved

    def backward(saved, dy):
        if fast and fused_epilogue:
            rows, inv, scale, rhs = saved
            dy = dy.astype(jnp.bfloat16)
            dh = dot(dy, rhs)
            lhs, unit = _reconstruct_rms_lhs(rows, inv, scale)
            du = dh * scale
            dx = (du - unit * jnp.mean(du * unit, axis=-1, keepdims=True)) * inv
            dx = dx if dx.dtype == x_dtype else dx.astype(x_dtype)
            return dx, jnp.sum(dh * unit, axis=0), dot(dy.T, lhs).astype(w_dtype)
        if fused_epilogue:
            rows, scale, weight = saved
            dx, ds, unit = _rms_bwd(rows.astype(jnp.float32) if fast else rows, scale, dot(dy, weight), eps)
            dx = dx if dx.dtype == x_dtype else dx.astype(x_dtype)
            return dx, ds, dot(dy.T, unit * scale)
        unit, inv, scale, weight = saved
        dh = dot(dy, weight)
        du = dh * scale
        radial = jnp.mean(du * unit, axis=-1, keepdims=True)
        dx = _training_panel("rms_projection_vjp", lambda u, g, r, s: (g - u * r) * s,
                             unit, du, radial, inv, interpret=interpret)
        dx = dx if dx.dtype == x_dtype else dx.astype(x_dtype)
        return dx, jnp.sum(dh * unit, axis=0), dot(dy.T, unit * scale).astype(w_dtype)

    @jax.custom_vjp
    def project(rows, scale, weight):
        return forward(rows, scale, weight)[0]

    project.defvjp(forward, backward)
    result = project(x.reshape(-1, x.shape[-1]), norm_w, proj_w)
    return result.reshape(*x.shape[:-1], proj_w.shape[0])


def fused_rms_gate_up_swiglu_vjp(x, norm_w, gate_up_w, *, eps=1e-6, gate_cap=0.,
                                 up_cap=0., bf16_matmul=False, recompute_pair=False,
                                 native_bf16=False):
    """One pullback for the packed projection and capped SwiGLU epilogue."""
    import jax
    import jax.numpy as jnp

    if (native_bf16 and bf16_matmul and x.dtype == norm_w.dtype == gate_up_w.dtype == jnp.bfloat16
            and norm_w.shape == x.shape[-1:] and gate_up_w.ndim == 2 and eps > 0):
        pair = _native_rms_linear(x, norm_w, gate_up_w, eps)
        return _swiglu(*jnp.split(pair, 2, -1), gate_cap, up_cap)
    x, norm_w, gate_up_w, fast = _rms_project_inputs(x, norm_w, gate_up_w, bf16_matmul)
    if (norm_w.shape != x.shape[-1:] or gate_up_w.ndim != 2 or gate_up_w.shape[0] % 2
            or gate_up_w.shape[1] != x.shape[-1] or eps <= 0):
        raise ValueError("invalid gate/up projection or normalization shape")
    dot = _training_dot(fast)
    carrier = jnp.bfloat16 if fast else x.dtype
    x_dtype, w_dtype = x.dtype, gate_up_w.dtype

    def project(lhs, weight):
        return dot(lhs, weight.T).astype(carrier)

    def forward(rows, scale, weight):
        rows_f32 = rows.astype(jnp.float32) if fast else rows
        unit, inv = _rms_stats(rows_f32, eps)
        lhs = (unit * scale).astype(carrier)
        weight = weight.astype(carrier)
        pair = project(lhs, weight)
        g, u = (a.astype(rows_f32.dtype) for a in jnp.split(pair, 2, -1))
        out = _swiglu(g, u, gate_cap, up_cap)
        saved = (rows, inv, scale, weight, None if recompute_pair else pair)
        return (out.astype(carrier) if native_bf16 else out), saved

    def backward(saved, dy):
        rows, inv, scale, weight, pair = saved
        if fast:
            lhs, unit = _reconstruct_rms_lhs(rows, inv, scale)
        else:
            unit = rows * inv
            lhs = (unit * scale).astype(carrier)
        if recompute_pair:
            pair = project(lhs, weight)
        g, u = jnp.split(pair, 2, -1)
        grads = fused_swiglu_bwd(g, u, dy, gate_cap=gate_cap, up_cap=up_cap)
        if fast:
            grads = tuple(a.astype(jnp.bfloat16) for a in grads)
        dp = jnp.concatenate(grads, -1)
        dh = dot(dp, weight)
        du = dh * scale
        dx = (du - unit * jnp.mean(du * unit, axis=-1, keepdims=True)) * inv
        dx = dx if dx.dtype == x_dtype else dx.astype(x_dtype)
        return dx, jnp.sum(dh * unit, axis=0), dot(dp.T, lhs).astype(w_dtype)

    @jax.custom_vjp
    def apply(rows, scale, weight):
        return forward(rows, scale, weight)[0]

    apply.defvjp(forward, backward)
    y = apply(x.reshape(-1, x.shape[-1]), norm_w, gate_up_w)
    return y.reshape(*x.shape[:-1], gate_up_w.shape[0]//2)


def _routed_swiglu_vjp(x, gate_up, down, ids, gates, *, interpret=True, gate_cap=0., up_cap=0.,
                       fused_epilogue=True, recompute_pair=None, pair_dtype=None):
    """Grouped projections on stable expert runs. Never gather a weight bank per row."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    x_in, w_in, wd_in, g_in = map(jnp.asarray, (x, gate_up, down, gates))
    x_dtype, w_dtype, wd_dtype = x_in.dtype, w_in.dtype, wd_in.dtype
    use_bf16 = (jnp.bfloat16 != jnp.float32
                and w_dtype == jnp.bfloat16 and wd_dtype == jnp.bfloat16
                and jnp.result_type(jnp.float32, x_in) == jnp.float32)
    if use_bf16:
        x_arr, w_arr, wd_arr = x_in, w_in, wd_in
        g_arr = jnp.asarray(g_in, jnp.float32)
    else:
        x_arr, w_arr, wd_arr, g_arr = _training_arrays(x_in, w_in, wd_in, g_in)
    top_k = ids.shape[-1]
    do_recompute = (top_k <= 2) if recompute_pair is None else bool(recompute_pair)
    flat = ids.reshape(-1)
    order = jnp.argsort(flat, stable=True)
    rows = order // top_k
    counts = jnp.bincount(flat, length=len(w_arr))
    # One weight cotangent per expert by contracting over its ragged rows.
    dims = lax.RaggedDotDimensionNumbers((((0,), (0,)), ((), ())), (0,), ())

    def rdot(lhs, rhs, group_counts):
        if use_bf16:
            return lax.ragged_dot(lhs, rhs, group_counts,
                                  precision=lax.Precision.DEFAULT,
                                  preferred_element_type=jnp.float32)
        return lax.ragged_dot(lhs, rhs, group_counts)

    def weight_grad(dy, activation, group_counts):
        if use_bf16:
            return lax.ragged_dot_general(dy, activation, group_counts, dims,
                                          precision=lax.Precision.DEFAULT,
                                          preferred_element_type=jnp.float32)
        return lax.ragged_dot_general(dy, activation, group_counts, dims)

    def gather_x_dot(x, rows):
        xr = x[rows]
        if use_bf16 and xr.dtype != jnp.bfloat16:
            return xr.astype(jnp.bfloat16)
        return xr

    def forward(x, w, wd, g, rows, counts):
        x_dot = gather_x_dot(x, rows)
        pair = rdot(x_dot, w.mT, counts)
        if use_bf16:
            pair = pair.astype(jnp.bfloat16)
        if not do_recompute and pair_dtype is not None:
            expected = jnp.bfloat16 if pair_dtype == "bf16" else jnp.float32
            if pair.dtype != expected:
                raise ValueError("MoE pair dtype disagrees with checkpoint plan")
        pair_f32 = pair.astype(jnp.float32) if use_bf16 else pair
        a, b = jnp.split(pair_f32, 2, axis=-1)
        hidden = _softcap_slope(a, gate_cap)[0] * jax.nn.sigmoid(a) * _softcap_slope(b, up_cap)[0]
        act = (g * hidden).astype(jnp.bfloat16) if use_bf16 else (g * hidden)
        y = rdot(act, wd.mT, counts)
        if use_bf16:
            out = jnp.zeros(x.shape, jnp.float32).at[rows].add(y).astype(x_dtype)
        else:
            out = jnp.zeros_like(x).at[rows].add(y)
        return out, (x, w, wd, g, rows, counts, None if do_recompute else pair)

    def backward(saved, dy):
        x, w, wd, g, rows, counts, pair = saved
        x_dot = gather_x_dot(x, rows)
        if pair is None:
            pair = rdot(x_dot, w.mT, counts)
            if use_bf16:
                pair = pair.astype(jnp.bfloat16)
        pair_f32 = pair.astype(jnp.float32) if use_bf16 else pair
        gate, up = jnp.split(pair_f32, 2, axis=-1)
        sig = jax.nn.sigmoid(gate)
        a, slope_a = _softcap_slope(gate, gate_cap)
        b, slope_b = _softcap_slope(up, up_cap)
        hidden = a * sig * b
        dy_rows = dy[rows].astype(jnp.bfloat16) if use_bf16 else dy[rows]
        u = rdot(dy_rows, wd, counts)
        dg = jnp.sum(u * hidden, axis=-1, keepdims=True)
        act = (g * hidden).astype(jnp.bfloat16) if use_bf16 else (g * hidden)
        ddown = weight_grad(dy_rows, act, counts)
        dh = g * u
        if fused_epilogue:
            da, db = fused_swiglu_bwd(gate, up, dh, gate_cap=gate_cap, up_cap=up_cap)
        else:
            da = _training_panel("swiglu_vjp", lambda a, b, s, dh, ds: dh * b * s * (ds + a * (1 - s)),
                                 a, b, sig, dh, slope_a, interpret=interpret)
            db = dh * a * sig * slope_b
        dpair = jnp.concatenate((da, db), axis=-1)
        dpair_dot = dpair.astype(jnp.bfloat16) if use_bf16 else dpair
        dx_rows = rdot(dpair_dot, w, counts)
        if use_bf16:
            dx = jnp.zeros(x.shape, jnp.float32).at[rows].add(dx_rows).astype(x_dtype)
        else:
            dx = jnp.zeros_like(x).at[rows].add(dx_rows)
        dw = weight_grad(dpair_dot, x_dot, counts)
        if use_bf16:
            dw = dw.astype(w_dtype)
            ddown = ddown.astype(wd_dtype)
        return dx, dw, ddown, dg, None, None

    @jax.custom_vjp
    def experts(*args):
        return forward(*args)[0]

    experts.defvjp(forward, backward)
    result = experts(x_arr.reshape(-1, x_arr.shape[-1]), w_arr, wd_arr, g_arr.reshape(-1, 1)[order], rows, counts)
    return result.reshape(x_arr.shape)


def ragged_moe_ffn_vjp(x, gate_up, down, router_w, *, top_k, interpret=True, recompute_pair=None):
    """Standard top-k softmax routing with a ragged SwiGLU expert bank."""
    import jax
    import jax.numpy as jnp
    x_in, rw_in = jnp.asarray(x), jnp.asarray(router_w)
    promote = (jnp.bfloat16 != jnp.float32
               and (x_in.dtype == jnp.bfloat16 or rw_in.dtype == jnp.bfloat16))
    router_logits = (jnp.asarray(x_in, jnp.float32) @ jnp.asarray(rw_in, jnp.float32).T
                     if promote else x_in @ rw_in.T)
    logits, ids = jax.lax.top_k(router_logits, top_k)
    return _routed_swiglu_vjp(x, gate_up, down, ids, jax.nn.softmax(logits),
                              interpret=interpret, recompute_pair=recompute_pair)


def gated_deltanet_vjp(state, q, k, v, log_decay, beta, *, chunk_c=16, interpret=True):
    """Return sequence and final [B,Hv,K,V] state for pre-scaled queries and keys.

    Scan only across chunks. The backward pass rebuilds the parallel WY
    solve from the chunk inputs and its incoming state.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    b, t, hk, dk = q.shape
    hv, dv = v.shape[2:]
    if (t < 1 or chunk_c <= 0 or hk < 1 or hv % hk or k.shape != q.shape or v.shape[:2] != (b, t)
            or state.shape != (b, hv, dk, dv) or log_decay.shape != (b, t, hv)
            or beta.shape != log_decay.shape):
        raise ValueError("invalid DeltaNet state, chunk or head grouping")
    repeat = hv // hk
    c = min(t, chunk_c)
    chunks = (t + c - 1) // c

    def split(x):
        # [chunks, B, H, C, ...]. Zero rate and log decay make padding inert.
        x = jnp.pad(x, ((0, 0), (0, chunks * c - t)) + ((0, 0),) * (x.ndim - 2))
        return x.reshape(b, chunks, c, *x.shape[2:]).swapaxes(0, 1).swapaxes(2, 3)

    def join(x):
        x = x.swapaxes(2, 3).swapaxes(0, 1)
        return x.reshape(b, chunks * c, *x.shape[3:])[:, :t]

    def mm(x, y):
        return jnp.matmul(x, y, precision=lax.Precision.HIGHEST)

    def wy(s, part):
        query, key, value, log_g, rate = part
        query, key = (jnp.repeat(x, repeat, axis=1) for x in (query, key))
        rate, log_g = rate[..., None], log_g[..., None]
        # A dense triangular solve and the WY contraction both evaluate
        # structural zeros. Track nonfinite updates separately so their
        # effects only reach later reads in the same reset interval.
        bad_decay = jnp.isnan(log_g) | jnp.isposinf(log_g)
        bad_row = bad_decay | ~jnp.isfinite(rate) | ~jnp.isfinite(key).all(-1, keepdims=True)
        bad_value = bad_row | ~jnp.isfinite(value)
        bad_state = ~jnp.isfinite(s).all(-2, keepdims=True)
        key = jnp.where(bad_row, 0., key)
        rate = jnp.where(bad_row, 0., rate)
        log_g = jnp.where(bad_decay, 0., log_g)
        value = jnp.where(bad_value, 0., value)
        s = jnp.where(bad_state, 0., s)
        gain = jnp.exp(jnp.cumsum(log_g, axis=-2))
        # Decay from write j through read i excludes the write's own decay.
        # Summing the interval directly avoids -inf - -inf after a reset.
        i, j = jnp.arange(c)[:, None], jnp.arange(c)[None, :]
        intervals = jnp.cumsum(jnp.where(i > j, log_g, 0.), axis=-2)
        decay = jnp.exp(jnp.where(i >= j, intervals, -jnp.inf))
        lower = jnp.tril(rate * decay * mm(key, key.mT), -1)
        rhs = rate * jnp.concatenate((value, gain * key), axis=-1)
        solved = lax.linalg.triangular_solve(lower, rhs, left_side=True, lower=True,
                                             unit_diagonal=True)
        u, w = jnp.split(solved, [dv], axis=-1)
        innovation = u - mm(w, s)
        y = mm(gain * query, s) + mm(decay * mm(query, key.mT), innovation)
        end_k = key * decay[..., -1:, :].mT
        final = gain[..., -1:, :] * s + mm(end_k.mT, innovation)

        def propagate():
            affected = mm((decay != 0).astype(value.dtype), bad_value.astype(value.dtype)) > 0
            affected |= (gain != 0) & bad_state
            return (jnp.where(affected[..., -1:, :], jnp.nan, final),
                    jnp.where(affected, jnp.nan, y))

        return lax.cond(bad_value.any() | bad_state.any(), propagate, lambda: (final, y))

    def forward(state, *inputs):
        def chunk(s, part):
            final, y = wy(s, part)
            return final, (y, s)

        final, (y, boundaries) = lax.scan(chunk, state, tuple(map(split, inputs)))
        return (join(y), final), (inputs, boundaries)

    def backward(saved, grads):
        inputs, boundaries = saved
        dy, ds = grads

        def reverse_chunk(ds, item):
            part, first, dy = item
            _, pullback = jax.vjp(wy, first, part)
            return pullback((ds, dy))

        parts = (tuple(map(split, inputs)), boundaries, split(dy))
        initial, grads = lax.scan(reverse_chunk, ds, parts, reverse=True)
        return (initial, *map(join, grads))

    @jax.custom_vjp
    def delta(*args):
        return forward(*args)[0]

    delta.defvjp(forward, backward)
    return delta(*_training_arrays(state, q, k, v, log_decay, beta))


def tiled_linear_ce_vjp(h, w, targets, *, chunk_size=1024, v_tile=1024, softcap=0.,
                        ignore_index=-100, bias=None, interpret=True, panel_grad=False,
                        matmul_mode="auto", save_logits=False, centered_bf16=False,
                        bf16_dlogits=False):
    """Online CE. Small BF16 grids expose independent vocab gradients to XLA.

    True saves raw logits, "bf16" saves centered scores in half the space.
    Both skip replay for single-tile vocabularies. FP64 audits stay full precision.
    centered_bf16 rounds centered logits during recomputation as well.
    bf16_dlogits shares one narrowed analytical gradient across dX and dW.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    h, w, bias = _training_arrays(h, w, jnp.zeros(w.shape[0], jnp.float32) if bias is None else bias)
    if matmul_mode not in ("auto", "bf16_fast", "fp32"):
        raise ValueError("invalid CE matmul mode")
    fast = h.dtype == jnp.float32 and (matmul_mode == "bf16_fast" or
                                      matmul_mode == "auto" and not interpret)
    dot = _training_dot(fast)
    vocab, d = w.shape
    if not hasattr(targets, "dtype"):
        targets = np.asarray(targets)
    if (chunk_size < 1 or v_tile < 1 or softcap < 0 or h.shape[-1] != d or vocab < 1
            or targets.size != h.size // d or targets.size < 1 or bias.shape != (vocab,)
            or not jnp.issubdtype(targets.dtype, jnp.integer)):
        raise ValueError("invalid CE geometry, softcap or labels")
    n = targets.size
    rows = min(n, chunk_size)
    width = min(v_tile, vocab)
    stripes = (n + rows - 1) // rows
    tiles = (vocab + width - 1) // width
    if save_logits not in (False, True, "bf16"):
        raise ValueError("expected False, True or bf16 for save_logits")
    compact = save_logits == "bf16" and h.dtype == jnp.float32
    if save_logits and tiles != 1:
        raise ValueError("save_logits requires a single vocabulary tile")
    parallel = tiles == 1 or (fast and tiles <= 4 and not panel_grad)
    labels = jnp.pad(_signed_ids(targets).reshape(-1), (0, stripes * rows - n), constant_values=ignore_index)
    labels = labels.reshape(stripes, rows)
    count = jnp.maximum((labels != ignore_index).sum(), 1)

    def prepare(x, w, bias, labels):
        x = jnp.pad(x.reshape(n, d), ((0, stripes * rows - n), (0, 0)))
        w = jnp.pad(w, ((0, tiles * width - vocab), (0, 0)))
        bias = jnp.pad(bias, (0, tiles * width - vocab))
        x = jnp.where(labels[..., None] == ignore_index, 0., x.reshape(stripes, rows, d))
        return x, w.reshape(tiles, width, d), bias.reshape(tiles, width)

    def forward(x, weight, bias, labels, count):
        xs, ws, bs = prepare(x, weight, bias, labels)
        ids = jnp.arange(width)

        def stripe(pair):
            hidden, target = pair

            def update(i, carry):
                peak, total, gold = carry
                col = i * width + ids
                raw = dot(hidden, ws[i].T) + bs[i]
                scores = softcap * jnp.tanh(raw / softcap) if softcap else raw
                scores = jnp.where(col < vocab, scores, -jnp.inf)
                next_peak = jnp.maximum(peak, scores.max(axis=1))
                total = total * jnp.exp(peak - next_peak) + jnp.exp(scores - next_peak[:, None]).sum(1)
                gold += jnp.where(target[:, None] == col, scores, 0.).sum(1)
                return next_peak, total, gold

            if tiles == 1:
                raw = dot(hidden, ws[0].T) + bs[0]
                scores = softcap * jnp.tanh(raw / softcap) if softcap else raw
                peak = scores.max(axis=1)
                total = jnp.exp(scores - peak[:, None]).sum(1)
                gold = jnp.where(target[:, None] == ids, scores, 0.).sum(1)
            else:
                zeros = jnp.zeros(rows, x.dtype)
                state = (zeros - jnp.inf, zeros, zeros)
                if parallel:
                    for i in range(tiles):
                        state = update(i, state)
                else:
                    state = lax.fori_loop(0, tiles, update, state)
                peak, total, gold = state
            loss = (peak - gold) + jnp.log(total)
            loss = jnp.where((target >= 0) & (target < vocab), loss, jnp.nan)
            result = jnp.where(target == ignore_index, 0., loss), peak, total
            if compact:
                # Center before rounding so replay cannot exponentiate a large
                # positive rounding error. The primal loss remains FP32.
                return (*result, (scores - peak[:, None]).astype(jnp.bfloat16))
            return (*result, raw) if save_logits else result

        if parallel and stripes <= 4:
            results = [stripe((xs[i], labels[i])) for i in range(stripes)]
            loss, peak, total, *cached = map(jnp.stack, zip(*results))
        else:
            loss, peak, total, *cached = lax.map(stripe, (xs, labels))
        return loss.sum() / count, (xs, ws, bs, peak, total, labels, count, *cached)

    def score_grad(raw, peak, total, one_hot, factor):
        if compact:
            centered = raw.astype(jnp.float32)
            slope = (1 - jnp.clip((centered + peak) / softcap, -1., 1.)**2 if softcap else 1.)
        elif softcap:
            capped = jnp.tanh(raw / softcap)
            centered = softcap * capped - peak
            slope = 1 - capped * capped
        else:
            centered, slope = raw - peak, 1.
        if centered_bf16 and fast and not compact:
            centered = centered.astype(jnp.bfloat16).astype(jnp.float32)
        prob = jnp.exp(centered) / total
        if bf16_dlogits and fast and not softcap:
            # Keep the loss and denominator FP32, then form the analytical
            # softmax gradient in BF16 once for both MXU contractions.
            grad = prob.astype(jnp.bfloat16) - one_hot.astype(jnp.bfloat16)
            return jnp.where(factor == 0, 0., grad * jnp.asarray(factor, jnp.bfloat16))
        grad = (prob - one_hot) * slope
        return jnp.where(factor == 0, 0., grad * factor)

    def backward(saved, g):
        xs, ws, bs, peak, total, labels, count, *cached = saved
        ids = jnp.arange(width)

        def stripe(carry, data):
            hidden, target, m, denom, *logits = data

            def gradients(i, weight, bias):
                col = i * width + ids
                raw = logits[0] if save_logits else dot(hidden, weight.T) + bias
                active = (target[:, None] != ignore_index) & (col < vocab)
                hit = target[:, None] == col
                if panel_grad:
                    ds = _training_panel("online_ce_vjp", score_grad, raw.astype(xs.dtype), m[:, None], denom[:, None],
                                         hit.astype(xs.dtype), jnp.where(active, g / count, 0.),
                                         interpret=interpret)
                else:
                    ds = score_grad(raw, m[:, None], denom[:, None], hit, g / count)
                    ds = jnp.where(active, ds, 0.)
                carrier = ds.astype(jnp.bfloat16) if bf16_dlogits and fast else ds
                return dot(carrier, weight), dot(carrier.T, hidden), ds.sum(0, dtype=xs.dtype)

            if parallel:
                if tiles == 1:
                    dx, dw, db = gradients(0, ws[0], bs[0])
                    dw, db = dw[None], db[None]
                else:
                    partials, dw, db = jax.vmap(gradients)(jnp.arange(tiles), ws, bs)
                    dx = partials.sum(0)
                if carry is not None:
                    dw, db = dw + carry[0], db + carry[1]
                return (dw, db), dx

            def update(dx, tile):
                i, weight, bias, dw, db = tile
                dh, dweight, dbias = gradients(i, weight, bias)
                return dx + dh, (dw + dweight, db + dbias)

            # Each vocabulary tile owns its gradient slice. Only dx is
            # loop-carried, avoiding indexed updates of the entire weight.
            dx, grads = lax.scan(update, jnp.zeros_like(hidden), (jnp.arange(tiles), ws, bs, *carry))
            return grads, dx

        data = (xs, labels, peak, total, *cached)
        if parallel:
            carry, first = stripe(None, tuple(a[0] for a in data))
            if stripes <= 4:
                parts = [first]
                for i in range(1, stripes):
                    carry, part = stripe(carry, tuple(a[i] for a in data))
                    parts.append(part)
                dx = jnp.stack(parts)
            else:
                carry, tail = lax.scan(stripe, carry, tuple(a[1:] for a in data))
                dx = jnp.concatenate((first[None], tail), 0)
            dw, db = carry
        else:
            initial = (jnp.zeros_like(ws), jnp.zeros_like(bs))
            (dw, db), dx = lax.scan(stripe, initial, data)
        return (dx.reshape(-1, d)[:n].reshape(h.shape), dw.reshape(-1, d)[:vocab],
                db.ravel()[:vocab], None, None)

    @jax.custom_vjp
    def cross_entropy(*args):
        return forward(*args)[0]

    cross_entropy.defvjp(forward, backward)
    return cross_entropy(h, w, bias, labels, count)


def _run_op(kind, a, inputs, outputs, interpret, xs, ws, fjepa=None, live_tokens=None):
    import jax
    import jax.numpy as jnp

    x = xs[0]
    b, t = x.shape[:2]
    if kind == "EmbeddingLookup":
        if ws[0].shape[0] != a["vocab"]:
            raise ValueError("embedding table and vocabulary disagree")
        return ws[0][x] if len(ws) == 1 else _tower(x, ws)
    if kind == "RMSNorm":
        d = a.get("group_size") or a["dim"]
        # BF16 execution rounds between operations. Full-precision gradient
        # audits retain their floating-point inputs throughout.
        round_bf16 = a.get("bf16_before_scale") and any(z.dtype == jnp.bfloat16 for z in (*xs, *ws))
        if round_bf16:
            x = x.astype(jnp.float32)
        y = _unit_rms(x.reshape(*x.shape[:-1], -1, d), a["eps"])
        if round_bf16:
            y = y.astype(jnp.bfloat16)
        if ws:
            w = ws[0].astype(jnp.float32) if round_bf16 else ws[0]
            y *= w.reshape(-1, d) + a.get("scale_offset", 0.)
            if round_bf16:
                y = y.astype(jnp.bfloat16)
        y = y.reshape(x.shape)
        if a.get("gate") == "sigmoid":
            gate = xs[1].astype(jnp.float32) if round_bf16 else xs[1]
            y *= jax.nn.sigmoid(gate)
            if round_bf16:
                y = y.astype(jnp.bfloat16)
        if a["rot128"]:
            y = _rotate(y)
        if a.get("defer_peak") and len(outputs) == 2:
            bits = jax.lax.bitcast_convert_type(jax.lax.stop_gradient(y).astype(jnp.float32), jnp.uint32)
            return y, (bits & jnp.uint32(0x7fffffff)).max(-1)
        return y
    if kind == "Linear":
        width = ws[0].shape[-1]
        segments = a["segments"]
        rows = (_rotate(x) if a["rot128"] else x).reshape(b, t, -1, width)
        if rows.shape[-2] == len(segments) > 1 and len(outputs) == 1:
            y = (ws[0].reshape(len(segments), -1, width) @ rows[..., None])[..., 0]
        else:
            y = rows @ ws[0].T
        y = y.reshape(b, t, -1)
        if a["bias"]:
            y += ws[1]
        if a["softcap"]:
            y = a["softcap"] * jnp.tanh(y / a["softcap"])
        return y if len(outputs) == 1 else tuple(jnp.split(y, np.cumsum(segments)[:-1].tolist(), -1))
    if kind == "ElementwiseAct":
        op = a["op"]
        if op == "add":
            return x + xs[1]
        if op == "mul":
            if a["width"] == x.shape[-1] * xs[1].shape[-1]:
                return (x[..., :, None] * xs[1][..., None, :]).reshape(b, t, -1)
            return x * xs[1]
        if op == "swiglu":
            g, u = xs if len(xs) == 2 else jnp.split(x, 2, -1)
            return _swiglu(g, u, a.get("gate_cap"), a.get("up_cap"))
        if op == "signed_sqrt":
            return jnp.sign(x) * jnp.sqrt(jnp.maximum(jnp.abs(x), 1e-6))
        return {"sigmoid": jax.nn.sigmoid, "silu": jax.nn.silu, "tanh": jnp.tanh}[op](x)
    if kind == "PositionalEncode":
        if a["mode"] == "rel_proj":
            y = x.reshape(b, t, -1, ws[0].shape[1]) @ ws[0].T
        else:
            hd = a.get("head_dim") or min(128, x.shape[-1])
            pos = xs[1].reshape(-1, 1) + jnp.arange(t)
            y = _rotary(x.reshape(b, t, -1, hd), pos, a.get("rotary_dim") or hd,
                        a["theta"], a["scaling"])
        return y.reshape(b, t, -1) * a.get("q_scale", 1.)
    if kind == "RecurrentCell":
        projected = x @ ws[0].T

        def gru(state, row):
            r, z, n = jnp.split(row, 3, -1)
            dr, dz, dn = jnp.split(state @ ws[1].T, 3, -1)
            reset, update = jax.nn.sigmoid(r + dr), jax.nn.sigmoid(z + dz)
            state = (1 - update) * jnp.tanh(n + reset * dn) + update * state
            return state, state

        initial = jnp.zeros((b, a["state_dim"]), projected.dtype)
        return jax.lax.scan(gru, initial, projected.swapaxes(0, 1))[1].swapaxes(0, 1)
    if kind == "KVQuantCommit":
        return xs[:2]
    if kind == "GQAAttention":
        mode = a.get("use_flash_train", "auto")
        return _gqa(xs, a, interpret=interpret, arch=a.get("arch", "v6e"), use_flash_train=mode,
                    bf16_matmul=a.get("flash_matmul", mode is True))
    if kind == "CausalConv":
        return _conv_train(x, ws, a, xs[1] if a.get("dynamic_taps") else None)
    if kind == "CrossBlockMix":
        sources = jnp.stack(xs, -2)
        coeff = jax.nn.softmax((sources * ws[0]).sum(-1)) if a["mode"] == "softmax_read" else ws[0]
        return (sources * coeff[..., None]).sum(-2)
    if kind == "GatedLowRankMix":
        u = x @ ws[0].T @ ws[1].T
        act = a["act"]
        if act == "signed_sqrt":
            gate = jnp.sign(u) * jnp.sqrt(jnp.maximum(jnp.abs(u), 1e-6))
        elif act in ("sigmoid", "silu", "tanh"):
            gate = {"sigmoid": jax.nn.sigmoid, "silu": jax.nn.silu, "tanh": jnp.tanh}[act](u)
        else:
            raise ValueError(f"Unsupported GatedLowRankMix activation {act!r}")
        return x + gate * (xs[1] - x) if a.get("residual_blend") else gate * xs[1]
    if kind == "TopKRouter":
        e, k = a["E"], a["K"]
        promote = (jnp.bfloat16 != jnp.float32
                   and (x.dtype == jnp.bfloat16 or ws[0].dtype == jnp.bfloat16))
        logits = (jnp.asarray(x, jnp.float32) @ jnp.asarray(ws[0], jnp.float32).T
                  if promote else x @ ws[0].T)
        scores = {"sigmoid_bias": jax.nn.sigmoid, "softmax": jax.nn.softmax,
                  "softmax_topk": lambda z: z}[a["norm"]](logits)
        bias = (jnp.asarray(ws[1], jnp.float32) if promote else ws[1]) if len(ws) > 1 else None
        selection = scores + bias if bias is not None and a["norm"] != "softmax_topk" else scores
        _, ids = jax.lax.top_k(selection, k)
        chosen = jnp.take_along_axis(scores, ids, -1)
        gates = (jax.nn.softmax(chosen) if a["norm"] == "softmax_topk"
                 else chosen / (chosen.sum(-1, keepdims=True) + 1e-20))
        result = (ids, gates * a["scale"])
        if len(outputs) > 2:
            live = jnp.ones((b, t), bool) if live_tokens is None else live_tokens
            # Static shapes for replay. Empty batches have zero auxiliary
            # loss and zero gradient, including on the softmax path.
            count = jnp.maximum(live.sum(), 1)
            votes = jnp.broadcast_to(live[..., None], ids.shape).astype(jnp.float32)
            freq = jnp.bincount(ids.ravel(), weights=votes.ravel(), length=e) / (count * k)
            probs = jax.nn.softmax(jnp.where(live[..., None], logits, 0.))
            mean = jnp.where(live[..., None], probs, 0.).sum((0, 1)) / count
            result += (e * (mean * freq).sum(),)
        return result
    if kind == "GroupedMoE":
        y = _routed_swiglu_vjp(x, ws[0], ws[1], xs[1], xs[2], interpret=interpret,
                               gate_cap=a["gate_cap"], up_cap=a["up_cap"],
                               recompute_pair=a.get("recompute_pair"), pair_dtype=a.get("pair_dtype"))
        return _conv_train(y, ws[2:], {"res": True}) if a.get("fused_conv") else y
    if kind == "FusedLinearCrossEntropy":
        # The byte projection follows the ordinary matrices and optional bias.
        weights = ws[:-1] if "byte_features" in inputs else ws
        bias = weights[-1] if a["bias"] else None
        matrices = weights[:-1] if a["bias"] else weights
        head = jnp.concatenate(matrices, axis=0) if len(matrices) > 1 else matrices[0]
        if "byte_features" in inputs:
            head = head + xs[inputs.index("byte_features")] @ ws[-1].T
        loss = tiled_linear_ce_vjp(_rotate(x) if a["rot128"] else x, head, xs[1],
                                   bias=bias, interpret=interpret,
                                   **{k: a[k] for k in ("chunk_size", "v_tile", "softcap", "ignore_index")})
        if "jepa.predictions" in inputs:
            loss += _prediction_loss(*xs[2:6], fjepa=fjepa, labels=xs[1])
        return loss + sum(y for key, y in zip(inputs, xs) if key.endswith(".load_balance"))
    return _hybrid_op(kind, a, xs, ws, interpret)


def _documents(tokens):
    import jax.numpy as jnp

    end = (tokens == 1) | (tokens < 0)
    return jnp.where(tokens < 0, -1, end.cumsum(1) - end)


def _hybrid_op(kind, a, xs, ws, interpret):
    import jax
    import jax.numpy as jnp

    x = xs[0]
    b, t = x.shape[:2]
    if kind == "RowReduce":
        if a["monoid"] != "dot":
            raise ValueError(f"unsupported JAX RowReduce monoid {a['monoid']!r}")
        y = x * xs[1]
        if "width" not in a:
            return y.sum(-1)
        y = y.reshape(*x.shape[:-1], a["width"], -1)
        return y.sum(-1) * y.shape[-1]**-.5
    if kind == "HyperConnection":
        c = a["C"]
        if a["mode"] == "init":
            return jnp.tile(x, c)
        if a["mode"] == "inject":
            return x + (xs[2][..., :, None] * xs[1][..., None, :]).reshape(x.shape)
        low = (x @ ws[0].T) / c
        gate = jax.nn.sigmoid(jax.nn.silu(low) @ ws[1].T)
        y = (x * gate).reshape(b, t, c, -1).mean(-2)
        return (y, 2 * jax.nn.sigmoid((x @ ws[2].T) / c)) if a["mode"] == "read" else y
    if kind == "GatedDeltaNet":
        hk, hv, dk, dv = (a[k] for k in ("H_k", "H_v", "D_k", "D_v"))
        q, k, v = jnp.split(x, (hk*dk, 2*hk*dk), -1)

        def normalized(y):
            y = y.reshape(b, t, hk, dk)
            return y * jax.lax.rsqrt((y*y).sum(-1, keepdims=True) + a["eps"])
        decay = -jnp.exp(ws[0]) * jax.nn.softplus(xs[1] + ws[1])
        y, _ = gated_deltanet_vjp(jnp.zeros((b, hv, dk, dv), x.dtype), normalized(q) * dk**-.5,
                                  normalized(k), v.reshape(b, t, hv, dv), decay, jax.nn.sigmoid(xs[2]),
                                  chunk_c=min(t, a["chunk_c"]), interpret=interpret)
        # The inference journal is dead after removal of the commit.
        return y.reshape(b, t, -1), None
    if kind == "SparseIndexerAttention":
        h, kv, d, r, block = (a[k] for k in ("H", "KV", "HD", "index_dim", "block_size"))
        pos = jnp.arange(t)
        paired = x.reshape(b, t, h, -1)

        def project(z, weight, where=pos):
            return _rotary(_unit_rms(z, a["eps"]) * (weight + 1), where, a["rope_dim"], a["theta"])
        q = project(paired[..., :d], ws[0])
        k = project(xs[1].reshape(b, t, kv, d), ws[1])
        query = project(xs[3].reshape(b, t, -1, r), ws[2])
        raw = xs[4]
        count = t // block
        mask = True
        blocks = jnp.zeros_like(raw)
        if count:
            pooled = raw[:, :count*block].reshape(b, count, block, r).mean(2)
            keys = project(pooled[..., None, :], ws[3], jnp.arange(count)*block)[..., 0, :]
            complete = (pos + 1) // block
            blocks = keys[:, (complete - 1).clip(0)] * ((pos + 1) % block == 0)[:, None]
            scores = jax.nn.relu(query @ keys[:, None].swapaxes(-1, -2)).sum(-2)
            scores = jnp.where(jnp.arange(count) < complete[:, None], scores, -jnp.inf)
            rank = jnp.argsort(jnp.argsort(-scores))
            mask = ((pos // block >= complete[:, None]) |
                    (rank[:, :, (pos // block).clip(max=count-1)] < a["budget"] // block))
        y = _gqa((q, k, xs[2], paired[..., d:].reshape(b, t, -1)), a, mask)
        return y, k.reshape(b, t, -1), xs[2], blocks, raw
    raise ValueError(f"Unsupported training operator {kind}")


def _tower(ids, ws):
    """Byte and digit features for the logical vocabulary used by the training tape."""
    import jax
    import jax.numpy as jnp

    table, emb, cnt, left, right, taps, pw, flags_w, flags_b, pool, proj, numeric = ws
    size = table.shape[0]
    alphabet = bytes(2) + b"0123456789,._aA" + bytes(range(17, 256))
    rows = [b"", b""][:size] + [alphabet[i:i+1] if i < 256 else str(i).encode() for i in range(2, size)]
    stems = [row.lstrip(b" ") for row in rows]
    flags = jnp.asarray([(r.startswith(b" "), s.isalpha() and s.islower(), s.istitle(), s != s.lower())
                         for r, s in zip(rows, stems)], emb.dtype)
    counts = np.array([len(row) for row in rows])
    hist = np.zeros((size, 256), np.float32)
    np.add.at(hist, (np.repeat(np.arange(size), counts), np.frombuffer(b"".join(rows), np.uint8)), 1.)
    hist /= np.sqrt(counts[:, None].clip(min=1))
    lengths = np.array([len(s) for s in stems])[:, None]
    width = max(1, int(lengths.max()))
    data = np.frombuffer(b"".join(s.ljust(width, bytes(1)) for s in stems), np.uint8).reshape(size, width)
    pos = np.arange(width)
    mask = (pos < lengths)[..., None]
    x = (emb[data] + left[:width] + right[(lengths - pos - 1).clip(min=0)]) * mask
    pad = jnp.pad(x, ((0, 0), (1, 1), (0, 0)))
    y = jax.nn.silu((pad[:, :-2]*taps[0] + x*taps[1] + pad[:, 2:]*taps[2]) @ pw.T) * mask
    length = lengths.clip(min=1)
    last = y[np.arange(size), length[:, 0] - 1]
    pooled = jnp.concatenate((y[:, 0], last, y.sum(1) / jnp.sqrt(length), flags @ flags_w.T + flags_b), -1)
    features = jnp.concatenate((jnp.asarray(hist) @ cnt, pooled @ pool.T), -1)
    features = _unit_rms(features, 1e-12) * (2 / math.sqrt(128))
    docs = _documents(ids)
    digit = jnp.array([len(r) == 1 and r.isdigit() for r in rows])[ids] & (docs >= 0)
    sep = jnp.array([r in (b",", b".", b"_") for r in rows])[ids]
    start = jnp.pad(docs[:, 1:] != docs[:, :-1], ((0, 0), (1, 0)), constant_values=True) | (docs < 0)
    bridge = sep & jnp.pad(digit[:, :-1], ((0, 0), (1, 0))) & ~start
    prefix = digit.cumsum(1)
    base = jax.lax.cummax(jnp.where(start | ~(digit | bridge), prefix - digit, 0), 1)
    run = (prefix - base)[..., None]
    bits = (run >> jnp.arange(14)) & 1
    positions = jnp.concatenate((bits, jnp.log2(run + 1), bridge[..., None]), -1)
    return table[ids] + features[ids] @ proj.T + .1 * (positions @ numeric.T), features


def _prediction_loss(pred, gates, target, tokens, *, fjepa=None, labels=None):
    """Four horizons with detached targets and the last accepted ZCA transform."""
    import jax
    import jax.numpy as jnp

    pred, gates, target, tokens = map(jnp.asarray, (pred, gates, target, tokens))
    b, t = tokens.shape
    if t < 4:
        return pred.sum() * 0.
    step = {k: jax.lax.stop_gradient(jnp.asarray(v)) for k, v in _fjepa_inputs(fjepa).items()}
    for key in ("docs", "next_tags", "history", "completed", "phase"):
        if key in step and not jnp.issubdtype(step[key].dtype, jnp.integer):
            raise ValueError(f"expected integer F-JEPA {key}")
    for key in ("docs", "next_tags", "completed", "phase", "scale"):
        if key in step and step[key].shape != ((b, t) if key in ("docs", "next_tags") else ()):
            raise ValueError(f"invalid F-JEPA {key} dimensions")
    completed = step.get("completed", 0)
    phase = step.get("phase", completed % 4)
    scale = step.get("scale", 2.)
    valid = (completed >= 0) & (phase >= 0) & (phase < 4) & (scale >= 0)
    docs = jnp.where(tokens == 1, -1, step["docs"] if "docs" in step else _documents(tokens))
    query = jnp.arange(t // 4) * 4 + phase % 4
    positive = query[:, None] + jnp.array([2, 4, 8, 16])
    pos = positive.clip(max=t-1)
    live = (positive < t) & (docs[:, query, None] == docs[:, pos]) & (docs[:, pos] >= 0)
    gates = gates.reshape(b, t, 4, -1, 2)[:, query]
    k = gates.shape[-2]
    u = pred.reshape(b, t, 4, k, -1)[:, query]
    d, width = u.shape[-1], target.shape[-1]
    u = u / jnp.sqrt(jnp.maximum((u*u).sum(-1, keepdims=True), 1e-12))
    basis = step.get("basis")
    if basis is None:
        sample = np.random.default_rng(20261217).standard_normal((max(width, d), min(width, d)))
        basis = np.linalg.qr(sample)[0]
        if width >= d:
            basis = basis.T
    mean, zca = step.get("zca_mean"), step.get("zca_mat")
    if (mean is None) != (zca is None):
        raise ValueError("incomplete F-JEPA whitening")
    if basis.shape != (d, width) or (mean is not None and (mean.shape != (d,) or zca.shape != (d, d))):
        raise ValueError("invalid F-JEPA target dimensions")
    latent = _unit_rms(jax.lax.stop_gradient(target)) @ jnp.asarray(basis, u.dtype).T
    z = jnp.where((docs >= 0)[..., None], latent, 0.)
    if mean is not None:
        z = (z - mean) @ zca.T
    v = z / jnp.maximum(jnp.linalg.norm(z, axis=-1, keepdims=True), 1e-6)
    route = gates[..., 0]
    kappa = 32 * jax.nn.sigmoid(gates[..., 1])
    gold = (u * v[:, pos, None, :]).sum(-1)
    time = jnp.arange(t)
    anchor = jnp.arange(16)
    other = (jnp.arange(b)[:, None] + 1 + anchor % max(1, b-1)) % b
    start = (query // 256) * 256
    window = (time >= start[:, None] - 120) & (time < start[:, None] + 376)
    nxt = step.get("next_tags", labels)
    if nxt is None:
        nxt = jnp.where((time+1 < t) & (docs == jnp.roll(docs, -1, 1)), jnp.roll(tokens, -1, 1), -100)
    else:
        nxt = jnp.asarray(nxt)
    hist = step.get("history")
    if hist is None:
        prev = jnp.where((time > 0) & (docs == jnp.roll(docs, 1, 1)), jnp.roll(tokens, 1, 1), -1)
        hist = jnp.stack((tokens, prev), axis=-1)
    # Compare both IDs directly. Arithmetic packing can collide or turn a
    # valid high-vocabulary bigram into a negative missing-history sentinel.
    previous = None
    if hist.ndim == 3 and hist.shape[-1] >= 2:
        hist, previous = hist[..., 0], hist[..., 1]
    if hist.shape != (b, t):
        raise ValueError("invalid F-JEPA history dimensions")

    def extend(x):
        return jnp.concatenate((x, x[other, anchor*t // 16]), axis=1) if b > 1 else x
    keep = (extend(docs)[:, None, None] >= 0) & (nxt[:, pos, None] != extend(nxt)[:, None, None])
    distinct = (hist[:, pos, None] < 0) | (hist[:, pos, None] != extend(hist)[:, None, None])
    if previous is not None:
        distinct |= previous[:, pos, None] != extend(previous)[:, None, None]
    keep &= distinct
    keep &= jnp.pad(window[None, :, None], ((0, 0), (0, 0), (0, 0), (0, keep.shape[-1]-t)),
                    constant_values=True)
    dots = u @ extend(v).swapaxes(-1, -2)[:, None, None]
    scores = kappa[..., None] * (dots - gold[..., None])
    logits = jnp.where(keep[..., None, :], scores, -jnp.inf)
    nce = jax.nn.logsumexp(jnp.concatenate((jnp.zeros_like(gold[..., None]), logits), -1), -1)
    nu = .5 * (d-1)
    root = jnp.sqrt(nu**2 + kappa*kappa)
    vmf = root - nu - nu * jnp.log((nu + root)/(2*nu)) - kappa*gold
    joint = jax.nn.log_softmax(route) - .25*vmf - .75*nce
    count = jnp.maximum(1, live.sum((0, 1)))
    loss = -(jax.nn.logsumexp(joint, -1)*live).sum((0, 1)) / (32 * count)
    if k > 1:
        marginal = (jax.nn.softmax(joint)*live[..., None]).sum((0, 1)) / count[:, None]
        kl = (marginal * jnp.log(jnp.where(marginal > 0, marginal*k, 1.))).sum(-1)
        gram = u @ u.swapaxes(-1, -2)
        penalty = (gram**2 * (1 - jnp.eye(k))).sum((-1, -2)) / (k*(k-1))
        loss += .05*kl + .02*(penalty*live).sum((0, 1))/count
    return jnp.where(valid, scale * (jnp.array([.4, .28, .2, .12]) * loss).sum(), jnp.nan)


def pass7_rope(q, k, *, head_dim=128, combined=False, barrier=False, use_pallas=False,
               tile=128, interpret=False):
    """Rotate Q and K, optionally sharing one VJP and its layout conversions."""
    import jax.numpy as jnp
    from jax import lax

    b, t = q.shape[:2]
    tables = precompute_rope_tables(t, head_dim)

    def rotate(a):
        shaped = a.reshape(b, t, -1, head_dim)
        return fused_rope_vjp(shaped, *tables, use_pallas=use_pallas,
                              interpret=interpret, tile=tile).reshape(a.shape)

    if combined:
        q, k = jnp.split(rotate(jnp.concatenate((q, k), -1)), (q.shape[-1],), axis=-1)
    else:
        q, k = rotate(q), rotate(k)
    return lax.optimization_barrier((q, k)) if barrier else (q, k)


def splash_capabilities():
    """Inspect the installed Splash API without assuming a particular SDK."""
    import inspect
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as splash

    return {name: tuple(inspect.signature(getattr(splash, name)).parameters)
            for name in ("make_splash_mha", "BlockSizes")}


def _xla_chunked_ce(z, w, labels, chunk):
    """Replay FP32 logsumexp stripes in the VJP, keeping the weights shared."""
    import jax
    import jax.numpy as jnp

    n = labels.size
    rows = min(n, chunk)
    if rows <= 0:
        raise ValueError("empty CE chunk")
    pad = -n % rows
    x = jnp.pad(z.reshape(n, -1), ((0, pad), (0, 0))).reshape(-1, rows, w.shape[1])
    ids = jnp.pad(_signed_ids(labels).ravel(), (0, pad), constant_values=-100).reshape(-1, rows)

    @jax.checkpoint
    def stripe(pair):
        hidden, target = pair
        logits = _training_dot(True)(hidden, w.T)
        gold = jnp.take_along_axis(logits, jnp.maximum(target, 0)[:, None], axis=1)[:, 0]
        return jnp.where(target == -100, 0., jax.nn.logsumexp(logits, axis=1) - gold).sum()

    return jax.lax.map(stripe, (x, ids)).sum() / jnp.maximum((ids != -100).sum(), 1)


def pass7_training_stages(*, rope_mode="xla", rope_tile=128, rope_barrier=True, rope_combined=False,
                          qkv_mode="xla_bf16", gate="split", bf16_x=True, ce_save=True,
                          ce_chunk=4096, ce_vtile=8192, fast_linear_xla=True,
                          attention="flash", q_tile=512, k_tile=512, preclean_bwd=False,
                          block_q_dq=None, block_kv_dq=None, block_q_dkv=None, block_kv_dkv=None,
                          block_kv_compute=None, block_kv_dkv_compute=None, splash_options=None,
                          xla_fused_ce=False, bf16_down=False,
                          centered_bf16=False, bf16_dlogits=False, bf16_silu=False, bf16_rms=False,
                          head_dim=128, window=512, reference=False, interpret=False):
    """Stages of the v6e windowed decoder benchmark, also usable in isolation.

    Defaults reproduce the Pass 6 split / barrier / saved-logits path on
    BF16 parameters and inputs. Pass FP32 masters with reference=True for
    the bounded FP32 attention and tiled CE control. GQA is 2:1.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    if (gate not in ("split", "pair", "custom") or attention not in ("flash", "xla", "splash", "splash_tuned")
            or qkv_mode not in ("xla_bf16", "native") or rope_mode not in ("xla", "pallas")):
        raise ValueError("invalid v6e training mode")
    bf = jnp.bfloat16

    def linear(x, w):
        if reference:
            return x @ w.T
        return jnp.matmul(x.astype(bf), w.T.astype(bf), precision=lax.Precision.DEFAULT,
                          preferred_element_type=jnp.float32).astype(bf)

    def residual(x, a, w):
        if not reference and not fast_linear_xla:
            return x + training_linear_vjp(a, w, bf16_matmul=True)
        return x + linear(a, w)

    def project(x, norm, w):
        if reference or qkv_mode == "native":
            return rms_projection_vjp(x, norm, w, interpret=interpret, bf16_matmul=not reference,
                                      native_bf16=not reference)
        return linear(_unit_rms(x.astype(bf if bf16_rms else jnp.float32))*norm, w)

    def rope(packed):
        width = packed.shape[-1]
        q, k, v = jnp.split(packed, (width//2, 3*width//4), axis=-1)
        q, k = pass7_rope(q, k, head_dim=head_dim, combined=rope_combined,
                          barrier=rope_barrier and not reference, tile=rope_tile,
                          use_pallas=not reference and rope_mode == "pallas", interpret=interpret)
        return q, k, v

    def attend(q, k, v):
        b, t, width = q.shape
        heads = width // head_dim
        if reference:
            return _gqa((q, k, v), dict(H=heads, KV=heads//2, HD=head_dim, window=window),
                        bounded=True, use_flash_train=False)
        query, key, value = (a.reshape(b, t, -1, head_dim) for a in (q, k, v))
        if attention == "xla":
            out = jax.nn.dot_product_attention(query, key, value, is_causal=True,
                                               local_window_size=(window-1, 0), implementation="xla")
            return out.reshape(q.shape)
        query, key, value = (a.swapaxes(1, 2) for a in (query, key, value))
        if attention in ("splash", "splash_tuned"):
            from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as splash
            from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as masks
            local = masks.LocalMask((t, t), (window-1, 0), offset=0)
            sizes = None
            if attention == "splash_tuned":
                sizes = splash.BlockSizes(block_q=q_tile, block_kv=k_tile,
                                          block_kv_compute=block_kv_compute or k_tile,
                                          block_q_dkv=block_q_dkv or q_tile,
                                          block_kv_dkv=block_kv_dkv or k_tile,
                                          block_kv_dkv_compute=block_kv_dkv_compute or block_kv_dkv or k_tile,
                                          block_q_dq=block_q_dq or q_tile,
                                          block_kv_dq=block_kv_dq or k_tile)
            supported = splash_capabilities()["make_splash_mha"]
            opts = dict(head_shards=1, q_seq_shards=1, interpret=interpret, block_sizes=sizes)
            for name, value in (splash_options or {}).items():
                if name not in supported:
                    raise ValueError(f"unsupported Splash argument {name}")
                opts[name] = value
            fn = splash.make_splash_mha(masks.MultiHeadMask((local,)*heads),
                                        **{k: v for k, v in opts.items() if k in supported})
            out = jax.vmap(fn)(query * head_dim**-.5, key, value)
        else:
            out = flash_attn_train(query, key, value, window=window, q_tile=q_tile, k_tile=k_tile,
                                   bf16_matmul="bf16_fast", native_bf16=True, interpret=interpret,
                                   preclean_bwd=preclean_bwd, block_q_dq=block_q_dq,
                                   block_kv_dq=block_kv_dq, block_q_dkv=block_q_dkv,
                                   block_kv_dkv=block_kv_dkv)
        return out.swapaxes(1, 2).reshape(q.shape)

    def mlp(x, norm, w):
        if reference:
            g, u = jnp.split(project(x, norm, w), 2, -1)
            return jax.nn.silu(g)*u
        if gate == "custom":
            return fused_rms_gate_up_swiglu_vjp(x, norm, w, bf16_matmul=True,
                                                native_bf16=True)
        a = (_unit_rms(x.astype(bf if bf16_rms else jnp.float32))*norm).astype(bf)
        if gate == "split":
            g, u = (linear(a, part) for part in jnp.split(w, 2, 0))
        else:
            g, u = jnp.split(linear(a, w), 2, -1)
        if bf16_silu:
            return jax.nn.silu(g)*u
        return (jax.nn.silu(g.astype(jnp.float32))*u.astype(jnp.float32)).astype(bf)

    def down(x, a, w):
        if reference or not bf16_down:
            return residual(x, a, w)
        return x + jnp.matmul(a.astype(bf), w.T.astype(bf), precision=lax.Precision.DEFAULT,
                              preferred_element_type=bf)

    def ce(z, w, labels):
        if reference:
            return tiled_linear_ce_vjp(z, w, labels, interpret=interpret, matmul_mode="fp32")
        if xla_fused_ce:
            return _xla_chunked_ce(z, w, labels, ce_chunk)
        return tiled_linear_ce_vjp(z, w, labels, interpret=interpret, chunk_size=ce_chunk,
                                   v_tile=ce_vtile, matmul_mode="bf16_fast", save_logits=ce_save,
                                   centered_bf16=centered_bf16, bf16_dlogits=bf16_dlogits)

    return dict(rms_proj=project, rope=rope, flash_attn=attend, o_proj_residual=residual,
                gate_up_swiglu=mlp, down_residual=down, linear_ce=ce)


def build_pass7_training_step(**options):
    """Return loss and gradients of (norm1, QKV, O, norm2, gate_up, down, head) and x."""
    import jax
    import jax.numpy as jnp

    stages = pass7_training_stages(**options)

    def objective(params, x, labels):
        n1, qkv, wo, n2, gu, down, head = params
        if options.get("bf16_x", True) and not options.get("reference", False):
            x = x.astype(jnp.bfloat16)
        packed = stages["rms_proj"](x, n1, qkv)
        attn = stages["flash_attn"](*stages["rope"](packed))
        y = stages["o_proj_residual"](x, attn, wo)
        hidden = stages["gate_up_swiglu"](y, n2, gu)
        z = stages["down_residual"](y, hidden, down)
        return stages["linear_ce"](z, head, labels)

    return jax.value_and_grad(objective, argnums=(0, 1))
