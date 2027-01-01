"""Passive CPU rollout capture and independent, teacher-forced offline replay."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType

import numpy as np

from selkie.models.llama import decoder_fixture
from selkie.numeric import bf16_fence_np
from selkie.numpy_ref import eval_op
from selkie.ops import OpKind
from selkie.rl_contracts import (
    BPB_PER_NAT, ContractValidationError,
    RolloutArtifact, RolloutKernelReceipt, RolloutSequenceEntry,
    canonical_json, decode_rollout_v1, digest_json, strict_loads_json,
    verify_rollout_replay_zero_drift,
)
from selkie.verifier_core import verify_model_spec
from selkie.w75.cascade_bon import (
    DeterministicDFA, Sample, _check_int, _stable_logp,
    cascade_attention_fp32, sample_logits_exact, score_action_on_support,
)


@dataclass(frozen=True)
class DeterministicDecoderSnapshot:
    spec: object
    weights: MappingProxyType
    weights_snapshot_digest: str
    plan_digest: str

    @property
    def config(self):
        return dict(width=self.spec.d_model, layers=len(self.spec.visits), vocab=self.spec.vocab,
                    max_len=self.spec.max_len, max_verify_m=self.spec.max_verify_m)


def _snapshot(spec, weights):
    verify_model_spec(spec)
    expected = {w.name: w.shape for pack in spec.weight_packs for w in pack.weights}
    if weights.keys() != expected.keys():
        raise ContractValidationError("missing or unexpected weights")
    digest = hashlib.sha256()
    frozen = {}
    for name, shape in sorted(expected.items()):
        w = weights[name]
        if w.shape != shape or w.dtype != np.float32 or not np.isfinite(w).all():
            raise ContractValidationError(f"invalid snapshot weight {name}")
        digest.update(canonical_json((name, shape, w.dtype.str)).encode())
        data = w.tobytes(order="C")
        digest.update(data)
        frozen[name] = np.frombuffer(data, dtype=w.dtype).reshape(shape)
    plan = digest_json(dict(graph=repr(spec), runner="w75_eval_op_page128",
                            attn_reduction_spec="fp32_page128", active_M=1,
                            prefill="serial", decode="serial", numpy=np.__version__))
    return DeterministicDecoderSnapshot(spec, MappingProxyType(frozen), digest.hexdigest(), plan)


def build_decoder_snapshot(*, width=64, layers=2, vocab=128, max_len=256, max_verify_m=1,
                           seed=75) -> DeterministicDecoderSnapshot:
    spec = decoder_fixture(width=width, layers=layers, vocab=vocab, max_batch=1,
                           max_len=max_len, max_verify_m=max_verify_m)
    rng = np.random.default_rng(seed)
    weights = {}
    for pack in spec.weight_packs:
        for w in pack.weights:
            weights[w.name] = (np.ones(w.shape, np.float32) if len(w.shape) == 1 else
                               rng.standard_normal(w.shape, dtype=np.float32) / math.sqrt(w.shape[1]))
    return _snapshot(spec, weights)


def save_decoder_snapshot(snapshot, snapshot_dir, *, dfa: DeterministicDFA | None = None):
    path = Path(snapshot_dir)
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / "weights.npz", **snapshot.weights)
    metadata = dict(config=snapshot.config, plan_digest=snapshot.plan_digest,
                    weights_snapshot_digest=snapshot.weights_snapshot_digest)
    (path / "snapshot.json").write_text(canonical_json(metadata), encoding="ascii")
    if dfa is not None:
        (path / "dfa.json").write_text(canonical_json(dfa.to_dict()), encoding="ascii")


def load_decoder_snapshot(snapshot_dir):
    path = Path(snapshot_dir)
    meta = strict_loads_json((path / "snapshot.json").read_bytes())
    spec = decoder_fixture(max_batch=1, **meta["config"])
    with np.load(path / "weights.npz", allow_pickle=False) as archive:
        snapshot = _snapshot(spec, dict(archive))
    if (snapshot.plan_digest != meta["plan_digest"] or
            snapshot.weights_snapshot_digest != meta["weights_snapshot_digest"]):
        raise ContractValidationError("snapshot digest mismatch")
    return snapshot


def load_dfa(dfa_path) -> DeterministicDFA:
    return DeterministicDFA.from_dict(strict_loads_json(Path(dfa_path).read_bytes()))


def _receipt(snapshot, sequences, *, dfa: DeterministicDFA | None = None):
    choice = dict(kernel="w75_eval_op_page128", exactness="bit_exact", max_error_bound=0.,
                  split_k=1, attn_reduction_spec="fp32_page128")
    launches = tuple(digest_json(dict(phase=phase, plan=snapshot.plan_digest, **choice))
                     for phase in ("prefill", "decode"))
    sampler = dict(
        version="legal-temperature-stable-id-topk-inclusive-topp-v1",
        rng="sha256-le-QIQ-high53",
        normalization="fp64-lse-fp32",
        parameters=[
            (s.seed, s.branch_id, s.temperature, s.top_k, s.top_p,
             s.max_new_tokens, s.eos_token_id)
            for s in sequences
        ],
    )
    dfa_digest = "" if dfa is None else dfa.canonical_digest()
    return RolloutKernelReceipt(snapshot.plan_digest, digest_json(choice), launches,
                                snapshot.weights_snapshot_digest, digest_json(sampler),
                                dfa_digest=dfa_digest)


def _wipe_buffers(buffers):
    """Cancellation-safe wipe: drain every registered array even on BaseException."""
    failed = False
    first_cancel: BaseException | None = None
    seen = set()
    for a in buffers:
        if not isinstance(a, np.ndarray) or id(a) in seen:
            continue
        seen.add(id(a))
        try:
            a.flags.writeable = True
            a.fill(0)
            if np.any(a.view(np.uint8)):
                failed = True
        except BaseException as exc:
            failed = True
            if first_cancel is None and not isinstance(exc, Exception):
                first_cancel = exc
            try:
                a.flags.writeable = True
                a.fill(0)
            except BaseException:
                pass
    if first_cancel is not None:
        raise first_cancel
    if failed:
        raise RuntimeError("episode wipe failed")


def _eval_gqa_page128(node, env, state):
    """Truthful FP32 page-128 online-softmax execution for OpKind.GQAAttention."""
    attrs = dict(node.attrs)
    q = env[node.inputs[0]]
    pending_k = env[node.inputs[1]]
    pending_v = env[node.inputs[2]]
    pos = int(env["position"])
    h, kv, d = attrs["H"], attrs["KV"], attrs["HD"]
    if attrs.get("rel") or attrs.get("sinks") or attrs.get("o_gate") or attrs.get("window", 0):
        raise ContractValidationError("page128 bridge supports dense GQA decoder_fixture ops only")
    if attrs.get("kv_codec") == "fp8":
        raise ContractValidationError("page128 bridge requires FP32/BF16 KV cache")
    history = state[node.state_reads[0]]
    # history shape: (batch=1, 2, max_len, kv, d) -> prefix shape: (kv, pos, d)
    k_prefix = history[0, 0, :pos].transpose(1, 0, 2)
    v_prefix = history[0, 1, :pos].transpose(1, 0, 2)
    k_cur = pending_k[0, 0].reshape(kv, 1, d)
    v_cur = pending_v[0, 0].reshape(kv, 1, d)
    q_cur = q[0, 0].reshape(h, d)
    out = np.zeros_like(q, np.float32)
    out[0, 0] = cascade_attention_fp32(q_cur, k_prefix, v_prefix, k_cur, v_cur, page_size=128).reshape(-1)
    y = bf16_fence_np(out)
    _wipe_buffers((out,))
    return {node.outputs[0].name: y}


def _eval_spec_step_page128(spec, weights, inputs, state, slots, weight_codecs):
    """Execute one serial active_M=1 step via eval_op + real fp32_page128 attention,
    tracking and unconditionally wiping EVERY intermediate SSA array on exit or cancel."""
    scratch = []
    env = dict(inputs)
    mask = np.arange(spec.max_verify_m) < np.array([[1]])
    scratch.append(mask)
    control_keys = frozenset(("ancestors", "path", "active_M", "position", "cursor", "rng"))
    try:
        for key, value in list(env.items()):
            if key in control_keys:
                continue
            arr = np.asarray(value)
            if arr.ndim >= 2 and arr.shape[:2] == mask.shape:
                valid = mask.reshape(*mask.shape, *(1,) * (arr.ndim - 2))
                masked = np.where(valid, arr, 0)
                scratch.append(masked)
                env[key] = masked
        for node in spec.ops:
            if node.op is OpKind.GQAAttention:
                results = _eval_gqa_page128(node, env, state)
            else:
                results = eval_op(node, env, weights, state, slots=slots,
                                  schema_version=spec.schema_version, block_sizes={},
                                  weight_codecs=weight_codecs, spec=spec)
            for value in results.values():
                scratch.append(value)
            if node.op != OpKind.TreeVerifyCommit:
                for name, value in list(results.items()):
                    if value.shape[:2] == mask.shape:
                        valid = mask.reshape(*mask.shape, *(1,) * (value.ndim - 2))
                        masked = np.where(valid, value, 0)
                        scratch.append(masked)
                        results[name] = masked
            env.update(results)
        return np.array(env["logits"][0, 0], dtype=np.float32, copy=True)
    finally:
        _wipe_buffers(scratch)


@contextmanager
def _episode(snapshot):
    """Own every KV, input, intermediate and result buffer until verified wipe."""
    spec = snapshot.spec
    buffers = []
    status = {"wipe_verified": False}
    slots = {s.name: s for s in spec.state_slots}
    weight_codecs = {w.name: w.codec for pack in spec.weight_packs for w in pack.weights}
    bound_weights = dict(snapshot.weights)
    for pack in spec.weight_packs:
        for w in pack.weights:
            if w.tied_to:
                bound_weights[w.name] = bound_weights[w.tied_to]

    def own(a):
        buffers.append(a)
        return a

    try:
        state = {slot.name: own(np.zeros(slot.shape, np.float32)) for slot in spec.state_slots}
        tokens = own(np.zeros((1, spec.max_verify_m), np.int32))
        ancestors = own(np.arange(spec.max_verify_m, dtype=np.int32) - 1)
        logits = own(np.empty(spec.vocab, np.float32))

        def forward(token, position):
            if not 0 <= token < spec.vocab or not 0 <= position < spec.max_len:
                raise ContractValidationError("token or position outside snapshot")
            tokens[0, 0] = token
            inputs = dict(tokens=tokens, ancestors=ancestors, position=position, active_M=1)
            step_logits = _eval_spec_step_page128(spec, bound_weights, inputs, state,
                                                  slots, weight_codecs)
            try:
                logits[:] = step_logits
            finally:
                _wipe_buffers((step_logits,))
            return logits

        yield forward, status
    finally:
        _wipe_buffers(buffers)
        status["wipe_verified"] = True


def _prefill(forward, prompt):
    if not prompt:
        raise ContractValidationError("empty prompt")
    for position, token in enumerate(prompt):
        logits = forward(token, position)
    return logits


def _intern_support(hashes: list[str], index_by_hash: dict[str, int], support_hash: str) -> int:
    idx = index_by_hash.get(support_hash)
    if idx is None:
        idx = len(hashes)
        hashes.append(support_hash)
        index_by_hash[support_hash] = idx
    return idx


class PassiveRolloutRecorder:
    """No callbacks, tools or updates. Publish records only after verified teardown."""

    def __init__(self, snapshot):
        self.snapshot = snapshot

    def record(self, prompt_ids, *, max_new_tokens=8, seed=0, seq_id=0, branch_id=0,
               temperature=1., top_k=0, top_p=1., eos_token_id=None,
               dfa: DeterministicDFA | None = None):
        prompt = tuple(_check_int(t, "prompt_token", upper=self.snapshot.spec.vocab) for t in prompt_ids)
        budget = _check_int(max_new_tokens, "max_new_tokens", allow_zero=False,
                            upper=self.snapshot.spec.max_len + 1)
        seed_i = _check_int(seed, "seed", upper=2**64)
        seq_i = _check_int(seq_id, "seq_id", upper=2**64)
        branch_i = _check_int(branch_id, "branch_id", upper=2**32)
        top_k_i = _check_int(top_k, "top_k", upper=2**32)
        eos_i = None if eos_token_id is None else _check_int(eos_token_id, "eos_token_id",
                                                             upper=self.snapshot.spec.vocab)
        if not prompt or len(prompt) + budget > self.snapshot.spec.max_len:
            raise ContractValidationError("invalid prompt or generation length")
        records, hashes, index_by_hash = [], [], {}
        terminal_status = "length"
        dfa_state = 0 if dfa is None else dfa.initial_state
        with _episode(self.snapshot) as (forward, wipe_state):
            logits = _prefill(forward, prompt)
            for step in range(budget):
                pos = len(prompt) + step
                if step:
                    logits = forward(records[-1].token_id, pos - 1)
                legal = None if dfa is None else dfa.legal_tokens(dfa_state)
                trans = None if dfa is None else dfa.step
                sample = sample_logits_exact(
                    logits, temperature=temperature, top_k=top_k_i, top_p=top_p,
                    seed=seed_i, branch_id=branch_i, rng_counter=step,
                    legal_token_ids=legal, dfa_state_before=dfa_state, dfa_transition=trans,
                )
                dfa_state = sample.dfa_state_after
                eos = (eos_i is not None and sample.token_id == eos_i)
                sup_idx = _intern_support(hashes, index_by_hash, sample.support_hash)
                records.append(sample.record(seq_i, branch_i, pos, step, sup_idx, eos))
                if eos:
                    terminal_status = "eos"
                    break
        seq = RolloutSequenceEntry(
            seq_i, branch_i, None, prompt, 0, len(records), terminal_status,
            seed_i, temperature, top_k_i, top_p, wipe_state["wipe_verified"],
            max_new_tokens=budget, eos_token_id=eos_i,
        )
        return RolloutArtifact(_receipt(self.snapshot, (seq,), dfa=dfa), (seq,),
                               tuple(records), tuple(hashes))


def _q4(snapshot):
    weights = {}
    for name, w in snapshot.weights.items():
        if w.ndim == 1:
            weights[name] = w
            continue
        groups = w.reshape(-1, 64)
        scale = np.max(np.abs(groups), axis=1, keepdims=True) / 7
        scale[scale == 0] = 1
        weights[name] = (np.rint(groups / scale) * scale).reshape(w.shape)
    return _snapshot(snapshot.spec, weights)


def _perturb(logits, token, support, temperature, mbpb) -> bool:
    """Lower the action logit so its normalized behavior log-prob falls by d nats.
    Returns False if support is a singleton where behavior probability is identically 1."""
    if len(support) <= 1:
        return False
    d = mbpb / (1000.0 * BPB_PER_NAT)
    t = temperature if temperature > 0.0 else 1.0
    logp = _stable_logp(logits.astype(np.float64), token, support, t)
    complement = -math.expm1(logp)
    if complement <= 0.0:
        return False
    shift = math.log1p(math.expm1(d) / complement)
    logits[token] -= t * shift
    return True


def replay_rollout_artifact(snapshot_dir, rollout_bytes, *, inject_logit_drift_mbpb=0.,
                            inject_quant_bits=None, clip_eps=.2,
                            dfa: DeterministicDFA | None = None):
    """Independently replay sequences, stopping decisions, DFA transitions and support hashes."""
    if (inject_quant_bits not in (None, 4) or isinstance(inject_logit_drift_mbpb, bool)
            or not math.isfinite(inject_logit_drift_mbpb) or inject_logit_drift_mbpb < 0):
        raise ContractValidationError("invalid replay perturbation")
    served = decode_rollout_v1(rollout_bytes)
    if served.receipt.dfa_digest:
        if dfa is None or dfa.canonical_digest() != served.receipt.dfa_digest:
            raise ContractValidationError("missing or mismatched DFA for DFA-active rollout")
    elif dfa is not None:
        raise ContractValidationError("unexpected DFA supplied for non-DFA rollout")
    clean = load_decoder_snapshot(snapshot_dir)
    snapshot = clean if inject_quant_bits is None else _q4(clean)
    records, replayed_sequences, hashes, index_by_hash = [], [], [], {}
    full_support_hash = digest_json(tuple(range(clean.spec.vocab)))
    perturbed_steps = 0
    for seq in served.sequences:
        seq_start = len(records)
        served_block = served.records[seq.token_offset:seq.token_offset + seq.token_count]
        dfa_state = 0 if dfa is None else dfa.initial_state
        terminal_status = "length"
        with ExitStack() as stack:
            forward, wipe_main = stack.enter_context(_episode(snapshot))
            if clean is snapshot:
                original, wipe_clean = forward, wipe_main
            else:
                original, wipe_clean = stack.enter_context(_episode(clean))
            logits = _prefill(forward, seq.prompt_tokens)
            baseline = logits if original is forward else _prefill(original, seq.prompt_tokens)
            for step in range(seq.max_new_tokens):
                pos = len(seq.prompt_tokens) + step
                if step:
                    prev_token = records[-1].token_id
                    logits = forward(prev_token, pos - 1)
                    baseline = logits if original is forward else original(prev_token, pos - 1)
                legal = None if dfa is None else dfa.legal_tokens(dfa_state)
                trans = None if dfa is None else dfa.step
                draw = sample_logits_exact(
                    baseline, temperature=seq.temperature, top_k=seq.top_k,
                    top_p=seq.top_p, seed=seq.seed, branch_id=seq.branch_id,
                    rng_counter=step, legal_token_ids=legal,
                    dfa_state_before=dfa_state, dfa_transition=trans,
                )
                if step >= len(served_block):
                    raise ContractValidationError("served trajectory truncated before stopping condition")
                old = served_block[step]
                if old.token_id not in draw.support:
                    raise ContractValidationError("recorded action outside reconstructed support")
                if old.token_id != draw.token_id:
                    raise ContractValidationError("recorded action disagrees with deterministic draw")
                if dfa is not None and (old.dfa_state_before != draw.dfa_state_before
                                        or old.dfa_state_after != draw.dfa_state_after):
                    raise ContractValidationError("recorded DFA state disagrees with replay")
                dfa_state = draw.dfa_state_after
                if inject_logit_drift_mbpb > 0.0:
                    if _perturb(logits, old.token_id, draw.support, seq.temperature, inject_logit_drift_mbpb):
                        perturbed_steps += 1
                result = score_action_on_support(
                    logits, seq.temperature, old.token_id, legal, draw.support,
                    draw.flags, draw.dfa_state_before, draw.dfa_state_after,
                )
                eos = (seq.eos_token_id is not None and old.token_id == seq.eos_token_id)
                sup_idx = _intern_support(hashes, index_by_hash, draw.support_hash)
                records.append(result.record(seq.seq_id, seq.branch_id, pos, step, sup_idx, eos))
                if eos:
                    terminal_status = "eos"
                    break
        replayed_count = len(records) - seq_start
        if replayed_count != len(served_block):
            raise ContractValidationError("served trajectory continued past stopping condition")
        replayed_sequences.append(RolloutSequenceEntry(
            seq.seq_id, seq.branch_id, seq.parent_branch_id, seq.prompt_tokens,
            seq_start, replayed_count, terminal_status, seq.seed, seq.temperature,
            seq.top_k, seq.top_p, wipe_main["wipe_verified"] and wipe_clean["wipe_verified"],
            max_new_tokens=seq.max_new_tokens, eos_token_id=seq.eos_token_id,
            selection_score=seq.selection_score,
        ))
    if inject_logit_drift_mbpb > 0.0 and perturbed_steps == 0:
        raise ContractValidationError(
            "cannot inject behavior-logprob drift on deterministic/singleton support"
        )
    replay = RolloutArtifact(_receipt(snapshot, replayed_sequences, dfa=dfa),
                             tuple(replayed_sequences), tuple(records), tuple(hashes))
    report = verify_rollout_replay_zero_drift(served, replay, clip_eps=clip_eps,
                                              full_support_hash=full_support_hash)
    if inject_logit_drift_mbpb > 0.0 and (report.zero_drift_ok or report.mean_abs_log_ratio_mbpb <= 0.0):
        raise ContractValidationError("injected drift failed to perturb behavior log probabilities")
    return replay, report


def verify_replay_in_fresh_process(snapshot_dir, rollout_path, *, clip_eps=.2,
                                   inject_logit_drift_mbpb=0., inject_quant_bits=None,
                                   dfa_path=None) -> dict:
    """Run a new interpreter with only paths and numerical options crossing the boundary."""
    cmd = [sys.executable, "-B", "-m", "selkie.w75.rollout_bridge", str(snapshot_dir),
           str(rollout_path), "--clip-eps", str(clip_eps), "--drift", str(inject_logit_drift_mbpb)]
    if inject_quant_bits is not None:
        cmd.extend(("--bits", str(inject_quant_bits)))
    if dfa_path is not None:
        cmd.extend(("--dfa", str(dfa_path)))
    child = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return strict_loads_json(child.stdout)


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_dir")
    parser.add_argument("rollout_path", type=Path)
    parser.add_argument("--clip-eps", type=float, default=.2)
    parser.add_argument("--drift", type=float, default=0.)
    parser.add_argument("--bits", type=int)
    parser.add_argument("--dfa", type=Path)
    args = parser.parse_args()
    dfa = None if args.dfa is None else load_dfa(args.dfa)
    replay, report = replay_rollout_artifact(args.snapshot_dir, args.rollout_path.read_bytes(),
                                             clip_eps=args.clip_eps, inject_logit_drift_mbpb=args.drift,
                                             inject_quant_bits=args.bits, dfa=dfa)
    assert "torch" not in sys.modules and "mlx" not in sys.modules
    print(canonical_json(dict(asdict(report), child_pid=os.getpid(), parent_pid=os.getppid(),
                              wipe_verified=bool(replay.sequences) and all(
                                  s.wipe_verified for s in replay.sequences))))


if __name__ == "__main__":
    _main()
