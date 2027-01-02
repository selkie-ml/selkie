"""Native Metal 4 serving with isolated episode state and shared sealed weights."""

from __future__ import annotations

import json
import platform
import sys
from contextlib import ExitStack, closing
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

import numpy as np

from selkie.serve.engine import BackendChecks, LogitsEngine
from .hf_q4_kernels import MAX_METAL4_MODEL_LEN as _MAX_METAL4_MODEL_LEN

if TYPE_CHECKING:
    from selkie.serve.hf_loader import BackendCapability, LoadedHFModel


def available() -> bool:
    from .build_ext import metal4_ext_available
    return sys.platform == "darwin" and metal4_ext_available()


_DEFAULT_CODEC = "q4_g64"
_MAX_QWEN4_MODEL_LEN = 4096  # QSA block selection uses order[1024].


def default_quant(family, source):
    return _DEFAULT_CODEC if family == "qwen4_35b_a3b" else source


def validate_checkpoint(raw, names, source, quant, *, use_mtp: bool = True):
    from selkie.serve.hf_loader import check_qwen4_ple, is_qwen4_config, normalized_text_config

    if not is_qwen4_config(raw):
        return
    check_qwen4_ple(raw, "metal4", quant, names=names, source=source, use_mtp=use_mtp)
    text = normalized_text_config(raw)
    head_dim = text.get("head_dim", 256)
    rope_dim = text.get("rope_dim", head_dim * text["partial_rotary_factor"]
                        if "partial_rotary_factor" in text else 64)
    # These are constants in qwen4_kernels and the native graph, not
    # arguments supplied by the weight encoder.
    fixed = dict(rope_theta=1e7, rms_norm_eps=1e-6, linear_conv_kernel_dim=4,
                 indexer_compress_ratio=4, hc_per_branch_norm=True, output_gate_type="sigmoid",
                 index_block_size=4, indexer_block_size=4, o_gate=True, kv_codec="bf16", norm_topk_prob=True,
                 routed_scaling_factor=1., scoring_func="softmax", hidden_act="silu",
                 hidden_activation="silu", attention_bias=False, mlp_bias=False, qkv_bias=False,
                 use_conv_bias=False, use_bias=False, rotary_dim=rope_dim, query_pre_attn_scalar=head_dim,
                 attention_multiplier=head_dim**-.5, embedding_multiplier=1., residual_multiplier=1.,
                 rope_traditional=False, rope_layout="neox", rope_pairing="neox",
                 attention_factor=1., rope_type="default", use_sliding_window=False,
                 use_qk_norm=True, qk_norm=True, logit_scale=1., logits_scaling=1.)
    for params in (text, text.get("rope_scaling") or {}):
        for key, expected in fixed.items():
            if params.get(key, expected) != expected:
                raise ValueError(f"Metal Qwen4 requires {key}={expected!r}, got {params[key]!r}")
    if (text.get("rope_scaling") or {}).get("factor", 1.) != 1.:
        raise ValueError("Metal Qwen4 requires unscaled RoPE")
    if text.get("sliding_window") or text.get("attn_logit_softcapping") or text.get("final_logit_softcapping"):
        raise ValueError("Metal Qwen4 does not support sliding attention or softcaps")
    if "partial_rotary_factor" in text and text["partial_rotary_factor"] * head_dim != rope_dim:
        raise ValueError("Metal Qwen4 partial_rotary_factor must match rope_dim")
    if rope_dim % 2 or not 0 < rope_dim <= min(text.get("index_dim", text.get("indexer_head_dim", 128)), head_dim):
        raise ValueError("Metal Qwen4 requires an even rope_dim within both index and attention heads")
    if not 1 <= text.get("num_experts_per_tok", text.get("top_k", 8)) <= min(
            8, text.get("num_experts", text.get("experts", 256))):
        raise ValueError("Metal Qwen4 supports at most eight routed experts per token")
    if text.get("full_attention_interval", 4) != 4 and text.get("layer_types") is None:
        raise ValueError("Specify explicit Qwen4 layer_types for a nonstandard full_attention_interval")
    width = text.get("moe_intermediate_size", text.get("expert_dim", 512))
    if text.get("shared_expert_intermediate_size", width) != width:
        raise ValueError("Metal Qwen4 requires equal shared and routed expert widths")


def _gguf_path(path):
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".gguf":
        return path
    if path.is_dir() and not (path/"config.json").exists():
        files = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".gguf"]
        if len(files) == 1:
            return files[0]
    return None


def accepts_checkpoint(directory, raw, source, quant, *, use_mtp: bool = True):
    from selkie.serve.hf_loader import is_qwen4_config
    from . import hf_q4_engine as affine
    from .inkling_ms_plan import is_inkling_checkpoint
    directory = Path(directory)
    try:
        if source == "gguf":
            from selkie.weight_bundle import WeightBundle
            path = _gguf_path(directory)
            if path is None or quant not in ("gguf", "auto"):
                return False
            affine._gguf_layout(WeightBundle(path), False, True)
            return True
        if is_inkling_checkpoint(raw):
            if source != "nvfp4_g16" or quant not in ("auto", source):
                return False
            with ExitStack() as files:
                tensors, _ = affine._headers(directory, files)
                return {"model.llm.embed.weight", "model.llm.unembed.weight"} <= tensors.keys()
        if is_qwen4_config(raw):
            from selkie.serve.hf_loader import check_qwen4_ple
            check_qwen4_ple(raw, "metal4", quant, directory=directory, source=source, use_mtp=use_mtp)
            validate_checkpoint(raw, (), source, quant, use_mtp=use_mtp)
            return (directory / "model.safetensors.index.json").is_file()
        if source != "q4_g64" or not affine.is_hf_q4_checkpoint(raw):
            return False
        with ExitStack() as files:
            tensors, _ = affine._text_headers(raw, directory, files)
            _, layout = affine.weight_layout(affine._config(raw, tensors))
            return all(tensors[name][1]["dtype"] == dtype and tensors[name][1]["shape"] == list(shape)
                       for name, (_, _, dtype, shape) in layout.items())
    except (ValueError, TypeError, KeyError, OSError, RuntimeError):
        return False


def supports_hf_family(family_name: str, quant_format: str = "bf16", *,
                       ple_layer_ids=(), tensor_names=()) -> BackendCapability:
    from selkie.serve.hf_loader import capability

    formats = None
    if family_name == "qwen4_35b_a3b":
        formats = {"bf16", "q4_g64"}
    elif family_name == "inkling_2_mini":
        formats = {"nvfp4_g16"}
    elif family_name in ("llama", "qwen2", "qwen3", "mistral"):
        formats = {"q4_g64", "gguf"}
    elif family_name == "qwen3_moe":
        formats = {"q4_g64"}
    return capability("metal4", family_name, quant_format, formats,
                      "Indexed Qwen4, Inkling NVFP4, affine G64 or bias-free dense GGUF text checkpoints.",
                      ple_layer_ids=ple_layer_ids, tensor_names=tensor_names)


def _validate_mtp_options(use_mtp=True, mtp_num_draft=3, mtp_use_shortlist=False):
    for name, value in (("use_mtp", use_mtp), ("mtp_use_shortlist", mtp_use_shortlist)):
        if type(value) is not bool:
            raise TypeError(f"{name} must be bool")
    if type(mtp_num_draft) is not int or not 1 <= mtp_num_draft <= 3:
        raise ValueError("mtp_num_draft must be an integer in 1..3")


def from_hf_bundle(loaded_hf: LoadedHFModel, **kwargs) -> LogitsEngine:
    from selkie.serve.hf_loader import adapter_options

    # adapter_options discards None overrides. Reject invalid explicit flags first.
    _validate_mtp_options(**{k: kwargs[k] for k in ("use_mtp", "mtp_num_draft", "mtp_use_shortlist")
                             if k in kwargs})
    options = adapter_options(loaded_hf, "metal4", kwargs)
    return _create(loaded_hf.model_path, loaded=loaded_hf, **options)


def _qwen4_weights(loaded, ext, codec, *, use_mtp=True):
    """Encode text tensors during WeightBundle traversal. No optional SDK probe."""
    from selkie.serve.hf_loader import _qwen4_key
    from . import qwen4_plan as plan

    validate_checkpoint(loaded.raw_config, (), loaded.source_format, codec, use_mtp=use_mtp)
    config, kinds, ple = plan._weight_config(loaded.hf_config.to_dict(), codec, None, ...)
    shapes, _ = plan._source_shapes(config, kinds, ple)
    keys = {_qwen4_key(name, kinds): name for name in shapes}
    unfused = {key.partition(".")[0] + "." + name + ".weight"
               for key, names in plan._fusion_groups(kinds) for name in names}
    alloc = plan._weight_allocator(ext)
    target, gate_up = {}, {}

    def store(name, value):
        if value.shape != shapes[name]:
            raise ValueError(f"{name} expected {shapes[name]}, got {value.shape}")
        encoded = plan._encode_tensor(config, name, value, np, True)
        if name not in unfused:
            if isinstance(encoded, tuple):
                encoded = tuple(plan._upload(a, alloc) for a in encoded)
            else:
                encoded = plan._upload(encoded, alloc)
        target[name] = encoded

    def consume(key, value):
        if key == "embed_tokens.weight" and "lm_head.weight" in loaded.lowered.weights.aliases:
            store(keys["lm_head.weight"], value)
        if ".mlp.experts." in key:
            base, label = key.removesuffix(".weight").rsplit(".", 1)
            if label in ("gate_proj", "up_proj"):
                pair = gate_up.setdefault(base, {})
                pair[label] = value
                if len(pair) == 2:
                    store(keys[base+".gate_up_proj"], np.concatenate((pair["gate_proj"], pair["up_proj"]), axis=1))
                    del gate_up[base]
                return True
            key = base + "." + label
        store(keys[key], value)
        return True

    draft, draft_count = {}, 0
    path = loaded.model_path / "model.safetensors.index.json"
    if use_mtp and path.is_file():
        index = json.loads(path.read_text())["weight_map"]
        if plan._has_mtp(index):
            draft, draft_count = plan._load_qwen4_draft_weights(
                loaded.model_path, loaded.raw_config, index, config, kinds, ple, ext=ext, codec=codec)
    loaded._bind(None, consume=consume)
    missing = shapes.keys() - target.keys()
    if missing:
        raise ValueError(f"Missing Qwen4 projection {min(missing)}")
    plan._fuse_projections(target, kinds, np)
    plan._upload_projections(target, {}, alloc)
    return plan._finish_weights(config, kinds, ple, target, draft, None,
                                len(loaded.bundle.source_manifest()["shards"]), len(shapes)+draft_count, 0)


def _host():
    host = f"{platform.system()} {platform.machine()}"
    if sys.platform == "darwin" and (version := platform.mac_ver()[0]):
        host += f", macOS {version}"
    return host


class _MetalEngine(LogitsEngine):
    def __init__(self, tokenizer, model_path, native, *, use_mtp=True, mtp_num_draft=3,
                 mtp_use_shortlist=False, **options):
        _validate_mtp_options(use_mtp, mtp_num_draft, mtp_use_shortlist)
        self.target_profile = options.pop("target_profile", None)
        super().__init__(tokenizer, model_path, backend="metal4", **options)
        self._native = native
        self._lifecycle = RLock()
        self._use_mtp = use_mtp
        self._mtp_num_draft = mtp_num_draft
        self._mtp_use_shortlist = mtp_use_shortlist
        if use_mtp and self.has_mtp:
            self._greedy_stream = self._mtp_greedy_stream

    @property
    def has_mtp(self) -> bool:
        return getattr(getattr(self._native, "weights", None), "draft", None) is not None

    def _live_native(self):
        if self._native is None:
            raise RuntimeError("Closed Metal engine")
        return self._native

    def _mtp_greedy_stream(self, prompt_ids, *, max_tokens, stop_token_ids, cancel_event):
        if not max_tokens or cancel_event.is_set():
            return
        with self._lifecycle:
            native = self._live_native()
            ep = native.open_episode(max_len=self.info.max_model_len, valid_vocab_size=self.info.vocab_size)
        shortlist = self._mtp_use_shortlist
        try:
            first = native._prefill(ep, prompt_ids, init_mtp=True, capture=False, shortlist=shortlist,
                                    cancel_event=cancel_event)
            if first is None:
                return
            emitted = (first.next_token,)
            remaining = max_tokens
            while not cancel_event.is_set():
                for token in emitted:
                    if cancel_event.is_set():
                        return
                    if not 0 <= token < self.info.vocab_size:
                        raise ValueError("Qwen4 prediction outside tokenizer vocabulary")
                    yield token
                    remaining -= 1
                    if not remaining or token in stop_token_ids:
                        return
                if cancel_event.is_set():
                    return
                m = min(self._mtp_num_draft + 1, remaining)
                if m == 1:
                    result = native.step_ar(ep, token)
                else:
                    ids, parents = native._propose(ep, token, m, False, False, shortlist, False)
                    if cancel_event.is_set():
                        return
                    result = native.step_verify_accept_commit_repair(
                        ep, ids, parents=parents, use_shortlist=shortlist)
                emitted = result.emitted_tokens
        finally:
            ep.close()

    def _logits(self, prompt_ids, cancel_event):
        if cancel_event.is_set():
            return
        with self._lifecycle:
            native = self._live_native()
            options = dict(max_len=self.info.max_model_len)
            if getattr(native, "weights", None) is not None:
                options["valid_vocab_size"] = self.info.vocab_size
            episode = native.open_episode(**options)
        try:
            # Native prefill concatenates every captured row. Only the final
            # eight-token bucket needs to cross to the host for sampling.
            for start in range(0, len(prompt_ids), 8):
                if cancel_event.is_set():
                    return
                result = native.prefill(episode, prompt_ids[start:start + 8], init_mtp=False,
                                        capture_logits=start + 8 >= len(prompt_ids))
            while not cancel_event.is_set():
                token = yield result.logits[0, -1]
                if cancel_event.is_set():
                    break
                result = native.step_ar(episode, token, capture_logits=True)
        finally:
            episode.close()

    def open_batched_episode(self, *, max_batch=64):
        from .qwen4_plan import Qwen4BatchedMetal4Engine

        with self._lifecycle:
            native = self._live_native()
            if not hasattr(self, "_batched"):
                self._batched = Qwen4BatchedMetal4Engine(native.weights, ext=native.runner.ext,
                                                         max_len=self.info.max_model_len)
            return self._batched.open_episode(max_batch=max_batch)

    def close(self):
        with self._lifecycle:
            native, self._native = self._native, None
            if hasattr(self, "_batched"):
                del self._batched
            table = getattr(getattr(native, "weights", None), "ple_table", None)
            try:
                if hasattr(native, "close"):
                    native.close()
            finally:
                if table is not None:
                    table.close()


class _InklingMetalEngine(_MetalEngine):
    def open_batched_episode(self, *, max_batch=1):
        if max_batch != 1:
            raise ValueError("Inkling chunk prefill requires max_batch=1")
        with self._lifecycle:
            return self._live_native().open_episode()

    def _head_logits(self, episode, row):
        from .inkling_ms_hf import _rot128_quant
        from .inkling_ms_spec_kernels import spec_arena_offsets

        native = episode.engine
        c = native.config
        d = c.d_model
        offsets, _ = spec_arena_offsets(c, max_batch=1, max_rows=native.max_rows,
                                        chunk_prefill=True, include_commit_buf=True,
                                        moe_mode="map162", nax_private_splitk=True)
        data = episode.session.read_slot_range(6, offsets["features"]+row*d*2, d*2)
        q, sx = _rot128_quant(np.frombuffer(data, "<u2").reshape(1, d))
        tensors = native.weights.tensors
        panels = np.frombuffer(tensors["head"], np.int8).reshape(-1, d, 64)
        scales = np.frombuffer(tensors["head_scale"], "<f4")
        # Widen before multiplication without expanding the full INT8 table.
        dots = np.einsum("pkc,k->pc", panels, q[0], dtype=np.int32).ravel()[:c.vocab_size]
        raw = dots.astype(np.float32) * (scales * sx[0])
        cap = np.float32(c.final_logit_softcap)
        return np.tanh(raw[:self.info.vocab_size] / cap) * cap

    def _stream(self, prompt_ids, cancel_event, *, greedy):
        from .inkling_ms_spec_plan import build_chunk_prefill_ctrl

        if cancel_event.is_set():
            return
        with self.open_batched_episode() as ep:
            ep.admit_slot(0)
            width = ep.engine.max_rows
            tokens = prompt_ids
            seq = 0
            while not cancel_event.is_set():
                for start in range(0, len(tokens), width):
                    if cancel_event.is_set():
                        return
                    seq += 1
                    ctrl = build_chunk_prefill_ctrl(width, ep.positions[0], tokens[start:start+width],
                                                    max_ctx=ep.engine.max_ctx, round_seq=seq)
                    out = ep.verify_step(ctrl)
                    if any(out.nonfinite[:ctrl.live_rows]):
                        raise ValueError("nonfinite Inkling logits")
                    ep.commit_accepted({0: range(ctrl.live_rows)})
                if cancel_event.is_set():
                    return
                row = ctrl.live_rows - 1
                if greedy:
                    token = int(out.out_token[row])
                    if not 0 <= token < self.info.vocab_size:
                        raise ValueError("Inkling prediction outside tokenizer vocabulary")
                    yield token
                else:
                    token = yield self._head_logits(ep, row)
                tokens = (token,)

    def _logits(self, prompt_ids, cancel_event):
        return self._stream(prompt_ids, cancel_event, greedy=False)

    def _greedy_stream(self, prompt_ids, *, max_tokens, stop_token_ids, cancel_event):
        with closing(self._stream(prompt_ids, cancel_event, greedy=True)) as stream:
            for _ in range(max_tokens):
                token = next(stream, None)
                if token is None or cancel_event.is_set():
                    return
                yield token
                if token in stop_token_ids:
                    return


class _HFQ4MetalEngine(_MetalEngine):
    def open_batched_episode(self, *, max_batch=1):
        with self._lifecycle:
            return self._live_native().open_episode(max_batch=max_batch, max_len=self.info.max_model_len)

    def _greedy_stream(self, prompt_ids, *, max_tokens, stop_token_ids, cancel_event):
        with self.open_batched_episode() as episode:
            first = episode.prefill(prompt_ids, valid_vocab_size=self.info.vocab_size, cancel_event=cancel_event)
            if first is None or cancel_event.is_set():
                return
            token = int(first.argmax[0])
            if not 0 <= token < self.info.vocab_size:
                raise ValueError("invalid prefill prediction or nonfinite logits")
            yield token
            remaining = max_tokens - 1
            while remaining and token not in stop_token_ids and not cancel_event.is_set():
                # LogitsEngine already merged tokenizer EOS according to ignore_eos.
                result = episode.step_decode_burst(token, k=min(8, remaining), max_new_tokens=remaining,
                                                   valid_vocab_size=self.info.vocab_size,
                                                   stop_token_ids=stop_token_ids, ignore_eos=True)
                if result.status != "ok":
                    raise ValueError("nonfinite burst logits")
                if not result.produced_counts[0]:
                    return
                for token in result.token_ids:
                    if cancel_event.is_set():
                        return
                    yield token
                    remaining -= 1

    def _logits(self, prompt_ids, cancel_event):
        if cancel_event.is_set():
            return
        episode = self.open_batched_episode()
        try:
            result = episode.prefill(prompt_ids, capture_logits=True, cancel_event=cancel_event)
            if result is None:
                return
            while not cancel_event.is_set():
                token = yield result.logits[0]
                if cancel_event.is_set():
                    break
                result = episode.step_ar(token, capture_logits=True)
        finally:
            episode.close()


def create_serve_engine(model_path, *, quant="auto", max_model_len=4096,
                        served_model_name=None, tokenizer=None, calibration=None,
                        use_mtp: bool = True, mtp_num_draft: int = 3,
                        mtp_use_shortlist: bool = False):
    """Serve a local text checkpoint or standalone GGUF on Metal 4."""
    return _create(model_path, quant=quant, max_model_len=max_model_len,
                   calibration=calibration,
                   served_model_name=served_model_name, tokenizer=tokenizer, use_mtp=use_mtp,
                   mtp_num_draft=mtp_num_draft, mtp_use_shortlist=mtp_use_shortlist)


def _create(model_path, *, quant, max_model_len, served_model_name, tokenizer, loaded=None,
            calibration=None, use_mtp: bool = True, mtp_num_draft: int = 3,
            mtp_use_shortlist: bool = False):
    from selkie.serve.hf_loader import (
        check_qwen4_ple, is_qwen4_config, load_checkpoint_tokenizer, load_hf_model, normalize_quant,
    )

    _validate_mtp_options(use_mtp, mtp_num_draft, mtp_use_shortlist)
    checks = BackendChecks("metal4", "Metal 4", _host())
    quant = normalize_quant(quant)
    codec = _DEFAULT_CODEC if quant == "auto" else quant
    if codec not in ("bf16", "q4_g64", "gguf", "nvfp4_g16"):
        raise checks.error(f"does not support --quant {quant}", "--quant auto, bf16, q4 or q4_g64",
                           "Use --quant auto for Q4 or --quant bf16.")
    directory = Path(model_path)
    gguf = _gguf_path(directory)
    raw = loaded.raw_config if loaded else {}
    if gguf is not None:
        from selkie.serve.hf_loader import gguf_metadata_to_hf_config
        from selkie.weight_bundle import read_gguf_metadata
        with checks.require("cannot read GGUF layout", "GGUF v3 metadata", "Check the GGUF file."):
            meta = loaded.bundle.gguf_metadata if loaded else read_gguf_metadata(gguf)
            raw = gguf_metadata_to_hf_config(meta)
            directory = gguf.parent
    elif not raw and (directory / "config.json").is_file():
        raw = checks.config(directory)
    from .inkling_ms_plan import InklingMSWeights, is_inkling_checkpoint
    inkling = is_inkling_checkpoint(raw)
    special = "gguf" if gguf is not None else "nvfp4_g16" if inkling else None
    if special and quant in ("auto", special):
        codec = special
    elif special:
        raise checks.error(f"does not support --quant {quant}", special, "Use --quant auto for this checkpoint.")
    elif codec in ("gguf", "nvfp4_g16"):
        raise checks.error(f"does not support --quant {quant}", "--quant auto, bf16, q4 or q4_g64",
                           "Use --quant auto for Q4 or --quant bf16.")
    with checks.require("cannot read Qwen4 layout", "valid text configuration and shard index",
                        "Check config.json and model.safetensors.index.json."):
        qwen4 = is_qwen4_config(raw)
        if qwen4:
            source = loaded.source_format if loaded is not None else None
            ple = check_qwen4_ple(raw, "metal4", quant, directory=directory, source=source, use_mtp=use_mtp)
            validate_checkpoint(raw, (), source, codec, use_mtp=use_mtp)
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise checks.error(
            "requires Apple Silicon", "macOS 26+ on Apple Silicon (darwin/arm64) with Xcode",
            "Use --backend cuda_cute on NVIDIA Linux, --backend rocm_hip on AMD MI300X Linux, "
            "or `selkie serve demo --backend echo` for CPU testing.")
    if not raw:
        raw = checks.config(directory)
    from .hf_q4_engine import is_hf_q4_checkpoint

    with checks.require("cannot read the model layout in config.json", "a qwen4* or affine Q4 checkpoint",
                        "Use a Qwen4 or affine 4-bit (group size 64) Qwen3/MoE/Qwen2/Llama checkpoint."):
        config = raw.get("text_config", raw)
        family = loaded.family if loaded else config.get("model_type", raw.get("model_type"))
        hf_q4 = not qwen4 and not special and is_hf_q4_checkpoint(raw)
        if hf_q4 and codec != "q4_g64":
            raise checks.error(
                f"does not support --quant {quant} for affine Q4 checkpoints",
                "--quant auto, q4 or q4_g64",
                "Use --quant auto or --quant q4 for affine 4-bit checkpoints.")
        if not hf_q4 and not qwen4 and not special:
            raise checks.error(
                f"found model_type={family!r} in config.json", "a qwen4* checkpoint",
                "Select a Qwen4 model directory or an affine 4-bit (group size 64) Qwen3/Qwen2/Llama checkpoint.")
        if qwen4:
            from types import SimpleNamespace
            from .qwen4_plan import _qwen4_max_context
            layers = config.get("num_hidden_layers", config.get("layers", 4))
            model_len_cap = min(config.get("max_position_embeddings", 4096),
                                config.get("max_len", config.get("max_position_embeddings", 4096)))
            probe_cfg = SimpleNamespace(layers=layers, max_len=model_len_cap,
                                        layer_types=config.get("layer_types"))
            probe_weights = SimpleNamespace(layer_types=config.get("layer_types"),
                                            draft=object() if use_mtp else None)
            limit = _qwen4_max_context(probe_cfg, probe_weights)
        else:
            limit = min(_MAX_METAL4_MODEL_LEN, config.get("max_position_embeddings", 4096))
            if inkling:
                limit = min(limit, config.get("max_len", limit))
            if gguf is not None and max_model_len == 4096:
                max_model_len = min(max_model_len, limit)
        checks.model_len(max_model_len, limit)
    if qwen4:
        index = directory / "model.safetensors.index.json"
        if not index.is_file():
            raise checks.error(f"cannot find {index}", index.name,
                               "Restore the Qwen4 safetensors index and all matching text shards.")
    with checks.require("extension unavailable", "a working Metal 4 device and native extension",
                        "Use macOS 26+ with Metal 4 and run `xcode-select --install`. "
                        "For shader version errors, run `export SELKIE_METAL_LANG_VERSION=4.0` and retry."):
        from .build_ext import load_metal4_ext

        ext = load_metal4_ext()
        if not ext.device_info()["supports_metal4"]:
            raise RuntimeError("Device does not support Metal 4")
        if ext.is_quarantined():
            raise RuntimeError("Metal 4 device is quarantined")
    from .learn import serving_prefill_chunk, serving_profile
    profile = serving_profile(calibration, ext) if calibration is not None else None
    if tokenizer is None:
        if gguf is not None and not any((directory/name).is_file() for name in (
                "tokenizer.json", "tokenizer.model", "tokenizer-compat/tokenizer.json")):
            import re
            from selkie.serve.hf_loader import _gg_tokenizer
            pre = meta.get("tokenizer.ggml.pre")
            tok_meta = {**meta, "tokenizer.ggml.pre": "qwen2"} if pre == "tekken" else meta
            tokenizer = _gg_tokenizer(tok_meta, raw)
            if pre == "tekken":
                tokenizer._split = re.compile(
                    r"(?:[^\r\n\w]|_)?[^\W\d_]+|\d| ?(?:[^\w\s]|_)+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                )
        else:
            tokenizer = load_checkpoint_tokenizer(directory, checks)
    if inkling:
        from dataclasses import replace
        from .inkling_ms_spec_plan import InklingMSpecEngine
        from .runner import Metal4Runner
        with checks.require(f"cannot load Inkling weights from {directory}", "Inkling-2-Mini text weights",
                            "Check the Inkling configuration and safetensors shards."):
            weights = InklingMSWeights.from_hf_dir(directory, ext=ext)
            checks.vocabulary(tokenizer, weights.config.vocab_size)
            # Chat prompts can contain end-of-turn markers. LogitsEngine owns
            # EOS and ignore_eos decisions for the generated continuation.
            if weights.config.terminal_tokens:
                extra_eos = tuple(t for t in weights.config.terminal_tokens if t < tokenizer.vocab_size)
                if extra_eos:
                    tokenizer.eos_token_ids = tuple(dict.fromkeys((*tokenizer.eos_token_ids, *extra_eos)))
                weights = replace(weights, config=replace(weights.config, terminal_tokens=()))
            native = InklingMSpecEngine(
                weights, max_ctx=max_model_len, chunk_prefill=True, max_batch=1, shared_prefix_cap=0,
                include_commit_buf=True, nax_attn=True, moe_mode="map162",
                unpadded_vocab_size=min(weights.config.vocab_size, tokenizer.vocab_size),
                runner=Metal4Runner(ext=ext))
            native.weights = weights
            return _InklingMetalEngine(tokenizer, model_path, native, quant=codec, target_profile=profile,
                                       max_model_len=max_model_len, served_model_name=served_model_name)
    if hf_q4 or gguf is not None:
        error = ((f"cannot load GGUF weights from {gguf}", "bias-free dense GGUF v3",
                  "Check the GGUF tensor shapes and quantization types.") if gguf is not None else
                 (f"cannot load affine Q4 weights from {directory}", "safetensors weights matching config.json",
                  "Check that all checkpoint safetensors shards are present and intact."))
        with checks.require(*error):
            from .hf_q4_engine import HFQ4Metal4Engine, load_gguf_q4_weights, load_hf_q4_weights

            weights = (load_gguf_q4_weights(gguf, ext=ext) if gguf is not None
                       else load_hf_q4_weights(directory, ext=ext))
            checks.vocabulary(tokenizer, weights.config.vocab_size)
            chunk = serving_prefill_chunk(profile, weights.config, max_model_len)
            native = HFQ4Metal4Engine(weights, ext=ext, max_batch=1, max_seq_len=max_model_len,
                                      prefill_chunk=chunk, reuse_episode_slot=True)
            return _HFQ4MetalEngine(tokenizer, model_path, native, quant=codec,
                                    target_profile=profile,
                                    max_model_len=max_model_len, served_model_name=served_model_name)
    with checks.require(f"cannot load Qwen4 weights from {directory}",
                        "model.safetensors.index.json and matching safetensors shards",
                        "Check that all Qwen4 text shards listed in the index are present and intact."):
        from .qwen4_plan import Qwen4NativeMetal4Engine, _qwen4_max_context, load_qwen4_native_weights

        if ple is not None:
            weights = load_qwen4_native_weights(directory, ext=ext, codec=codec, use_mtp=use_mtp)
        elif loaded is None:
            with load_hf_model(directory, backend="metal4", quant=codec, max_model_len=max_model_len,
                               tokenizer=tokenizer, strict_backend=False, use_mtp=use_mtp) as checkpoint:
                weights = _qwen4_weights(checkpoint, ext, codec, use_mtp=use_mtp)
        else:
            weights = _qwen4_weights(loaded, ext, codec, use_mtp=use_mtp)
        with ExitStack() as cleanup:
            if weights.ple_table is not None:
                cleanup.callback(weights.ple_table.close)
            checks.model_len(max_model_len, _qwen4_max_context(weights.config, weights))
            checks.vocabulary(tokenizer, weights.config.vocab)
            native = Qwen4NativeMetal4Engine(weights, ext=ext)
            engine = _MetalEngine(tokenizer, model_path, native, quant=codec,
                                  target_profile=profile,
                                  use_mtp=use_mtp, mtp_num_draft=mtp_num_draft,
                                  mtp_use_shortlist=mtp_use_shortlist,
                                  max_model_len=max_model_len, served_model_name=served_model_name)
            cleanup.pop_all()
            return engine
