"""Stream the text portion of an Inkling-2-Mini snapshot into Metal weight slots."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
import json
from math import prod
import mmap
from pathlib import Path

import numpy as np

from selkie.numeric import bf16_fence_np, fwht128_sign
from selkie.weight_stream import _DTYPES, madvise_dontneed
from .hf_q4_engine import _headers, _unique


def is_inkling_checkpoint(raw_config: dict) -> bool:
    return isinstance(raw_config, dict) and raw_config.get("model_type") in (
        "inkling2_loop", "inkling2_loop_text", "inkling_2_mini")


def _upload(a, ext):
    if not hasattr(ext, "alloc_weight_buffer"):
        # No mapped view may escape the loader.
        return np.array(a, copy=True, order="C")
    buf = ext.alloc_weight_buffer(a.nbytes)
    with memoryview(buf) as view:
        np.copyto(np.ndarray(a.shape, a.dtype, buffer=view), a)
    buf.seal()
    return buf


def _float(a):
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32, copy=False)


def _rot128_quant(weight):
    with np.errstate(invalid="ignore", over="ignore"):
        v = fwht128_sign(_float(weight))
        peak = np.maximum(np.abs(v).max(axis=1), np.float32(1e-8))
        bad = ~np.isfinite(peak)
        peak[bad] = np.inf
        v[bad] = 0
        v *= (np.float32(127) / peak)[:, None]
        return np.rint(v).clip(-127, 127).astype(np.int8), peak / np.float32(127)


def rot128_pack_col_panel_i8(weight, *, ext=None):
    a = np.asarray(weight)
    if (a.ndim != 2 or a.dtype not in (np.dtype("uint16"), np.dtype("float32"))
            or not a.shape[0] or not 0 < a.shape[1] <= 131072 or a.shape[1] % 128):
        raise ValueError("expected BF16 or FP32 rows of whole rot128 blocks")
    n, k = a.shape
    if hasattr(ext, "pack_rot128_col_panel_i8"):
        return ext.pack_rot128_col_panel_i8(np.ascontiguousarray(a), n, k)
    panels = np.zeros(((n+63)//64, k, 64), np.int8)
    scales = np.empty(n, np.float32)
    for start in range(0, n, 64):
        q, scales[start:start+64] = _rot128_quant(a[start:start+64])
        panels[start//64, :, :len(q)] = q.T
    if hasattr(ext, "alloc_weight_buffer"):
        return _upload(panels, ext), _upload(scales, ext)
    return panels, scales


def _config(text, headers, config_cls):

    loop = text.get("loop_config") or {}
    n = text["num_hidden_layers"]
    local = set(text.get("local_layer_ids", ()))
    if text.get("layer_types"):
        local = {i for i, kind in enumerate(text["layer_types"])
                 if kind in ("hybrid_sliding", "sliding_attention", "sliding", "local")}
        if len(text["layer_types"]) != n:
            raise ValueError("invalid Inkling layer_types")
    kinds = tuple("hybrid_sliding" if i in local else "global" for i in range(n))
    dynamic, extents, experts = [], [], []
    first_mx = n
    for i in range(n):
        layer = f"layers.{i}."
        if layer+"attn.k_sconv.static_w" in headers:
            dynamic.append(i)
        shape = headers[layer+"attn.rel_logits_proj.proj"][1]["shape"]
        if len(shape) != 2 or shape[0] != 16:
            raise ValueError("expected a [16, extent] relative projection")
        extents.append(shape[1])
        base = next((layer+p for p in ("mlp.experts.", "mlp.", "experts.")
                     if layer+p+"w13_weight" in headers), None)
        if base is None:
            raise ValueError(f"missing {layer}mlp.experts.w13_weight")
        experts.append(base)
        formats = {headers[base+w+"_weight"][1]["dtype"] for w in ("w13", "w2")}
        if formats <= {"F8_E4M3", "F8_E4M3FN"}:
            first_mx = min(first_mx, i)
        elif formats != {"U8"} or first_mx != n:
            raise ValueError("expected NVFP4 experts followed by an MXFP8 suffix")
    return config_cls(
        d_model=text["hidden_size"], vocab_size=text.get("unpadded_vocab_size") or text["vocab_size"],
        n_layers=n, loop_start=loop.get("core_start", text.get("loop_start")),
        loop_end=loop.get("core_end", text.get("loop_end")),
        loop_passes=loop.get("num_passes", text.get("loop_passes")),
        n_heads=text["num_attention_heads"], kv_heads=text["num_key_value_heads"],
        head_dim=text["head_dim"], sliding_window=text["sliding_window_size"],
        n_experts=text["n_routed_experts"], top_k=text["num_experts_per_tok"],
        expert_dim=text["intermediate_size"], n_layers_per_attn_res_block=text["n_layers_per_attn_res_block"],
        rms_norm_eps=text["rms_norm_eps"], gate_softcap=text["mlp_gate_softcap"],
        up_softcap=text["mlp_up_softcap"], final_logit_softcap=text.get("final_logit_softcapping", 30.),
        route_scale=text["route_scale"], qk_l2_clip_threshold=text["qk_l2_clip_threshold"],
        rel_l2_clip_threshold=text["rel_l2_clip_threshold"], log_scaling_n_floor=text["log_scaling_n_floor"],
        log_scaling_alpha=text["log_scaling_alpha"], layer_types=kinds, mxfp8_start_layer=first_mx,
        dynamic_conv_layers=tuple(dynamic), rel_extents=tuple(extents),
        has_conv_bias=any(k.endswith("_sconv.bias") for k in headers)), experts


class _Snapshot:
    def __init__(self, directory, stack, ext, config_cls):
        raw = json.loads((directory/"config.json").read_bytes(), object_pairs_hook=_unique)
        if not is_inkling_checkpoint(raw):
            raise ValueError("expected an Inkling-2-Mini checkpoint")
        tensors, _ = _headers(directory, stack)
        self.headers = {}
        self.maps = {}
        self.target = {}
        self.ext = ext
        for name, entry in tensors.items():
            if not name.startswith("model.llm."):
                continue
            f, info, _, size = entry
            shape = info["shape"]
            dtype = np.dtype(_DTYPES[info["dtype"]])
            if (not isinstance(shape, list) or any(type(v) is not int or v <= 0 for v in shape)
                    or size != prod(shape)*dtype.itemsize):
                raise ValueError(f"invalid shape or byte length for {name}")
            self.headers[name.removeprefix("model.llm.")] = entry
            if f not in self.maps:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                self.maps[f] = mm
                stack.callback(self._close, mm)
        self.config, self.experts = _config(raw.get("text_config", raw), self.headers, config_cls)

    @staticmethod
    def _close(mm):
        madvise_dontneed(mm, 0, len(mm))
        try:
            mm.close()
        except BufferError:
            # A failing conversion's traceback can still own a borrowed view.
            # The last such view releases the mapping.
            pass

    def read(self, key):
        f, info, start, _ = self.headers[key]
        return np.frombuffer(self.maps[f], _DTYPES[info["dtype"]], prod(info["shape"]), start).reshape(info["shape"])

    def discard(self, key):
        f, _, start, size = self.headers[key]
        madvise_dontneed(self.maps[f], start, size)

    def bf(self, key):
        a = self.read(key)
        if a.dtype == np.uint16:
            return a
        return (bf16_fence_np(a).view(np.uint32) >> 16).astype(np.uint16)

    def fp(self, key):
        return _float(self.read(key))

    def store(self, key, a):
        self.target[key] = _upload(a, self.ext)

    def panel(self, key, a):
        self.target[key], self.target[key+"_scale"] = rot128_pack_col_panel_i8(a, ext=self.ext)

    def expert(self, i, name, source):
        c, base = self.config, self.experts[i]
        nv = i < c.mxfp8_start_layer
        dest = f"{i}.{name}"
        e, f, d = c.n_experts, c.expert_dim, c.d_model
        rows, k = (2*f, d) if name == "gate" else (d, f)
        safe = False
        for scale in (False, True):
            key = base+source+("_weight_scale" if scale else "_weight")
            a = self.read(key)
            width = k//(16 if nv else 32) if scale else k//(2 if nv else 1)
            if a.dtype != np.uint8 or a.shape != (e, rows, width):
                raise ValueError(f"invalid expert plane {key}")
            if not scale:
                a = a.view("<u4")
            elif nv:
                safe = bool(a.min() >= 8 and a.max() <= 126)
            if name == "gate":
                a = a.reshape(e, f, 2, -1).swapaxes(1, 2)
            # Copy strided even/odd rows straight into final storage.
            shape = (e, rows, a.shape[-1])
            buf = _upload(a, self.ext)
            if isinstance(buf, np.ndarray):
                buf = buf.reshape(shape)
            self.target[dest+("_s" if scale else "_w")] = buf
            del a
            self.discard(key)
        if nv:
            def param(suffix):
                keys = (base+source+"_weight_"+suffix, base+source+"_"+suffix, base+source+"_weight_scale_"+suffix,
                        base+suffix, f"layers.{i}.mlp."+suffix, suffix)
                return self.fp(next((key for key in keys if key in self.headers), keys[0]))

            amax = param("amax").reshape(e)
            denom = param("outer_scale_denominator").reshape(-1)
            if (denom.size not in (1, e) or not np.isfinite(amax).all() or (amax < 0).any()
                    or not np.isfinite(denom).all() or (denom <= 0).any()):
                raise ValueError(f"invalid NVFP4 gain for {dest}")
            gain = amax * (np.float32(2688) / denom)
            if not np.isfinite(gain).all():
                raise ValueError(f"nonfinite NVFP4 gain for {dest}")
            self.store(dest+"_g", gain)
        return safe

    def layer(self, i):
        c = self.config
        d, kv = c.d_model, c.kv_width
        prefix, dest = f"layers.{i}.", f"{i}."

        def bf(key):
            return self.bf(prefix+key)

        def fp(key):
            return self.fp(prefix+key)

        def store(key, a):
            self.store(dest+key, a)

        q = [self.read(prefix+"attn."+key+".weight")
             for key in ("wq_du", "wr_du", "attn_sink_proj", "gate_attn")]
        if len({a.dtype for a in q}) > 1:
            q = list(map(_float, q))
        self.panel(dest+"q", np.concatenate(q))
        for name, label in (("k", "wk_dv"), ("v", "wv_dv"), ("o", "wo_ud")):
            self.panel(dest+name, self.read(prefix+"attn."+label+".weight"))
        store("q_gain", fp("attn.q_l2_clip.scale").reshape(c.n_heads, 128))
        store("rel_gain", fp("attn.rel_l2_clip.scale").reshape(c.n_heads, 16))
        store("rel_proj", bf("attn.rel_logits_proj.proj").T)
        norms = ("attn_norm",) if c.sliding(i) else ("q_input_norm", "k_input_norm", "v_input_norm")
        store("attn_query", self.fp(f"attn_res.attn_queries.{i-1}").reshape(len(norms), d)
              if i else np.zeros((len(norms), d), np.float32))
        store("attn_norm", np.stack([bf(key+".weight").reshape(d) for key in norms]))
        store("mlp_query", self.fp(f"attn_res.mlp_queries.{i}").reshape(d))
        store("mlp_norm", bf("mlp_norm.weight").reshape(d))
        store("router", bf("mlp.gate.weight"))
        store("bias", fp("mlp.gate.bias").reshape(c.n_experts))
        taps, biases, dynamic = [], [], []
        for op, width in (("attn.k_sconv", kv), ("attn.v_sconv", kv), ("attn_sconv", d), ("mlp_sconv", d)):
            if op.startswith("attn.") and i in c.dynamic_conv_layers:
                taps.append(fp(op+".static_w").reshape(4, width))
                dynamic.append(bf(op+".weight_proj").reshape(c.kv_heads*4, d))
            else:
                taps.append(fp(op+".weight").reshape(width, 4)[:, ::-1].T)
            biases.append(fp(op+".bias").reshape(width) if prefix+op+".bias" in self.headers
                          else np.zeros(width, np.float32))
        store("taps", np.concatenate(taps, axis=1))
        store("conv_bias", np.concatenate(biases))
        if dynamic:
            store("dyn_proj", np.stack(dynamic))
        if c.loop_start <= i < c.loop_end:
            controllers = ["controllers."+k+"." for k in ("attn", "k", "v", "mlp")]
            store("mix_down", np.stack([bf(k+"down_weight") for k in controllers]))
            store("mix_up", np.stack([np.concatenate([bf(k+"forget_weight"), bf(k+"gain_weight")])
                                      for k in controllers]))
        return self.expert(i, "gate", "w13"), self.expert(i, "down", "w2")

    def load(self):
        d, vocab = self.config.d_model, self.config.vocab_size
        self.store("embedding", self.bf("embed.weight")[:vocab])
        self.discard("embed.weight")
        self.store("embed_norm", self.bf("embed_norm.weight").reshape(d))
        self.store("final_norm", self.bf("norm.weight").reshape(d))
        self.store("final_query", self.fp("attn_res.output_query").reshape(d))
        q = self.fp("middle_cycle_cross_pass_queries").reshape(-1, 2, d)
        kv = self.fp("middle_cycle_cross_pass_kv_queries").reshape(-1, 2, d)
        self.store("message_query", np.concatenate([q[:, :1], kv, q[:, 1:]], axis=1).reshape(-1, d))
        self.panel("head", self.read("unembed.weight")[:vocab])
        self.discard("unembed.weight")
        flags = []
        for i in range(self.config.n_layers):
            flags.append(self.layer(i))
            for mm in self.maps.values():
                madvise_dontneed(mm, 0, len(mm))
        return replace(self.config, fast_scale_safe=tuple(flags)), self.target


def load_snapshot(model_dir, ext, config_cls):
    with ExitStack() as stack:
        try:
            return _Snapshot(Path(model_dir), stack, ext, config_cls).load()
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"malformed or missing Inkling tensor or configuration field {exc}") from exc
