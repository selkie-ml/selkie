#!/usr/bin/env python3
"""Trace on the meta device in a standalone exporter environment.

Use --out model.selkie_aten.json to capture a portable wire trace. Parameters
and buffers are named inputs, so no model weight data is loaded or serialized.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode


class Recorder(TorchDispatchMode):
    def __init__(self, inputs):
        super().__init__()
        self.nodes = []
        self.names = {}
        self.used = set()
        self.serial = 0
        self.inputs = [self.register(t, name) for name, t in inputs.items()]

    def register(self, tensor, name):
        # Keep references alive so Python cannot reuse an intermediate's id.
        self.names[tensor] = name
        self.used.add(name)
        return dict(name=name, shape=list(tensor.shape), dtype=str(tensor.dtype))

    def fresh(self, prefix):
        # Mutations can reuse a tensor object. Every result still needs a new SSA name.
        while True:
            name = f"{prefix}_{self.serial}"
            self.serial += 1
            if name not in self.used:
                return name

    def encode(self, value):
        if isinstance(value, torch.Tensor):
            if value not in self.names:
                self.inputs.append(self.register(value, self.fresh("external")))
            return {"__t__": self.names[value]}
        if type(value) is float and not math.isfinite(value):
            return {"__float__": value.hex()}
        if isinstance(value, (tuple, list)):
            return list(map(self.encode, value))
        if isinstance(value, (torch.dtype, torch.device, torch.memory_format, torch.layout)):
            return str(value)
        return value

    def check_mutation(self, value):
        if isinstance(value, (tuple, list)):
            for item in value:
                self.check_mutation(item)
        elif isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            # Meta and empty tensors can all have null pointers. Storage
            # identity still distinguishes aliases, including detached views.
            ptr = 0 if value.is_meta else storage.data_ptr()
            if value._is_view() or any(
                other is not value and (
                    other._base is value or value._base is other
                    or other.untyped_storage() is storage
                    or (ptr and other.device == value.device and other.untyped_storage().data_ptr() == ptr)
                ) for other in self.names
            ):
                raise ValueError("unsupported in-place mutation on view or aliased tensor")

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        encoded = self.encode(args)
        options = {key: self.encode(v) for key, v in kwargs.items()}
        schema = getattr(func, "_schema", None)
        if schema is not None and schema.is_mutable:
            for i, arg in enumerate(schema.arguments):
                if arg.alias_info is not None and arg.alias_info.is_write:
                    self.check_mutation(args[i] if i < len(args) else kwargs.get(arg.name))
        result = func(*args, **kwargs)

        def output(t):
            if t is None:
                return None
            if isinstance(t, (list, tuple)):
                return list(map(output, t))
            if isinstance(t, torch.Tensor):
                return self.register(t, self.fresh("trace"))
            raise ValueError(f"{func} returned a non-tensor value")

        self.nodes.append(dict(op=str(func), args=encoded, kwargs=options, out=output(result)))
        return result


def trace_function(fn, inputs):
    """Record a callable on named meta tensors and collect its tensor outputs."""
    with torch.no_grad(), Recorder(inputs) as recorder:
        result = fn(**inputs)
    values = result if isinstance(result, (list, tuple)) else (result,)
    return dict(schema="selkie.aten_meta_wire.v1", inputs=recorder.inputs, nodes=recorder.nodes,
                outputs=[recorder.names[t] for t in values if t is not None])


class LlamaMini(nn.Module):
    """One small attention and gated feed-forward block with external weights."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(24, 16)
        self.q = nn.Linear(16, 16, bias=False)
        self.k = nn.Linear(16, 8, bias=False)
        self.v = nn.Linear(16, 8, bias=False)
        self.o = nn.Linear(16, 16, bias=False)
        self.gate = nn.Linear(16, 32, bias=False)
        self.up = nn.Linear(16, 32, bias=False)
        self.down = nn.Linear(32, 16, bias=False)
        self.head = nn.Linear(16, 24, bias=False)
        self.norms = nn.Parameter(torch.ones(3, 16))

    def norm(self, x, i):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-5) * self.norms[i]

    def forward(self, input_ids, causal_mask):
        x = self.embed(input_ids)
        h = self.norm(x, 0)
        q = self.q(h).view(1, 4, 4, 4).transpose(1, 2)

        def repeat(t):
            t = t.view(1, 4, 2, 4).transpose(1, 2)
            return t.unsqueeze(2).expand(1, 2, 2, 4, 4).reshape(1, 4, 4, 4)

        k, v = repeat(self.k(h)), repeat(self.v(h))
        probs = F.softmax((q @ k.transpose(-2, -1)) * 0.5 + causal_mask, -1)
        x = x + self.o((probs @ v).transpose(1, 2).reshape(1, 4, 16))
        h = self.norm(x, 1)
        x = x + self.down(F.silu(self.gate(h)) * self.up(h))
        return self.head(self.norm(x, 2))


class PleHash(nn.Module):
    def forward(self, input_ids):
        # Signed 64-bit accumulation followed by Python floor modulo per head.
        sizes = (10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339)
        value = input_ids * 23703573157769 + input_ids * 20109073645365 + input_ids * 8052911324071
        heads = []
        offset = 0
        for size in sizes:
            heads.append(((value % size) + offset).unsqueeze(-1))
            offset += size
        return torch.cat(heads, dim=-1)


def trace(args):
    if args.hf_model:
        from transformers import AutoConfig, AutoModelForCausalLM
        config = AutoConfig.from_pretrained(args.hf_model, trust_remote_code=False)
    with torch.device("meta"):
        inputs = {"input_ids": torch.empty((1, 4), dtype=torch.int64)}
        if args.builtin == "qwen4_ple_hash":
            model = PleHash()
        elif args.builtin == "llama_mini":
            model = LlamaMini().double()
            inputs["causal_mask"] = torch.empty((1, 1, 4, 4), dtype=torch.float64)
        else:
            model = AutoModelForCausalLM.from_config(config, trust_remote_code=False, attn_implementation="eager")
            inputs["position_ids"] = torch.empty((1, 4), dtype=torch.int64)
            inputs["attention_mask"] = torch.empty((1, 1, 4, 4), dtype=model.dtype)
    model.eval()
    tensors = {**inputs, **dict(model.named_parameters()), **dict(model.named_buffers())}
    with torch.no_grad(), Recorder(tensors) as recorder:
        if args.hf_model:
            output = model(**inputs, use_cache=False).logits
        else:
            output = model(**inputs)
    return dict(schema="selkie.aten_meta_wire.v1", model=args.builtin or args.hf_model,
                inputs=recorder.inputs, nodes=recorder.nodes, output=recorder.names[output])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--builtin", choices=("llama_mini", "qwen4_ple_hash"))
    source.add_argument("--hf-model")
    parser.add_argument("--out", "--wire-out", type=Path, required=True)
    parser.add_argument("--ir-out", type=Path)
    parser.add_argument("--compress", action="store_true")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(trace(args), allow_nan=False), encoding="utf-8")
    if args.ir_out:
        args.ir_out.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "selkie", "import-hf", "--wire", str(args.out.resolve()),
                   "--out", str(args.ir_out.resolve())]
        subprocess.run(command + (["--compress"] if args.compress else []), check=True,
                       cwd=Path(__file__).resolve().parents[1])


if __name__ == "__main__":
    main()
