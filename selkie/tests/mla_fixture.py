"""Isolated, passive MLA graph plus small CPU numerical bindings."""
import numpy as np

from selkie.ir import LayerVisit, ModelSpec, OpNode, TensorSpec, WeightPack, WeightSpec
from selkie.registry import CustomOpExtension, ModelRegistry


MLA_DEFAULT_DIMS = dict(H=32, dc=512, dn=128, dr=64, dv=128, S=2048)
_NAME = "test.latent_attention"


def _schema(node, spec):
    attrs = dict(node.attrs)
    weights = {w.name: w.shape for pack in spec.weight_packs for w in pack.weights}
    h, dc = attrs["H"], attrs["dc"]
    return (len(node.inputs) == 4 and len(node.outputs) == 1
            and node.outputs[0].shape[-1] == h * attrs["dv"]
            and all(type(attrs[k]) is int and attrs[k] > 0 for k in MLA_DEFAULT_DIMS)
            and tuple(weights[w] for w in node.weights) == ((h, attrs["dn"], dc), (h, attrs["dv"], dc)))


MLA_REGISTRY = ModelRegistry().register_custom_op(CustomOpExtension(_NAME, _schema))


def build_mla_spec(*, layers=2, B=1, q=1, **dimensions):
    dims = MLA_DEFAULT_DIMS | dimensions
    width = dims["H"] * dims["dv"]
    packs, visits = [], []
    hidden = "x"
    for i in range(layers):
        weights = tuple(WeightSpec(f"l{i}.{name}", (dims["H"], dims[d], dims["dc"]), "bf16")
                        for name, d in (("W_UK", "dn"), ("W_UV", "dv")))
        packs.append(WeightPack(i, "shared_block", weights))
        out = TensorSpec(f"l{i}.context", "bf16", (B, q, width))
        op = OpNode.custom(f"l{i}.mla", _NAME, (hidden, "q", "k", "v"), (out,),
                           weights=tuple(w.name for w in weights), attrs=dims)
        visits.append(LayerVisit(i, i, ops=(op,)))
        hidden = out.name
    return ModelSpec("Synthetic-MLA", 128, width, B, dims["S"], min(8, q),
                     tuple(packs), (), (), tuple(visits), (), schema_version=2)


def make_mla_tensors(*, seed=17, B=1, H=1, q=1, S=64, dc=16, dn=8, dr=4, dv=8, dtype=np.float64):
    """Return Q_N, Q_R, C, K_R, W_UK and W_UV in output-major projection order."""
    rng = np.random.default_rng(seed)
    shapes = ((B, H, q, dn), (B, H, q, dr), (B, S, dc), (B, S, dr),
              (H, dn, dc), (H, dv, dc))
    result = []
    for i, shape in enumerate(shapes):
        data = rng.normal(size=shape) / (np.sqrt(dc) if i >= 4 else 1.)
        if B == H == 1:
            data = data.reshape(shape[-2:])
        result.append(data.astype(dtype))
    return tuple(result)
