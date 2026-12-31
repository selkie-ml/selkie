"""Declarative model builders. No weights or runtime objects are loaded here."""
from .dspark import dspark
from .inkling import inkling_2_mini
from .llama import llama3_8b
from .synthetic import sparse_decoder, shortlist_decoder, training_decoder, training_moe
from .qwen3 import qwen3_30b_a3b
from .qwen4 import Qwen4Config, qwen4_35b_a3b, qwen4_mtp, qwen4_speculative_pair
from ..registry import DEFAULT_REGISTRY

_ALIASES = {"inkling": "inkling_2_mini",
            "llama": "llama3_8b", "llama3": "llama3_8b", "llama_3_8b": "llama3_8b",
            "qwen3": "qwen3_30b_a3b", "qwen4": "qwen4_35b_a3b"}


def build_model_spec(name: str, *, registry=DEFAULT_REGISTRY, **options):
    key = name.lower().replace("-", "_")
    try:
        builder = registry.get_model(_ALIASES.get(key, key))
    except KeyError:
        raise ValueError(f"Unknown model {name!r}") from None
    return builder(**options)
