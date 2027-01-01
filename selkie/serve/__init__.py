"""Local tokenization, generation and OpenAI-compatible serving."""
from .engine import (
    BackendUnavailableError, EchoServeEngine, EngineError, EngineInfo,
    GenerationRequest, ServeEngine, TokenEvent, sample_next_token,
)
from .server import create_server, run_server
from .tokenizer import EchoTokenizer, StreamDecoder, Tokenizer, apply_chat_template, load_tokenizer

__all__ = [
    "BackendUnavailableError", "EchoServeEngine", "EchoTokenizer", "EngineError", "EngineInfo",
    "GenerationRequest", "ServeEngine", "StreamDecoder", "TokenEvent", "Tokenizer",
    "apply_chat_template", "create_server", "load_tokenizer", "run_server", "sample_next_token",
    "LoadedHFModel", "load_hf_model",
]


def __getattr__(name):
    if name in ("LoadedHFModel", "load_hf_model"):
        from . import hf_loader
        return getattr(hf_loader, name)
    raise AttributeError(name)
