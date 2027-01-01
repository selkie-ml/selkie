"""Local tokenizer.json reader and streaming text codec. No template code is executed."""
from __future__ import annotations

import codecs
import heapq
import json
import math
import re
import unicodedata
from collections.abc import Iterable, Mapping
from pathlib import Path


def _byte_alphabet() -> tuple[str, ...]:
    # GPT-2 maps the bytes without a visible Latin-1 glyph to U+0100 onwards.
    extra = iter(range(256, 512))
    return tuple(chr(i if 33 <= i <= 126 or 161 <= i <= 172 or 174 <= i <= 255
                     else next(extra)) for i in range(256))


_BYTES = _byte_alphabet()
_INVERSE = {char: i for i, char in enumerate(_BYTES)}
_GPT2 = re.compile(r"'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d+| ?(?:[^\w\s]|_)+|"
                   r"\s+(?!\S)|\s+")
_MODERN = (r"(?i:'(?:s|t|re|ve|m|ll|d))|(?:[^\r\n\w]|_)?[^\W\d_]+|"
           r"\d{1,%d}| ?(?:[^\w\s]|_)+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
_FALLBACK = re.compile(r"<0x([a-fA-F0-9]{2})>")
_MARKERS = ("<|im_start|>", "<|im_end|>", "<|begin_of_text|>", "<|start_header_id|>",
            "<|end_header_id|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>",
            "<start_of_turn>", "<end_of_turn>", "<bos>", "<eos>", "<s>", "</s>")


def _content(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for part in value:
            if isinstance(part, Mapping) and part.get("type") in ("text", "input_text"):
                part = part.get("text")
            if not isinstance(part, str):
                raise ValueError("Only text message parts are supported")
            parts.append(part)
        return "".join(parts)
    raise ValueError("Expected message content to be text or a list of text parts")


def apply_chat_template(messages: Iterable[Mapping], add_generation_prompt: bool = True,
                        *, chat_template: str | None = None) -> str:
    """Select a fixed renderer from a template name or its literal delimiters."""
    turns = []
    for msg in messages:
        if not isinstance(msg, Mapping) or not isinstance(msg.get("role"), str):
            raise ValueError("Every message needs a role")
        turns.append((msg["role"], _content(msg.get("content"))))
    template = chat_template or ""
    if "<|im_start|>" in template or template.lower() == "chatml":
        result = "".join(f"<|im_start|>{role}\n{text}<|im_end|>\n" for role, text in turns)
        suffix = "<|im_start|>assistant\n"
    elif "<|start_header_id|>" in template or template.lower() in ("llama3", "llama-3"):
        result = "<|begin_of_text|>" + "".join(
            f"<|start_header_id|>{role}<|end_header_id|>\n\n{text.strip()}<|eot_id|>"
            for role, text in turns)
        suffix = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    elif "<start_of_turn>" in template or template.lower() == "gemma":
        result = "<bos>" + "".join(
            f"<start_of_turn>{'model' if role == 'assistant' else role}\n{text}<end_of_turn>\n"
            for role, text in turns)
        suffix = "<start_of_turn>model\n"
    else:
        result = "".join(f"{role.capitalize()}: {text}\n" for role, text in turns)
        suffix = "Assistant:"
    return result + suffix if add_generation_prompt else result


def _components(node) -> dict[str, dict]:
    if node is None:
        return {}
    if not isinstance(node, dict):
        raise ValueError("Expected a tokenizer component")
    result = {node.get("type"): node}
    for key in ("pretokenizers", "decoders", "normalizers", "processors"):
        for child in node.get(key, []):
            result.update(_components(child))
    return result


def _token_id(value) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid token id {value!r}")
    return value


def _merge_ranks(merges: list) -> dict[tuple[str, str], int]:
    if not isinstance(merges, list):
        raise ValueError("Expected a list of BPE merges")
    ranks = {}
    for rank, pair in enumerate(merges):
        if isinstance(pair, str):
            pair = pair.split(" ")
        if (not isinstance(pair, list) or len(pair) != 2 or
                not all(isinstance(s, str) and s for s in pair)):
            raise ValueError(f"Invalid BPE merge at index {rank}")
        ranks[tuple(pair)] = rank
    return ranks


class Tokenizer:
    """Tokenizer built from the parsed tokenizer and optional sidecar objects."""

    def __init__(self, data: dict, tokenizer_config: dict | None = None,
                 config: dict | None = None):
        options, config = tokenizer_config or {}, config or {}
        model = data["model"]
        self._kind = model["type"]
        vocab = model["vocab"]
        if self._kind == "Unigram":
            if not isinstance(vocab, list) or not vocab:
                raise ValueError("Expected a nonempty Unigram vocabulary")
            self._scores = {piece: float(score) for piece, score in vocab}
            if len(self._scores) != len(vocab) or not all(map(math.isfinite, self._scores.values())):
                raise ValueError("Invalid Unigram vocabulary")
            self._penalty = min(self._scores.values()) - 10
            lengths = {}
            for piece in self._scores:
                lengths.setdefault(piece[0], {1}).add(len(piece))
            self._lengths = {char: sorted(sizes) for char, sizes in lengths.items()}
            vocab = {piece: i for i, piece in enumerate(self._scores)}
        elif self._kind not in ("BPE", "WordPiece"):
            raise ValueError(f"Unsupported tokenizer model {self._kind!r}")
        if not isinstance(vocab, dict) or not vocab or not all(vocab):
            raise ValueError("Expected a nonempty token vocabulary")
        self.vocab = dict(vocab)
        self._tokens = {_token_id(i): word for word, i in vocab.items()}
        if len(self._tokens) != len(vocab):
            raise ValueError("Duplicate token ids in vocabulary")
        self._ranks = _merge_ranks(model.get("merges", []))
        for a, b in self._ranks:
            if a not in vocab or b not in vocab or a + b not in vocab:
                raise ValueError(f"BPE merge {a!r} + {b!r} is missing from the vocabulary")
        self._ignore_merges = model.get("ignore_merges", False)
        self._continuation = model.get("continuing_subword_prefix") or "##"
        self._word_limit = model.get("max_input_chars_per_word", 100)
        self._unk = model.get("unk_id", vocab.get(model.get("unk_token", "[UNK]")))
        if self._unk is not None and _token_id(self._unk) not in self._tokens:
            raise ValueError("Unknown token id is missing from vocabulary")

        pre = _components(data.get("pre_tokenizer"))
        dec = _components(data.get("decoder"))
        norm = _components(data.get("normalizer"))
        byte = pre.get("ByteLevel", {})
        meta = pre.get("Metaspace", dec.get("Metaspace", {}))
        self._fallback = {int(m[1], 16): i for token, i in vocab.items()
                          if (m := _FALLBACK.fullmatch(token))}
        self._metaspace = ("Metaspace" in pre or "Metaspace" in dec or
                           self._kind == "Unigram" or any(s.startswith("▁") for s in vocab))
        self._byte_level = self._kind == "BPE" and (
            "ByteLevel" in pre or "ByteLevel" in dec or
            not (self._metaspace or self._fallback or " " in vocab))
        self._marker = meta.get("replacement", "▁")
        self._prefix = byte.get("add_prefix_space", False) if self._byte_level else (
            "Prepend" in norm or self._metaspace and meta.get("prepend_scheme") != "never"
            and meta.get("add_prefix_space", "Replace" not in norm))
        self._split = _GPT2 if byte.get("use_regex", True) else None
        if "Split" in pre:
            pattern = str(pre["Split"].get("pattern", ""))
            self._split = re.compile(_MODERN % (3 if "{1,3}" in pattern else 1))
        self._unicode = next((fmt for fmt in ("NFC", "NFKC", "NFD", "NFKD") if fmt in norm), None)
        self._lower = "Lowercase" in norm or norm.get("BertNormalizer", {}).get("lowercase", False)
        self._read_specials(data, options, config)

    def _read_specials(self, data, options, config):
        added = set()
        special = {self.vocab[t] for t in _MARKERS if t in self.vocab}
        for item in data.get("added_tokens", []):
            word, i = item["content"], _token_id(item["id"])
            if (not isinstance(word, str) or not word or self.vocab.get(word, i) != i
                    or self._tokens.get(i, word) != word):
                raise ValueError(f"Invalid added token for id {i}")
            self.vocab[word] = i
            self._tokens[i] = word
            added.add(word)
            if item.get("special", False):
                special.add(i)
        self.vocab_size = max(self._tokens) + 1

        def named(name):
            value = options.get(name + "_token")
            if isinstance(value, dict):
                value = value["content"]
            return self.vocab.get(value)

        def first(*names):
            return next((self.vocab[name] for name in names if name in self.vocab), None)

        self.bos_token_id = options.get("bos_token_id", named("bos"))
        if self.bos_token_id is None:
            self.bos_token_id = config.get("bos_token_id", first("<|begin_of_text|>", "<bos>", "<s>"))
        self.pad_token_id = options.get("pad_token_id", named("pad"))
        if self.pad_token_id is None:
            self.pad_token_id = config.get("pad_token_id", first("<pad>", "[PAD]"))
        eos = config.get("eos_token_id", options.get("eos_token_id"))
        eos = list(eos) if isinstance(eos, list) else ([] if eos is None else [eos])
        if named("eos") is not None:
            eos.append(named("eos"))
        if not eos:
            eos = [self.vocab[s] for s in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>",
                   "<|endoftext|>", "<end_of_turn>", "<eos>", "</s>") if s in self.vocab]
        self.eos_token_ids = tuple(dict.fromkeys(map(_token_id, eos)))
        special.update(eos)
        for i in (self.bos_token_id, self.pad_token_id):
            if i is not None:
                special.add(_token_id(i))
        self._special = special
        added.update(self._tokens[i] for i in special if i in self._tokens)
        self._added = added
        words = sorted(added, key=len, reverse=True)
        self._match = re.compile("(" + "|".join(map(re.escape, words)) + ")") if words else None
        self._add_bos = options.get("add_bos_token", self.bos_token_id not in eos)
        self._add_eos = options.get("add_eos_token", False)
        template = options.get("chat_template")
        if isinstance(template, list):
            template = next((t["template"] for t in template if t["name"] == "default"), None)
        if isinstance(template, dict):
            template = template.get("default")
        if template is not None and not isinstance(template, str):
            raise ValueError("Invalid chat template")
        self.chat_template = template

    def apply_chat_template(self, messages, add_generation_prompt: bool = True) -> str:
        template = self.chat_template or "".join(t for t in _MARKERS if t in self.vocab)
        return apply_chat_template(messages, add_generation_prompt, chat_template=template)

    def _unknown(self, char: str) -> list[int]:
        raw = char.encode()
        if all(b in self._fallback for b in raw):
            return [self._fallback[b] for b in raw]
        if self._unk is not None:
            return [self._unk]
        raise ValueError(f"No token or fallback for {char!r}")

    def _merge(self, piece: str) -> list[str]:
        if not self._ranks and self._byte_level and not self._fallback:
            return [self.vocab[c] if c in self.vocab else self._unknown(c)[0] for c in piece]
        # Indices stay fixed while a heap orders adjacent merges by rank, then position.
        parts = list(piece)
        left = list(range(-1, len(parts) - 1))
        right = list(range(1, len(parts) + 1))
        queue = []

        def offer(i):
            if i >= 0 and right[i] < len(parts):
                rank = self._ranks.get((parts[i], parts[right[i]]))
                if rank is not None:
                    heapq.heappush(queue, (rank, i, right[i]))

        for i in range(len(parts) - 1):
            offer(i)
        while queue:
            rank, i, j = heapq.heappop(queue)
            if right[i] != j or self._ranks.get((parts[i], parts[j])) != rank:
                continue
            parts[i] += parts[j]
            parts[j] = ""
            right[i] = right[j]
            if right[i] < len(parts):
                left[right[i]] = i
            offer(left[i])
            offer(i)
        return parts

    def _bpe(self, piece: str) -> list[int]:
        if self._ignore_merges and piece in self.vocab:
            return [self.vocab[piece]]
        ids = []
        for token in self._merge(piece) if self._ranks else piece:
            if token in self.vocab:
                ids.append(self.vocab[token])
            elif token:
                ids.extend(self._unknown(token))
        return ids

    def _unigram(self, text: str) -> list[int]:
        # Maximum total log probability with one backpointer per character boundary.
        scores = [0.0] + [-math.inf] * len(text)
        back = [0] * (len(text) + 1)
        for i, char in enumerate(text):
            for size in self._lengths.get(char, (1,)):
                end = i + size
                if end > len(text):
                    break
                score = self._scores.get(text[i:end], self._penalty if end == i + 1 else -math.inf)
                if scores[i] + score > scores[end]:
                    scores[end] = scores[i] + score
                    back[end] = i
        ids = []
        end = len(text)
        while end:
            piece = text[back[end]:end]
            if piece in self.vocab:
                ids.append(self.vocab[piece])
            else:
                ids.extend(reversed(self._unknown(piece)))
            end = back[end]
        return ids[::-1]

    def _wordpiece(self, word: str) -> list[int]:
        ids = []
        start = 0
        while start < len(word) <= self._word_limit:
            prefix = self._continuation if start else ""
            for end in range(len(word), start, -1):
                piece = prefix + word[start:end]
                if piece in self.vocab:
                    ids.append(self.vocab[piece])
                    start = end
                    break
            else:
                break
        return ids if start == len(word) else self._unknown(word)

    def _ordinary(self, text: str) -> list[int]:
        if self._unicode:
            text = unicodedata.normalize(self._unicode, text)
        if self._lower:
            text = text.lower()
        if self._kind == "WordPiece":
            return [i for word in re.findall(r"\w+|[^\w\s]", text) for i in self._wordpiece(word)]
        if self._prefix and not text.startswith(" "):
            text = " " + text
        if self._byte_level:
            words = self._split.findall(text) if self._split else [text]
            return [i for word in words for i in self._bpe("".join(_BYTES[b] for b in word.encode()))]
        if self._metaspace:
            text = text.replace(" ", self._marker)
        return self._unigram(text) if self._kind == "Unigram" else self._bpe(text)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if not isinstance(text, str):
            raise ValueError("Expected text to encode")
        ids = []
        for part in self._match.split(text) if self._match else [text]:
            if part in self._added:
                ids.append(self.vocab[part])
            elif part:
                ids.extend(self._ordinary(part))
        if add_special_tokens:
            if self._add_bos and self.bos_token_id is not None and ids[:1] != [self.bos_token_id]:
                ids.insert(0, self.bos_token_id)
            if self._add_eos and self.eos_token_ids and ids[-1:] != [self.eos_token_ids[0]]:
                ids.append(self.eos_token_ids[0])
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        stream = StreamDecoder(self, skip_special_tokens)
        return "".join(stream.push(i) for i in ids) + stream.flush()


class StreamDecoder:
    """One UTF-8 decoder per output stream, including SentencePiece byte tokens."""

    def __init__(self, tokenizer: Tokenizer, skip_special_tokens: bool = True, *, prompt_ids=()):
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        has_visible_prompt = any(not skip_special_tokens or tid not in tokenizer._special
                                 for tid in prompt_ids)
        self._first = not has_visible_prompt

    def push(self, token_id: int) -> str:
        tok = self.tokenizer
        if self.skip_special_tokens and token_id in tok._special:
            return ""
        word = tok._tokens.get(token_id, "\ufffd")
        if word in tok._added:
            raw = word.encode()
        elif tok._byte_level:
            raw = bytes(_INVERSE[c] for c in word) if all(c in _INVERSE for c in word) else word.encode()
        elif tok._fallback and (match := _FALLBACK.fullmatch(word)):
            raw = bytes([int(match[1], 16)])
        elif tok._kind == "WordPiece":
            if word.startswith(tok._continuation):
                word = word[len(tok._continuation):]
            elif not self._first and word not in ".,!?;:":
                word = " " + word
            raw = word.encode()
        else:
            if tok._metaspace:
                if self._first and tok._prefix:
                    word = word.removeprefix(tok._marker)
                word = word.replace(tok._marker, " ")
            raw = word.encode()
        self._first = False
        return self._decoder.decode(raw)

    def flush(self) -> str:
        return self._decoder.decode(b"", final=True)


class EchoTokenizer(Tokenizer):
    """Explicit test codec. The first 256 ids are the literal UTF-8 bytes."""

    def __init__(self):
        markers = ("<|eos|>", "<|im_start|>", "<|im_end|>")
        super().__init__({
            "model": {"type": "BPE", "vocab": _INVERSE},
            "pre_tokenizer": {"type": "ByteLevel", "use_regex": False},
            "added_tokens": [{"id": 256 + i, "content": word, "special": True}
                             for i, word in enumerate(markers)],
        }, {"chat_template": "chatml"}, {"eos_token_id": [256, 258]})


def load_tokenizer(model_dir: str | Path) -> Tokenizer:
    root = Path(model_dir)

    def read(filename, optional=False):
        path = root / filename
        if optional and not path.exists():
            return {}
        if not optional and not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. A local Hugging Face checkpoint needs config.json, tokenizer.json "
                "and safetensors weights. tokenizer_config.json is optional. "
                "Use --backend echo to skip loading weights and tokenizers.")
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError(f"Expected an object in {path}")
        return doc

    try:
        data = read("tokenizer.json")
        tokenizer_config = read("tokenizer_config.json", True)
        template = root / "chat_template.jinja"
        if not tokenizer_config.get("chat_template") and template.is_file():
            tokenizer_config = {**tokenizer_config, "chat_template": template.read_text(encoding="utf-8")}
        return Tokenizer(data, tokenizer_config, read("config.json", True))
    except (KeyError, AttributeError, TypeError, IndexError, ValueError) as error:
        raise ValueError(f"Malformed tokenizer in {root}: {error}") from error
