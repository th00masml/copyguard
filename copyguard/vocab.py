"""Decoded-vocabulary construction, shared by every backend binding.

Kept out of `decoder.py` because that module imports MLX at load time, which makes
it unimportable off Apple silicon -- and nothing here depends on a tensor library.
"""

from __future__ import annotations

import json
import os

_CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", ".vocab_cache")


def decoded_vocab(tokenizer, model_id: str) -> dict[int, str]:
    """Map every token id to the literal string it emits.

    Decoding the whole vocabulary one id at a time is slow (tens of seconds), so the
    result is cached per model. Going through `decode` rather than reading the raw
    vocab matters: it resolves byte-level BPE artifacts (the Ġ/Ċ markers) into the
    actual characters the model will produce.
    """
    os.makedirs(_CACHE_DIR, exist_ok=True)
    path = os.path.join(_CACHE_DIR, model_id.replace("/", "__") + ".json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return {int(k): v for k, v in json.load(f).items()}

    out = {}
    for i in range(tokenizer.vocab_size):
        try:
            s = tokenizer.decode([i])
        except Exception:
            continue
        if s:
            out[i] = s
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return out
