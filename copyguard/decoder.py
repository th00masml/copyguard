"""Wires CopySpan into the MLX sampling loop as a logits processor."""

from __future__ import annotations

import json
import os

import mlx.core as mx

from .constraint import CopySpan, VocabTrie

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
        with open(path) as f:
            return {int(k): v for k, v in json.load(f).items()}

    size = tokenizer.vocab_size
    out = {}
    for i in range(size):
        try:
            s = tokenizer.decode([i])
        except Exception:
            continue
        if s:
            out[i] = s
    with open(path, "w") as f:
        json.dump(out, f)
    return out


class CopyGuard:
    """Logits processor that confines generation to substrings of `source`.

    On each step mlx_lm hands the processor the tokens it has produced so far; we
    replay whatever is new into the span, then mask the vocabulary down to tokens
    that keep the span literal. Stop tokens stay unmasked so the model can always
    end the field -- that escape hatch is what lets it abstain instead of padding
    with noise.

    The baseline is measured, not assumed. mlx_lm passes `[last prompt token] +
    generated-so-far`, not the full prompt, so a processor that computes its offset
    from `len(prompt)` never advances the span: every step then reports the
    empty-span allowed set, and the guarantee silently weakens from "output is a
    contiguous substring" to "output is a *concatenation* of substrings". That is a
    real bug this class shipped with, invisible to both the differential benchmark
    (which never touches the binding) and the unit tests (which encoded the same
    wrong contract). Taking the first call's width as the baseline is correct under
    either convention.
    """

    def __init__(
        self,
        source: str,
        vocab: VocabTrie,
        decoded: dict[int, str],
        stop_ids: set[int],
        case_insensitive: bool = False,
    ):
        self.span = CopySpan(source, vocab, case_insensitive)
        self.decoded = decoded
        self.stop_ids = stop_ids
        self._base: int | None = None
        self._seen = 0

    def __call__(self, tokens: mx.array, logits: mx.array) -> mx.array:
        n = tokens.size
        if self._base is None:
            # Whatever context is present before we have generated anything belongs
            # to the prompt, not to the span.
            self._base = self._seen = n
        # Replay tokens generated since the last call into the span.
        if n > self._seen:
            new = tokens[self._seen : n].tolist()
            for t in new:
                if t in self.stop_ids:
                    continue
                self.span.accept(self.decoded.get(t, ""))
            self._seen = n

        allowed = self.span.allowed()
        allowed |= self.stop_ids
        if not allowed:
            return logits

        mask = mx.full(logits.shape, -mx.inf, dtype=logits.dtype)
        idx = mx.array(sorted(allowed))
        # Keep original scores on allowed ids; everything else is unreachable.
        mask[..., idx] = logits[..., idx]
        return mask


def copy_field(
    model,
    tokenizer,
    decoded: dict[int, str],
    vocab: VocabTrie,
    source: str,
    instruction: str,
    max_tokens: int = 48,
    case_insensitive: bool = False,
) -> str:
    """Generate one verbatim field: the result is guaranteed to occur in `source`."""
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    messages = [{"role": "user", "content": f"{instruction}\n\n---\n{source}\n---"}]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True
    )
    prompt_arr = mx.array(prompt)

    stop_ids = set(tokenizer.eos_token_ids or [tokenizer.eos_token_id])
    guard = CopyGuard(source, vocab, decoded, stop_ids, case_insensitive)

    pieces = []
    for tok, _ in generate_step(
        prompt_arr,
        model,
        max_tokens=max_tokens,
        sampler=make_sampler(temp=0.0),
        logits_processors=[guard],
    ):
        if tok in stop_ids:
            break
        pieces.append(decoded.get(tok, ""))

    return "".join(pieces).strip()
