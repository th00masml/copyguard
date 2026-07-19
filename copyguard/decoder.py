"""Wires CopySpan into the MLX sampling loop as a logits processor."""

from __future__ import annotations

import mlx.core as mx

from .constraint import CopySpan, VocabTrie
from .vocab import decoded_vocab  # re-exported: `from copyguard.decoder import ...` still works

__all__ = ["CopyGuard", "copy_field", "decoded_vocab"]



class CopyGuard:
    """Logits processor that confines generation to substrings of `source`.

    Replays new tokens into the span, then masks the vocabulary to those that keep
    it literal. Stop tokens stay unmasked so the model can abstain.

    mlx_lm passes `[last prompt token] + generated-so-far`, not the full prompt, so
    the baseline is measured on the first call rather than derived from prompt
    length. Deriving it leaves the span permanently unanchored, which degrades the
    guarantee to "concatenation of substrings" without failing anywhere visible.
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
            self._base = self._seen = n  # prompt context, not ours to replay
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
