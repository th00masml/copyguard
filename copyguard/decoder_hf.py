"""Wires CopySpan into a HuggingFace `generate()` loop as a LogitsProcessor.

The CUDA/CPU counterpart to `decoder.py`. All the span logic is shared; only the
tensor type and the processor contract differ.

transformers passes the full `input_ids` including the prompt; mlx_lm passes only
`[last prompt token] + generated-so-far`. Both bindings measure the baseline on the
first call rather than deriving it from prompt length, so the same approach is
correct under either convention.
"""

from __future__ import annotations

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from .constraint import CopySpan, VocabTrie
from .vocab import decoded_vocab

__all__ = ["CopyGuardHF", "copy_field_hf", "decoded_vocab"]


class CopyGuardHF(LogitsProcessor):
    """Confines generation to substrings of `source`.

    Holds one span, so it serves one sequence. Beam search and
    `num_return_sequences > 1` interleave rows from different hypotheses through a
    single processor, and replaying them into one span would silently corrupt it --
    hence the explicit batch check rather than a quiet `[0]`.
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

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[0] != 1:
            raise ValueError(
                f"CopyGuardHF tracks a single span but received a batch of "
                f"{input_ids.shape[0]}. Generate with num_beams=1 and "
                f"num_return_sequences=1, or build one processor per sequence."
            )

        n = int(input_ids.shape[1])
        if self._base is None:
            self._base = self._seen = n  # prompt, not ours to replay
        if n > self._seen:
            for t in input_ids[0, self._seen : n].tolist():
                if t in self.stop_ids:
                    continue
                self.span.accept(self.decoded.get(t, ""))
            self._seen = n

        allowed = self.span.allowed() | self.stop_ids
        if not allowed:
            return scores

        # The output layer is usually wider than the tokenizer vocabulary; drop any
        # id past its edge rather than letting the index raise.
        width = scores.shape[-1]
        idx = torch.tensor(
            [i for i in sorted(allowed) if i < width],
            device=scores.device,
            dtype=torch.long,
        )
        mask = torch.full_like(scores, float("-inf"))
        mask[0, idx] = scores[0, idx]
        return mask


def copy_field_hf(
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
    messages = [{"role": "user", "content": f"{instruction}\n\n---\n{source}\n---"}]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)

    eos = tokenizer.eos_token_id
    stop_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    guard = CopyGuardHF(source, vocab, decoded, stop_ids, case_insensitive)

    out = model.generate(
        prompt,
        max_new_tokens=max_tokens,
        do_sample=False,
        num_beams=1,
        logits_processor=LogitsProcessorList([guard]),
        pad_token_id=tokenizer.eos_token_id,
    )

    # Decode the sequence, not each token: joining per-token strings renders byte
    # fragments as U+FFFD.
    ids = [t for t in out[0, prompt.shape[1] :].tolist() if t not in stop_ids]
    return tokenizer.decode(ids).strip() if ids else ""
