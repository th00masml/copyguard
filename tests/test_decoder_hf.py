import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import torch
except ImportError:  # torch is the CUDA/CPU path; the core constraint is portable.
    import pytest

    pytest.skip("torch not available", allow_module_level=True)

from copyguard.constraint import VocabTrie
from copyguard.decoder_hf import CopyGuardHF

TOY = {
    0: "Kow", 1: "Kowal", 2: "ski", 3: "s", 4: "ki", 5: " ", 6: "Jan",
    7: "J", 8: "an", 9: "\"", 10: "Kowalskl", 11: "owalski", 12: "z",
}
EOS = 13
VOCAB = VocabTrie(TOY)
SRC = "Jan Kowalski, ul. Zielona 5"
V = 14
PROMPT = [9, 9, 9, 9, 9]  # stands in for a five-token prompt


def guard(case_insensitive=False):
    return CopyGuardHF(SRC, VOCAB, TOY, {EOS}, case_insensitive)


def scores():
    return torch.arange(V, dtype=torch.float32).reshape(1, V)


def unmasked(out):
    row = out[0].tolist()
    return sorted(i for i, v in enumerate(row) if v != float("-inf"))


def ids(*pieces):
    rev = {v: k for k, v in TOY.items()}
    return [rev[p] for p in pieces]


def drive(g, *pieces):
    """Replay the transformers contract: full `input_ids`, prompt included.

    This is the opposite of mlx_lm's convention, which is the point -- the same
    baseline-measuring class has to be correct under both.
    """
    toks = list(PROMPT)
    masks = [g(torch.tensor([toks]), scores())]
    for p in pieces:
        toks = toks + ids(p)
        masks.append(g(torch.tensor([toks]), scores()))
    return masks


def test_prompt_is_not_replayed_into_the_span():
    g = guard()
    drive(g, "Kowal")
    assert g.span.text == "Kowal", f"prompt leaked into span: {g.span.text!r}"


def test_first_generated_token_is_already_constrained():
    live = unmasked(drive(guard())[0])
    assert 10 not in live and 12 not in live


def test_stop_id_always_survives():
    assert EOS in unmasked(drive(guard())[0])


def test_allowed_scores_are_preserved():
    row = drive(guard())[0][0].tolist()
    for i in ids("Kow", "Kowal"):
        assert row[i] == float(i), f"score for {i} was altered: {row[i]}"


def test_anchored_span_forbids_substrings_from_elsewhere():
    """The span must advance, not merely accept any source substring. Otherwise
    'Kowal' + 'Jan' passes: both occur in the source, their concatenation does not."""
    live = unmasked(drive(guard(), "Kowal")[-1])
    for piece in ("Jan", "J", "Kow", "Kowal"):
        assert ids(piece)[0] not in live, f"{piece!r} does not continue 'Kowal'"
    assert set(ids("ski", "s")) <= set(live)


def test_replay_is_not_double_counted():
    g = guard()
    toks = torch.tensor([PROMPT + ids("Kowal")])
    g(torch.tensor([PROMPT]), scores())
    g(toks, scores())
    g(toks, scores())
    assert g.span.text == "Kowal", g.span.text


def test_stop_token_is_not_accepted_into_span():
    g = guard()
    g(torch.tensor([PROMPT]), scores())
    g(torch.tensor([PROMPT + ids("Kowal") + [EOS]]), scores())
    assert g.span.text == "Kowal", g.span.text
    assert g.span.is_valid()


def test_ids_past_the_output_width_are_dropped():
    """Output layers are wider than the tokenizer vocabulary; a stop id past the
    edge of `scores` must not raise."""
    g = CopyGuardHF(SRC, VOCAB, TOY, {9999})
    out = g(torch.tensor([PROMPT]), scores())
    assert out.shape == (1, V)


def test_batch_is_rejected_loudly():
    """One span cannot serve interleaved beams; silence here would corrupt it."""
    g = guard()
    try:
        g(torch.tensor([PROMPT, PROMPT]), torch.zeros(2, V))
    except ValueError as e:
        assert "batch" in str(e).lower()
    else:
        raise AssertionError("a batch of 2 must raise")


if __name__ == "__main__":
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"  PASS  {name}")
                passed += 1
            except Exception as e:
                print(f"  FAIL  {name}: {type(e).__name__}: {e}")
                failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
