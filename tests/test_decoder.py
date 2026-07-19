import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import mlx.core as mx
except ImportError:  # MLX is Apple-silicon only; the core constraint is portable.
    import pytest
    pytest.skip("mlx not available", allow_module_level=True)

from copyguard.constraint import VocabTrie
from copyguard.decoder import CopyGuard

# Same toy vocabulary as test_constraint, plus an explicit stop id so we can check
# that the abstain escape hatch survives masking.
TOY = {
    0: "Kow", 1: "Kowal", 2: "ski", 3: "s", 4: "ki", 5: " ", 6: "Jan",
    7: "J", 8: "an", 9: "\"", 10: "Kowalskl", 11: "owalski", 12: "z",
}
EOS = 13
VOCAB = VocabTrie(TOY)
SRC = "Jan Kowalski, ul. Zielona 5"
V = 14  # vocabulary width including EOS


CTX = 9  # stands in for the trailing prompt token mlx_lm supplies as context


def guard(case_insensitive=False):
    return CopyGuard(SRC, VOCAB, TOY, {EOS}, case_insensitive)


def drive(g, *pieces):
    """Replay mlx_lm's real call sequence and return the mask from each step.

    mlx_lm passes `[last prompt token] + generated-so-far` -- NOT the whole prompt.
    Earlier versions of these tests fed `[prompt..., generated...]`, which matched the
    binding's own (wrong) assumption, so they passed against a binding that never
    advanced the span. Drive the contract the runtime actually implements.
    """
    toks = [CTX]
    masks = [g(mx.array(toks), logits())]
    for p in pieces:
        toks = toks + ids(p)
        masks.append(g(mx.array(toks), logits()))
    return masks


def logits():
    # Distinct per-id scores so we can tell "kept" from "overwritten".
    return mx.arange(V, dtype=mx.float32).reshape(1, V)


def unmasked(out):
    row = out[0].tolist()
    return sorted(i for i, v in enumerate(row) if v != float("-inf"))


def ids(*pieces):
    rev = {v: k for k, v in TOY.items()}
    return [rev[p] for p in pieces]


def test_masks_to_source_prefixes_at_start():
    # Nothing generated yet, so any token starting a substring is legal.
    live = unmasked(drive(guard())[0])
    assert 10 not in live, "'Kowalskl' is not in the source and must be masked"
    assert set(ids("Kow", "Kowal", "Jan", "J")) <= set(live)


def test_first_generated_token_is_already_constrained():
    """The very first step must be masked, not just later ones."""
    live = unmasked(drive(guard())[0])
    assert 10 not in live and 12 not in live


def test_stop_id_always_survives():
    assert EOS in unmasked(drive(guard())[0]), "the model must always be able to abstain"


def test_allowed_scores_are_preserved():
    row = drive(guard())[0][0].tolist()
    for i in ids("Kow", "Kowal"):
        assert row[i] == float(i), f"score for {i} was altered: {row[i]}"


def test_replays_generated_tokens_into_span():
    g = guard()
    live = unmasked(drive(g, "Kowal")[-1])
    assert g.span.text == "Kowal", g.span.text
    # Source continues "ski," -- both "ski" and "s" are live continuations.
    assert set(ids("ski", "s")) <= set(live)
    # "ki" only occurs one char later, so it must not be reachable yet.
    assert ids("ki")[0] not in live
    assert 10 not in live and 12 not in live


def test_prompt_context_is_not_replayed_into_the_span():
    """The trailing prompt token mlx_lm supplies must not enter the span."""
    g = guard()
    drive(g, "Kowal")
    assert g.span.text == "Kowal", f"prompt context leaked into span: {g.span.text!r}"


def test_anchored_span_forbids_substrings_from_elsewhere():
    """Regression: the span must ADVANCE, not merely accept any source substring.

    A binding that never advances reports the empty-span allowed set at every step,
    so the output degrades to a *concatenation* of substrings -- e.g. 'Kowal' + 'Jan'.
    Both pieces occur in the source; their concatenation does not. This is the exact
    failure a live decode exposed, and it is invisible unless the span is anchored.
    """
    g = guard()
    live = unmasked(drive(g, "Kowal")[-1])
    for piece in ("Jan", "J", "Kow", "Kowal"):
        assert ids(piece)[0] not in live, (
            f"{piece!r} occurs in the source but does not continue 'Kowal' -- "
            f"allowing it means the span never advanced"
        )


def test_replay_is_not_double_counted():
    """Two calls at the same token count must not re-accept the same piece."""
    g = guard()
    toks = mx.array([CTX] + ids("Kowal"))
    g(mx.array([CTX]), logits())
    g(toks, logits())
    g(toks, logits())
    assert g.span.text == "Kowal", g.span.text


def test_stop_token_is_not_accepted_into_span():
    g = guard()
    g(mx.array([CTX]), logits())
    g(mx.array([CTX] + ids("Kowal") + [EOS]), logits())
    assert g.span.text == "Kowal", g.span.text
    assert g.span.is_valid()


def test_exhausted_span_still_permits_stopping():
    g = guard()
    g(mx.array([CTX]), logits())
    # Force an impossible span directly; masking should never strand the decoder.
    g.span.accept("Kowal")
    g.span.accept("z")
    assert g.span.exhausted
    out = g(mx.array([CTX]), logits())
    assert unmasked(out) == [EOS]


def test_case_insensitive_guard_tracks_folded_source():
    g = guard(case_insensitive=True)
    g.span.accept("kowal")
    assert g.span.is_valid()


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
