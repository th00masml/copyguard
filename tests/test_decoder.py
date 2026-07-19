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


def guard(prompt_len=3, case_insensitive=False):
    return CopyGuard(SRC, VOCAB, TOY, {EOS}, prompt_len, case_insensitive)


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
    # Prompt only: nothing generated, so any token starting a substring is legal.
    out = guard()(mx.array([9, 9, 9]), logits())
    live = unmasked(out)
    assert 10 not in live, "'Kowalskl' is not in the source and must be masked"
    assert set(ids("Kow", "Kowal", "Jan", "J")) <= set(live)


def test_stop_id_always_survives():
    out = guard()(mx.array([9, 9, 9]), logits())
    assert EOS in unmasked(out), "the model must always be able to abstain"


def test_allowed_scores_are_preserved():
    out = guard()(mx.array([9, 9, 9]), logits())
    row = out[0].tolist()
    for i in ids("Kow", "Kowal"):
        assert row[i] == float(i), f"score for {i} was altered: {row[i]}"


def test_replays_generated_tokens_into_span():
    g = guard()
    toks = mx.array([9, 9, 9])
    g(toks, logits())
    # Model picks "Kowal"; next call sees it appended.
    toks = mx.array([9, 9, 9] + ids("Kowal"))
    out = g(toks, logits())
    assert g.span.text == "Kowal"
    live = unmasked(out)
    # Source continues "ski," -- both "ski" and "s" are live continuations.
    assert set(ids("ski", "s")) <= set(live)
    # "ki" only occurs one char later, so it must not be reachable yet.
    assert ids("ki")[0] not in live
    assert 10 not in live and 12 not in live


def test_replay_is_not_double_counted():
    """Two calls at the same token count must not re-accept the same piece."""
    g = guard()
    toks = mx.array([9, 9, 9] + ids("Kowal"))
    g(toks, logits())
    g(toks, logits())
    assert g.span.text == "Kowal", g.span.text


def test_stop_token_is_not_accepted_into_span():
    g = guard()
    g(mx.array([9, 9, 9] + ids("Kowal") + [EOS]), logits())
    assert g.span.text == "Kowal", g.span.text
    assert g.span.is_valid()


def test_exhausted_span_still_permits_stopping():
    g = guard()
    # Force an impossible span directly; masking should never strand the decoder.
    g.span.accept("Kowal")
    g.span.accept("z")
    assert g.span.exhausted
    out = g(mx.array([9, 9, 9]), logits())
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
