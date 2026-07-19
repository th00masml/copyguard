import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from copyguard.constraint import VocabTrie, CopySpan

# A toy vocabulary with deliberately awkward pieces: overlapping prefixes,
# multi-char tokens, and single chars -- the shapes that break token-level tries.
TOY = {
    0: "Kow", 1: "Kowal", 2: "ski", 3: "s", 4: "ki", 5: " ", 6: "Jan",
    7: "J", 8: "an", 9: "\"", 10: "Kowalskl", 11: "owalski", 12: "z",
}
VOCAB = VocabTrie(TOY)
SRC = "Jan Kowalski, ul. Zielona 5"


def ids_to_str(ids):
    return sorted(TOY[i] for i in ids)


def test_matches_all_prefixes_at_offset():
    # At offset 4 ("Kowalski...") every vocab entry that is a literal prefix must match.
    got = ids_to_str(VOCAB.matches(SRC, 4))
    assert got == ["Kow", "Kowal"], got


def test_single_char_and_multi_char_both_found():
    got = ids_to_str(VOCAB.matches(SRC, 0))  # "Jan ..."
    assert got == ["J", "Jan"], got


def test_copies_real_substring():
    span = CopySpan(SRC, VOCAB)
    for piece in ["Kowal", "ski"]:
        assert TOY_id(piece) in span.allowed(), f"{piece!r} should be allowed"
        span.accept(piece)
    assert span.text == "Kowalski"
    assert span.is_valid()


def test_blocks_plausible_lookalike():
    """The whole point: 'Kowalskl' is a believable OCR-ish variant, but it is not
    in the source, so the constraint must never let the model reach it."""
    span = CopySpan(SRC, VOCAB)
    assert TOY_id("Kowalskl") not in span.allowed()
    span.accept("Kow")
    # After "Kow" the only survivor is the real spelling.
    assert TOY_id("Kowalskl") not in span.allowed()
    assert TOY_id("al") if "al" in TOY.values() else True


def test_invented_content_exhausts_the_span():
    span = CopySpan(SRC, VOCAB)
    span.accept("Kowal")
    span.accept("z")  # not what follows in the source
    assert span.exhausted
    assert not span.is_valid()


def test_span_can_start_anywhere():
    span = CopySpan(SRC, VOCAB)
    span.accept("ski")  # mid-word start is legal; the model picks the span
    assert span.is_valid()


def test_distinct_ids_sharing_a_decoded_string_are_all_returned():
    """Real vocabularies map several token ids to the same string -- in Qwen2.5,
    1336 byte-fragment ids all decode to U+FFFD. A scalar id per trie node would
    silently shadow every id but one, masking out legal tokens."""
    dup = VocabTrie({0: "ab", 1: "ab", 2: "abc"})
    assert sorted(dup.matches("abc", 0)) == [0, 1, 2]


def test_case_insensitive_mode():
    span = CopySpan(SRC, VOCAB, case_insensitive=True)
    span.accept("kowal")
    assert span.is_valid()
    strict = CopySpan(SRC, VOCAB)
    strict.accept("kowal")
    assert not strict.is_valid()


def TOY_id(s):
    for k, v in TOY.items():
        if v == s:
            return k
    raise KeyError(s)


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
