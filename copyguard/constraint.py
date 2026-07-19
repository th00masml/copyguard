"""Force a generated span to stay a verbatim substring of a source. See REPORT.md §2."""

from __future__ import annotations


class VocabTrie:
    """Character trie over the decoded vocabulary.

    Which token ids match `text` at `start`? Costs O(longest token) regardless of
    vocabulary size. Keyed on decoded strings rather than source tokens because
    tokenization is context-dependent -- a token-level trie dead-ends on text that
    demonstrably occurs in the source.
    """

    __slots__ = ("_children", "_ids", "_root")

    def __init__(self, decoded_vocab: dict[int, str]):
        # Node layout: [children dict, token_ids or None]. Ids are a list because
        # distinct tokens can decode to the same string -- 1336 of them in Qwen2.5,
        # all byte fragments rendering as U+FFFD -- and a scalar would shadow them.
        self._root: list = [{}, None]
        for tid, s in decoded_vocab.items():
            if not s:
                continue
            node = self._root
            for ch in s:
                nxt = node[0].get(ch)
                if nxt is None:
                    nxt = [{}, None]
                    node[0][ch] = nxt
                node = nxt
            if node[1] is None:
                node[1] = [tid]
            else:
                node[1].append(tid)

    def matches(self, text: str, start: int) -> list[int]:
        """Token ids whose decoded string appears in `text` at offset `start`."""
        out: list[int] = []
        node = self._root
        i = start
        n = len(text)
        while i < n:
            node = node[0].get(text[i])
            if node is None:
                break
            if node[1] is not None:
                out.extend(node[1])
            i += 1
        return out


class CopySpan:
    """Tracks one verbatim field mid-generation.

    Maintains the set of source offsets consistent with what's been emitted so far.
    Empty output => every offset is a candidate start. Each accepted token advances
    the surviving offsets and prunes the rest.
    """

    __slots__ = ("source", "_vocab", "_ends", "_text", "_fold")

    def __init__(self, source: str, vocab: VocabTrie, case_insensitive: bool = False):
        self._fold = case_insensitive
        self.source = source.casefold() if case_insensitive else source
        self._vocab = vocab
        self.reset()

    def reset(self) -> None:
        self._text = ""
        # Before anything is emitted, the span could start anywhere.
        self._ends = list(range(len(self.source) + 1))

    @property
    def text(self) -> str:
        return self._text

    @property
    def exhausted(self) -> bool:
        """True when no source position can extend the current span."""
        return not self._ends

    def allowed(self) -> set[int]:
        """Token ids that keep this span a substring of the source."""
        out: set[int] = set()
        for e in self._ends:
            out.update(self._vocab.matches(self.source, e))
        return out

    def accept(self, piece: str) -> None:
        """Advance state by the decoded string of the chosen token."""
        if self._fold:
            piece = piece.casefold()
        src = self.source
        self._ends = [e + len(piece) for e in self._ends if src.startswith(piece, e)]
        self._text += piece

    def is_valid(self) -> bool:
        """True when the emitted text is a genuine substring of the source.

        The empty span counts as valid -- it encodes 'the model declined to copy',
        which is the honest answer when the field isn't present.
        """
        return bool(self._ends)
