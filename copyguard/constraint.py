"""Force a generated span to stay a verbatim substring of a source. See REPORT.md §2."""

from __future__ import annotations


class VocabTrie:
    """Which token ids match `text` at `start`. O(longest token), any vocabulary size."""

    # Keyed on decoded strings, not source tokens: tokenization is context-dependent.

    __slots__ = ("_children", "_ids", "_root")

    def __init__(self, decoded_vocab: dict[int, str]):
        # [children, ids]. Ids are a list: 1336 Qwen2.5 tokens share the string U+FFFD.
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
    """One verbatim field mid-generation: the source offsets still consistent with it."""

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
        """True when the text is a real substring. Empty counts as valid: declined to copy."""
        return bool(self._ends)
