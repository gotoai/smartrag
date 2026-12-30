"""Text for the keyword index: NFKC, lowercase, every Japanese character a token.

A quoted term is found as a phrase, a run of tokens. With one token per Japanese character
that finds it wherever it stands: `税` in 相続税, `第29条` in 特許法第29条の2. Latin words and
numbers stay whole, so `AI` is not found in `maintain`, nor `29条` in 129条. Punctuation is a
token too, as `ǀ` and its code, since FTS5's `unicode61` tokenizer would drop it and find
損害賠償 in 損害、賠償. White space only separates words, so a line break inside a Japanese
word does not matter.

The same function runs on documents and on terms; changing it changes `LEXIFY_VERSION`,
and an index made with another one is refused.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator

LEXIFY_VERSION = "char-v1"
BREAK = "ǀ"
"""A token no text has: a phrase does not run across it."""

_CJK = "々〆〇ぁ-ゖゝ-ゟァ-ヺー-ヿ㐀-䶿一-鿿豈-﫿\U00020000-\U0003ffff"
_TOKEN = re.compile(f"([{_CJK}])|([^\\W_{_CJK}]+)|(\\S)")
_CLUSTER = re.compile("(?s).[\u0300-\u036f\u3099\u309a\uff9e\uff9f]*")
"""A character with the marks that belong to it, such as half-width `ｶﾞ`."""


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def _tokens(normalized: str) -> Iterator[tuple[str, int, int]]:
    for m in _TOKEN.finditer(normalized):
        other = m.group(3)
        yield (f"{BREAK}{ord(other):x}" if other else m.group()), m.start(), m.end()


def lexify(text: str) -> str:
    return " ".join(token for token, _start, _end in _tokens(_normalized(text)))


def fts_phrase(term: str) -> str:
    """The FTS5 MATCH expression that finds `term`. It is quoted, so the text can never be
    read as FTS5 query syntax."""
    return f'"{lexify(term)}"'


Span = tuple[int, int]


class Findable:
    """A text normalized for searching, that knows where each place stands in the original."""

    def __init__(self, text: str) -> None:
        pieces: list[str] = []
        origin: list[Span] = []  # for each normalized character, its place in `text`
        for m in _CLUSTER.finditer(text):
            piece = _normalized(m.group())
            pieces.append(piece)
            origin += [m.span()] * len(piece)
        self._text = "".join(pieces)
        self._origin = origin
        self._tokens: list[tuple[str, int, int]] | None = None

    def _span(self, start: int, end: int) -> Span:
        return self._origin[start][0], self._origin[end - 1][1]

    def term(self, term: str) -> list[Span]:
        """Where a term stands, found the way the index finds it."""
        if self._tokens is None:
            self._tokens = list(_tokens(self._text))
        tokens, wanted = self._tokens, lexify(term).split()
        n = len(wanted)
        return [self._span(tokens[i][1], tokens[i + n - 1][2])
                for i in range(len(tokens) - n + 1)
                if n and tokens[i][0] == wanted[0]
                and [token for token, _start, _end in tokens[i:i + n]] == wanted]

    def piece(self, piece: str) -> list[Span]:
        """Where a normalized piece of text stands, inside words too."""
        found: list[Span] = []
        at = self._text.find(piece)
        while at != -1:
            found.append(self._span(at, at + len(piece)))
            at = self._text.find(piece, at + 1)
        return found


def pieces_of(text: str) -> list[str]:
    """What a text that is only a meaning may share with a passage: its Latin words and
    numbers, and the two-character pieces of its Japanese that are not hiragana alone, which
    are mostly particles and endings."""
    normalized = _normalized(text)
    pieces = [m.group() for m in re.finditer(f"[^\\W_{_CJK}]{{2,}}", normalized)]
    for run in re.findall(f"[{_CJK}]{{2,}}", normalized):
        pieces += [run[i:i + 2] for i in range(len(run) - 1)
                   if not re.fullmatch("[ぁ-ゟー]+", run[i:i + 2])]
    return list(dict.fromkeys(pieces))
