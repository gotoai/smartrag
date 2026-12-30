"""The query language: `"…"` is an exact term, everything else a meaning.

    ("松尾芭蕉" OR "与謝蕪村") AND "季語" 俳句という呼び名が広まった経緯

Quoted terms make a condition a passage must meet. `AND`, `OR` and parentheses combine
them, and a space means AND. The condition becomes an AND of OR groups (conjunctive normal
form). The unquoted text is one meaning; it ranks passages and is never a condition, since
every passage is close to a meaning to some degree. A query that could be read in two ways,
or whose operators would be ignored, is refused with what to write instead.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from smartrag.core.errors import InvalidRequest
from smartrag.core.util.indexdb import lexify

MAX_TERMS = 20
MAX_GROUPS = 50

_FULL_WIDTH = str.maketrans({"“": '"', "”": '"', "„": '"', "＂": '"'})
_OPERATORS = {"AND", "OR", "NOT"}

Group = tuple[str, ...]
Item = tuple[str, str]
"""A kind (`term`, `text`, `(`, `)`, `AND` or `OR`) and, for the first two, its text."""


@dataclass(frozen=True)
class ParsedQuery:
    groups: tuple[Group, ...]
    """The condition: at least one term of every group."""
    meaning: str

    @property
    def terms(self) -> list[str]:
        """The distinct terms, in the order of the condition. Two that the index cannot
        tell apart, such as `AI` and `ＡＩ`, are one."""
        distinct: dict[str, str] = {}
        for group in self.groups:
            for term in group:
                distinct.setdefault(lexify(term), term)
        return list(distinct.values())

    @property
    def condition(self) -> str | None:
        """The condition as it was read, in the query language."""
        if not self.groups:
            return None
        parts = [" OR ".join(f'"{term}"' for term in group) for group in self.groups]
        if len(parts) == 1:
            return parts[0]
        return " AND ".join(f"({part})" if len(group) > 1 else part
                            for part, group in zip(parts, self.groups, strict=True))


def parse_query(query: str) -> ParsedQuery:
    items = _items(query)
    texts = [text for kind, text in items if kind == "text"]
    if not any(kind == "term" for kind, _text in items):
        if any(kind in _OPERATORS for kind, _text in items):
            raise InvalidRequest(
                "AND and OR combine terms in double quotes, as in \"A\" AND \"B\". Quote the "
                "terms, or describe the meaning without operators")
        return ParsedQuery((), query.strip())
    return ParsedQuery(tuple(_Parser(_without_text(items)).parse()), " ".join(texts))


def _items(query: str) -> list[Item]:
    pieces = query.translate(_FULL_WIDTH).split('"')
    if len(pieces) % 2 == 0:
        raise InvalidRequest("a double quote is not closed; put double quotes on both sides of "
                             "each exact term")
    items: list[Item] = []
    for i, piece in enumerate(pieces):
        if i % 2:
            term = " ".join(piece.split())
            if not lexify(term):
                raise InvalidRequest("a pair of double quotes holds no text")
            items.append(("term", term))
        else:
            items += _between(piece, after_term=i > 0, before_term=i < len(pieces) - 1)
    return items if len(pieces) > 1 else [
        item for item in items if item[0] not in ("(", ")")]


def _between(piece: str, *, after_term: bool, before_term: bool) -> list[Item]:
    """The operators and the text outside quotes. A parenthesis is an operator when it
    touches a quoted term or stands alone: the ones in 俳句(ハイク) are text."""
    closing = opening = ""
    if after_term:
        rest = piece.lstrip(")）")
        closing, piece = piece[:len(piece) - len(rest)], rest
    if before_term:
        rest = piece.rstrip("(（")
        opening, piece = piece[len(rest):], rest
        if re.search(r"(?:^|\s)[-－−]$", piece):
            raise _no_not()
    items: list[Item] = [(")", "")] * len(closing)
    for word in piece.split():
        plain = unicodedata.normalize("NFKC", word)
        if plain == "NOT":
            raise _no_not()
        if plain in _OPERATORS:
            items.append((plain, ""))
        elif not plain.strip("()"):
            items += [(mark, "") for mark in plain]
        elif any(ch.isalnum() for ch in plain):
            if items and items[-1][0] == "text":
                items[-1] = ("text", f"{items[-1][1]} {word}")
            else:
                items.append(("text", word))
    return items + [("(", "")] * len(opening)


def _no_not() -> InvalidRequest:
    return InvalidRequest("NOT and - are not supported: a query says what a passage contains, "
                          "not what it lacks. To search for the word itself, put it in double "
                          "quotes or write it in lower case")


def _without_text(items: list[Item]) -> list[Item]:
    """The items of the condition alone. Text may stand before, between or after its parts."""
    kept: list[Item] = []
    depth = 0
    pending = False  # text was just left out
    for i, item in enumerate(items):
        kind = item[0]
        if kind == "text":
            around = {items[i - 1][0] if i else "",
                      items[i + 1][0] if i + 1 < len(items) else ""}
            if "OR" in around:
                raise InvalidRequest(
                    f"OR combines terms in double quotes only, and {_short(item[1])} is not "
                    "quoted. Every passage is close to a meaning to some degree, so the OR "
                    "would exclude nothing. Quote it, or leave out the OR")
            if depth:
                raise InvalidRequest(
                    f"{_short(item[1])} is inside parentheses but not in double quotes. Quote "
                    "it, or move it outside of the parentheses")
            if kept and kept[-1][0] == "AND":
                kept.pop()
            pending = True
            continue
        if kind == "AND" and pending:
            pending = False
            continue
        pending = False
        depth += {"(": 1, ")": -1}.get(kind, 0)
        kept.append(item)
    return kept


def _short(text: str) -> str:
    return f"'{text[:30]}…'" if len(text) > 30 else f"'{text}'"


class _Parser:
    def __init__(self, items: list[Item]) -> None:
        self.items = items
        self.at = 0

    def parse(self) -> list[Group]:
        groups = self._expression()
        if self.at < len(self.items):
            raise _unbalanced()
        terms = {lexify(term) for group in groups for term in group}
        if len(terms) > MAX_TERMS:
            raise InvalidRequest(f"the query has {len(terms)} different quoted terms; the limit "
                                 f"is {MAX_TERMS}")
        return groups

    def _next(self) -> str:
        return self.items[self.at][0] if self.at < len(self.items) else ""

    def _expression(self) -> list[Group]:
        operands = [self._operand()]
        operators: set[str] = set()
        while (kind := self._next()) not in ("", ")"):
            if kind in ("AND", "OR"):
                self.at += 1
            operators.add("OR" if kind == "OR" else "AND")
            operands.append(self._operand())
        if len(operators) > 1:
            raise InvalidRequest(
                "AND (or a space) and OR are mixed, which can be read in two ways. Add "
                "parentheses: (\"A\" OR \"B\") AND \"C\", or \"A\" OR (\"B\" AND \"C\")")
        return _any_of(operands) if operators == {"OR"} else _all_of(operands)

    def _operand(self) -> list[Group]:
        kind = self._next()
        if kind == "term":
            term = self.items[self.at][1]
            self.at += 1
            return [(term,)]
        if kind == "(":
            self.at += 1
            if self._next() == ")":
                raise InvalidRequest("a pair of parentheses holds no quoted term")
            groups = self._expression()
            if self._next() != ")":
                raise _unbalanced()
            self.at += 1
            return groups
        if kind == ")":
            raise _unbalanced()
        raise InvalidRequest("AND and OR need a term in double quotes, or a group in "
                             "parentheses, on both sides")


def _unbalanced() -> InvalidRequest:
    return InvalidRequest("the parentheses are not balanced")


def _all_of(operands: list[list[Group]]) -> list[Group]:
    return _reduced([group for groups in operands for group in groups])


def _any_of(operands: list[list[Group]]) -> list[Group]:
    """`(a AND b) OR c` as `(a OR c) AND (b OR c)`."""
    groups = operands[0]
    for more in operands[1:]:
        groups = _reduced([left + right for left in groups for right in more])
    return groups


def _reduced(groups: list[Group]) -> list[Group]:
    """Without repeated terms, and without the groups another one already implies."""
    distinct: dict[frozenset[str], Group] = {}
    for group in groups:
        terms = {lexify(term): term for term in reversed(group)}
        distinct.setdefault(frozenset(terms), tuple(reversed(terms.values())))
    kept = [group for keys, group in distinct.items()
            if not any(other < keys for other in distinct)]
    if len(kept) > MAX_GROUPS:
        raise InvalidRequest(f"the condition has more than {MAX_GROUPS} groups once it is "
                             "written as an AND of OR groups; simplify it, or search in parts")
    return kept
