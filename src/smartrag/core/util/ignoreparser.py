"""Patterns written as in a `.gitignore` file: parsing them and matching paths.

    rules = IgnoreRules(["*.pdf", "!final.pdf", "drafts/"])
    rules.decide("x/a.pdf")                # True: the last pattern that matches takes it
    rules.decide("x/final.pdf")            # False: the last one that matches is a `!` one
    rules.decide("x/a.txt")                # None: no pattern matches it
    rules.covers("drafts/a.txt")           # True: a folder above it is matched

Paths are relative to one root, with `/` as separator and none at either end. The rules are
those of https://git-scm.com/docs/gitignore, with two differences:

* A list of patterns is given, not the lines of a file, so an empty pattern and a comment
  are errors.
* A pattern that can match nothing (`a[`, `[z-a]`, `a//b`) is an error; Git skips it in
  silence. The classes of `[[:alpha:]]` are an error too.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass


class PatternError(ValueError):
    """A pattern that cannot be used."""

    def __init__(self, pattern: str, problem: str) -> None:
        super().__init__(f"invalid pattern {pattern!r}: {problem}")
        self.pattern = pattern
        self.problem = problem


_SPECIAL = re.compile(r"([\\*?\[\]!#])")


def escape(text: str) -> str:
    """The pattern text that matches `text` itself, whatever characters it holds."""
    escaped = _SPECIAL.sub(r"\\\1", text)
    return escaped[:-1] + "\\ " if escaped.endswith(" ") else escaped


@dataclass(frozen=True)
class IgnorePattern:
    """One pattern. `parse` reads it."""

    text: str
    negated: bool
    """It starts with `!`: it takes back a match of an earlier pattern."""
    folders_only: bool
    """It ends with `/`."""
    anchored: bool
    """It has a `/` at the start or inside: it is matched against the whole path, not
    against the last name in it."""
    regex: re.Pattern[str]

    @classmethod
    def parse(cls, text: str, *, ignore_case: bool = False) -> IgnorePattern:
        if text.startswith("#"):
            raise PatternError(text, "write a leading '#' as '\\#'")
        body = _without_trailing_spaces(text.lower() if ignore_case else text)
        if not body.strip():
            raise PatternError(text, "a pattern is not empty")
        negated = body.startswith("!")
        body = body[1:] if negated else body
        folders_only = body.endswith("/")
        body = body[:-1] if folders_only else body
        anchored = "/" in body
        body = body.removeprefix("/")
        if not body:
            raise PatternError(text, "it names no file or folder")
        if body.startswith("/") or body.endswith("/") or "//" in body:
            raise PatternError(text, "two '/' with no name between them")
        try:
            regex = re.compile(_translate(body, anchored), re.DOTALL)
        except _Unusable as exc:
            raise PatternError(text, str(exc)) from None
        return cls(text, negated, folders_only, anchored, regex)

    def matches(self, path: str, *, folder: bool = False) -> bool:
        """Whether it matches the object itself. What is under a matched folder is
        `IgnoreRules.covers`'s question."""
        if self.folders_only and not folder:
            return False
        subject = path if self.anchored else path.rpartition("/")[2]
        return self.regex.fullmatch(subject) is not None


class IgnoreRules:
    """A list of patterns, where a later one wins over an earlier one."""

    def __init__(self, patterns: Iterable[str], *, ignore_case: bool = False) -> None:
        self._ignore_case = ignore_case
        self._last_first = [IgnorePattern.parse(pattern, ignore_case=ignore_case)
                            for pattern in patterns][::-1]

    def decide(self, path: str, *, folder: bool = False) -> bool | None:
        """What the patterns say of the object itself: matched, taken back by a `!`
        pattern, or None when none of them matches it."""
        return self._last([(path, folder)])

    def covers(self, path: str, *, folder: bool = False) -> bool:
        """Whether the object is matched, itself or by a folder above it. A pattern that
        matches the object itself counts before those that match a folder above it."""
        own = self.decide(path, folder=folder)
        if own is not None:
            return own
        parts = path.split("/")
        above = [("/".join(parts[:depth]), True) for depth in range(1, len(parts))]
        return self._last(above) is True

    def _last(self, objects: list[tuple[str, bool]]) -> bool | None:
        if self._ignore_case:
            objects = [(path.lower(), folder) for path, folder in objects]
        for pattern in self._last_first:
            if any(pattern.matches(path, folder=folder) for path, folder in objects):
                return not pattern.negated
        return None


class _Unusable(Exception):
    pass


def _without_trailing_spaces(text: str) -> str:
    """Spaces at the end do not count, unless a backslash is before them."""
    kept = i = 0
    while i < len(text):
        step = 2 if text[i] == "\\" else 1
        if text[i] != " ":
            kept = i + step
        i += step
    return text[:kept]


def _translate(body: str, anchored: bool) -> str:
    """The regular expression for a pattern without its `!` and its outer `/`."""
    out: list[str] = []
    i, end = 0, len(body)
    while i < end:
        char = body[i]
        if char == "*":
            start = i
            while i < end and body[i] == "*":
                i += 1
            whole_name = ((start == 0 or body[start - 1] == "/")
                          and (i == end or body[i] == "/"))
            if not (anchored and whole_name and i - start > 1):
                out.append("[^/]*")
            elif i == end:
                out.append(".+")  # `a/**`: everything inside
            else:
                out.append("(?:[^/]+/)*")  # `**/`: any number of folders, or none
                i += 1
        elif char == "?":
            out.append("[^/]")
            i += 1
        elif char == "[":
            text, i = _one_of(body, i + 1)
            out.append(text)
        else:
            char, i = _character(body, i)
            out.append(re.escape(char))
    return "".join(out)


def _character(body: str, i: int) -> tuple[str, int]:
    """The character at `i`, the one after it when it is a backslash, and what follows."""
    if body[i] != "\\":
        return body[i], i + 1
    if i + 1 == len(body):
        raise _Unusable("a '\\' at the end has no character to escape")
    return body[i + 1], i + 2


def _one_of(body: str, i: int) -> tuple[str, int]:
    """`[abc]`, `[a-z]` or `[!abc]`, from after its `[`. It never matches a `/`."""
    negated = body.startswith(("!", "^"), i)
    first = i = i + negated
    members: list[str] = []
    while i < len(body):
        if body[i] == "]" and i > first:
            return f"(?!/)[{'^' if negated else ''}{''.join(members)}]", i + 1
        if body.startswith("[:", i):
            raise _Unusable("classes such as '[:alpha:]' are not supported")
        low, i = _character(body, i)
        if body[i:i + 1] == "-" and body[i + 1:i + 2] not in ("", "]"):
            high, i = _character(body, i + 1)
            if high < low:
                raise _Unusable(f"the range '{low}-{high}' is empty")
            members.append(f"{re.escape(low)}-{re.escape(high)}")
        else:
            members.append(re.escape(low))
    raise _Unusable("a '[' has no ']'; write a literal one as '\\['")
