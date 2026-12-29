"""The `include` and `exclude` patterns of a source, written as in a `.gitignore` file.

A pattern is matched against an object's path relative to the source's root, with `/`
as separator:

* no `/` in it (`*.pdf`, `tmp*`, `.git`): a file or folder of that name at any depth;
* a `/` inside or at the start (`drafts/old`, `/build`): relative to the root only;
* a `/` at the end (`drafts/`): folders only;
* `*` and `?` stay within one name, `[abc]` and `[!abc]` are one character;
* `**/` and `/**` span any number of folders;
* `!` at the start takes back a match of an earlier pattern in the same list.

A later pattern wins over an earlier one. A pattern that matches a folder covers
everything in it. Upper and lower case are not told apart.

The two lists are used differently. An excluded folder is not entered, so nothing under
it is listed, and no `!` pattern brings such an object back. `include` decides on files
only and never stops a folder from being entered.

Every dialect matches with this one module, so a pattern means the same in every kind of
storage.
"""

from __future__ import annotations

from collections.abc import Sequence

from smartrag.core.util.ignoreparser import IgnoreRules, PatternError

__all__ = ["Matcher", "PatternError", "check_patterns"]


def _compile(patterns: Sequence[str]) -> IgnoreRules | None:
    if isinstance(patterns, str):
        raise TypeError("patterns are a list of text, not one text")
    return IgnoreRules(patterns, ignore_case=True) if patterns else None


def check_patterns(patterns: Sequence[str]) -> None:
    """Raise `PatternError` for the first pattern that cannot be used."""
    _compile(patterns)


class Matcher:
    """Decides which objects a listing leaves out."""

    def __init__(self, include: Sequence[str] = (), exclude: Sequence[str] = ()) -> None:
        self._include = _compile(include)
        self._exclude = _compile(exclude)

    def excludes(self, path: str, *, folder: bool = False) -> bool:
        """Whether `exclude` matches the object itself. For a walk from the root down,
        which has already asked about every folder above."""
        if self._exclude is None:
            return False
        return self._exclude.decide(path, folder=folder) is True

    def excludes_path(self, path: str, *, folder: bool = False) -> bool:
        """Whether `exclude` matches the object or a folder above it: the answer a walk
        would reach. For a caller that has the path alone."""
        if self._exclude is None:
            return False
        parts = path.split("/")
        for depth in range(1, len(parts)):
            if self.excludes("/".join(parts[:depth]), folder=True):
                return True
        return self.excludes(path, folder=folder)

    def includes(self, path: str) -> bool:
        """Whether `include` takes the file: the list is empty, or it matches."""
        if self._include is None:
            return True
        return self._include.covers(path)
