"""The parser of `.gitignore` patterns. How a source uses them: test_storage_patterns.py."""

from __future__ import annotations

import pytest

from smartrag.core.util.ignoreparser import IgnorePattern, IgnoreRules, PatternError, escape


def matches(pattern, path, *, folder=False):
    return IgnorePattern.parse(pattern).matches(path, folder=folder)


@pytest.mark.parametrize(("pattern", "yes", "no"), [
    ("a", ["a", "x/a"], ["ab", "a/x", "A"]),
    ("a b", ["a b"], ["a", "b"]),
    ("規程?.md", ["規程1.md", "規程集.md"], ["規程.md", "規程10.md"]),
    ("a.b", ["a.b"], ["axb"]),
    ("*", ["a", "x/y", ".hidden", "a\nb"], []),
    ("a**b", ["ab", "a--b"], ["a/b"]),
    ("**", ["a", "x/y"], []),
    ("x/a**", ["x/a", "x/abc"], ["x/a/b"]),
    ("/a", ["a"], ["x/a"]),
    ("x/a", ["x/a"], ["y/x/a", "a"]),
    ("**/a", ["a", "x/a", "x/y/a"], ["xa", "x/ba"]),
    ("**/x/a", ["x/a", "y/x/a"], ["yx/a"]),
    ("a/**", ["a/b", "a/b/c"], ["a", "x/a/b"]),
    ("a/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["ab", "a/xb", "a/x/b/c"]),
    ("a/**/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["a/xb"]),
    ("/**/a*/**", ["a/x", "x/ab/y/z"], ["a", "x/ab"]),
    ("a/***/b", ["a/b", "a/x/y/b"], ["ab"]),
    ("a/*/b", ["a/x/b"], ["a/b", "a/x/y/b"]),
])
def test_names_stars_and_folders(pattern, yes, no):
    assert [path for path in yes if not matches(pattern, path)] == []
    assert [path for path in no if matches(pattern, path)] == []


@pytest.mark.parametrize(("pattern", "yes", "no"), [
    ("[ab]", "ab", "c]["),
    ("[!ab]", "c!^", "ab"),
    ("[^ab]", "c!^", "ab"),
    ("[a-c]", "abc", "d-"),
    ("[a-c-]", "abc-", "d"),
    ("[-a]", "-a", "b"),
    ("[]a]", "]a", "b["),
    ("[!]a]", "b[", "]a"),
    ("[]-a]", "]^_`a", "b-"),
    ("[\\]a]", "]a", "\\"),
    ("[a\\-c]", "a-c", "b\\"),
    ("[\\\\]", "\\", "a"),
    ("[a!^&~|[]", "a!^&~|[", "b"),
    ("[ぁ-ん]", "あん", "ア"),
])
def test_one_of_some_characters(pattern, yes, no):
    assert [char for char in yes if not matches(pattern, char)] == []
    assert [char for char in no if matches(pattern, char)] == []


@pytest.mark.parametrize("pattern", ["x[!a]y", "x[+-0]y", "x[/a]y", "x?y", "x*y"])
def test_a_slash_is_matched_by_a_slash_only(pattern):
    assert not matches(f"/{pattern}", "x/y")


def test_a_slash_at_the_end_means_folders_only():
    for pattern in ("a/", "/a/", "**/a/"):
        assert matches(pattern, "a", folder=True) and not matches(pattern, "a")
    assert matches("a/**/", "a/x/y", folder=True) and not matches("a/**/", "a/x/y")
    assert not matches("a/", "x/a/b", folder=True)


@pytest.mark.parametrize(("pattern", "name"), [
    ("\\#a", "#a"), ("\\!a", "!a"), ("a\\*", "a*"), ("\\[a]", "[a]"), ("\\a", "a"),
    ("a\\\\", "a\\"), ("a]", "a]"), ("a#", "a#"), ("a!", "a!"),
    ("a   ", "a"), ("a\\ ", "a "), ("a\\   ", "a "), ("a\\\\ ", "a\\"), (" a", " a"),
    ("{a,b}", "{a,b}"), ("a+", "a+"), ("$a^", "$a^"),
])
def test_escapes_spaces_and_plain_characters(pattern, name):
    assert matches(pattern, name)
    assert not matches(pattern, name + "x") and not matches(pattern, "x" + name)


@pytest.mark.parametrize("pattern", [
    "", " ", "!", "! ", "/", "!/", "//", "a//b", "//a", "a//", "#a", "a\\", "a\\/", "a[", "[]",
    "[!]", "[a", "a[b\\", "[z-a]", "[a-\\", "[[:alpha:]]", "x/[ab"])
def test_a_pattern_that_can_match_nothing_is_refused(pattern):
    with pytest.raises(PatternError) as caught:
        IgnoreRules(["ok", pattern])
    assert caught.value.pattern == pattern and caught.value.problem in str(caught.value)


def test_the_last_match_decides():
    rules = IgnoreRules(["*.pdf", "!final.pdf", "x/final.pdf"])
    assert rules.decide("a.pdf") is True
    assert rules.decide("final.pdf") is False
    assert rules.decide("x/final.pdf") is True
    assert rules.decide("a.txt") is None
    assert IgnoreRules(["!!a"]).decide("!a") is False
    assert IgnoreRules([]).decide("a") is None


@pytest.mark.parametrize(("patterns", "path", "covered"), [
    (["docs/"], "docs/x/a", True),
    (["docs/"], "docs", False),
    (["docs/x"], "docs/x/y/a", True),
    # The object's own match counts before a folder's, wherever it is in the list.
    (["docs/", "!*.txt"], "docs/a.txt", False),
    (["!*.txt", "docs/"], "docs/a.txt", False),
    (["*.pdf", "!draft/"], "draft/a.pdf", True),
    # Among the folders above, the last pattern counts, not the nearest folder.
    (["docs/", "!/archive/"], "archive/docs/a", False),
    (["!/archive/", "docs/"], "archive/docs/a", True),
    (["!/a/old/", "/a/"], "a/old/x", True),
])
def test_what_is_under_a_folder(patterns, path, covered):
    assert IgnoreRules(patterns).covers(path) is covered


def test_ignoring_case():
    rules = IgnoreRules(["*.PDF", "[A-C]x"], ignore_case=True)
    assert rules.decide("Report.pdf") and rules.decide("BX") and rules.covers("bX/y")
    assert IgnoreRules(["*.PDF"]).decide("a.pdf") is None


@pytest.mark.parametrize("name", ["a*b", "what?", "[x]", "back\\slash", "!bang", "#hash",
                                  "tail ", "two  ", " lead", "\\", "規程 2026"])
def test_escape(name):
    rules = IgnoreRules([escape(name)])
    assert rules.decide(name) is True and rules.decide(f"{name}x") is None
