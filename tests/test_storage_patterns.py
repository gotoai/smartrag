"""The include and exclude patterns: the `.gitignore` idioms, and how the two lists differ."""

from __future__ import annotations

import pytest

from smartrag.core.util.storage import Matcher, PatternError, check_patterns


def excluded(patterns, path, *, folder=False):
    return Matcher(exclude=patterns).excludes_path(path, folder=folder)


@pytest.mark.parametrize(("pattern", "path", "folder", "matches"), [
    # No "/": a file or folder of that name at any depth.
    ("*.pdf", "a.pdf", False, True),
    ("*.pdf", "x/y/a.pdf", False, True),
    ("*.pdf", "a.pdf.txt", False, False),
    ("tmp*", "tmp1", False, True),
    ("tmp*", "x/tmp-old", True, True),
    ("tmp*", "x/tmp-old/kept.txt", False, True),
    (".git", ".git", True, True),
    (".git", "x/.git/config", False, True),
    (".git", "x/.gitignore", False, False),
    # A "/" inside or at the start: relative to the root only.
    ("drafts/old", "drafts/old", False, True),
    ("drafts/old", "x/drafts/old", False, False),
    ("/build", "build", True, True),
    ("/build", "build/out.txt", False, True),
    ("/build", "x/build", True, False),
    # A "/" at the end: folders only.
    ("drafts/", "drafts", True, True),
    ("drafts/", "x/drafts", True, True),
    ("drafts/", "drafts", False, False),
    ("drafts/", "drafts/a.txt", False, True),
    # "*" and "?" stay within one name.
    ("sub/*", "sub/a.txt", False, True),
    ("sub/*.txt", "sub/deeper/a.txt", False, False),
    ("report-?.txt", "report-1.txt", False, True),
    ("report-?.txt", "report-10.txt", False, False),
    # One of these characters, or none of them.
    ("[abc].txt", "a.txt", False, True),
    ("[abc].txt", "d.txt", False, False),
    ("[!abc].txt", "d.txt", False, True),
    ("[!abc].txt", "a.txt", False, False),
    # Any number of folders.
    ("docs/**/*.pdf", "docs/a.pdf", False, True),
    ("docs/**/*.pdf", "docs/x/y/a.pdf", False, True),
    ("docs/**/*.pdf", "x/docs/a.pdf", False, False),
    ("**/*.pdf", "x/y/a.pdf", False, True),
    ("drafts/**", "drafts/x/y.txt", False, True),
    ("drafts/**", "x/drafts/y.txt", False, False),
    ("**/.git/**", "a/.git/objects/o", False, True),
])
def test_one_pattern(pattern, path, folder, matches):
    assert excluded([pattern], path, folder=folder) is matches


def test_a_later_pattern_takes_back_an_earlier_match():
    patterns = ["*.pdf", "!final.pdf"]
    assert excluded(patterns, "x/draft.pdf")
    assert not excluded(patterns, "x/final.pdf")
    assert excluded([*patterns, "final.pdf"], "x/final.pdf")


def test_a_literal_exclamation_mark_is_escaped():
    assert excluded(["\\!keep.txt"], "!keep.txt")
    assert not excluded(["\\!keep.txt"], "keep.txt")


def test_nothing_comes_back_from_under_an_excluded_folder():
    whole_folder = ["drafts/", "!drafts/final.pdf"]
    assert excluded(whole_folder, "drafts", folder=True)
    assert excluded(whole_folder, "drafts/final.pdf")
    its_contents = ["drafts/*", "!drafts/final.pdf"]
    assert not excluded(its_contents, "drafts", folder=True)
    assert not excluded(its_contents, "drafts/final.pdf")
    assert excluded(its_contents, "drafts/other.pdf")
    assert excluded(its_contents, "drafts/sub/final.pdf")


def test_a_walk_asks_about_the_object_alone():
    matcher = Matcher(exclude=["drafts/", "!drafts/final.pdf"])
    assert matcher.excludes("drafts", folder=True)
    assert not matcher.excludes("drafts/final.pdf")
    assert matcher.excludes_path("drafts/final.pdf")


def test_case_is_not_told_apart():
    assert excluded(["*.pdf"], "x/REPORT.PDF")
    assert excluded(["Drafts/"], "drafts", folder=True)
    assert Matcher(include=["*.PDF"]).includes("a.pdf")


def test_patterns_listed_last_win_over_a_take_back():
    """What the caller appends after a source's own patterns cannot be taken back by them."""
    patterns = ["!.env", "!.git/", ".env", ".git/"]
    assert excluded(patterns, ".env")
    assert excluded(patterns, "x/.git/config")


@pytest.mark.parametrize(("include", "path", "taken"), [
    ([], "any/file.bin", True),
    (["*.pdf", "*.docx"], "x/y/a.pdf", True),
    (["*.pdf", "*.docx"], "x/y/a.DOCX", True),
    (["*.pdf", "*.docx"], "x/y/a.txt", False),
    (["/2026/"], "2026/q3/report.pdf", True),
    (["/2026/"], "2025/report.pdf", False),
    (["/2026/"], "archive/2026/report.pdf", False),
    (["*.pdf", "!draft-*.pdf"], "x/draft-1.pdf", False),
    (["*.pdf", "!draft-*.pdf"], "x/final.pdf", True),
    (["/2026/", "!/2026/notes.txt"], "2026/notes.txt", False),
])
def test_include(include, path, taken):
    assert Matcher(include=include).includes(path) is taken


def test_without_patterns_nothing_is_left_out():
    matcher = Matcher()
    assert matcher.includes("a.txt")
    assert not matcher.excludes("a.txt")
    assert not matcher.excludes_path("x/y/a.txt")


@pytest.mark.parametrize("pattern", ["", "   ", "#comment", "a\\"])
def test_a_pattern_that_cannot_be_used(pattern):
    with pytest.raises(PatternError) as caught:
        check_patterns(["*.pdf", pattern])
    assert caught.value.pattern == pattern
    with pytest.raises(PatternError):
        Matcher(exclude=[pattern])
    with pytest.raises(PatternError):
        Matcher(include=[pattern])


def test_a_leading_hash_is_escaped():
    assert excluded(["\\#notes#"], "x/#notes#")


def test_patterns_are_a_list():
    with pytest.raises(TypeError):
        Matcher(exclude="*.pdf")


@pytest.mark.parametrize("name", ["plain", "a*b", "what?", "[x]", "a]b", "back\\slash",
                                  "!bang", "#hash", "tail ", " lead", "x!y#z", "規程 2026"])
def test_escape_gives_a_pattern_for_the_text_itself(name):
    from smartrag.core.util.storage.patterns import escape

    matcher = Matcher(exclude=[f"/top/{escape(name)}/"])
    assert matcher.excludes(f"top/{name}", folder=True)
    assert not matcher.excludes("top/other", folder=True)
    assert not matcher.excludes(f"x/top/{name}", folder=True)
    assert Matcher(exclude=[escape(name)]).excludes(f"x/{name}")
