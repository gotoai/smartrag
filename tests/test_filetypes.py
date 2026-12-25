from __future__ import annotations

import itertools

import pytest

from smartrag.core.errors import InvalidRequest
from smartrag.core.kb.filetypes import ALL_TYPES, FILE_TYPES, OTHER_TEXT, type_patterns, types_of
from smartrag.core.util.extract.units import EXTRACTOR_EXTENSIONS
from smartrag.core.util.storage import Matcher


def test_the_groups_cover_every_extractor():
    grouped = {ext for extensions in FILE_TYPES.values() for ext in extensions}
    assert EXTRACTOR_EXTENSIONS <= grouped


def test_every_type_means_no_patterns():
    assert type_patterns(ALL_TYPES) == ([], [])


def test_with_the_other_text_files_the_rest_is_excluded():
    include, exclude = type_patterns([t for t in ALL_TYPES if t not in ("pdf", "excel")])
    assert include == []
    assert exclude == ["**/*.xlsx", "**/*.xlsm", "**/*.xls", "**/*.xlsb", "**/*.pdf"]


def test_without_the_other_text_files_only_the_chosen_are_included():
    include, exclude = type_patterns(["pdf", "word"])
    assert include == ["**/*.pdf", "**/*.docx", "**/*.docm"] and exclude == []
    matcher = Matcher(include=include)
    assert matcher.includes("報告/2024/REPORT.PDF")
    assert matcher.includes("top.pdf")
    assert not matcher.includes("top.pdf.txt")


@pytest.mark.parametrize(("types", "message"), [([], "at least one"), (["pdf", "gif"], "gif")])
def test_bad_choices(types, message):
    with pytest.raises(InvalidRequest, match=message):
        type_patterns(types)


def test_the_patterns_lead_back_to_the_types():
    keys = list(ALL_TYPES)
    for size in (1, 2, len(keys) - 1, len(keys)):
        for chosen in itertools.islice(itertools.combinations(keys, size), 40):
            include, exclude = type_patterns(chosen)
            assert set(types_of(include, exclude)) == set(chosen)


def test_patterns_written_by_hand_are_not_types():
    assert types_of([], ["**/tmp/**"]) is None
    assert types_of(["**/*.pdf", "**/*.docx"], []) is None
    assert types_of(["**/*.pdf"], []) == ["pdf"]
    assert OTHER_TEXT in types_of([], [])
