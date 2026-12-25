"""The shared comparison: a full listing against the stored keys and content tags."""

from __future__ import annotations

import pytest

from smartrag.core.util.storage import Delta, Listing, ListOutcome, ObjectEntry, compare


class Stored:
    def __init__(self, tags):
        self._tags = tags

    def tags(self):
        return list(self._tags.items())


def file(key, tag):
    return ObjectEntry(key=key, parent_key=".", name=key, kind="file", path=key,
                       content_tag=tag)


def folder(key):
    return ObjectEntry(key=key, parent_key=".", name=key, kind="folder", path=key)


def listing(*pages, unread=()):
    def produce():
        yield from (list(page) for page in pages)
        outcome = ListOutcome()
        for key in unread:
            outcome.add_error(key, "Permission denied")
        return outcome
    return Listing(produce())


def delta(listed, stored, **options):
    result = Delta(compare(listed, Stored(stored), **options))
    entries = list(result.entries())
    return [(entry.kind, entry.key) for entry in entries], result.outcome


def test_each_kind():
    listed = listing([file("new.txt", "1:1"), file("same.txt", "2:2"), file("edited.txt", "9:9")])
    stored = {"same.txt": "2:2", "edited.txt": "3:3", "gone.txt": "4:4"}
    kinds, outcome = delta(listed, stored)
    assert kinds == [("new", "new.txt"), ("modified", "edited.txt"), ("deleted", "gone.txt")]
    assert outcome.token == "0"
    assert outcome.complete
    assert outcome.unseen == 0


def test_an_entry_carries_the_object_as_it_is_now():
    result = Delta(compare(listing([file("a.txt", "5:5")]), Stored({"gone.txt": "1:1"})))
    new, deleted = result.entries()
    assert new.entry == file("a.txt", "5:5")
    assert deleted.entry is None
    assert result.token == "0"
    assert result.complete


def test_nothing_stored_makes_everything_new():
    kinds, _ = delta(listing([file("a", "1:1")], [file("b", "2:2")]), {})
    assert kinds == [("new", "a"), ("new", "b")]


def test_nothing_changed_gives_no_entry():
    kinds, outcome = delta(listing([file("a", "1:1"), file("b", "2:2")]),
                           {"a": "1:1", "b": "2:2"})
    assert kinds == []
    assert outcome.complete


def test_deleted_entries_come_last_and_in_key_order():
    listed = listing([file("m", "1:1")], [file("z", "1:1")])
    kinds, _ = delta(listed, {"y": "1:1", "b": "1:1"})
    assert kinds == [("new", "m"), ("new", "z"), ("deleted", "b"), ("deleted", "y")]


def test_an_incomplete_listing_deletes_nothing():
    listed = listing([file("a", "1:1"), file("edited", "9:9")], unread=["locked"])
    stored = {"edited": "2:2", "locked/x": "3:3", "locked/y": "4:4"}
    kinds, outcome = delta(listed, stored)
    assert kinds == [("new", "a"), ("modified", "edited")]
    assert not outcome.complete
    assert outcome.unseen == 2
    assert outcome.listing.errors_total == 1


def test_folders_are_not_compared():
    kinds, _ = delta(listing([folder("sub"), file("sub/a", "1:1")]), {})
    assert kinds == [("new", "sub/a")]


def test_an_object_listed_twice_is_reported_once():
    kinds, _ = delta(listing([file("a", "1:1")], [file("a", "1:1")]), {})
    assert kinds == [("new", "a")]


def test_pages():
    listed = listing([file(f"n{i}", "1:1") for i in range(5)])
    result = Delta(compare(listed, Stored({f"d{i}": "1:1" for i in range(4)}), page_size=3))
    pages = list(result)
    assert [len(page) for page in pages] == [3, 3, 3]
    assert [entry.kind for page in pages for entry in page] == ["new"] * 5 + ["deleted"] * 4


def test_the_outcome_is_known_only_after_the_last_page():
    result = Delta(compare(listing([file("a", "1:1")]), Stored({})))
    with pytest.raises(RuntimeError):
        _ = result.outcome
    next(result)
    with pytest.raises(RuntimeError):
        _ = result.token
    assert list(result) == []
    assert result.token == "0"


def test_a_page_holds_at_least_one_entry():
    with pytest.raises(ValueError, match="page_size"):
        list(compare(listing(), Stored({}), page_size=0))


def test_every_gives_folders_and_unchanged_objects_as_unknown():
    listed = listing([folder("sub"), file("same.txt", "2:2")],
                     [file("edited.txt", "9:9"), file("new.txt", "1:1")])
    kinds, outcome = delta(listed, {"same.txt": "2:2", "edited.txt": "3:3", "gone.txt": "4:4"},
                           every=True)
    assert kinds == [("unknown", "sub"), ("unknown", "same.txt"), ("modified", "edited.txt"),
                     ("new", "new.txt"), ("deleted", "gone.txt")]
    assert outcome.listing is not None


def test_every_keeps_to_the_page_size():
    listed = listing([folder("a"), folder("b"), file("c", "1:1")])
    pages = list(Delta(compare(listed, Stored({"c": "1:1"}), page_size=2, every=True)))
    assert [len(page) for page in pages] == [2, 1]
