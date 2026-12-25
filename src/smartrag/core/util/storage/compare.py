"""The delta of a storage that keeps no change log, computed from a full listing.

The stored keys and content tags are the snapshot of the last call:

| Listing | Stored            | Entry      |
|---------|-------------------|------------|
| present | none              | `new`      |
| present | the same tag      | none       |
| present | another tag       | `modified` |
| absent  | present           | `deleted`  |

`deleted` means "stored but not listed", so such entries are produced only when the
listing was complete, and they come last. After an incomplete listing the outcome says
how many stored objects were not seen.

Only files are compared. The stored keys and tags of the source are held in memory.

A storage with a change log of its own needs a full listing too: for the token `0`, and
for a token older than its log. It calls `compare` with `every=True`, which gives every
listed object, folders included, whether it changed or not. A rename keeps the content
tag, so only this form shows one. The dialect puts its own token into the outcome.
"""

from __future__ import annotations

from collections.abc import Generator

from smartrag.core.util.storage.api import (
    DEFAULT_PAGE_SIZE,
    START_TOKEN,
    DeltaEntry,
    DeltaOutcome,
    Listing,
    StoredRecords,
)

_SEEN = object()
_ABSENT = object()


def compare(listing: Listing, stored: StoredRecords, *, page_size: int = DEFAULT_PAGE_SIZE,
            every: bool = False) -> Generator[list[DeltaEntry], None, DeltaOutcome]:
    """Pages of delta entries for `Delta`. The returned token is `START_TOKEN`: the
    comparison needs none. `every` also gives the folders and the objects whose tag is
    the stored one, both as `unknown`."""
    if page_size < 1:
        raise ValueError("page_size is at least 1")
    tags: dict[str, object] = dict(stored.tags())
    page: list[DeltaEntry] = []
    for entry in listing.entries():
        if entry.kind != "file":
            if every:
                page.append(DeltaEntry("unknown", entry.key, entry))
                if len(page) >= page_size:
                    yield page
                    page = []
            continue
        before = tags.get(entry.key, _ABSENT)
        if before is _SEEN:
            continue
        tags[entry.key] = _SEEN
        if before is _ABSENT:
            page.append(DeltaEntry("new", entry.key, entry))
        elif before != entry.content_tag:
            page.append(DeltaEntry("modified", entry.key, entry))
        elif every:
            page.append(DeltaEntry("unknown", entry.key, entry))
        if len(page) >= page_size:
            yield page
            page = []

    outcome = listing.outcome
    missing = sorted(key for key, value in tags.items() if value is not _SEEN)
    if outcome.complete:
        for key in missing:
            page.append(DeltaEntry("deleted", key))
            if len(page) >= page_size:
                yield page
                page = []
    if page:
        yield page
    return DeltaOutcome(token=START_TOKEN, complete=outcome.complete,
                        unseen=0 if outcome.complete else len(missing), listing=outcome)
