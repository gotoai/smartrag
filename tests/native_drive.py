"""A storage for the tests that keeps a change log, as a cloud drive does.

* Keys are ids that say nothing about the place; entries carry no path.
* A folder that is renamed, moved or deleted is reported alone, without what is in it.
* The delta says `unknown` or `deleted`, never which kind of change it was.
* The token is a position in the log; one older than `log_start` needs a full listing.
* An object is only bytes: there is no local file.
"""

from __future__ import annotations

import dataclasses
import io
from dataclasses import dataclass, field

from smartrag.core.util.storage import (
    START_TOKEN,
    AccessDenied,
    Delta,
    DeltaEntry,
    DeltaOutcome,
    Dialect,
    Listing,
    ListOutcome,
    ObjectContent,
    ObjectEntry,
    ObjectNotFound,
    Setting,
    SourceUnavailable,
    compare,
)

ROOT = "id-root"


@dataclass
class Node:
    parent: str
    name: str
    data: bytes | None = None
    """None for a folder."""
    version: int = 1
    modified_ns: int = 1_700_000_000_000_000_000


@dataclass
class Drive:
    nodes: dict[str, Node] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)
    log_start: int = 0
    tokens: list[str] = field(default_factory=list)
    """The tokens it was asked with."""
    reads: list[str] = field(default_factory=list)
    bytes_read: int = 0
    down: bool = False
    failing: dict[str, int] = field(default_factory=dict)
    """How many more reads of an object the service does not answer."""
    breaks_off: bool = False
    """The failing reads fail in the middle, not at the start."""
    tells_size: bool = True
    unreadable: set[str] = field(default_factory=set)
    """Folders a full listing cannot read."""

    # --- what people do on the drive

    def add(self, name, data=None, parent=ROOT):
        key = f"id-{len(self.log):04d}"
        self.nodes[key] = Node(parent, name, data.encode() if isinstance(data, str) else data)
        self.log.append(key)
        return key

    def write(self, key, data):
        node = self.nodes[key]
        node.data, node.version = data.encode(), node.version + 1
        node.modified_ns += 10**9
        self.log.append(key)

    def move(self, key, *, name=None, parent=None):
        node = self.nodes[key]
        node.name, node.parent = name or node.name, parent or node.parent
        self.log.append(key)

    def delete(self, key):
        """Only `key` gets into the log, not what was in it."""
        del self.nodes[key]
        self.log.append(key)
        inside = [k for k, node in self.nodes.items() if node.parent == key]
        while inside:
            gone = inside.pop()
            del self.nodes[gone]
            inside += [k for k, node in self.nodes.items() if node.parent == gone]

    # --- the connection

    root_key = ROOT
    root_kind = "folder"

    def close(self):
        pass

    def entry(self, key):
        node = self.nodes[key]
        if node.data is None:
            return ObjectEntry(key=key, parent_key=node.parent, name=node.name, kind="folder")
        return ObjectEntry(key=key, parent_key=node.parent, name=node.name, kind="file",
                           size=len(node.data) if self.tells_size else None,
                           modified_ns=node.modified_ns,
                           content_tag=f"c{node.version}")

    def list_object(self, key, *, recursive=False, page_size=1000, exclude=(), include=()):
        def pages():
            outcome = ListOutcome()
            folders = [key]
            while folders:
                folder = folders.pop()
                if folder in self.unreadable:
                    outcome.add_error(folder, "the service answered 500")
                    continue
                inside = [k for k, node in self.nodes.items() if node.parent == folder]
                yield [self.entry(k) for k in inside]
                if recursive:
                    folders += [k for k in inside if self.nodes[k].data is None]
            return outcome
        return Listing(pages())

    def list_delta(self, token, stored, *, page_size=1000, exclude=(), include=()):
        self.tokens.append(token)
        now = f"log-{len(self.log)}"

        def full():
            listing = self.list_object(ROOT, recursive=True)
            outcome = yield from compare(listing, stored, every=True)
            return dataclasses.replace(outcome, token=now)

        def changed(position):
            for key in self.log[position:]:  # an object changed twice comes twice
                if key not in self.nodes:
                    yield [DeltaEntry("deleted", key)]
                    continue
                page = [DeltaEntry("unknown", key, self.entry(key))]
                parent = self.nodes[key].parent
                while parent != ROOT:  # the folders above come along, unchanged
                    page.append(DeltaEntry("unknown", parent, self.entry(parent)))
                    parent = self.nodes[parent].parent
                page.append(DeltaEntry("unknown", ROOT, ObjectEntry(
                    key=ROOT, parent_key=None, name="Documents", kind="folder")))
                yield page
            return DeltaOutcome(token=now)

        position = -1 if token == START_TOKEN else int(token.removeprefix("log-"))
        return Delta(full() if position < self.log_start else changed(position))

    def get_object_attributes(self, key):
        if key not in self.nodes:
            raise ObjectNotFound(f"{key} is gone")
        return self.entry(key)

    def read_object(self, key, *, byte_range=None):
        node = self.nodes.get(key)
        if node is None or node.data is None:
            raise ObjectNotFound(f"{key} is gone")
        self.reads.append(key)
        offset, length = byte_range or (0, None)
        drive = self
        fails = self.failing.get(key, 0) > 0
        if fails:
            self.failing[key] -= 1
            if not self.breaks_off:
                raise SourceUnavailable("the service answered 503")

        class Stream(io.BytesIO):
            def read(self, size=-1):
                if fails and self.tell():
                    raise SourceUnavailable("the connection broke off")
                data = super().read(8 if fails else size)
                drive.bytes_read += len(data)
                return data

        return ObjectContent(Stream(node.data[offset:]), f"c{node.version}",
                             size=len(node.data), limit=length)


def dialect(drives):
    """The dialect `test_drive`; `drives` maps the location's `site` to a `Drive`."""
    def open_drive(location, credentials):
        if credentials.get("secret") != "right":
            raise AccessDenied("the sign-in was refused")
        drive = drives[location["site"]]
        if drive.down:
            raise SourceUnavailable("the service does not answer")
        return drive

    return Dialect(name="test_drive", open=open_drive, location=(Setting("site"),),
                   credentials=(Setting("secret", secret=True),))
