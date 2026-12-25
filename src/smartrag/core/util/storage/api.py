"""The storage interface: what is asked of any storage that documents are read from.

A *dialect* reads one kind of storage. Its `open` function takes a source's location and
credentials and returns a connection, and four primitives are called on the connection:

* `list_object` lists the objects under a folder, one level or the whole tree;
* `list_delta` lists the objects that changed since a token;
* `get_object_attributes` describes one object;
* `read_object` gives one object's bytes.

Terms:

* A **key** says which object this is: opaque text from the dialect, stored and passed
  back, never interpreted by the caller. A **path** says where the object is now, as the
  names from the source's root down to it, separated by `/`. In some storage the two have
  the same value; they are still two fields.
* A **content tag** is a short value that changes when the object's content changes. It
  comes with a listing at no extra cost and is compared only with the same object's
  earlier value.
* A **token** is the checkpoint of `list_delta`: opaque text, saved by the caller and
  given back at the next call. A source that was never listed has the token `0`.

Access is read-only: no primitive writes to the storage.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import BinaryIO, Generic, Literal, Protocol, TypeVar, cast, final

#: The token of a source that was never listed.
START_TOKEN = "0"

#: The most entries a listing hands over at once, unless the caller asks otherwise.
DEFAULT_PAGE_SIZE = 1000

#: How many unreadable objects a listing names; the rest are only counted.
MAX_ERRORS_KEPT = 100

ObjectKind = Literal["file", "folder"]
DeltaKind = Literal["new", "modified", "deleted", "unknown"]


# --- errors ------------------------------------------------------------------------


class StorageError(Exception):
    """What every dialect reports the same way when the storage does not answer."""


class ObjectNotFound(StorageError):
    """The key names no object of the source."""


class AccessDenied(StorageError):
    """The storage refuses to show the object or the source."""


class SourceUnavailable(StorageError):
    """The source cannot be reached now: a share that is not mounted, a service that does
    not answer. Nothing can be concluded about what the source holds. A sync tries again,
    and then leaves the rest of the source for the next one. A problem with one object
    alone is another `StorageError`: it fails that object and the sync goes on."""


class SettingsError(ValueError):
    """A source's dialect, location or credentials are not what the dialect accepts."""


# --- objects -----------------------------------------------------------------------


@dataclass(frozen=True)
class ObjectEntry:
    """One object as a listing or `get_object_attributes` describes it."""

    key: str
    parent_key: str | None
    """The key of the folder that holds the object; None for the source's root."""
    name: str
    kind: ObjectKind
    path: str | None = None
    """None when the dialect does not know it. Patterns apply to paths, so the caller
    derives the path from the folders and checks the patterns itself."""
    size: int | None = None
    """Bytes; files only."""
    modified_ns: int | None = None
    """Nanoseconds since 1970."""
    content_tag: str | None = None
    """Files only."""


@dataclass(frozen=True)
class DeltaEntry:
    """One changed object. `new`, `modified` and `unknown` carry the object as it is now;
    `deleted` may carry the key alone. `unknown` means new or modified, never deleted."""

    kind: DeltaKind
    key: str
    entry: ObjectEntry | None = None


@dataclass(frozen=True)
class ListProblem:
    """An object or folder that a listing could not read."""

    key: str
    reason: str


@dataclass
class ListOutcome:
    """What a listing knows once its last page is out."""

    errors: list[ListProblem] = field(default_factory=list)
    """The first `MAX_ERRORS_KEPT` objects that could not be read."""
    errors_total: int = 0
    excluded: int = 0
    """Files and folders an exclude pattern left out. What is under an excluded folder
    is not counted."""
    not_included: int = 0
    """Files no include pattern took."""
    skipped: int = 0
    """Objects that are neither a file nor a folder, such as symbolic links."""

    @property
    def complete(self) -> bool:
        """Whether everything under the listed folder was seen. Only then does an object
        that is missing from the listing not exist."""
        return self.errors_total == 0

    def add_error(self, key: str, reason: str) -> None:
        self.errors_total += 1
        if len(self.errors) < MAX_ERRORS_KEPT:
            self.errors.append(ListProblem(key, reason))


@dataclass(frozen=True)
class DeltaOutcome:
    """What a delta knows once its last page is out."""

    token: str
    """The token for the next call. The caller stores it only when `complete` is true."""
    complete: bool = True
    """False if part of the source could not be read; the delta then holds no `deleted`
    entry that was concluded from an object's absence."""
    unseen: int = 0
    """Stored objects that an incomplete listing did not show: gone, or only unread."""
    listing: ListOutcome | None = None
    """The outcome of the full listing, when the delta was computed from one. The folders
    of such a delta are then all the folders there are."""


_T = TypeVar("_T")
_R = TypeVar("_R")


class _Pages(Generic[_T, _R]):
    """Pages of entries, read once. The outcome is known after the last page."""

    def __init__(self, pages: Generator[list[_T], None, _R]) -> None:
        self._pages = pages
        self._outcome: _R | None = None
        self._finished = False

    def __iter__(self) -> Iterator[list[_T]]:
        return self

    def __next__(self) -> list[_T]:
        try:
            return next(self._pages)
        except StopIteration as stop:
            if not self._finished:
                self._outcome = stop.value
                self._finished = True
            raise StopIteration from None

    def entries(self) -> Iterator[_T]:
        """The entries of every page, one by one."""
        for page in self:
            yield from page

    @property
    def outcome(self) -> _R:
        if not self._finished:
            raise RuntimeError("the outcome is known only after the last page")
        return cast(_R, self._outcome)

    def close(self) -> None:
        """Stop early: no further page is produced, and there is no outcome."""
        self._pages.close()


class Listing(_Pages[ObjectEntry, ListOutcome]):
    """The result of `list_object`. A dialect builds it from a generator that yields
    pages and returns the `ListOutcome`."""


class Delta(_Pages[DeltaEntry, DeltaOutcome]):
    """The result of `list_delta`. A dialect builds it from a generator that yields
    pages and returns the `DeltaOutcome`. The same object may appear more than once;
    the last entry counts."""

    @property
    def token(self) -> str:
        return self.outcome.token

    @property
    def complete(self) -> bool:
        return self.outcome.complete


@final
class ObjectContent:
    """The bytes of one object, or of a range of it. Read it once, then close it."""

    def __init__(self, stream: BinaryIO, content_tag: str | None, *, size: int | None = None,
                 local_path: Path | None = None, limit: int | None = None) -> None:
        self._stream = stream
        self._left = limit
        self.content_tag = content_tag
        """The tag of the content that is read here, which may be newer than the tag a
        listing gave."""
        self.size = size
        """The size of the whole object, when the dialect knows it."""
        self.local_path = local_path
        """Where the object is as a local file, for a dialect whose objects are local
        files. It may be read in place; it is never written."""

    def read(self, size: int = -1) -> bytes:
        if self._left is None:
            return self._stream.read(size)
        wanted = self._left if size < 0 else min(size, self._left)
        data = self._stream.read(wanted)
        self._left -= len(data)
        return data

    def close(self) -> None:
        self._stream.close()

    def __enter__(self) -> ObjectContent:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        self.close()


# --- the connection ----------------------------------------------------------------


class StoredRecords(Protocol):
    """What the caller has stored for one source. A dialect without a change log of its
    own computes a delta from it."""

    def tags(self) -> Iterable[tuple[str, str]]:
        """The key and the content tag of every stored object."""
        ...


class Connection(Protocol):
    """An opened source. A storage problem is raised as a `StorageError`."""

    @property
    def root_key(self) -> str:
        """The key of the source's root."""
        ...

    @property
    def root_kind(self) -> ObjectKind:
        """`file` for a source that is one file. Its root then lists that one file."""
        ...

    def list_object(self, key: str, *, recursive: bool = False,
                    page_size: int = DEFAULT_PAGE_SIZE, exclude: Sequence[str] = (),
                    include: Sequence[str] = ()) -> Listing:
        """The objects under the folder `key`: its own level, or with `recursive` the
        whole tree. `exclude` and `include` are pattern lists (`smartrag.core.util.storage.patterns`):
        an excluded object is left out and an excluded folder is not entered; a file is
        listed only if `include` is empty or takes it."""
        ...

    def list_delta(self, token: str, stored: StoredRecords, *,
                   page_size: int = DEFAULT_PAGE_SIZE, exclude: Sequence[str] = (),
                   include: Sequence[str] = ()) -> Delta:
        """The objects under the root that changed since `token`, with the token for the
        next call. With `START_TOKEN`, and nothing stored, every object is listed. An
        object the patterns leave out counts as not existing.

        A dialect whose storage keeps a change log answers from it. For `START_TOKEN`,
        and for a token its log no longer covers, it lists everything and calls `compare`
        with `every`. An object that is renamed or moved keeps its key; a renamed or
        moved folder may be reported alone, without what is in it, and so may a deleted
        one. Entries without a path are given without regard to the patterns, and every
        folder above such an object must be reported in this delta or an earlier one."""
        ...

    def get_object_attributes(self, key: str) -> ObjectEntry:
        ...

    def read_object(self, key: str, *,
                    byte_range: tuple[int, int] | None = None) -> ObjectContent:
        """The file's bytes: all of them, or `byte_range` as (offset, length)."""
        ...

    def close(self) -> None:
        ...


# --- dialects ----------------------------------------------------------------------


@dataclass(frozen=True)
class Setting:
    """One key a dialect accepts in a source's `location` or `credentials`."""

    name: str
    required: bool = True
    secret: bool = False
    """A secret is stored as a reference to an environment variable, never as a value."""


OpenFunction = Callable[[Mapping[str, str], Mapping[str, str]], Connection]

_DIALECT_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


@dataclass(frozen=True)
class Dialect:
    """A kind of storage: its name, the settings it accepts, and how it is opened.

    `open` receives the location and the credentials with their values resolved, signs in
    where the storage needs it, and returns the connection. It raises `SourceUnavailable`
    or `AccessDenied` when the storage cannot be reached, and `SettingsError` when the
    location can never be a source.
    """

    name: str
    open: OpenFunction
    location: tuple[Setting, ...]
    credentials: tuple[Setting, ...] = ()
    normalize: Callable[[Mapping[str, str]], dict[str, str]] | None = None
    """Turns a location as a person gives it into the form that is stored. It raises
    `SettingsError` for a location that can never be a source."""

    def __post_init__(self) -> None:
        if not _DIALECT_NAME.match(self.name):
            raise ValueError(f"invalid dialect name {self.name!r}: use lowercase letters, "
                             "digits and '_', starting with a letter")

    def check_settings(self, location: Mapping[str, object],
                       credentials: Mapping[str, object] | None = None) -> None:
        """Raise `SettingsError` unless both hold exactly keys this dialect accepts, with
        text values, and every required key."""
        _check_keys(self.name, "location", self.location, location)
        _check_keys(self.name, "credentials", self.credentials, credentials or {})

    def normalized(self, location: Mapping[str, str]) -> dict[str, str]:
        """The location in the form that is stored."""
        return dict(location) if self.normalize is None else self.normalize(location)


def _check_keys(dialect: str, block: str, accepted: tuple[Setting, ...],
                given: Mapping[str, object]) -> None:
    names = [setting.name for setting in accepted]
    takes = f"takes {', '.join(names)}" if names else "takes none"
    unknown = sorted(key for key in given if key not in names)
    if unknown:
        raise SettingsError(f"{block} of a {dialect} source has no key "
                            f"{', '.join(repr(key) for key in unknown)}: it {takes}")
    missing = [s.name for s in accepted if s.required and s.name not in given]
    if missing:
        raise SettingsError(f"{block} of a {dialect} source needs "
                            f"{', '.join(repr(key) for key in missing)}")
    for key, value in given.items():
        if not isinstance(value, str) or not value:
            raise SettingsError(f"{block} of a {dialect} source: {key!r} must be text "
                                "and not empty")


_DIALECTS: dict[str, Dialect] = {}


def register(dialect: Dialect) -> None:
    """Make a dialect available under its name. A name is registered once."""
    existing = _DIALECTS.get(dialect.name)
    if existing is not None and existing != dialect:
        raise ValueError(f"a dialect named {dialect.name!r} is already registered")
    _DIALECTS[dialect.name] = dialect


def dialect_names() -> list[str]:
    return sorted(_DIALECTS)


def get_dialect(name: str) -> Dialect:
    try:
        return _DIALECTS[name]
    except KeyError:
        raise SettingsError(f"unknown dialect {name!r}; available: "
                            f"{', '.join(dialect_names())}") from None


def open_source(dialect: str, location: Mapping[str, str],
                credentials: Mapping[str, str] | None = None) -> Connection:
    """Open a source of the named dialect."""
    found = get_dialect(dialect)
    found.check_settings(location, credentials)
    return found.open(location, credentials or {})
