"""The `local_folder` dialect: a folder, or one file, of the local file system.

A folder mounted from a file server is a local folder too.

* **Location:** one key, `path`, stored as a plain absolute path. A person may give a
  relative path, `~` or a `file://` URI. No credentials: the process's own file
  permissions decide what can be read.
* **Key:** the object's path relative to the root, with `/` as separator and the names
  exactly as the file system gives them. The root's key is `.`. The path equals the key.
* **Content tag:** `<size>:<modified time in nanoseconds>`, both from the `stat` call
  the listing makes anyway. An edit that keeps both values is not seen.
* **Delta:** the file system keeps no change log, so `list_delta` compares a full
  listing with the stored records (`smartrag.core.util.storage.compare`). The token is always `0`.
  A renamed or moved file is one `deleted` and one `new` object.

Symbolic links are skipped and never followed, so a walk has no cycles and stays inside
the root. A key is checked to stay inside the root before anything is opened.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from urllib.parse import unquote

from smartrag.core.util.storage.api import (
    DEFAULT_PAGE_SIZE,
    AccessDenied,
    Delta,
    Dialect,
    Listing,
    ListOutcome,
    ObjectContent,
    ObjectEntry,
    ObjectKind,
    ObjectNotFound,
    Setting,
    SettingsError,
    SourceUnavailable,
    StorageError,
    StoredRecords,
)
from smartrag.core.util.storage.compare import compare
from smartrag.core.util.storage.patterns import Matcher

ROOT_KEY = "."


def content_tag(size: int, modified_ns: int) -> str:
    return f"{size}:{modified_ns}"


def _reason(exc: OSError) -> str:
    return exc.strerror or str(exc)


def _raised(exc: OSError, what: str, *, root: bool) -> StorageError:
    """The storage error for a failed call on `what`."""
    if isinstance(exc, PermissionError):
        return AccessDenied(f"{what} cannot be read: {_reason(exc)}")
    if isinstance(exc, (FileNotFoundError, NotADirectoryError)):
        if root:
            return SourceUnavailable(f"{what} does not exist (not mounted?)")
        return ObjectNotFound(f"{what} does not exist")
    return (SourceUnavailable if root else StorageError)(
        f"{what} cannot be read: {_reason(exc)}")


def _entry(key: str, info: os.stat_result) -> ObjectEntry:
    parent, _, name = key.rpartition("/")
    if stat.S_ISDIR(info.st_mode):
        return ObjectEntry(key=key, parent_key=parent or ROOT_KEY, name=name, kind="folder",
                           path=key, modified_ns=info.st_mtime_ns)
    return ObjectEntry(key=key, parent_key=parent or ROOT_KEY, name=name, kind="file",
                       path=key, size=info.st_size, modified_ns=info.st_mtime_ns,
                       content_tag=content_tag(info.st_size, info.st_mtime_ns))


class LocalFolder:
    """A connection to a local folder or file."""

    root_key = ROOT_KEY

    def __init__(self, root: Path, root_kind: ObjectKind) -> None:
        self.root = root
        self.root_kind: ObjectKind = root_kind
        self._resolved = root.resolve()

    def close(self) -> None:
        pass

    def _stat(self, path: Path) -> os.stat_result:
        """The root may be a symbolic link. Nothing under it is followed."""
        return os.stat(path) if path is self.root else os.lstat(path)

    def _failed(self, exc: OSError, what: str, *, root: bool = False) -> StorageError:
        """The storage error for a failed call. An object that cannot be read because the
        whole root went away, as an unmounted share does, says so."""
        if not root:
            try:
                os.stat(self.root)
            except OSError as gone:
                return _raised(gone, str(self.root), root=True)
        return _raised(exc, what, root=root)

    # --- keys ----------------------------------------------------------------------

    def _locate(self, key: str) -> Path | None:
        """The file-system path of a key, or None for the root of a one-file source,
        which is not an object of the file system."""
        if key == ROOT_KEY:
            return self.root if self.root_kind == "folder" else None
        if self.root_kind == "file":
            if key == self.root.name:
                return self.root
            raise ObjectNotFound(f"{key!r} is not an object of this source")
        parts = key.split("/")
        if not key or "\0" in key or any(part in ("", ".", "..") for part in parts):
            raise ObjectNotFound(f"{key!r} is not a key of this source")
        path = self.root.joinpath(*parts)
        if not path.resolve().is_relative_to(self._resolved):
            raise ObjectNotFound(f"{key!r} is not inside this source")
        return path

    # --- list_object ---------------------------------------------------------------

    def list_object(self, key: str, *, recursive: bool = False,
                    page_size: int = DEFAULT_PAGE_SIZE, exclude: Sequence[str] = (),
                    include: Sequence[str] = ()) -> Listing:
        if page_size < 1:
            raise ValueError("page_size is at least 1")
        matcher = Matcher(include, exclude)
        folder = self._locate(key)
        if folder is None:
            return Listing(self._one_file(matcher))
        if key != ROOT_KEY:
            try:
                mode = os.lstat(folder).st_mode
            except OSError as exc:
                raise self._failed(exc, repr(key)) from exc
            if not stat.S_ISDIR(mode):
                raise ObjectNotFound(f"{key!r} is not a folder")
            if matcher.excludes_path(key, folder=True):
                return Listing(self._excluded())
        return Listing(self._walk(folder, key, recursive, page_size, matcher))

    @staticmethod
    def _excluded() -> Generator[list[ObjectEntry], None, ListOutcome]:
        yield from ()
        return ListOutcome(excluded=1)

    def _one_file(self, matcher: Matcher) -> Generator[list[ObjectEntry], None, ListOutcome]:
        outcome = ListOutcome()
        name = self.root.name
        if matcher.excludes(name):
            outcome.excluded += 1
        elif not matcher.includes(name):
            outcome.not_included += 1
        else:
            try:
                info = self._stat(self.root)
            except OSError as exc:
                raise _raised(exc, str(self.root), root=True) from exc
            yield [_entry(name, info)]
        return outcome

    def _walk(self, start: Path, start_key: str, recursive: bool, page_size: int,
              matcher: Matcher) -> Generator[list[ObjectEntry], None, ListOutcome]:
        """A folder's own entries in name order, then its subfolders one after another.
        One folder is held in memory at a time."""
        outcome = ListOutcome()
        page: list[ObjectEntry] = []
        pending: list[tuple[Path, str]] = [(start, start_key)]
        at_start = True
        while pending:
            folder, folder_key = pending.pop()
            try:
                with os.scandir(folder) as found:
                    items = sorted(found, key=lambda item: item.name)
            except OSError as exc:
                if at_start:
                    what = str(folder) if folder_key == ROOT_KEY else repr(folder_key)
                    raise self._failed(exc, what, root=folder_key == ROOT_KEY) from exc
                outcome.add_error(folder_key, _reason(exc))
                continue
            at_start = False
            subfolders: list[tuple[Path, str]] = []
            for item in items:
                key = item.name if folder_key == ROOT_KEY else f"{folder_key}/{item.name}"
                try:
                    key.encode("utf-8")
                except UnicodeEncodeError:
                    outcome.add_error(key.encode("utf-8", "replace").decode("utf-8"),
                                      "the name is not valid Unicode text")
                    continue
                try:
                    if item.is_symlink():
                        outcome.skipped += 1
                    elif item.is_dir(follow_symlinks=False):
                        if matcher.excludes(key, folder=True):
                            outcome.excluded += 1
                            continue
                        page.append(_entry(key, item.stat(follow_symlinks=False)))
                        if recursive:
                            subfolders.append((Path(item.path), key))
                    elif item.is_file(follow_symlinks=False):
                        if matcher.excludes(key):
                            outcome.excluded += 1
                        elif not matcher.includes(key):
                            outcome.not_included += 1
                        else:
                            page.append(_entry(key, item.stat(follow_symlinks=False)))
                    else:
                        outcome.skipped += 1
                except OSError as exc:
                    outcome.add_error(key, _reason(exc))
                if len(page) >= page_size:
                    yield page
                    page = []
            pending.extend(reversed(subfolders))
        if page:
            yield page
        return outcome

    # --- list_delta ----------------------------------------------------------------

    def list_delta(self, token: str, stored: StoredRecords, *,
                   page_size: int = DEFAULT_PAGE_SIZE, exclude: Sequence[str] = (),
                   include: Sequence[str] = ()) -> Delta:
        listing = self.list_object(ROOT_KEY, recursive=True, page_size=page_size,
                                   exclude=exclude, include=include)
        return Delta(compare(listing, stored, page_size=page_size))

    # --- one object ----------------------------------------------------------------

    def get_object_attributes(self, key: str) -> ObjectEntry:
        path = self._locate(key)
        if path is None:
            return ObjectEntry(key=ROOT_KEY, parent_key=None, name="", kind="folder",
                               path=ROOT_KEY)
        try:
            info = self._stat(path)
        except OSError as exc:
            what = str(path) if key == ROOT_KEY else repr(key)
            raise self._failed(exc, what, root=key == ROOT_KEY) from exc
        if key == ROOT_KEY:
            return ObjectEntry(key=ROOT_KEY, parent_key=None, name=self.root.name,
                               kind="folder", path=ROOT_KEY, modified_ns=info.st_mtime_ns)
        if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
            raise ObjectNotFound(f"{key!r} is neither a file nor a folder")
        return _entry(key, info)

    def read_object(self, key: str, *,
                    byte_range: tuple[int, int] | None = None) -> ObjectContent:
        if byte_range is not None and (byte_range[0] < 0 or byte_range[1] < 0):
            raise ValueError("byte_range is (offset, length), neither negative")
        path = self._locate(key)
        if path is None or key == ROOT_KEY:
            raise ObjectNotFound(f"{key!r} is not a file")
        try:
            if not stat.S_ISREG(self._stat(path).st_mode):
                raise ObjectNotFound(f"{key!r} is not a file")
            stream = open(path, "rb")  # noqa: SIM115 - ObjectContent closes it
        except OSError as exc:
            raise self._failed(exc, repr(key)) from exc
        try:
            info = os.fstat(stream.fileno())
            if byte_range is not None:
                stream.seek(byte_range[0])
        except OSError as exc:
            stream.close()
            raise self._failed(exc, repr(key)) from exc
        return ObjectContent(stream, content_tag(info.st_size, info.st_mtime_ns),
                             size=info.st_size, local_path=path,
                             limit=None if byte_range is None else byte_range[1])


def open_local(location: Mapping[str, str], credentials: Mapping[str, str]) -> LocalFolder:
    """Check the path and return the connection. There is no sign-in."""
    if credentials:
        raise SettingsError("a local_folder source takes no credentials")
    text = location.get("path")
    if not text:
        raise SettingsError("a local_folder source needs a path")
    root = Path(text)
    if not root.is_absolute():
        raise SettingsError(f"the path of a local_folder source is absolute, not {str(root)!r}")
    try:
        mode = os.stat(root).st_mode
        if stat.S_ISDIR(mode):
            os.scandir(root).close()
            return LocalFolder(root, "folder")
    except OSError as exc:
        raise _raised(exc, str(root), root=True) from exc
    if stat.S_ISREG(mode):
        return LocalFolder(root, "file")
    raise SettingsError(f"{root} is neither a folder nor a file")


_SCHEME = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*)://")
_WINDOWS_DRIVE = re.compile(r"^/[A-Za-z]:/")


def normalize_local(location: Mapping[str, str]) -> dict[str, str]:
    """`path` as a plain absolute path. A `file://` URI is percent-decoded once. A path
    that refers to an environment variable is left as it is."""
    text = location.get("path", "")
    if not text.strip():
        raise SettingsError("the path of a local_folder source is empty")
    if "${" in text:
        return dict(location)
    scheme = _SCHEME.match(text)
    if scheme:
        if scheme.group(1).lower() != "file":
            raise SettingsError("a local_folder source is a path or a file:// URI, not "
                                f"{scheme.group(1).lower()}://")
        text = unquote(text[len(scheme.group(0)):])
        if text.startswith("localhost/"):
            text = text[len("localhost"):]
        if _WINDOWS_DRIVE.match(text):
            text = text[1:]
    return {**location, "path": str(Path(text).expanduser().resolve(strict=False))}


LOCAL_FOLDER = Dialect(name="local_folder", open=open_local, location=(Setting("path"),),
                       normalize=normalize_local)
