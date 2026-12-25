"""The folder tree of a source whose storage names objects by key and not by path.

Such a storage reports a renamed folder on the folder alone, so a path read from it once
would go stale. The tree holds each folder's parent and name, and a path is derived from
it whenever one is needed.
"""

from __future__ import annotations

from smartrag.core.util.storage import Matcher


class FolderTree:
    def __init__(self, root_key: str, rows: dict[str, tuple[str, str]] | None = None) -> None:
        self.root_key = root_key
        self.rows = dict(rows or {})
        """Folder key to (parent's key, name). The root itself is not in it."""

    def put(self, key: str, parent_key: str | None, name: str) -> None:
        if key != self.root_key:
            self.rows[key] = (parent_key if parent_key is not None else self.root_key, name)

    def locate(self, parent_key: str | None, name: str) -> tuple[str | None, str | None]:
        """The path of the object `name` in the folder `parent_key`. When the folders
        above it do not lead to the root: None, and the key where they end."""
        names = [name]
        seen: set[str] = set()
        key = self.root_key if parent_key is None else parent_key
        while key != self.root_key:
            if key not in self.rows or key in seen:
                return None, key
            seen.add(key)
            key, folder = self.rows[key]
            names.append(folder)
        return "/".join(reversed(names)), None

    def folder_path(self, key: str) -> str | None:
        """None for a folder that is not in the tree or not under its root."""
        return self.locate(*self.rows[key])[0] if key in self.rows else None

    def drop(self, gone: set[str]) -> None:
        """Take out the folders `gone` and every folder under them."""
        for key in gone:
            self.rows.pop(key, None)
        orphans = [key for key, row in self.rows.items() if self.locate(*row)[1] in gone]
        for key in orphans:
            del self.rows[key]


def left_out(matcher: Matcher, path: str) -> bool:
    """Whether a source's patterns leave out the file at this path."""
    return matcher.excludes_path(path) or not matcher.includes(path)
