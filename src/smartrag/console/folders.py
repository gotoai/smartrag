"""The folder browser of the add-source view: a server-side folder and its subfolders.

It reads only names, never file contents, and lists folders only. Hidden folders (a name
starting with `.`) are left out. It reaches any folder the `serve` process can read: the
console has the CLI's scope (web console memo §6).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Folder:
    path: str
    parent: str | None
    subfolders: list[tuple[str, str]] = field(default_factory=list)
    """(name, full path), sorted by name."""
    error: str | None = None


def browse(raw: str | None) -> Folder:
    """The folder `raw` names (`~` expanded; default the user's home folder). A path that
    is not a readable folder gives its nearest existing parent, with an error."""
    start = Path(raw).expanduser() if raw and raw.strip() else Path.home()
    path = start if start.is_absolute() else Path.home() / start
    error = None
    while not path.is_dir() and path != path.parent:
        error = f"{start} はフォルダではないか、見つかりません。"
        path = path.parent
    folder = Folder(path=str(path), parent=None if path == path.parent else str(path.parent),
                    error=error)
    try:
        with os.scandir(path) as entries:
            names = sorted(entry.name for entry in entries
                           if not entry.name.startswith(".") and _is_folder(entry))
    except OSError as exc:
        folder.error = f"{path} を読めません: {exc.strerror or exc}"
        return folder
    folder.subfolders = [(name, str(path / name)) for name in names]
    return folder


def _is_folder(entry: os.DirEntry[str]) -> bool:
    try:
        return entry.is_dir()
    except OSError:
        return False
