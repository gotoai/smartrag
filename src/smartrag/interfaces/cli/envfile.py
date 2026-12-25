"""`--env FILE`: environment variables from a file, for `run`, `serve` and `mcp`.

One `NAME=VALUE` per line:

    # a comment line
    OPENAI_API_KEY=sk-...
    export VOYAGE_API_KEY=pa-...        # `export ` is allowed, and so is a comment here
    SMARTRAG_HOME="/srv/rag home"       # quotes keep spaces and `#`; they are removed

* Names are letters, digits and `_`, not starting with a digit.
* An unquoted value ends at ` #` (a space, then `#`); surrounding spaces are removed.
* A value in single or double quotes is taken as written, with no escapes and no
  `${VAR}` expansion; anything after the closing quote must be a comment.
* A variable already set in the environment wins: the file only fills in the rest.
* Any other line is an error naming the file and the line, and nothing is applied.
"""

from __future__ import annotations

import os
import re
from collections.abc import MutableMapping
from pathlib import Path

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvFileError(ValueError):
    pass


def read_env_file(path: Path) -> dict[str, str]:
    """The variables in `path`, in file order. Raises EnvFileError."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise EnvFileError(f"{path}: no such file") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise EnvFileError(f"{path}: cannot be read: {exc}") from None
    values: dict[str, str] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, equals, rest = line.partition("=")
        name = name.strip()
        if not equals or not _NAME.fullmatch(name):
            raise EnvFileError(f"{path}:{number}: expected NAME=VALUE")
        try:
            values[name] = _value(rest.strip())
        except EnvFileError as exc:
            raise EnvFileError(f"{path}:{number}: {exc}") from None
    return values


def _value(text: str) -> str:
    if text[:1] in ("'", '"'):
        end = text.find(text[0], 1)
        if end < 0:
            raise EnvFileError("the closing quote is missing")
        after = text[end + 1:].strip()
        if after and not after.startswith("#"):
            raise EnvFileError("only a comment may follow a quoted value")
        return text[1:end]
    if text.startswith("#"):
        return ""
    return text.split(" #", 1)[0].split("\t#", 1)[0].strip()


def load_env_file(path: Path, environ: MutableMapping[str, str] | None = None) -> list[str]:
    """Set the variables in `path` that `environ` (default: the process's) does not have
    yet. Returns the names it set. Raises EnvFileError, having set nothing."""
    target = os.environ if environ is None else environ
    values = read_env_file(path)
    added = [name for name in values if name not in target]
    for name in added:
        target[name] = values[name]
    return added
