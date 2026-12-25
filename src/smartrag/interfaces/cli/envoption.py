"""The `--env FILE` option shared by `run`, `serve` and `mcp`."""

from __future__ import annotations

from pathlib import Path

import typer

from smartrag.interfaces.cli.envfile import EnvFileError, load_env_file


def load_env_option(path: Path | None) -> None:
    """Load `--env FILE` before anything reads the environment. A bad file is a
    command-line error: exit 2, with nothing set."""
    if path is None:
        return
    try:
        load_env_file(path)
    except EnvFileError as exc:
        raise typer.BadParameter(str(exc), param_hint="--env") from None
