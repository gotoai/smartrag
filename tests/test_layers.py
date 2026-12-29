"""Which part of the package may import which: `interfaces` → `core` → `core.util`."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parent.parent / "src"
OLD_WEB_API = {"api", "engine"}
ALLOWED = {
    # part of the package: what it may import besides itself, `core.errors` and the version
    "core.util.refs": set(),
    "core.util.tokens": set(),
    "core.util.ignoreparser": set(),
    "core.util.storage": {"core.util.ignoreparser"},
    "core.util.extract": set(),
    "core.util.indexdb": set(),
    "core.util.chunking": {"core.util.extract", "core.util.tokens"},
    "core.util.embedding": {"core.util.refs", "core.util.tokens"},
    "core.errors": set(),
    "core.kb": {"core.util"},
    "core.indexing": {"core.kb", "core.util"},
    "core.search": {"core.kb", "core.util"},
    "core.operations": {"core.kb", "core.indexing", "core.search", "core.util"},
    "interfaces.agent": {"core"},
    "interfaces.mcp": {"core", "interfaces.agent"},
    "interfaces.console": {"core"},
    "interfaces.cli": {"core", "interfaces.console", "interfaces.mcp"},
}
ALWAYS = {"core.errors", "__about__"}


def _within(module: str, part: str) -> bool:
    return module == part or module.startswith(part + ".")


def _modules() -> dict[str, Path]:
    found = {}
    for path in (SRC / "smartrag").rglob("*.py"):
        parts = path.relative_to(SRC / "smartrag").with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        if name and parts[0] not in OLD_WEB_API and name != "__main__":
            found[name] = path
    return found


MODULES = _modules()


def _imports(path: Path) -> set[str]:
    """The modules of this package a file imports, inside functions too."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert not node.level, f"{path}: a relative import"
            names = [f"{node.module}.{alias.name}" for alias in node.names]
        else:
            continue
        for name in names:
            if _within(name, "smartrag"):
                inner = name.removeprefix("smartrag").removeprefix(".")
                found.add(inner if inner in MODULES else inner.rpartition(".")[0])
    return found


@pytest.mark.parametrize("part", ALLOWED)
def test_a_part_imports_only_what_is_below_it(part):
    allowed = ALLOWED[part] | ALWAYS | {part}
    wrong = [f"{name} imports {imported}" for name, path in MODULES.items()
             if _within(name, part) for imported in _imports(path)
             if not any(_within(imported, other) for other in allowed)]
    assert wrong == []


def test_every_module_belongs_to_a_part():
    packages = {"core", "core.util", "interfaces", "__about__"}
    assert [name for name in MODULES if name not in packages
            and not any(_within(name, part) for part in ALLOWED)] == []


def test_operations_exports_what_it_imports():
    from smartrag.core import operations

    tree = ast.parse(MODULES["core.operations"].read_text(encoding="utf-8"))
    imported = [alias.name for node in tree.body if isinstance(node, ast.ImportFrom)
                for alias in node.names]
    assert sorted(imported) == operations.__all__
