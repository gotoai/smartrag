"""An index works only with the `x.y` version of Smart RAG that built it."""

from __future__ import annotations

import json
import sqlite3

import pytest
from typer.testing import CliRunner

from smartrag.__about__ import __version__
from smartrag.core.errors import InvalidRequest, VersionMismatch
from smartrag.core.indexing.reindex import reindex
from smartrag.core.indexing.sync import sync_kb
from smartrag.core.kb.sources import test_source as try_source
from smartrag.core.operations import (
    list_sources,
    read_chunk,
    remove_source,
    search_kb,
    update_source,
)
from smartrag.core.search.describe import describe_kb
from smartrag.core.util.indexdb import SqliteIndex
from smartrag.interfaces.agent import AgentService, QueryEmbedders
from smartrag.interfaces.agent.errors import agent_error
from tests.test_search_read import CharEmbedder

MAJOR, MINOR, PATCH = (int(part) for part in __version__.split("."))
OTHERS = [f"{MAJOR}.{MINOR + 1}.0", f"{MAJOR + 1}.{MINOR}.0", f"{MAJOR}.{MINOR}1.0", None]


def index_of(home):
    return home.kb_dir("legal") / "index.db"


def stamp(home, version):
    db = sqlite3.connect(index_of(home))
    with db:
        db.execute("DELETE FROM meta WHERE key = 'package_version'")
        if version is not None:
            db.execute("INSERT INTO meta VALUES ('package_version', ?)", (version,))
    db.close()


def held(home):
    store = SqliteIndex.open(index_of(home), readonly=True)
    try:
        return store.meta("package_version")
    finally:
        store.close()


def documents(home):
    db = sqlite3.connect(index_of(home))
    try:
        return db.execute("SELECT source_id, path FROM documents ORDER BY 1, 2").fetchall()
    finally:
        db.close()


def test_an_index_records_the_version_that_built_it(agent_home):
    assert held(agent_home) == __version__
    status = agent_home.status("legal")
    assert status.index.version == __version__ and status.index.documents == 3
    report = sync_kb(agent_home, "legal", embedder=CharEmbedder())
    assert report.pipeline_version_hash and report.error is None


@pytest.mark.parametrize("version", [f"{MAJOR}.{MINOR}.{PATCH + 7}", f"{MAJOR}.{MINOR}.0rc1"])
def test_a_patch_release_uses_the_index_and_keeps_its_version(agent_home, version):
    stamp(agent_home, version)
    assert sync_kb(agent_home, "legal", embedder=CharEmbedder()).counts.unchanged == 3
    assert search_kb(agent_home, "legal", "相続", search_mode="keyword").results
    assert held(agent_home) == version


@pytest.mark.parametrize("version", OTHERS)
def test_another_version_is_refused_until_reindexed(agent_home, version):
    hit = search_kb(agent_home, "legal", "相続", search_mode="keyword").results[0]
    stamp(agent_home, version)
    before = index_of(agent_home).read_bytes()
    embedder = CharEmbedder()
    for use in (lambda: sync_kb(agent_home, "legal", embedder=embedder),
                lambda: sync_kb(agent_home, "legal", dry_run=True),
                lambda: search_kb(agent_home, "legal", "相続", search_mode="keyword"),
                lambda: read_chunk(agent_home, "legal", hit.chunk_id),
                lambda: describe_kb(agent_home, "legal")):
        with pytest.raises(VersionMismatch, match="reindex --kb legal") as refused:
            use()
        assert refused.value.code == "version_mismatch"
        assert refused.value.details == {"kb": "legal", "index_version": version,
                                         "smartrag_version": __version__}
        assert (version or "older than 0.1.0") in refused.value.message
        assert __version__ in refused.value.message
    assert index_of(agent_home).read_bytes() == before
    with pytest.raises(InvalidRequest, match="another version"):
        reindex(agent_home, "legal", reuse_unchanged=True, embedder=embedder)

    report = reindex(agent_home, "legal", embedder=embedder)
    assert report.error is None and report.chunks_embedded == report.chunks_written > 0
    assert held(agent_home) == __version__
    assert search_kb(agent_home, "legal", "相続", search_mode="keyword").results


def test_agents_do_not_see_a_kb_of_another_version(agent_home):
    service = AgentService(agent_home, embedders=QueryEmbedders(lambda _config: CharEmbedder()))
    assert [kb.kb_id for kb in service.list_kbs().kbs] == ["legal"]
    stamp(agent_home, OTHERS[0])
    assert service.list_kbs().kbs == []
    error = agent_error(VersionMismatch("the index of kb 'legal' …"), "legal")
    assert error.code == "not_found" and "index" not in error.message


def test_the_settings_of_such_a_kb_can_still_be_changed(agent_home):
    stamp(agent_home, OTHERS[0])
    listed = {kb.kb: kb for kb in agent_home.list().kbs}
    summary = listed["legal"]
    assert listed["nodesc"].status == "ok" and summary.status == "version_mismatch" and OTHERS[0] in summary.error
    status = agent_home.status("legal")
    assert status.index.version == OTHERS[0] and status.index.documents is None
    assert sum("reindex --kb legal" in warning for warning in status.warnings) == 1

    source = list_sources(agent_home, "legal").sources[0]
    assert source.documents is None and try_source(agent_home, "legal", source.id).ok
    update_source(agent_home, "legal", source.id, exclude=["*.txt"])
    before = documents(agent_home)
    removed = remove_source(agent_home, "legal", source.id)
    assert removed.documents_removed is None and "index was not changed" in removed.note
    assert documents(agent_home) == before
    assert list_sources(agent_home, "legal").sources == []
    agent_home.remove("legal")
    assert "legal" not in [kb.kb for kb in agent_home.list().kbs]


def test_an_index_stopped_while_it_was_created_is_new(agent_home):
    db = sqlite3.connect(index_of(agent_home))
    with db:
        db.execute("DELETE FROM meta")
    db.close()
    sync_kb(agent_home, "legal", embedder=CharEmbedder())
    assert held(agent_home) == __version__


def test_cli(agent_home):
    from smartrag.interfaces.cli.main import app

    def run(*options):
        return CliRunner().invoke(app, ["run", "--home", str(agent_home.root), *options])

    assert f"version    {__version__}" in run("kb", "status", "--kb", "legal").stdout
    stamp(agent_home, None)
    assert "version    older than 0.1.0" in run("kb", "status", "--kb", "legal").stdout
    assert "version_mismatch: " in run("kb", "list").stdout
    refused = run("--format", "json", "kb", "sync", "--kb", "legal")
    assert refused.exit_code == 1
    assert json.loads(refused.stdout)["error"]["code"] == "version_mismatch"
