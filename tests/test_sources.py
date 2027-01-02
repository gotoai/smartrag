"""A kb's sources: add, set, list, remove, and what `test` sees."""

from __future__ import annotations

import os

import pytest

from smartrag.core.errors import Conflict, InvalidRequest, NotFound
from smartrag.core.indexing.sync import sync_kb
from smartrag.core.kb import sources as src
from smartrag.core.operations import Home, add_source, list_sources, remove_source, update_source
from smartrag.core.util.storage import Dialect, Setting, SourceUnavailable, api, register
from tests.test_search_read import CharEmbedder


@pytest.fixture
def home(tmp_path):
    home = Home(tmp_path / "home")
    home.new("legal")
    return home


def write(root, files):
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


@pytest.fixture
def docs(tmp_path):
    root = tmp_path / "docs"
    write(root, {
        "就業規則.txt": "a",
        "sub/report.PDF": "bb",
        "sub/deeper/slides.pptx": "ccc",
        "old.xls": "d",
        "~$lock.docx": "e",
        ".git/objects/o": "f",
        "node_modules/pkg/index.html": "g",
    })
    return root


@pytest.fixture
def drive(monkeypatch):
    """A second dialect, with credentials, that cannot be reached."""
    def unreachable(location, credentials):
        raise SourceUnavailable("the drive service does not answer")

    monkeypatch.setattr(api, "_DIALECTS", dict(api._DIALECTS))
    register(Dialect(
        name="drive", open=unreachable,
        location=(Setting("site"), Setting("folder", required=False)),
        credentials=(Setting("client_id"), Setting("client_secret", secret=True))))


def synced_paths(home, source=None):
    import sqlite3

    db = sqlite3.connect(home.kb_dir("legal") / "index.db")
    try:
        return sorted(row[0] for row in db.execute(
            "SELECT path FROM documents WHERE status = 'ok'"
            + (" AND source_id = ?" if source else ""), (source,) if source else ()))
    finally:
        db.close()


# --- add ---------------------------------------------------------------------------


def test_add_and_list(home, docs):
    added = add_source(home, "legal", "kitei", str(docs), include=["*.txt"])
    view = added.source
    assert (view.dialect, view.location) == ("local_folder", {"path": str(docs.resolve())})
    assert view.root == str(docs.resolve()) and view.root_exists
    assert view.include == ["*.txt"] and view.credentials == {}
    listed = list_sources(home, "legal")
    assert listed.sources == [view]
    assert ".git/" in listed.builtin_exclude


def test_the_general_form_is_the_same_source(home, docs):
    short = add_source(home, "legal", "short", str(docs / "sub")).source
    general = add_source(home, "legal", "general", dialect="local_folder",
                         location={"path": str(docs / "sub" / "deeper")}).source
    assert short.dialect == general.dialect == "local_folder"
    assert general.location == {"path": str((docs / "sub" / "deeper").resolve())}
    stored = home.load("legal").sources[1]
    assert (stored.dialect, stored.location, stored.credentials) == (
        "local_folder", general.location, {})


@pytest.mark.parametrize("given", ["file://{path}", "file://localhost{path}", "{path}/",
                                   "{path}/sub/.."])
def test_a_local_location_is_stored_as_a_plain_path(home, docs, given):
    typed = given.format(path=docs.resolve().as_posix())
    assert add_source(home, "legal", "kitei", typed).source.location == {
        "path": str(docs.resolve())}


def test_a_file_uri_is_decoded_once(home, tmp_path):
    folder = tmp_path / "規程 100%41"
    folder.mkdir()
    typed = "file://" + folder.resolve().as_posix().replace(" ", "%20").replace("%41", "%2541")
    assert add_source(home, "legal", "kitei", typed).source.location == {
        "path": str(folder.resolve())}


def test_a_relative_path_and_a_home_path_become_absolute(home, docs, monkeypatch):
    monkeypatch.chdir(docs.parent)
    monkeypatch.setenv("HOME", str(docs))
    assert add_source(home, "legal", "relative", "docs/sub").source.location == {
        "path": str((docs / "sub").resolve())}
    assert add_source(home, "legal", "tilde", "~/sub/deeper").source.location == {
        "path": str((docs / "sub" / "deeper").resolve())}


def test_a_path_may_refer_to_an_environment_variable(home, docs, monkeypatch):
    monkeypatch.setenv("DOCS_ROOT", str(docs))
    added = add_source(home, "legal", "kitei", "${DOCS_ROOT}/sub")
    assert added.source.location == {"path": "${DOCS_ROOT}/sub"} and added.source.root_exists
    assert src.test_source(home, "legal", "kitei").files_matched == 2
    monkeypatch.delenv("DOCS_ROOT")
    (view,) = list_sources(home, "legal").sources
    assert not view.root_exists
    report = src.test_source(home, "legal", "kitei")
    assert not report.ok and "DOCS_ROOT" in report.problems[0]


@pytest.mark.parametrize(("arguments", "message"), [
    ({}, "give a path, or a dialect with its location"),
    ({"dialect": "local_folder"}, "give a path, or a dialect with its location"),
    ({"location": {"path": "/srv"}}, "give a path, or a dialect with its location"),
    ({"path": "/srv", "location": {"path": "/srv"}}, "not both"),
    ({"path": "/srv", "dialect": "sharepoint"}, "not both"),
    ({"dialect": "sharepoint", "location": {"site": "x"}},
     "unknown dialect 'sharepoint'; available: local_folder"),
    ({"dialect": "local_folder", "location": {"folder": "/srv"}},
     "no key 'folder': it takes path"),
    ({"dialect": "local_folder", "location": {}}, "needs 'path'"),
    ({"path": "/srv", "credentials": {"token": "${T}"}}, "no key 'token': it takes none"),
    ({"path": "s3://bucket/docs"}, "a path or a file:// URI, not s3://"),
    ({"path": "  "}, "empty"),
])
def test_settings_that_are_refused(home, arguments, message):
    arguments = dict(arguments)
    with pytest.raises(InvalidRequest, match=message):
        add_source(home, "legal", "x", arguments.pop("path", None), **arguments)
    assert home.load("legal").sources == []


def test_add_refuses_conflicts_and_bad_ids(home, docs):
    add_source(home, "legal", "kitei", str(docs))
    with pytest.raises(Conflict):
        add_source(home, "legal", "kitei", str(docs / "sub"))
    with pytest.raises(Conflict, match="already source 'kitei'"):
        add_source(home, "legal", "again", str(docs))
    with pytest.raises(InvalidRequest):
        add_source(home, "legal", "Bad Id", str(docs))


def test_add_warns_about_overlap(home, docs):
    add_source(home, "legal", "all", str(docs))
    added = add_source(home, "legal", "sub", str(docs / "sub"))
    assert any("overlaps source 'all'" in w for w in added.warnings)


def test_add_opens_the_storage_once(home, docs, tmp_path):
    with pytest.raises(InvalidRequest, match="does not exist .* --allow-missing=true"):
        add_source(home, "legal", "nas", str(tmp_path / "unmounted"))
    added = add_source(home, "legal", "nas", str(tmp_path / "unmounted"), allow_missing=True)
    assert not added.source.root_exists
    with pytest.raises(InvalidRequest, match="inside the kb"):
        add_source(home, "legal", "self", str(home.project_dir / "legal" / "cache"))


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a special file")
def test_add_refuses_what_is_neither_folder_nor_file(home, tmp_path):
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(InvalidRequest, match="neither a folder nor a file"):
        add_source(home, "legal", "pipe", str(tmp_path / "pipe"))


@pytest.mark.parametrize(("option", "pattern"), [("include", ""), ("exclude", "#old"),
                                                 ("exclude", "a\\")])
def test_add_refuses_a_pattern_that_cannot_be_used(home, docs, option, pattern):
    with pytest.raises(InvalidRequest, match=f"{option}: invalid pattern"):
        add_source(home, "legal", "x", str(docs), **{option: [pattern]})


def test_remote_kbs_have_no_sources(home, docs):
    home.new("factory", remote="https://rag.example.jp/v1/projects/3/mcp", token_env="T")
    with pytest.raises(InvalidRequest, match="managed by its server"):
        add_source(home, "factory", "x", str(docs))
    with pytest.raises(InvalidRequest, match="managed by its server"):
        list_sources(home, "factory")


# --- a dialect with credentials ----------------------------------------------------


def test_a_source_of_another_dialect(home, drive, monkeypatch):
    monkeypatch.setenv("DRIVE_SECRET", "s3cret")
    location = {"site": "example.test/sites/legal", "folder": "contracts/2026"}
    credentials = {"client_id": "app-1", "client_secret": "${DRIVE_SECRET}"}
    with pytest.raises(InvalidRequest, match="the drive service does not answer"):
        add_source(home, "legal", "contracts", dialect="drive", location=location,
                   credentials=credentials)
    added = add_source(home, "legal", "contracts", dialect="drive", location=location,
                       credentials=credentials, allow_missing=True)
    view = added.source
    assert (view.dialect, view.location, view.credentials) == ("drive", location, credentials)
    assert view.root == "site=example.test/sites/legal, folder=contracts/2026"
    assert not view.root_exists

    text = (home.kb_dir("legal") / "config.yaml").read_text(encoding="utf-8")
    assert ("  - id: contracts\n    dialect: drive\n    location:\n"
            "      site: example.test/sites/legal\n      folder: contracts/2026\n"
            "    credentials:\n      client_id: app-1\n"
            "      client_secret: ${DRIVE_SECRET}\n") in text
    assert home.load("legal").env_refs()[-1] == "DRIVE_SECRET"

    with pytest.raises(Conflict, match="already source 'contracts'"):
        add_source(home, "legal", "again", dialect="drive", location=location,
                   credentials=credentials, allow_missing=True)
    report = src.test_source(home, "legal", "contracts")
    assert not report.ok and report.root_kind == "missing"
    assert report.problems == ["the drive service does not answer"]
    assert "s3cret" not in report.model_dump_json() + text

    monkeypatch.delenv("DRIVE_SECRET")
    report = src.test_source(home, "legal", "contracts")
    assert not report.ok and report.root_kind == "other"
    assert "DRIVE_SECRET" in report.problems[0]


def test_a_secret_is_never_stored_as_a_value(home, drive):
    with pytest.raises(InvalidRequest, match="credentials.client_secret must be an "
                                             "environment variable reference"):
        add_source(home, "legal", "contracts", dialect="drive",
                   location={"site": "example.test"}, allow_missing=True,
                   credentials={"client_id": "app-1", "client_secret": "s3cret"})
    with pytest.raises(InvalidRequest, match="credentials of a drive source needs "
                                             "'client_id', 'client_secret'"):
        add_source(home, "legal", "contracts", dialect="drive",
                   location={"site": "example.test"}, allow_missing=True)
    assert "s3cret" not in (home.kb_dir("legal") / "config.yaml").read_text(encoding="utf-8")


# --- set ---------------------------------------------------------------------------


def test_set_patterns_and_document_counts(home, tmp_path):
    docs = tmp_path / "docs"
    write(docs, {"a.md": "# A\n\ntext\n"})
    add_source(home, "legal", "docs", str(docs))
    assert [s.documents for s in list_sources(home, "legal").sources] == [None]
    path = home.kb_dir("legal") / "config.yaml"
    path.write_text("# mine\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    result = update_source(home, "legal", "docs", exclude=["*.pdf"], include=["*.md", "*.pdf"])
    assert result.changed == ["include", "exclude"]
    source = home.load("legal").sources[0]
    assert (source.include, source.exclude) == (["*.md", "*.pdf"], ["*.pdf"])
    assert path.read_text(encoding="utf-8").startswith("# mine\n")
    assert update_source(home, "legal", "docs", exclude=["*.pdf"]).changed == []
    assert update_source(home, "legal", "docs", include=[]).source.include == []
    with pytest.raises(InvalidRequest, match="include: invalid pattern"):
        update_source(home, "legal", "docs", include=["#x"])
    with pytest.raises(NotFound):
        update_source(home, "legal", "nosuch", include=["*.md"])
    sync_kb(home, "legal", embedder=CharEmbedder())
    assert {s.id: s.documents for s in list_sources(home, "legal").sources} == {"docs": 1}


def test_set_location(home, docs, tmp_path):
    add_source(home, "legal", "kitei", str(docs), exclude=["old.*"])
    add_source(home, "legal", "other", str(tmp_path / "other"), allow_missing=True)
    moved = update_source(home, "legal", "kitei", location={"path": f"file://{docs}/sub"})
    assert moved.changed == ["location"]
    assert moved.source.location == {"path": str((docs / "sub").resolve())}
    assert moved.source.exclude == ["old.*"] and moved.source.root_exists
    assert home.load("legal").sources[0].location == moved.source.location
    assert update_source(home, "legal", "kitei",
                         location={"path": str(docs / "sub")}).changed == []

    missing = update_source(home, "legal", "kitei", location={"path": str(tmp_path / "gone")})
    assert not missing.source.root_exists
    with pytest.raises(Conflict, match="already source 'other'"):
        update_source(home, "legal", "kitei", location={"path": str(tmp_path / "other")})
    with pytest.raises(InvalidRequest, match="inside the kb"):
        update_source(home, "legal", "kitei", location={"path": str(home.kb_dir("legal"))})
    with pytest.raises(InvalidRequest, match="no key 'uri'"):
        update_source(home, "legal", "kitei", location={"uri": "file:///srv"})
    with pytest.raises(InvalidRequest, match="it takes none"):
        update_source(home, "legal", "kitei", credentials={"token": "${T}"})
    assert update_source(home, "legal", "kitei", credentials={}).changed == []
    overlapping = update_source(home, "legal", "kitei",
                                location={"path": str(tmp_path / "other" / "sub")})
    assert any("overlaps source 'other'" in w for w in overlapping.warnings)


def test_set_credentials(home, drive):
    add_source(home, "legal", "contracts", dialect="drive", allow_missing=True,
               location={"site": "example.test"},
               credentials={"client_id": "app-1", "client_secret": "${DRIVE_SECRET}"})
    changed = update_source(home, "legal", "contracts",
                            credentials={"client_id": "app-2", "client_secret": "${OTHER}"})
    assert changed.changed == ["credentials"]
    assert changed.source.credentials == {"client_id": "app-2", "client_secret": "${OTHER}"}
    assert changed.source.location == {"site": "example.test"}
    with pytest.raises(InvalidRequest, match="needs 'client_secret'"):
        update_source(home, "legal", "contracts", credentials={"client_id": "app-2"})
    with pytest.raises(InvalidRequest, match="environment variable reference"):
        update_source(home, "legal", "contracts",
                      credentials={"client_id": "app-2", "client_secret": "s3cret"})


# --- remove ------------------------------------------------------------------------


def test_remove(home, docs):
    add_source(home, "legal", "kitei", str(docs))
    removed = remove_source(home, "legal", "kitei")
    assert removed.source == "kitei" and removed.documents_removed is None
    assert removed.root == str(docs.resolve())
    assert list_sources(home, "legal").sources == []
    assert (docs / "就業規則.txt").exists()
    with pytest.raises(NotFound):
        remove_source(home, "legal", "kitei")


# --- test --------------------------------------------------------------------------


def test_test_reports_what_a_sync_would_see(home, docs):
    add_source(home, "legal", "kitei", str(docs), exclude=["old.*"])
    report = src.test_source(home, "legal", "kitei", sample=2)
    assert report.ok and report.root_kind == "directory"
    assert (report.dialect, report.location) == ("local_folder", {"path": str(docs.resolve())})
    assert report.files_matched == 3
    assert report.by_extension == {".txt": 1, ".pdf": 1, ".pptx": 1}
    assert report.supported_files == 3 and report.unsupported_files == 0
    assert report.excluded == 4  # old.xls, ~$lock.docx, and the folders .git and node_modules
    assert report.bytes_matched == 1 + 2 + 3
    assert report.sample == ["就業規則.txt", "sub/report.PDF"]


def test_test_include(home, docs):
    add_source(home, "legal", "pdfs", str(docs), include=["*.pdf"])
    report = src.test_source(home, "legal", "pdfs")
    assert report.files_matched == 1 and report.not_included == 3
    assert report.sample == ["sub/report.PDF"]


def test_test_flags_unsupported_types_and_skips_symlinks(home, docs):
    (docs / "archive.zip").write_text("x", encoding="utf-8")
    (docs / "legacy.doc").write_text("x", encoding="utf-8")
    os.symlink(docs / "就業規則.txt", docs / "link.txt")
    add_source(home, "legal", "kitei", str(docs))
    report = src.test_source(home, "legal", "kitei")
    assert report.unsupported_files == 2  # archive.zip, legacy.doc
    assert report.symlinks_skipped == 1
    assert any("cannot extract (.doc, .zip)" in p for p in report.problems)


def test_tabular_files_are_supported(home, tmp_path):
    root = tmp_path / "tables"
    root.mkdir()
    for name in ("見積.csv", "export.tsv", "売上.xlsx", "old.xls", "big.xlsb", "macro.xlsm"):
        (root / name).write_text("x", encoding="utf-8")
    add_source(home, "legal", "tables", str(root))
    report = src.test_source(home, "legal", "tables")
    assert report.files_matched == 6 and report.supported_files == 6


def test_text_files_are_found_by_their_bytes(home, tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "main.py").write_text("print('hi')\n", encoding="utf-8")
    (root / "Makefile").write_text("all:\n\techo hi\n", encoding="utf-8")
    (root / "notes.rtf").write_text("{\\rtf1 x}", encoding="utf-8")
    (root / "blob.dat").write_bytes(b"\x00\x01" * 50)
    (root / "logo.svg").write_text("<svg/>", encoding="utf-8")
    (root / "core").write_bytes(b"\x00\x01" * 50)
    add_source(home, "legal", "repo", str(root))
    report = src.test_source(home, "legal", "repo")
    assert report.supported_files == 3 and report.unsupported_files == 3
    assert any("cannot extract ((none), .dat, .svg)" in p for p in report.problems)


def test_test_reports_what_could_not_be_read(home, docs, monkeypatch):
    real = os.scandir

    def scandir(path):
        if str(path).endswith("deeper"):
            raise PermissionError(13, "Permission denied")
        return real(path)

    add_source(home, "legal", "kitei", str(docs))
    monkeypatch.setattr(os, "scandir", scandir)
    report = src.test_source(home, "legal", "kitei")
    assert report.ok and report.files_matched == 3
    assert [(e.path, e.error) for e in report.errors] == [("sub/deeper", "Permission denied")]
    assert report.errors_total == 1
    assert "1 path could not be read" in report.problems


def test_test_missing_root_is_not_ok(home, tmp_path):
    add_source(home, "legal", "nas", str(tmp_path / "gone"), allow_missing=True)
    report = src.test_source(home, "legal", "nas")
    assert not report.ok and report.root_kind == "missing"
    assert "does not exist" in report.problems[0]


def test_test_a_single_file(home, docs):
    add_source(home, "legal", "one", str(docs / "就業規則.txt"))
    report = src.test_source(home, "legal", "one")
    assert report.root_kind == "file" and report.files_matched == 1
    assert report.sample == ["就業規則.txt"]


# --- the pattern rules, as a sync applies them -------------------------------------


def test_secrets_and_generated_files_are_always_left_out(home, tmp_path):
    root = tmp_path / "project"
    write(root, {rel: "x" for rel in (
        ".env", ".env.local", "certs/server.pem", ".ssh/id_rsa", ".aws/credentials",
        "package-lock.json", "web/app.min.js", ".venv/lib/site.py", "Cargo.lock",
        "deep/down/.git/config", "deep/node_modules/pkg/readme.md", "README.md")})
    add_source(home, "legal", "project", str(root))
    report = src.test_source(home, "legal", "project")
    assert report.files_matched == 1 and report.sample == ["README.md"]
    assert src.builtin_excluded(".env") and not src.builtin_excluded("env.md")
    assert src.builtin_excluded("a/b/.ssh/id_rsa") and src.builtin_excluded("x/y/Cargo.lock")


def test_no_pattern_of_a_source_brings_back_a_built_in_exclude(home, tmp_path):
    root = tmp_path / "project"
    write(root, {".env": "SECRET=1", ".git/config": "[core]", "certs/server.pem": "x",
                 "notes.md": "# Notes\n\ntext\n"})
    add_source(home, "legal", "project", str(root),
               exclude=["!.env", "!.git/", "!.git", "!*.pem", "!config"])
    assert src.test_source(home, "legal", "project").sample == ["notes.md"]
    sync_kb(home, "legal", embedder=CharEmbedder())
    assert synced_paths(home) == ["notes.md"]


def test_excluded_folders_are_not_walked(home, docs, monkeypatch):
    add_source(home, "legal", "kitei", str(docs), exclude=["deeper/"])
    walked = []
    real = os.scandir

    def scandir(path):
        if os.fspath(path).startswith(str(docs)):
            walked.append(os.path.relpath(path, docs))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    events: list[dict] = []
    report = sync_kb(home, "legal", dry_run=True, progress=events.append)
    assert sorted(e["path"] for e in events if e["event"] == "document") == [
        "old.xls", "sub/report.PDF", "就業規則.txt"]
    assert report.sources[0].files == 3 and report.sources[0].complete
    assert sorted(set(walked)) == [".", "sub"]


def test_only_the_top_level(home, docs):
    add_source(home, "legal", "flat", str(docs), exclude=["*/"])
    report = src.test_source(home, "legal", "flat")
    assert sorted(report.sample) == ["old.xls", "就業規則.txt"]


def test_a_pattern_without_a_slash_matches_at_any_depth(home, tmp_path):
    root = tmp_path / "notes"
    write(root, {name: f"# {name}\n\ntext\n" for name in (
        "a.md", "draft.md", "x/b.md", "x/draft.md", "x/y/c.md", "x/y/draft.md", "tmp/d.md",
        "x/tmp/e.md")})
    add_source(home, "legal", "notes", str(root), exclude=["draft.md", "/tmp"])
    sync_kb(home, "legal", embedder=CharEmbedder())
    assert synced_paths(home) == ["a.md", "x/b.md", "x/tmp/e.md", "x/y/c.md"]


def test_a_changed_pattern_takes_effect_at_the_next_sync(home, tmp_path):
    root = tmp_path / "notes"
    write(root, {name: f"# {name}\n\ntext about {name}\n" for name in (
        "a.md", "drafts/b.md", "drafts/final.md", "c.txt")})
    add_source(home, "legal", "notes", str(root))
    sync_kb(home, "legal", embedder=CharEmbedder())
    assert synced_paths(home) == ["a.md", "c.txt", "drafts/b.md", "drafts/final.md"]

    update_source(home, "legal", "notes", exclude=["drafts/*", "!drafts/final.md"])
    report = sync_kb(home, "legal", embedder=CharEmbedder())
    assert report.counts.removed == 1
    assert synced_paths(home) == ["a.md", "c.txt", "drafts/final.md"]

    update_source(home, "legal", "notes", exclude=[], include=["*.md"])
    report = sync_kb(home, "legal", embedder=CharEmbedder())
    assert (report.counts.added, report.counts.removed) == (1, 1)
    assert synced_paths(home) == ["a.md", "drafts/b.md", "drafts/final.md"]


def test_the_smart_rag_home_inside_a_source_is_never_entered(tmp_path):
    root = tmp_path / "share"
    home = Home(root / "tools [x] #1" / "smartrag home")
    home.new("legal")
    write(root, {"a.md": "# A\n\ntext\n", "tools [x] #1/b.md": "# B\n\ntext\n"})
    added = add_source(home, "legal", "share", str(root))
    assert any("is inside this source" in w for w in added.warnings)
    assert src.test_source(home, "legal", "share").sample == ["a.md", "tools [x] #1/b.md"]
    sync_kb(home, "legal", embedder=CharEmbedder())
    assert synced_paths(home) == ["a.md", "tools [x] #1/b.md"]


def test_a_single_file_source_syncs(home, docs, tmp_path):
    write(tmp_path, {"one.md": "# One\n\ntext\n"})
    add_source(home, "legal", "one", str(tmp_path / "one.md"))
    sync_kb(home, "legal", embedder=CharEmbedder())
    assert synced_paths(home, "one") == ["one.md"]
