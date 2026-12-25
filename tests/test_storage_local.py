"""The local folder dialect, and the registry it is found in."""

from __future__ import annotations

import os

import pytest

from smartrag.core.util.storage import (
    LOCAL_FOLDER,
    AccessDenied,
    Dialect,
    ObjectNotFound,
    PatternError,
    Setting,
    SettingsError,
    SourceUnavailable,
    api,
    dialect_names,
    get_dialect,
    open_source,
    register,
)

FILES = {
    "a.txt": "a",
    "b.PDF": "bb",
    "sub/c.md": "ccc",
    "sub/deep/d.txt": "dddd",
    "drafts/x.txt": "x",
    "drafts/final.pdf": "final",
    ".git/config": "[core]",
}


def write(root, files):
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "docs"
    write(root, FILES)
    return root


@pytest.fixture
def source(root):
    return open_source("local_folder", {"path": str(root)})


class Stored:
    def __init__(self, tags=None):
        self.records = dict(tags or {})

    def tags(self):
        return list(self.records.items())

    def apply(self, delta):
        """Store what a delta reports, as a sync would."""
        for entry in delta.entries():
            if entry.kind == "deleted":
                del self.records[entry.key]
            else:
                self.records[entry.key] = entry.entry.content_tag


def keys(listing, kind=None):
    return [e.key for e in listing.entries() if kind is None or e.kind == kind]


def changes(delta):
    return [(e.kind, e.key) for e in delta.entries()]


def scanned(monkeypatch, root, fail=()):
    """Record the folders a walk reads, by key; fail on those named in `fail`."""
    seen = []
    real = os.scandir

    def scandir(path):
        key = os.path.relpath(path, root).replace(os.sep, "/")
        seen.append(key)
        if key in fail:
            raise PermissionError(13, "Permission denied")
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    return seen


# --- open --------------------------------------------------------------------------


def test_open_a_folder(source, root):
    assert source.root_key == "."
    assert source.root_kind == "folder"
    assert source.root == root
    source.close()


def test_a_missing_root_is_an_unavailable_source(tmp_path):
    with pytest.raises(SourceUnavailable, match="does not exist"):
        open_source("local_folder", {"path": str(tmp_path / "not-mounted")})


def test_a_root_that_cannot_be_read(root, monkeypatch):
    scanned(monkeypatch, root, fail=["."])
    with pytest.raises(AccessDenied):
        open_source("local_folder", {"path": str(root)})


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a special file")
def test_a_root_that_is_neither_folder_nor_file(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(SettingsError, match="neither a folder nor a file"):
        open_source("local_folder", {"path": str(tmp_path / "pipe")})


@pytest.mark.parametrize(("location", "credentials", "message"), [
    ({"path": "docs"}, None, "absolute"),
    ({}, None, "needs 'path'"),
    ({"path": ""}, None, "not empty"),
    ({"path": "/srv", "uri": "file:///srv"}, None, "no key 'uri': it takes path"),
    ({"path": "/srv"}, {"token": "${TOKEN}"}, "no key 'token': it takes none"),
])
def test_settings_the_dialect_does_not_accept(location, credentials, message):
    with pytest.raises(SettingsError, match=message):
        open_source("local_folder", location, credentials)


def test_a_location_is_stored_as_a_plain_absolute_path(tmp_path, monkeypatch):
    normalized = LOCAL_FOLDER.normalized
    folder = tmp_path / "規程 2026"
    plain = {"path": str(folder.resolve())}
    assert normalized({"path": str(folder)}) == plain
    assert normalized({"path": f"{folder}/sub/../"}) == plain
    assert normalized({"path": "file://" + folder.resolve().as_posix()}) == plain
    assert normalized({"path": "FILE://localhost" + folder.resolve().as_posix()}) == plain
    assert normalized({"path": "file://" + folder.resolve().as_posix().replace(" ", "%20")}) \
        == plain
    monkeypatch.chdir(tmp_path)
    assert normalized({"path": "規程 2026"}) == plain
    monkeypatch.setenv("HOME", str(tmp_path))
    assert normalized({"path": "~/規程 2026"}) == plain
    assert normalized({"path": "${DOCS}/sub"}) == {"path": "${DOCS}/sub"}
    for refused in ("", "  ", "s3://bucket/docs", "https://example.test/docs"):
        with pytest.raises(SettingsError):
            normalized({"path": refused})


def test_a_dialect_without_a_rule_stores_the_location_as_given():
    plain = Dialect(name="plain", open=LOCAL_FOLDER.open, location=(Setting("folder"),))
    assert plain.normalized({"folder": "a/../b"}) == {"folder": "a/../b"}


# --- list_object -------------------------------------------------------------------


def test_one_level(source, root):
    entries = list(source.list_object(".").entries())
    assert [(e.key, e.kind) for e in entries] == [
        (".git", "folder"), ("a.txt", "file"), ("b.PDF", "file"), ("drafts", "folder"),
        ("sub", "folder")]
    file = entries[2]
    info = (root / "b.PDF").stat()
    assert (file.parent_key, file.name, file.path) == (".", "b.PDF", "b.PDF")
    assert (file.size, file.modified_ns) == (2, info.st_mtime_ns)
    assert file.content_tag == f"2:{info.st_mtime_ns}"
    folder = entries[4]
    assert (folder.parent_key, folder.name, folder.path) == (".", "sub", "sub")
    assert (folder.size, folder.content_tag) == (None, None)
    assert folder.modified_ns == (root / "sub").stat().st_mtime_ns


def test_the_whole_tree(source):
    listing = source.list_object(".", recursive=True)
    entries = list(listing.entries())
    assert [e.key for e in entries] == [
        ".git", "a.txt", "b.PDF", "drafts", "sub",
        ".git/config",
        "drafts/final.pdf", "drafts/x.txt",
        "sub/c.md", "sub/deep",
        "sub/deep/d.txt"]
    deepest = entries[-1]
    assert (deepest.parent_key, deepest.name, deepest.path) == ("sub/deep", "d.txt",
                                                                "sub/deep/d.txt")
    outcome = listing.outcome
    assert outcome.complete
    assert (outcome.errors_total, outcome.excluded, outcome.skipped) == (0, 0, 0)


def test_a_folder_below_the_root(source):
    assert keys(source.list_object("sub")) == ["sub/c.md", "sub/deep"]
    assert keys(source.list_object("sub", recursive=True)) == [
        "sub/c.md", "sub/deep", "sub/deep/d.txt"]


@pytest.mark.parametrize("key", ["a.txt", "missing", "../docs", "sub/../sub", "/etc", ""])
def test_a_key_that_is_not_a_folder_of_the_source(source, key):
    with pytest.raises(ObjectNotFound):
        source.list_object(key)


def test_pages(source):
    listing = source.list_object(".", recursive=True, page_size=4)
    with pytest.raises(RuntimeError):
        _ = listing.outcome
    pages = list(listing)
    assert [len(page) for page in pages] == [4, 4, 3]
    assert listing.outcome.complete
    with pytest.raises(ValueError, match="page_size"):
        source.list_object(".", page_size=0)


def test_symbolic_links_are_skipped(source, root, tmp_path):
    outside = tmp_path / "outside"
    write(outside, {"secret.txt": "s"})
    (root / "link-to-file.txt").symlink_to(root / "a.txt")
    (root / "link-to-folder").symlink_to(root / "sub", target_is_directory=True)
    (root / "link-outside").symlink_to(outside, target_is_directory=True)
    (root / "loop").symlink_to(root, target_is_directory=True)
    listing = source.list_object(".", recursive=True)
    assert len(keys(listing)) == 11
    assert listing.outcome.skipped == 4
    assert listing.outcome.complete


def test_an_excluded_folder_is_not_entered(source, root, monkeypatch):
    seen = scanned(monkeypatch, root)
    listing = source.list_object(".", recursive=True, exclude=["drafts/", ".git"])
    assert keys(listing, "file") == ["a.txt", "b.PDF", "sub/c.md", "sub/deep/d.txt"]
    assert sorted(seen) == [".", "sub", "sub/deep"]
    assert listing.outcome.excluded == 2


def test_exclude(source):
    def files(*exclude):
        return keys(source.list_object(".", recursive=True, exclude=exclude), "file")

    assert files("*.txt") == ["b.PDF", ".git/config", "drafts/final.pdf", "sub/c.md"]
    assert files("*.pdf", ".git") == ["a.txt", "drafts/x.txt", "sub/c.md", "sub/deep/d.txt"]
    assert files("/sub/deep/", ".git", "drafts") == ["a.txt", "b.PDF", "sub/c.md"]
    assert files(".git", "drafts/", "!drafts/final.pdf") == [
        "a.txt", "b.PDF", "sub/c.md", "sub/deep/d.txt"]
    assert files(".git", "drafts/*", "!drafts/final.pdf") == [
        "a.txt", "b.PDF", "drafts/final.pdf", "sub/c.md", "sub/deep/d.txt"]


def test_an_excluded_folder_lists_nothing(source):
    for key in ("drafts", "sub/deep"):
        listing = source.list_object(key, recursive=True, exclude=["drafts/", "/sub/"])
        assert keys(listing) == []
        assert listing.outcome.excluded == 1
        assert listing.outcome.complete


def test_patterns_listed_last_cannot_be_taken_back(source):
    listing = source.list_object(".", recursive=True, exclude=["!.git", "!config", ".git/"])
    assert ".git/config" not in keys(listing)


def test_only_the_top_level(source):
    listing = source.list_object(".", recursive=True, exclude=["*/"])
    assert keys(listing) == ["a.txt", "b.PDF"]
    assert listing.outcome.excluded == 3


def test_include_decides_on_files_only(source, root, monkeypatch):
    seen = scanned(monkeypatch, root)
    listing = source.list_object(".", recursive=True, include=["*.pdf"])
    assert keys(listing, "file") == ["b.PDF", "drafts/final.pdf"]
    assert keys(source.list_object(".", include=["*.pdf"]), "folder") == [".git", "drafts", "sub"]
    assert "sub/deep" in seen
    assert listing.outcome.not_included == 5
    under_one_folder = source.list_object(".", recursive=True, include=["/sub/"])
    assert keys(under_one_folder, "file") == ["sub/c.md", "sub/deep/d.txt"]


def test_include_and_exclude_together(source):
    listing = source.list_object(".", recursive=True, include=["*.txt", "*.md"],
                                 exclude=["drafts/"])
    assert keys(listing, "file") == ["a.txt", "sub/c.md", "sub/deep/d.txt"]


def test_a_pattern_that_cannot_be_used_fails_at_the_call(source):
    with pytest.raises(PatternError):
        source.list_object(".", exclude=["#old"])
    with pytest.raises(PatternError):
        source.list_delta("0", Stored(), include=[""])


def test_a_folder_that_cannot_be_read(source, root, monkeypatch):
    scanned(monkeypatch, root, fail=["sub/deep"])
    listing = source.list_object(".", recursive=True)
    assert keys(listing, "file") == ["a.txt", "b.PDF", ".git/config", "drafts/final.pdf",
                                    "drafts/x.txt", "sub/c.md"]
    outcome = listing.outcome
    assert not outcome.complete
    assert [(p.key, p.reason) for p in outcome.errors] == [("sub/deep", "Permission denied")]


def test_the_root_cannot_be_read_any_more(source, root, monkeypatch):
    scanned(monkeypatch, root, fail=["."])
    with pytest.raises(AccessDenied):
        list(source.list_object(".", recursive=True))


def test_the_root_went_away(source, root):
    root.rename(root.with_name("moved"))
    with pytest.raises(SourceUnavailable, match="not mounted"):
        list(source.list_object(".", recursive=True))
    with pytest.raises(SourceUnavailable):
        list(source.list_delta("0", Stored({"a.txt": "1:1"})))


def test_a_name_that_is_not_unicode(source, root):
    try:
        with open(os.fsencode(root) + b"/bad-\xff.txt", "wb") as handle:
            handle.write(b"x")
    except OSError:
        pytest.skip("this file system refuses such a name")
    listing = source.list_object(".")
    assert "a.txt" in keys(listing)
    outcome = listing.outcome
    assert not outcome.complete
    assert outcome.errors[0].reason == "the name is not valid Unicode text"
    outcome.errors[0].key.encode("utf-8")


# --- list_delta --------------------------------------------------------------------


def test_the_first_delta_lists_every_file(source):
    delta = source.list_delta("0", Stored())
    assert sorted(changes(delta)) == sorted(("new", key) for key in FILES)
    assert delta.token == "0"
    assert delta.complete


def test_nothing_changed(source):
    stored = Stored()
    stored.apply(source.list_delta("0", stored))
    delta = source.list_delta("0", stored)
    assert changes(delta) == []
    assert delta.token == "0"


def test_changes_between_two_deltas(source, root):
    stored = Stored()
    stored.apply(source.list_delta("0", stored))

    (root / "sub" / "new.txt").write_text("new", encoding="utf-8")
    (root / "a.txt").write_text("longer than before", encoding="utf-8")
    before = (root / "b.PDF").stat()
    os.utime(root / "b.PDF", ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    (root / "drafts" / "x.txt").unlink()
    (root / "sub" / "c.md").rename(root / "sub" / "renamed.md")

    delta = source.list_delta("0", stored)
    found = changes(delta)
    assert sorted(found) == [
        ("deleted", "drafts/x.txt"), ("deleted", "sub/c.md"),
        ("modified", "a.txt"), ("modified", "b.PDF"),
        ("new", "sub/new.txt"), ("new", "sub/renamed.md")]
    assert [kind for kind, _ in found][-2:] == ["deleted", "deleted"]
    assert delta.complete


def test_the_token_is_not_read(source):
    assert sorted(changes(source.list_delta("anything", Stored()))) == sorted(
        ("new", key) for key in FILES)


def test_a_changed_pattern_takes_effect_in_both_directions(source):
    stored = Stored()
    stored.apply(source.list_delta("0", stored))

    narrowed = source.list_delta("0", stored, exclude=["drafts/"])
    assert changes(narrowed) == [("deleted", "drafts/final.pdf"), ("deleted", "drafts/x.txt")]
    stored = Stored({k: v for k, v in stored.records.items() if not k.startswith("drafts/")})

    assert changes(source.list_delta("0", stored, exclude=["drafts/"])) == []
    widened = source.list_delta("0", stored)
    assert changes(widened) == [("new", "drafts/final.pdf"), ("new", "drafts/x.txt")]

    only_pdf = source.list_delta("0", stored, include=["*.pdf"])
    assert sorted(changes(only_pdf)) == [
        ("deleted", ".git/config"), ("deleted", "a.txt"), ("deleted", "sub/c.md"),
        ("deleted", "sub/deep/d.txt"), ("new", "drafts/final.pdf")]


def test_nothing_is_deleted_when_a_folder_could_not_be_read(source, root, monkeypatch):
    stored = Stored()
    stored.apply(source.list_delta("0", stored))
    (root / "a.txt").unlink()
    (root / "new.txt").write_text("n", encoding="utf-8")
    scanned(monkeypatch, root, fail=["sub"])

    delta = source.list_delta("0", stored)
    assert changes(delta) == [("new", "new.txt")]
    outcome = delta.outcome
    assert not delta.complete
    assert outcome.unseen == 3
    assert [p.key for p in outcome.listing.errors] == ["sub"]


def test_delta_pages(source):
    delta = source.list_delta("0", Stored(), page_size=3)
    assert [len(page) for page in delta] == [3, 3, 1]


# --- get_object_attributes ---------------------------------------------------------


def test_attributes_are_those_of_a_listing(source):
    listed = {e.key: e for e in source.list_object(".", recursive=True).entries()}
    for key in ("a.txt", "sub", "sub/deep/d.txt"):
        assert source.get_object_attributes(key) == listed[key]


def test_attributes_of_the_root(source, root):
    entry = source.get_object_attributes(".")
    assert (entry.key, entry.parent_key, entry.name, entry.kind) == (".", None, "docs", "folder")
    assert entry.path == "."


def test_attributes_of_what_is_not_an_object(source, root):
    (root / "link.txt").symlink_to(root / "a.txt")
    for key in ("missing.txt", "link.txt", "../docs/a.txt", "sub/../a.txt", "a.txt/x"):
        with pytest.raises(ObjectNotFound):
            source.get_object_attributes(key)


# --- read_object -------------------------------------------------------------------


def test_read_a_file(source, root):
    with source.read_object("sub/deep/d.txt") as content:
        assert content.read() == b"dddd"
        assert content.read() == b""
        assert content.size == 4
        assert content.local_path == root / "sub" / "deep" / "d.txt"
        assert content.content_tag == source.get_object_attributes("sub/deep/d.txt").content_tag


def test_read_a_range(source):
    with source.read_object("drafts/final.pdf", byte_range=(1, 3)) as content:
        assert content.read(2) == b"in"
        assert content.read() == b"a"
        assert content.read() == b""
        assert content.size == 5
    with source.read_object("a.txt", byte_range=(0, 8192)) as content:
        assert content.read() == b"a"
    with pytest.raises(ValueError, match="byte_range"):
        source.read_object("a.txt", byte_range=(-1, 4))


def test_the_tag_is_of_what_is_read(source, root):
    listed = source.get_object_attributes("a.txt").content_tag
    (root / "a.txt").write_text("changed since the listing", encoding="utf-8")
    with source.read_object("a.txt") as content:
        assert content.content_tag != listed
        assert content.content_tag == source.get_object_attributes("a.txt").content_tag


@pytest.mark.parametrize("key", [".", "sub", "missing.txt", "", "sub//c.md", "./a.txt",
                                 "../outside/secret.txt", "sub/../../outside/secret.txt",
                                 "a.txt\0"])
def test_read_what_is_not_a_file_of_the_source(source, tmp_path, key):
    write(tmp_path / "outside", {"secret.txt": "s"})
    with pytest.raises(ObjectNotFound):
        source.read_object(key)


def test_a_key_never_leaves_the_root(source, root, tmp_path):
    outside = tmp_path / "outside"
    write(outside, {"secret.txt": "s"})
    (root / "way-out").symlink_to(outside, target_is_directory=True)
    (root / "secret-link.txt").symlink_to(outside / "secret.txt")
    with pytest.raises(ObjectNotFound, match="not inside"):
        source.read_object("way-out/secret.txt")
    with pytest.raises(ObjectNotFound):
        source.read_object("secret-link.txt")
    with pytest.raises(ObjectNotFound):
        source.read_object(str(outside / "secret.txt"))


# --- a source that is one file -----------------------------------------------------


@pytest.fixture
def one_file(root):
    return open_source("local_folder", {"path": str(root / "sub" / "c.md")})


def test_a_one_file_source(one_file, root):
    assert one_file.root_kind == "file"
    listing = one_file.list_object(".", recursive=True)
    (entry,) = listing.entries()
    info = (root / "sub" / "c.md").stat()
    assert (entry.key, entry.parent_key, entry.name, entry.kind) == ("c.md", ".", "c.md", "file")
    assert entry.content_tag == f"3:{info.st_mtime_ns}"
    assert listing.outcome.complete
    assert one_file.get_object_attributes("c.md") == entry
    assert one_file.get_object_attributes(".").kind == "folder"
    with one_file.read_object("c.md") as content:
        assert content.read() == b"ccc"
    for key in (".", "deep/d.txt", "../a.txt"):
        with pytest.raises(ObjectNotFound):
            one_file.read_object(key)


def test_patterns_on_a_one_file_source(one_file):
    assert keys(one_file.list_object(".", exclude=["*.md"])) == []
    assert keys(one_file.list_object(".", include=["*.pdf"])) == []
    assert keys(one_file.list_object(".", include=["*.MD"])) == ["c.md"]


def test_delta_of_a_one_file_source(one_file, root):
    stored = Stored()
    first = one_file.list_delta("0", stored)
    stored.apply(first)
    assert stored.records.keys() == {"c.md"}
    assert changes(one_file.list_delta("0", stored)) == []
    (root / "sub" / "c.md").write_text("a longer text", encoding="utf-8")
    assert changes(one_file.list_delta("0", stored)) == [("modified", "c.md")]
    (root / "sub" / "c.md").unlink()
    with pytest.raises(SourceUnavailable):
        list(one_file.list_delta("0", stored))


# --- the registry ------------------------------------------------------------------


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(api, "_DIALECTS", dict(api._DIALECTS))


def test_local_folder_is_registered():
    assert "local_folder" in dialect_names()
    assert get_dialect("local_folder") is LOCAL_FOLDER
    assert [(s.name, s.required, s.secret) for s in LOCAL_FOLDER.location] == [
        ("path", True, False)]
    assert LOCAL_FOLDER.credentials == ()


def test_an_unknown_dialect_names_those_that_exist():
    with pytest.raises(SettingsError, match="unknown dialect 'sharepoint'; available: .*local_folder"):
        open_source("sharepoint", {"site": "example"})


def test_another_dialect_is_added_with_register(registry, source):
    opened = []

    def open_drive(location, credentials):
        opened.append((dict(location), dict(credentials)))
        return source

    drive = Dialect(name="drive", open=open_drive,
                    location=(Setting("folder"), Setting("library", required=False)),
                    credentials=(Setting("client_id"), Setting("client_secret", secret=True)))
    register(drive)
    register(drive)
    assert dialect_names() == ["drive", "local_folder"]

    credentials = {"client_id": "app", "client_secret": "s3cret"}
    assert open_source("drive", {"folder": "contracts"}, credentials) is source
    assert opened == [({"folder": "contracts"}, credentials)]
    with pytest.raises(SettingsError, match="credentials of a drive source needs 'client_id'"):
        open_source("drive", {"folder": "contracts"})
    with pytest.raises(SettingsError, match="no key 'site': it takes folder, library"):
        open_source("drive", {"folder": "contracts", "site": "x"}, credentials)
    with pytest.raises(SettingsError, match="'library' must be text"):
        open_source("drive", {"folder": "contracts", "library": 3}, credentials)


def test_a_name_is_registered_once(registry):
    with pytest.raises(ValueError, match="already registered"):
        register(Dialect(name="local_folder", open=LOCAL_FOLDER.open, location=()))


@pytest.mark.parametrize("name", ["", "Drive", "share-point", "9lives", "a b"])
def test_a_dialect_name(name):
    with pytest.raises(ValueError, match="invalid dialect name"):
        Dialect(name=name, open=LOCAL_FOLDER.open, location=())
