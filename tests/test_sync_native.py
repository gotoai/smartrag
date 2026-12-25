"""`kb sync` on a storage that keeps a change log and names objects by id."""

from __future__ import annotations

import json
import sqlite3

import pytest

from smartrag.core.errors import InvalidRequest
from smartrag.core.indexing.reindex import reindex
from smartrag.core.indexing.sync import sync_kb
from smartrag.core.kb.sources import test_source as try_source
from smartrag.core.kb.tree import FolderTree
from smartrag.core.operations import (
    Home,
    add_source,
    read_chunk,
    remove_source,
    search_kb,
    update_source,
)
from smartrag.core.search.models import SearchFilter
from smartrag.core.util.storage import api, register
from tests.native_drive import ROOT, Drive, dialect
from tests.test_sync import FailsAfter, FakeEmbedder


@pytest.fixture
def drives(monkeypatch):
    monkeypatch.setattr(api, "_DIALECTS", dict(api._DIALECTS))
    monkeypatch.setenv("DRIVE_SECRET", "right")
    drives = {"main": Drive(), "other": Drive()}
    register(dialect(drives))
    return drives


@pytest.fixture
def drive(drives):
    return drives["main"]


@pytest.fixture
def keys(drive):
    """policies/leave.md, policies/travel/trips.md, readme.md"""
    policies = drive.add("policies")
    travel = drive.add("travel", parent=policies)
    return {
        "policies": policies, "travel": travel,
        "leave": drive.add("leave.md", "# Leave\n\nHoliday rules for staff.\n", policies),
        "trips": drive.add("trips.md", "# Trips\n\nTravel expenses.\n", travel),
        "readme": drive.add("readme.md", "# Read me\n\nAn overview.\n"),
    }


@pytest.fixture
def home(tmp_path, drives, keys):
    home = Home(tmp_path / "home")
    home.new("legal")
    add_source(home, "legal", "drive", dialect="test_drive", location={"site": "main"},
               credentials={"secret": "${DRIVE_SECRET}"})
    return home


def sync(home, embedder=None, **options):
    return sync_kb(home, "legal", embedder=embedder or FakeEmbedder(), **options)


def query(home, sql):
    db = sqlite3.connect(home.project_dir / "legal" / "index.db")
    try:
        return db.execute(sql).fetchall()
    finally:
        db.close()


def paths(home):
    return [row[0] for row in query(home, "SELECT path FROM documents ORDER BY path")]


def token(home):
    return query(home, "SELECT delta_token FROM source_state")[0][0]


def found(home, text, **options):
    return [hit.citation.path for hit in
            search_kb(home, "legal", text, search_mode="keyword", **options).results]


def changed(report):
    return {name: n for name, n in report.counts.model_dump().items() if n}


# --- the first sync, the token -----------------------------------------------------


def test_the_first_sync_takes_everything_and_keeps_the_token(home, drive, keys):
    report = sync(home)
    assert changed(report) == {"added": 3} and report.sources[0].files == 3
    assert report.sources[0].root == "main"
    assert paths(home) == ["policies/leave.md", "policies/travel/trips.md", "readme.md"]
    assert drive.tokens == ["0"] and token(home) == "log-5"
    assert sorted(query(home, "SELECT folder_key, parent_key, name FROM folders")) == [
        (keys["policies"], ROOT, "policies"), (keys["travel"], keys["policies"], "travel")]
    row = query(home, "SELECT object_key, parent_key, name, content_tag FROM documents "
                      "WHERE name = 'trips.md'")
    assert row == [(keys["trips"], keys["travel"], "trips.md", "c1")]


def test_later_syncs_ask_from_the_stored_token(home, drive, keys):
    sync(home)
    drive.reads.clear()
    assert changed(sync(home)) == {"unchanged": 3}
    drive.write(keys["leave"], "# Leave\n\nParental leave.\n")
    new = drive.add("notes.md", "# Notes\n\nMinutes.\n", keys["travel"])
    drive.delete(keys["readme"])
    report = sync(home)
    assert changed(report) == {"added": 1, "updated": 1, "removed": 1, "unchanged": 1}
    assert report.sources[0].files == 3
    assert drive.tokens == ["0", "log-5", "log-5"] and token(home) == "log-8"
    assert sorted(drive.reads) == sorted([keys["leave"], new])
    assert paths(home) == ["policies/leave.md", "policies/travel/notes.md",
                           "policies/travel/trips.md"]


def test_a_stopped_sync_keeps_the_old_token(home, drive, keys):
    sync(home)
    drive.move(keys["policies"], name="rules")
    drive.write(keys["leave"], "# Leave\n\nParental leave.\n")
    drive.add("notes.md", "# Notes\n\nMinutes.\n")
    assert sync(home, FailsAfter(1)).error
    assert token(home) == "log-5"
    drive.reads.clear()
    report = sync(home)
    assert report.error is None and changed(report) == {"added": 1, "unchanged": 3}
    assert len(drive.reads) == 1  # what the stopped run wrote is not read again
    assert token(home) == "log-8"
    assert paths(home) == ["notes.md", "readme.md", "rules/leave.md", "rules/travel/trips.md"]


def test_a_token_the_log_no_longer_covers(home, drive, keys):
    sync(home)
    drive.move(keys["travel"], name="trips")
    drive.move(keys["readme"], name="overview.md")
    drive.delete(keys["leave"])
    drive.log_start = len(drive.log)
    drive.reads.clear()
    report = sync(home)
    assert changed(report) == {"moved": 2, "removed": 1} and drive.reads == []
    assert paths(home) == ["overview.md", "policies/trips/trips.md"]


def test_an_incomplete_listing_removes_nothing_and_keeps_the_token(home, drive, keys):
    sync(home)
    drive.log_start = len(drive.log) + 1
    drive.unreadable = {keys["travel"]}
    drive.delete(keys["readme"])
    report = sync(home)
    assert not report.sources[0].complete and report.counts.removed == 0
    assert changed(report) == {"unchanged": 1}  # the other two were not seen
    assert "2 documents not seen were kept" in report.sources[0].note
    assert token(home) == "log-5" and len(paths(home)) == 3
    drive.unreadable = set()
    assert changed(sync(home)) == {"removed": 1, "unchanged": 2}


def test_a_service_that_does_not_answer_changes_nothing(home, drive, monkeypatch):
    sync(home)
    drive.down = True
    report = sync(home)
    assert "does not answer" in report.sources[0].note and len(paths(home)) == 3
    drive.down = False
    monkeypatch.setenv("DRIVE_SECRET", "wrong")
    assert "sign-in was refused" in sync(home).sources[0].note and token(home) == "log-5"


# --- names and places --------------------------------------------------------------


def test_a_renamed_file_keeps_its_id_and_its_vectors(home, drive, keys):
    sync(home)
    before = query(home, "SELECT id, chunk_id, embedding FROM chunks ORDER BY id")
    drive.reads.clear()
    drive.move(keys["leave"], name="vacation.md", parent=keys["travel"])
    embedder = FakeEmbedder()
    report = sync(home, embedder)
    assert changed(report) == {"moved": 1, "unchanged": 2}
    assert drive.reads == [] and embedder.calls == []
    assert query(home, "SELECT id, chunk_id, embedding FROM chunks ORDER BY id") == before
    moved = ["policies/travel/vacation.md"]
    assert found(home, "vacation") == moved  # by the new name,
    assert found(home, "leave") == moved     # the heading,
    assert found(home, "holiday") == moved   # and the text
    assert found(home, "holiday", filters=SearchFilter(path_prefix="policies/travel")) == moved


def test_a_renamed_folder_moves_every_document_in_it(home, drive, keys):
    sync(home)
    drive.reads.clear()
    drive.move(keys["policies"], name="handbook")
    assert changed(sync(home)) == {"moved": 2, "unchanged": 1} and drive.reads == []
    assert paths(home) == ["handbook/leave.md", "handbook/travel/trips.md", "readme.md"]
    assert found(home, "policies") == []
    assert sorted(found(home, "handbook")) == ["handbook/leave.md", "handbook/travel/trips.md"]
    assert changed(sync(home)) == {"unchanged": 3}
    drive.add("late.md", "# Late\n\nAdded afterwards.\n", keys["travel"])
    sync(home)
    assert "handbook/travel/late.md" in paths(home)


def test_a_deleted_folder_takes_its_documents_unless_they_were_moved_out(home, drive, keys):
    sync(home)
    drive.move(keys["leave"], parent=ROOT)
    drive.delete(keys["policies"])
    assert changed(sync(home)) == {"moved": 1, "removed": 1, "unchanged": 1}
    assert paths(home) == ["leave.md", "readme.md"]
    assert query(home, "SELECT * FROM folders") == []


def test_a_file_renamed_and_edited(home, drive, keys):
    sync(home)
    drive.move(keys["leave"], name="vacation.md")
    drive.write(keys["leave"], "# Leave\n\nParental leave.\n")
    assert changed(sync(home)) == {"updated": 1, "unchanged": 2}
    assert found(home, "parental") == ["policies/vacation.md"]


def test_a_new_tag_and_place_on_the_same_bytes(home, drive, keys):
    sync(home)
    drive.move(keys["leave"], name="vacation.md")
    drive.write(keys["leave"], "# Leave\n\nHoliday rules for staff.\n")
    embedder = FakeEmbedder()
    assert changed(sync(home, embedder)) == {"moved": 1, "unchanged": 2}
    assert embedder.calls == [] and found(home, "vacation") == ["policies/vacation.md"]
    assert query(home, "SELECT content_tag FROM documents WHERE name = 'vacation.md'") == [
        ("c2",)]


def test_a_new_extension_is_read_again(home, drive):
    page = "<html><body><h1>Rules</h1><p>Smoking is not allowed.</p></body></html>"
    key = drive.add("page.txt", page)
    sync(home)
    drive.move(key, name="page.html")
    assert changed(sync(home)) == {"updated": 1, "unchanged": 3}
    hit = search_kb(home, "legal", "smoking", search_mode="keyword").results[0]
    assert read_chunk(home, "legal", hit.chunk_id).chunks[0].text.endswith(
        "Smoking is not allowed.")


# --- patterns ----------------------------------------------------------------------


def test_patterns_are_checked_on_the_derived_path(home, drive, keys):
    git = drive.add(".git")
    drive.add("config", "[core]", git)
    drive.add(".env", "SECRET=1")
    update_source(home, "legal", "drive", exclude=["/policies/travel/"])
    sync(home)
    assert paths(home) == ["policies/leave.md", "readme.md"]
    report = try_source(home, "legal", "drive")
    assert report.ok and sorted(report.sample) == paths(home) and report.excluded == 3


def test_changed_patterns_ask_for_the_whole_source(home, drive):
    sync(home)
    drive.reads.clear()
    update_source(home, "legal", "drive", exclude=["travel/"])
    assert changed(sync(home)) == {"removed": 1, "unchanged": 2} and drive.reads == []
    update_source(home, "legal", "drive", exclude=[], include=["travel/"])
    assert changed(sync(home)) == {"added": 1, "removed": 2}
    assert drive.tokens == ["0", "0", "0"] and paths(home) == ["policies/travel/trips.md"]
    sync(home)
    assert drive.tokens[-1] == "log-5"


def test_a_folder_renamed_into_and_out_of_a_pattern(home, drive, keys):
    update_source(home, "legal", "drive", exclude=["drafts/"])
    sync(home)
    drive.move(keys["travel"], name="drafts")
    assert changed(sync(home)) == {"removed": 1, "unchanged": 2}
    drive.move(keys["travel"], name="final")  # the file in it is not in the log
    assert changed(sync(home)) == {"added": 1, "unchanged": 2}
    assert "policies/final/trips.md" in paths(home)


def test_a_folder_renamed_out_of_a_built_in_exclude(home, drive):
    hidden = drive.add(".venv")
    drive.add("guide.md", "# Guide\n\nHow to start.\n", hidden)
    sync(home)
    drive.move(hidden, name="guides")
    assert changed(sync(home)) == {"added": 1, "unchanged": 3}


def test_another_location_is_not_asked_with_the_old_token(home, drives):
    sync(home)
    drives["other"].add("other.md", "# Other\n\nAnother site.\n")
    update_source(home, "legal", "drive", location={"site": "other"})
    assert changed(sync(home)) == {"added": 1, "removed": 3}
    assert drives["other"].tokens == ["0"] and paths(home) == ["other.md"]


# --- bytes, and the rest -----------------------------------------------------------


def test_a_binary_is_not_read_to_its_end(home, drive):
    drive.add("film.mp4", b"\x00" * 100_000)
    drive.add("data.xyz", b"\x00" * 100_000)
    text = drive.add("notes.xyz", "Plain notes about parking.\n" * 1000)
    drive.bytes_read = 0
    report = sync(home)
    assert report.counts.skipped == 2 and report.counts.added == 4
    assert drive.bytes_read < 8192 + 30_000 and text in drive.reads
    assert "notes.xyz" in found(home, "parking")


def test_a_damaged_file_is_reported_under_its_own_name(home, drive):
    drive.add("報告.pdf", b"not a pdf")
    issue = sync(home).issues[0]
    assert issue.status == "failed" and "報告.pdf is not a readable PDF" in issue.reason


def test_no_copy_is_left_behind(home, monkeypatch, tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(scratch))
    sync(home)
    assert list(scratch.iterdir()) == []


def test_a_citation_has_no_file_path(home):
    sync(home)
    citation = search_kb(home, "legal", "holiday", search_mode="keyword").results[0].citation
    assert citation.path == "policies/leave.md" and citation.file_path is None


def test_dry_run_leaves_the_index_alone(home, drive, keys):
    sync(home)
    drive.move(keys["policies"], name="handbook")
    drive.delete(keys["readme"])
    assert changed(sync_kb(home, "legal", dry_run=True)) == {"moved": 2, "removed": 1}
    assert token(home) == "log-5" and "readme.md" in paths(home)


def test_a_reindex_starts_from_nothing(home, drive, keys):
    sync(home)
    drive.move(keys["policies"], name="handbook")
    report = reindex(home, "legal", embedder=FakeEmbedder())
    assert changed(report) == {"added": 3} and drive.tokens[-1] == "0"
    assert token(home) == "log-6" and "handbook/leave.md" in paths(home)


def test_removing_the_source_removes_its_folders(home):
    sync(home)
    remove_source(home, "legal", "drive")
    assert query(home, "SELECT * FROM folders") == query(home, "SELECT * FROM source_state") == []


def test_a_file_in_a_folder_never_reported_stops_the_source(home, drive):
    drive.add("lost.md", "# Lost\n", "id-nowhere")
    drive.list_object = lambda *a, _real=drive.list_object, **o: _with_lost(_real(*a, **o), drive)
    report = sync(home)
    assert "'lost.md' without the folder it is in" in report.sources[0].note
    assert paths(home) == []


def _with_lost(listing, drive):
    from smartrag.core.util.storage import Listing

    def pages():
        yield from listing
        yield [entry for key in drive.nodes if (entry := drive.entry(key)).name == "lost.md"]
        return listing.outcome
    return Listing(pages())


def test_a_tree_with_a_loop_ends():
    tree = FolderTree("root", {"a": ("b", "a"), "b": ("a", "b")})
    assert tree.locate("a", "x") == (None, "a")


# --- a storage that stops answering ------------------------------------------------


@pytest.fixture
def waits(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr("smartrag.core.indexing.sync.time.sleep", slept.append)
    return slept


@pytest.mark.parametrize("breaks_off", [False, True])
def test_a_read_is_tried_again(home, drive, keys, waits, breaks_off):
    drive.failing, drive.breaks_off = {keys["leave"]: 3}, breaks_off
    events: list[dict] = []
    report = sync(home, progress=events.append)
    assert report.error is None and changed(report) == {"added": 3}
    assert waits == [15.0] * 3 and report.storage_retries == 3
    assert {"event": "wait", "seconds": 15.0, "kind": "storage"} in events
    assert found(home, "holiday") == ["policies/leave.md"]


def test_an_outage_leaves_the_rest_for_the_next_sync(home, drives, drive, keys, waits):
    drives["other"].add("other.md", "# Other\n\nAnother site.\n")
    add_source(home, "legal", "second", dialect="test_drive", location={"site": "other"},
               credentials={"secret": "${DRIVE_SECRET}"})
    order = [e["path"] for e in _documents(home)]
    drive.failing = {keys["trips"]: 99, keys["readme"]: 99}
    report = sync(home)
    at = min(order.index("policies/travel/trips.md"), order.index("readme.md"))
    assert "stopped answering" in report.error and "'drive'" in report.error
    assert report.counts.failed == 0 and report.counts.added == at + 1  # and other.md
    assert f"{3 - at} files are left" in report.sources[0].note
    assert waits == [15.0] * 3  # not again for every file
    assert "other.md" in paths(home) and token(home) == "0"
    drive.failing = {}
    again = sync(home)
    assert again.error is None and again.counts.added == 3 - at and len(paths(home)) == 4


def _documents(home):
    events: list[dict] = []
    sync_kb(home, "legal", dry_run=True, source="drive", progress=events.append)
    return [e for e in events if e["event"] == "document"]


def test_an_outage_during_a_reindex_keeps_the_old_index(home, drive, keys, waits):
    sync(home)
    drive.failing = {keys["leave"]: 99}
    report = reindex(home, "legal", embedder=FakeEmbedder())
    assert "old index is still in use" in report.error and len(paths(home)) == 3


def test_a_file_that_is_gone_is_not_waited_for(home, drive, keys, waits, monkeypatch):
    real = drive.read_object

    def read_object(key, **options):
        drive.nodes.pop(keys["leave"], None)
        return real(key, **options)

    drive.read_object = read_object
    report = sync(home)
    assert waits == [] and report.counts.failed == 1 and report.error is None


def test_the_retry_variables(home, drive, keys, waits, monkeypatch):
    monkeypatch.setenv("SMARTRAG_STORAGE_RETRIES", "1")
    monkeypatch.setenv("SMARTRAG_STORAGE_RETRY_WAIT_SECONDS", "0.5")
    drive.failing = {keys["leave"]: 2}
    assert sync(home).error and waits == [0.5]
    monkeypatch.setenv("SMARTRAG_STORAGE_RETRIES", "0")
    drive.failing = {keys["leave"]: 1}
    assert sync(home).error and waits == [0.5]


@pytest.mark.parametrize(("name", "value"), [
    ("SMARTRAG_STORAGE_RETRIES", "-1"), ("SMARTRAG_STORAGE_RETRIES", "many"),
    ("SMARTRAG_STORAGE_RETRY_WAIT_SECONDS", "nan"),
    ("SMARTRAG_STORAGE_RETRY_WAIT_SECONDS", "-2"),
    ("SMARTRAG_MAX_DOCUMENT_SIZE_MB", "0"), ("SMARTRAG_MAX_DOCUMENT_SIZE_MB", "1.5")])
def test_a_wrong_value_stops_the_run_at_the_start(home, drive, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(InvalidRequest, match=name):
        sync(home)
    assert drive.tokens == []


# --- the size limit ----------------------------------------------------------------


@pytest.mark.parametrize("tells_size", [True, False])
def test_a_large_file_waits_for_a_higher_limit(home, drive, keys, monkeypatch, tells_size):
    drive.tells_size = tells_size
    big = drive.add("big.md", "# Big\n\n" + "Parking rules. " * 80_000, keys["travel"])
    monkeypatch.setenv("SMARTRAG_MAX_DOCUMENT_SIZE_MB", "1")
    report = sync(home)
    assert changed(report) == {"added": 3, "skipped": 1}
    assert "larger than the limit of 1 MB" in report.issues[0].reason
    assert (big in drive.reads) == (not tells_size)  # a known size costs no read
    drive.reads.clear()
    assert changed(sync(home)) == {"unchanged": 4} and drive.reads == []

    drive.move(keys["travel"], name="trips")  # its path is still kept up
    monkeypatch.setenv("SMARTRAG_MAX_DOCUMENT_SIZE_MB", "2")
    report = sync(home)
    assert changed(report) == {"updated": 1, "moved": 1, "unchanged": 2}
    assert report.sources[0].files == 4 and drive.reads == [big]
    assert found(home, "parking", group_by="document") == ["policies/trips/big.md"]
    monkeypatch.setenv("SMARTRAG_MAX_DOCUMENT_SIZE_MB", "1")
    assert changed(sync(home)) == {"unchanged": 4}  # what is in the index stays


def test_a_large_binary_is_skipped_for_its_type(home, drive, monkeypatch):
    drive.add("film.mp4", b"\x00" * (2 * 1024 * 1024))
    monkeypatch.setenv("SMARTRAG_MAX_DOCUMENT_SIZE_MB", "1")
    assert "unsupported file type" in sync(home).issues[0].reason


def test_source_test_counts_large_files(home, drive, monkeypatch):
    drive.add("big.md", "a" * (2 * 1024 * 1024))
    monkeypatch.setenv("SMARTRAG_MAX_DOCUMENT_SIZE_MB", "1")
    report = try_source(home, "legal", "drive")
    assert report.too_large_files == 1 and "1 file larger than 1 MB" in report.problems[0]


# --- the attributes folder ---------------------------------------------------------


@pytest.fixture
def attributes(drive):
    folder = drive.add(".attributes")
    row = {"path": "policies/leave.md", "owner": "HR", "year": 2026}
    schema = {"properties": {"year": {"type": "integer"}}}
    return {"folder": folder,
            "rows": drive.add("attributes.jsonl", json.dumps(row) + "\n", folder),
            "schema": drive.add("schema.json", json.dumps(schema), folder)}


def shown(home):
    return search_kb(home, "legal", "holiday", search_mode="keyword").results[0].attributes


def test_attributes_are_read_through_the_storage(home, drive, attributes):
    report = sync(home)
    applied = report.attributes[0]
    assert (applied.status, applied.rows, applied.folder) == ("applied", 1, ".attributes")
    assert shown(home) == {"owner": "HR", "year": 2026}
    assert changed(report) == {"added": 3} and len(paths(home)) == 3  # not documents
    assert sync(home).attributes[0].status == "unchanged"

    drive.write(attributes["rows"], '{"path": "policies/leave.md", "owner": "Legal"}\n')
    report = sync(home)
    assert report.attributes[0].status == "applied" and changed(report) == {"unchanged": 3}
    assert shown(home) == {"owner": "Legal"}
    drive.delete(attributes["folder"])
    assert sync(home).attributes[0].status == "removed" and shown(home) == {}


def test_reading_attributes_is_tried_again(home, drive, attributes, waits):
    drive.failing = {attributes["rows"]: 1, attributes["schema"]: 1}
    report = sync(home)
    assert report.attributes[0].status == "applied" and report.attributes[0].has_schema
    assert waits == [15.0] * 2 and report.storage_retries == 2


def test_attributes_are_kept_when_the_storage_does_not_give_them(home, drive, attributes, waits):
    sync(home)
    drive.failing = {attributes["rows"]: 99}
    kept = sync(home).attributes[0]
    assert kept.status == "kept" and "cannot be read" in kept.warnings[0]
    assert shown(home) == {"owner": "HR", "year": 2026} and waits == [15.0] * 3


def test_an_incomplete_listing_does_not_remove_the_attributes(home, drive, attributes):
    sync(home)
    drive.unreadable = {ROOT}
    del drive.nodes[attributes["folder"]]
    assert sync(home).attributes[0].status == "kept"
    assert shown(home) == {"owner": "HR", "year": 2026}
