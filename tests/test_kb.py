"""The kb library: homes, configs, locks."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from smartrag.core.errors import ConfigError, Conflict, InvalidRequest, KbLocked, NotFound
from smartrag.core.kb.config import CONFIG_FILE, ConfigDocument, KbConfig, load_config
from smartrag.core.kb.lock import LOCK_FILE, kb_lock, read_lock
from smartrag.core.operations import Home, list_projects, resolve_home
from tests.own_endpoint import own_endpoint


@pytest.fixture
def home(tmp_path):
    return Home(tmp_path / "home")


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# --- home resolution ---------------------------------------------------------------


def test_home_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("SMARTRAG_HOME", str(tmp_path / "from-env"))
    assert resolve_home(tmp_path / "explicit") == tmp_path / "explicit"
    assert resolve_home(None) == tmp_path / "from-env"
    monkeypatch.delenv("SMARTRAG_HOME")
    assert resolve_home(None).name == ".smartrag"


# --- projects ----------------------------------------------------------------------


def test_a_kb_lives_under_its_project(tmp_path):
    root = tmp_path / "home"
    default, other = Home(root), Home(root, 7)
    default.new("legal", title="法務")
    assert (root / "0" / "legal" / CONFIG_FILE).is_file()
    assert other.list().kbs == [] and other.list().project == 7
    with pytest.raises(NotFound, match="project 7"):
        other.status("legal")
    other.new("legal", title="別の法務")
    assert stat.S_IMODE((root / "7").stat().st_mode) == 0o700
    assert default.load("legal").title == "法務" and other.load("legal").title == "別の法務"
    other.remove("legal")
    assert default.status("legal").title == "法務" and (root / "7").is_dir()


def test_a_kb_directly_under_the_home_is_not_seen(home):
    _write(home.root / "legal" / CONFIG_FILE, "id: legal\ntitle: old\n")
    assert home.list().kbs == []
    with pytest.raises(NotFound):
        home.load("legal")


def test_the_projects_of_a_home(tmp_path):
    root = tmp_path / "home"
    assert list_projects(root).projects == [] and not list_projects(root).home_exists
    for name in ("10", "7", "0", "007", "-1", "７", "notes", "9" * 255):
        (root / name).mkdir(parents=True)
    (root / "8").write_text("a file")
    Home(root, 7).new("legal")
    Home(root, 7).new("hr")
    (root / "7" / "notes").mkdir()
    listed = list_projects(root)
    assert listed.home == str(root) and listed.home_exists
    assert [(p.project, p.kbs) for p in listed.projects] == [
        (0, 0), (7, 2), (10, 0), (10**255 - 1, 0)]


@pytest.mark.parametrize("project", [-1, 1.0, "7", True])
def test_a_project_id_is_a_non_negative_integer(tmp_path, project):
    with pytest.raises(ValueError, match="non-negative integer"):
        Home(tmp_path / "home", project)


# --- kb new ------------------------------------------------------------------------


def test_new_local_kb_layout_and_permissions(home):
    created = home.new("legal", title="法務", description="契約書")
    kb_dir = home.project_dir / "legal"
    assert created.kind == "local"
    assert {p.name for p in kb_dir.iterdir()} == {"config.yaml", "cache", "runs"}
    assert stat.S_IMODE(kb_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((kb_dir / CONFIG_FILE).stat().st_mode) == 0o600
    config = load_config(kb_dir / CONFIG_FILE)
    assert config.embedding is not None
    assert (config.embedding.provider_id, config.embedding.model_profile_id) == \
        ("gotoai", "ruri-v3-310m@8k")
    assert config.embedding.base_url is None  # GotoAI's endpoint, from the catalog
    assert config.embedding.api_key == "${GOTOAI_EMBED_API_KEY}"
    assert config.sources == []


def test_new_rejects_duplicates_and_bad_ids(home):
    home.new("legal")
    with pytest.raises(Conflict):
        home.new("legal")
    for bad in ("Legal", "-x", "has space", "a" * 65, "", "../up"):
        with pytest.raises(InvalidRequest):
            home.new(bad)


def test_new_remote_kb_needs_tls_and_takes_a_token_reference(home):
    with pytest.raises(InvalidRequest, match="https"):
        home.new("factory", remote="http://rag.example.jp/v1/projects/3/mcp", token_env="TOKEN")
    home.new("local-dev", remote="http://127.0.0.1:8710/v1/projects/3/mcp", token_env="TOKEN")
    created = home.new("factory", remote="https://rag.example.jp/v1/projects/3/mcp", token_env="FACTORY_TOKEN")
    assert created.kind == "remote"
    assert [p.name for p in (home.project_dir / "factory").iterdir()] == [CONFIG_FILE]
    text = (home.project_dir / "factory" / CONFIG_FILE).read_text(encoding="utf-8")
    assert "${FACTORY_TOKEN}" in text
    assert "sources" not in text and "embedding" not in text


def test_new_rejects_remote_options_without_remote(home):
    with pytest.raises(InvalidRequest):
        home.new("legal", token_env="TOKEN")


# --- config rules ------------------------------------------------------------------


def _base(**extra):
    data = {"version": 2, "id": "legal", "title": "t", "kind": "local",
            "embedding": {"provider_id": "custom", "model_profile_id": "p", "base_url": "${U}",
                          "api_key": "${K}", "model_canonical_name": "org/p",
                          "dimensions": 8, "max_input_tokens": 8192}}
    data.update(extra)
    return data


def test_literal_secrets_are_rejected():
    with pytest.raises(ValueError, match="environment variable reference"):
        KbConfig.model_validate(_base(embedding={"provider_id": "openai", "api_key": "sk-123",
                                                 "model_profile_id": "text-embedding-3-small"}))
    with pytest.raises(ValueError, match="environment variable reference"):
        KbConfig.model_validate({"id": "f", "title": "f", "kind": "remote", "remote": {
            "endpoint": "https://x.example/v1/projects/3/mcp", "kb": "f", "token": "abc"}})


def test_remote_kb_cannot_carry_sources_or_a_further_hop():
    remote = {"endpoint": "https://x.example/v1/projects/3/mcp", "kb": "f", "token": "${T}"}
    with pytest.raises(ValueError, match="managed by its server"):
        KbConfig.model_validate({"id": "f", "title": "f", "kind": "remote", "remote": remote,
                                 "sources": [{"id": "a", "dialect": "local_folder",
                                              "location": {"path": "/tmp"}}]})
    with pytest.raises(ValueError):
        KbConfig.model_validate({"id": "f", "title": "f", "kind": "remote",
                                 "remote": {**remote, "cascade": "https://y.example"}})


def test_unknown_keys_and_versions_are_refused():
    with pytest.raises(ValueError):
        KbConfig.model_validate(_base(cascade=True))
    with pytest.raises(ValueError, match="version 3"):
        KbConfig.model_validate(_base(version=3))


def test_a_config_of_0_0_x_is_refused(home):
    home.new("legal")
    path = home.project_dir / "legal" / CONFIG_FILE
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Smart RAG") and "\nversion: 2\n" in text
    path.write_text(text.replace("version: 2", "version: 1").replace(
        "sources: []", "sources:\n  - id: docs\n    uri: file:///srv/docs\n"
                       "    recursive: true"), encoding="utf-8")
    with pytest.raises(ConfigError, match="made by smartrag 0.0.x") as caught:
        home.load("legal")
    assert "uri" not in caught.value.message
    (listed,) = home.list().kbs
    assert "0.0.x" in listed.error


@pytest.mark.parametrize(("source", "message"), [
    ({"dialect": "sharepoint", "location": {"site": "x"}},
     "unknown dialect 'sharepoint'; available: local_folder"),
    ({"dialect": "local_folder", "location": {"path": "/srv", "uri": "file:///srv"}},
     "no key 'uri': it takes path"),
    ({"dialect": "local_folder", "location": {}}, "needs 'path'"),
    ({"dialect": "local_folder", "location": {"path": "/srv"},
      "credentials": {"token": "${T}"}}, "no key 'token': it takes none"),
    ({"dialect": "local_folder", "location": {"path": "/srv"}, "recursive": False},
     "recursive"),
    ({"uri": "file:///srv"}, "uri"),
    ({"dialect": "local_folder", "location": {"path": "/srv"}, "exclude": ["#old"]},
     "invalid pattern '#old'"),
    ({"dialect": "local_folder", "location": {"path": "/srv"}, "include": [""]},
     "invalid pattern ''"),
])
def test_a_source_must_fit_its_dialect(source, message):
    with pytest.raises(ValueError, match=message):
        KbConfig.model_validate(_base(sources=[{"id": "docs", **source}]))


def test_a_secret_of_a_source_is_a_reference(monkeypatch):
    from smartrag.core.util import storage
    from smartrag.core.util.storage import Dialect, Setting, api

    monkeypatch.setattr(api, "_DIALECTS", dict(api._DIALECTS))
    storage.register(Dialect(
        name="drive", open=storage.LOCAL_FOLDER.open, location=(Setting("folder"),),
        credentials=(Setting("client_id"), Setting("client_secret", secret=True))))
    source = {"id": "docs", "dialect": "drive", "location": {"folder": "contracts"}}
    config = KbConfig.model_validate(_base(sources=[
        {**source, "credentials": {"client_id": "app-1", "client_secret": "${DRIVE_SECRET}"}}]))
    assert config.env_refs() == ["U", "K", "DRIVE_SECRET"]
    with pytest.raises(ValueError, match="credentials.client_secret must be an environment "
                                         "variable reference"):
        KbConfig.model_validate(_base(sources=[
            {**source, "credentials": {"client_id": "app-1", "client_secret": "s3cret"}}]))


def test_env_refs_and_missing():
    config = KbConfig.model_validate(_base())
    assert config.env_refs() == ["U", "K"]
    assert config.missing_env({"U": "http://x"}) == ["K"]


def test_config_id_must_match_directory(home):
    home.new("legal")
    path = home.project_dir / "legal" / CONFIG_FILE
    path.write_text(path.read_text(encoding="utf-8").replace("id: legal", "id: other"),
                    encoding="utf-8")
    with pytest.raises(ConfigError, match="does not match"):
        home.load("legal")


# --- kb list / status --------------------------------------------------------------


def test_list_reports_each_kb_without_failing_on_a_broken_one(home):
    assert home.list().kbs == [] and not home.list().home_exists
    home.new("legal", title="法務")
    home.new("broken")
    _write(home.project_dir / "broken" / CONFIG_FILE, "id: [unclosed")
    _write(home.project_dir / "stray" / "notes.txt", "not a kb")
    kbs = {k.kb: k for k in home.list().kbs}
    assert set(kbs) == {"legal", "broken"}
    assert kbs["legal"].status == "ok" and kbs["legal"].title == "法務"
    assert kbs["broken"].status == "config_error" and "YAML" in (kbs["broken"].error or "")


def test_status_warns_about_what_needs_doing(home, monkeypatch, tmp_path):
    monkeypatch.delenv("GOTOAI_EMBED_API_KEY", raising=False)
    home.new("legal")
    status = home.status("legal")
    assert status.env.missing == ["GOTOAI_EMBED_API_KEY"]
    assert status.embedding is not None
    assert status.embedding.vector_space == "cl-nagoya/ruri-v3-310m|768|field:input_type"
    assert status.index is not None and not status.index.exists
    joined = " ".join(status.warnings)
    for expected in ("no description", "GOTOAI_EMBED_API_KEY", "no index yet", "no sources"):
        assert expected in joined
    with pytest.raises(NotFound):
        home.status("nope")


# --- kb set ------------------------------------------------------------------------


def test_set_description_in_place(home):
    home.new("legal")
    path = home.kb_dir("legal") / CONFIG_FILE
    path.write_text(path.read_text(encoding="utf-8") + "# my note\n", encoding="utf-8")
    updated = home.set("legal", description="  裁判例のナレッジベース\n")
    assert updated.changed == ["description"] and updated.description == "裁判例のナレッジベース"
    assert home.load("legal").description == "裁判例のナレッジベース"
    text = path.read_text(encoding="utf-8")
    assert "# my note" in text and "Agents choose a kb by this text." in text
    assert home.set("legal", description="裁判例のナレッジベース").changed == []
    assert not any("description" in w for w in home.status("legal").warnings)


def test_set_description_keeps_line_breaks_and_can_clear(home):
    home.new("legal", description="old")
    home.set("legal", description="第一行\n第二行")
    assert home.load("legal").description == "第一行\n第二行"
    cleared = home.set("legal", description="")
    assert cleared.changed == ["description"] and "do not see this kb" in cleared.notes[0]
    assert "no description" in " ".join(home.status("legal").warnings)


def test_set_description_inserts_a_missing_key_after_the_title(home):
    home.new("legal", description="x")
    path = home.kb_dir("legal") / CONFIG_FILE
    lines = [line for line in path.read_text(encoding="utf-8").splitlines()
             if not line.startswith("description:")]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    home.set("legal", description="裁判例")
    keys = [line.split(":")[0] for line in path.read_text(encoding="utf-8").splitlines()
            if line and not line.startswith((" ", "#", "-"))]
    assert keys[keys.index("title") + 1] == "description"


def test_description_limit_is_enforced_on_writing_only(home):
    with pytest.raises(InvalidRequest, match="301 characters"):
        home.new("legal", description="判" * 301)
    home.new("legal", description="判" * 300)
    with pytest.raises(InvalidRequest, match="limit is 300"):
        home.set("legal", description="判" * 301)
    home.set("legal", description="判 \n " * 150)  # counted as agents see it: 299
    by_hand = ConfigDocument.load(home.kb_dir("legal") / CONFIG_FILE)  # no limit on load
    by_hand.set_description("判" * 400)
    by_hand.save()
    assert home.load("legal").description == "判" * 400
    assert "agents see only the first 300" in " ".join(home.status("legal").warnings)


def test_set_needs_a_value_a_kb_and_the_lock(home):
    with pytest.raises(InvalidRequest, match="nothing to set"):
        home.set("legal")
    with pytest.raises(NotFound):
        home.set("legal", description="x")
    home.new("legal")
    with kb_lock(home.kb_dir("legal"), "kb sync"), pytest.raises(KbLocked):
        home.set("legal", description="x")
    home.new("factory", remote="https://rag.example.jp/v1/projects/3/mcp", token_env="FACTORY_TOKEN")
    assert home.set("factory", description="工場の資料").changed == ["description"]


# --- kb remove ---------------------------------------------------------------------


def test_remove_deletes_the_kb_but_never_source_files(home, tmp_path):
    from smartrag.core.operations import add_source

    originals = tmp_path / "docs"
    _write(originals / "a.txt", "keep me")
    home.new("legal")
    add_source(home, "legal", "docs", str(originals))
    removed = home.remove("legal")
    assert not removed.index_deleted
    assert not (home.project_dir / "legal").exists()
    assert (originals / "a.txt").read_text(encoding="utf-8") == "keep me"
    with pytest.raises(NotFound):
        home.remove("legal")


def test_a_broken_kb_can_still_be_removed(home):
    home.new("broken")
    _write(home.project_dir / "broken" / CONFIG_FILE, "not: [valid")
    home.remove("broken")
    assert not (home.project_dir / "broken").exists()


def test_remove_refuses_while_locked(home):
    home.new("legal")
    with kb_lock(home.project_dir / "legal", "kb sync"), pytest.raises(KbLocked):
        home.remove("legal")
    assert (home.project_dir / "legal").exists()


def test_a_kb_whose_files_are_in_use_is_left_whole(home, monkeypatch):
    home.new("legal")
    before = sorted(p.name for p in (home.project_dir / "legal").iterdir())

    def in_use(self, target):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr("smartrag.core.kb.home._IN_USE_WAIT_SECONDS", 0.2)
    with monkeypatch.context() as patched, pytest.raises(KbLocked, match="was not deleted"):
        patched.setattr(Path, "rename", in_use)
        home.remove("legal")
    assert sorted(p.name for p in (home.project_dir / "legal").iterdir()) == before
    assert home.kb_ids() == ("legal",)
    assert home.remove("legal").files_left is None


def test_remove_waits_for_a_short_use_to_end(home, monkeypatch):
    home.new("legal")
    rename, refusals = Path.rename, [1, 2]

    def in_use_at_first(self, target):
        if refusals:
            refusals.pop()
            raise PermissionError(13, "Access is denied")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", in_use_at_first)
    home.remove("legal")
    assert list(home.project_dir.iterdir()) == []


def test_an_interrupted_delete_frees_the_id_and_is_finished_later(home, monkeypatch):
    home.new("legal")
    with monkeypatch.context() as patched:
        patched.setattr("smartrag.core.kb.home.shutil.rmtree", lambda *a, **k: None)
        left = home.remove("legal").files_left
    assert left is not None and (Path(left) / CONFIG_FILE).is_file()
    assert home.kb_ids() == ()
    home.new("legal")
    assert [p.name for p in home.project_dir.iterdir()] == ["legal"]


def test_a_search_does_not_bring_back_a_removed_kb(home, tmp_path):
    from smartrag.core.util.indexdb.store import SqliteIndex
    from smartrag.core.util.indexdb.vectors import refresh_vectors

    home.new("legal")
    store = SqliteIndex.open(tmp_path / "index.db")
    try:
        home.remove("legal")
        refresh_vectors(store, home.kb_dir("legal") / "cache", "space")
    finally:
        store.close()
    assert not home.kb_dir("legal").exists()


# --- locks -------------------------------------------------------------------------


def test_lock_is_released_and_stale_locks_are_taken_over(tmp_path):
    with kb_lock(tmp_path, "test"):
        holder = read_lock(tmp_path)
        assert holder is not None and holder.pid == os.getpid() and not holder.stale
    assert not (tmp_path / LOCK_FILE).exists()

    (tmp_path / LOCK_FILE).write_text(json.dumps({"pid": 2**22 + 12345, "command": "x"}))
    holder = read_lock(tmp_path)
    assert holder is not None and holder.stale
    with kb_lock(tmp_path, "test"):
        pass


def test_live_lock_blocks(tmp_path):
    (tmp_path / LOCK_FILE).write_text(json.dumps({"pid": os.getpid(), "command": "kb sync"}))
    with pytest.raises(KbLocked, match="kb sync"), kb_lock(tmp_path, "test"):
        pass


# --- editing config.yaml in place --------------------------------------------------


def test_commands_keep_hand_written_comments_and_formatting(home, tmp_path):
    from smartrag.core.operations import add_source, remove_source

    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True)
    home.new("legal", title="法務")
    path = home.project_dir / "legal" / CONFIG_FILE
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Smart RAG knowledge base.")
    assert "# What this kb contains" in text
    text = text.replace("description: ''", "description: |\n  契約書と規程。\n  判例は含まない。")
    text = text.replace("  model_profile_id: ruri-v3-310m@8k",
                        "  model_profile_id: ruri-v3-310m@8k   # chosen by eval")
    path.write_text(text + "# TODO: add the 人事 share\n", encoding="utf-8")

    add_source(home, "legal", "docs", str(docs), include=["**/*.pdf"])
    add_source(home, "legal", "sub", str(docs / "sub"))
    remove_source(home, "legal", "sub")

    after = path.read_text(encoding="utf-8")
    for kept in ("# chosen by eval", "# TODO: add the 人事 share", "description: |",
                 "  契約書と規程。", "# What this kb contains"):
        assert kept in after, kept
    assert "  - id: docs" in after and "id: sub" not in after
    assert ("  - id: docs\n    dialect: local_folder\n    location:\n"
            f"      path: {docs.resolve().as_posix()}\n    include:\n") in after
    assert "credentials" not in after and "recursive" not in after
    assert home.load("legal").sources[0].include == ["**/*.pdf"]


def test_hand_edits_that_break_the_rules_are_caught_on_load(home):
    home.new("legal")
    path = home.project_dir / "legal" / CONFIG_FILE
    path.write_text(path.read_text(encoding="utf-8").replace(
        "${GOTOAI_EMBED_API_KEY}", "sk-live-123"), encoding="utf-8")
    with pytest.raises(ConfigError, match="environment variable reference"):
        home.load("legal")


# --- the embedding section: a custom endpoint, and changes before the first sync ---------


def test_new_kb_with_a_custom_endpoint(home):
    from smartrag.core.kb.models import EndpointSettings

    home.new("own", provider_id="custom", model_profile_id="bge-m3",
             endpoint=EndpointSettings(base_url="http://127.0.0.1:9000/v1",
                                       api_key="${MY_KEY}", dimensions=1024,
                                       max_input_tokens=8192))
    embedding = home.load("own").embedding
    assert embedding.model_canonical_name == "bge-m3"
    assert (embedding.base_url, embedding.api_key) == ("http://127.0.0.1:9000/v1", "${MY_KEY}")
    with pytest.raises(InvalidRequest, match="dimensions"):
        home.new("bad", provider_id="custom", model_profile_id="bge-m3")
    with pytest.raises(InvalidRequest, match="give the model"):
        home.new("bad", provider_id="custom", model_profile_id=" ")
    with pytest.raises(InvalidRequest, match="never the secret"):
        home.new("bad", provider_id="openai", model_profile_id="text-embedding-3-small",
                 endpoint=EndpointSettings(api_key="sk-abc"))
    assert not home.kb_dir("bad").exists()


def test_a_change_keeps_what_a_custom_section_says_by_hand(home):
    from smartrag.core.kb.models import EndpointSettings

    home.new("own", **own_endpoint())
    path = home.kb_dir("own") / CONFIG_FILE
    path.write_text(path.read_text(encoding="utf-8").replace(
        "model_canonical_name: ruri-v3-310m@8k",
        "model_canonical_name: GotoAI-Inc/ruri-v3-310m-mirror\n"
        "  model_embedding_compatibility_id: cl-nagoya/ruri-v3-310m"), encoding="utf-8")
    home.set_embedding("own", endpoint=EndpointSettings(base_url="http://127.0.0.1:9000/v1"))
    embedding = home.load("own").embedding
    assert embedding.base_url == "http://127.0.0.1:9000/v1"
    assert embedding.dialect == "openai_input_type"
    assert embedding.model_canonical_name == "GotoAI-Inc/ruri-v3-310m-mirror"
    assert embedding.model_embedding_compatibility_id == "cl-nagoya/ruri-v3-310m"
    # Another model does not take over the names of the one before.
    home.set_embedding("own", model_profile_id="bge-m3")
    embedding = home.load("own").embedding
    assert embedding.model_canonical_name == "bge-m3"
    assert embedding.model_embedding_compatibility_id is None


def test_prefix_templates_stay_with_their_dialect(home):
    from smartrag.core.kb.models import EndpointSettings

    home.new("own", **own_endpoint())
    path = home.kb_dir("own") / CONFIG_FILE
    path.write_text(path.read_text(encoding="utf-8").replace(
        "dialect: openai_input_type",
        "dialect: openai_prefix\n  prefix: {query: 'Q: {text}', document: 'D: {text}'}"),
        encoding="utf-8")
    home.set_embedding("own", model_profile_id="bge-m3")
    embedding = home.load("own").embedding
    assert embedding.prefix is not None and embedding.prefix.query == "Q: {text}"
    home.set_embedding("own", endpoint=EndpointSettings(dialect="openai_input_type"))
    embedding = home.load("own").embedding
    assert embedding.dialect == "openai_input_type" and embedding.prefix is None


def test_set_embedding_until_the_first_sync(home, monkeypatch):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    home.new("legal")
    text = home.kb_dir("legal").joinpath(CONFIG_FILE).read_text(encoding="utf-8")
    home.kb_dir("legal").joinpath(CONFIG_FILE).write_text(
        "# mine\n" + text.replace("parallelism: 1", "parallelism: 4"), encoding="utf-8")
    result = home.set_embedding("legal", provider_id="cohere",
                                model_profile_id="embed-v5.0-fast")
    assert result.changed == ["embedding"]
    assert result.notes == ["Set COHERE_API_KEY in the environment."]
    embedding = home.load("legal").embedding
    assert (embedding.provider_id, embedding.model_profile_id) == ("cohere", "embed-v5.0-fast")
    assert embedding.api_key == "${COHERE_API_KEY}" and embedding.parallelism == 4
    assert home.kb_dir("legal").joinpath(CONFIG_FILE).read_text(
        encoding="utf-8").startswith("# mine\n")
    assert home.set_embedding("legal", model_profile_id="embed-v5.0-fast").changed == []
    home.set_embedding("legal", model_profile_id="embed-v5.0-pro")
    assert home.load("legal").embedding.provider_id == "cohere"
    (home.kb_dir("legal") / "index.db").write_bytes(b"")
    with pytest.raises(InvalidRequest, match="has an index"):
        home.set_embedding("legal", provider_id="openai",
                           model_profile_id="text-embedding-3-small")
    assert home.load("legal").embedding.model_profile_id == "embed-v5.0-pro"


def test_set_embedding_is_refused_for_a_remote_or_locked_kb(home):
    home.new("factory", remote="https://rag.example.jp/v1/projects/3/mcp", token_env="FACTORY_TOKEN")
    with pytest.raises(InvalidRequest, match="remote"):
        home.set_embedding("factory", provider_id="openai")
    home.new("legal")
    with kb_lock(home.kb_dir("legal"), "kb sync"), pytest.raises(KbLocked):
        home.set_embedding("legal", provider_id="openai",
                           model_profile_id="text-embedding-3-small")


def test_set_the_title(home):
    home.new("legal", description="契約書")
    path = home.kb_dir("legal") / CONFIG_FILE
    path.write_text("# mine\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    result = home.set("legal", title="  法務   ナレッジ ")
    assert result.changed == ["title"] and result.title == "法務 ナレッジ"
    assert home.load("legal").title == "法務 ナレッジ"
    assert path.read_text(encoding="utf-8").startswith("# mine\n")
    both = home.set("legal", title="法務", description="契約書と規程")
    assert both.changed == ["title", "description"]
    assert (both.title, both.description) == ("法務", "契約書と規程")
    assert home.set("legal", title="法務", description="契約書と規程").changed == []
    with pytest.raises(InvalidRequest, match="title cannot be empty"):
        home.set("legal", title=" \n ")
    assert home.load("legal").title == "法務"


def test_chunk_sizes_at_creation_and_until_the_first_sync(home):
    from smartrag.core.kb.models import ChunkSettings

    home.new("legal", chunk=ChunkSettings(target_tokens=350, max_tokens=512))
    chunk = home.load("legal").chunk
    assert (chunk.target_tokens, chunk.max_tokens, chunk.min_tokens) == (350, 512, 80)
    assert home.set_embedding("legal", chunk=ChunkSettings(min_tokens=100)).changed == ["chunk"]
    assert home.load("legal").chunk.min_tokens == 100
    with pytest.raises(InvalidRequest, match="cannot be less than chunk.target_tokens"):
        home.set_embedding("legal", chunk=ChunkSettings(max_tokens=300))
    with pytest.raises(InvalidRequest, match="cannot be greater than chunk.target_tokens"):
        home.set_embedding("legal", chunk=ChunkSettings(min_tokens=400))
    with pytest.raises(InvalidRequest, match="input limit of 8192"):
        home.set_embedding("legal", chunk=ChunkSettings(max_tokens=6000))
    changed = home.set_embedding("legal", model_profile_id="harrier-oss-v1-0.6b@32k",
                                 chunk=ChunkSettings(target_tokens=5000, max_tokens=8000))
    assert changed.changed == ["embedding", "chunk"]
    (home.kb_dir("legal") / "index.db").write_bytes(b"")
    with pytest.raises(InvalidRequest, match="has an index"):
        home.set_embedding("legal", chunk=ChunkSettings(target_tokens=6000))
    with pytest.raises(InvalidRequest, match="local kb"):
        home.new("factory", remote="https://rag.example.jp/v1/projects/3/mcp", token_env="T",
                 chunk=ChunkSettings(max_tokens=600))
