"""`smartrag run`: the CLI contract — options, JSON output, exit codes."""

from __future__ import annotations

import json

import pytest
from rich.text import Text
from typer.main import get_command
from typer.testing import CliRunner

from smartrag.interfaces.cli.main import app

runner = CliRunner()


@pytest.fixture
def run(tmp_path):
    home = tmp_path / "home"

    def invoke(*args: str, fmt: str = "json"):
        return runner.invoke(app, ["run", "--home", str(home), "--format", fmt, *args])

    return invoke


def _json(result):
    return json.loads(result.stdout)


def test_bare_smartrag_prints_help():
    result = runner.invoke(app, [])
    assert "Usage" in result.output and "run" in result.output


def _help_texts(command, path=()):
    yield path, command.help or ""
    for option in command.params:
        yield (*path, option.name), getattr(option, "help", None) or ""
    for name, sub in getattr(command, "commands", {}).items():
        yield from _help_texts(sub, (*path, name))


def test_no_help_text_is_lost_as_markup():
    """The help renderer drops `[default: ...]` in a help text: it takes it for markup."""
    texts = dict(_help_texts(get_command(app)))
    assert ("run", "kb", "new", "base_url") in texts
    assert {path for path, text in texts.items() if Text.from_markup(text).plain != text} == set()


def test_help_shows_defaults_that_are_not_plain_values():
    result = runner.invoke(app, ["mcp", "--help"], env={"COLUMNS": "200"})
    assert "$SMARTRAG_HOME or ~/.smartrag" in result.output


def test_kb_lifecycle(run, tmp_path):
    created = _json(run("kb", "new", "--kb", "legal", "--title", "法務"))
    assert created["kb"] == "legal" and created["kind"] == "local"
    listed = _json(run("kb", "list"))
    assert [(k["kb"], k["title"], k["status"]) for k in listed["kbs"]] == [("legal", "法務", "ok")]
    status = _json(run("kb", "status", "--kb", "legal"))
    assert status["title"] == "法務" and status["index"]["exists"] is False
    removed = run("kb", "remove", "--kb", "legal", "--yes")
    assert removed.exit_code == 0 and _json(removed)["kb"] == "legal"
    assert _json(run("kb", "list"))["kbs"] == []


def test_project_selects_the_kbs(tmp_path):
    home = tmp_path / "home"

    def run(*args: str):
        return runner.invoke(app, ["run", "--home", str(home), "--format", "json", *args])

    assert run("kb", "new", "--kb", "legal").exit_code == 0
    assert run("--project", "7", "kb", "new", "--kb", "legal", "--title", "七").exit_code == 0
    assert (home / "0" / "legal").is_dir() and (home / "7" / "legal").is_dir()
    assert _json(run("kb", "list"))["project"] == 0
    listed = _json(run("--project", "7", "kb", "list"))
    assert listed["project"] == 7 and [k["title"] for k in listed["kbs"]] == ["七"]
    assert _json(run("--project", "8", "kb", "list"))["kbs"] == []
    missing = run("--project", "8", "kb", "status", "--kb", "legal")
    assert missing.exit_code == 1 and _json(missing)["error"]["code"] == "not_found"
    assert not (home / "8").exists()


def test_project_list(tmp_path):
    home = tmp_path / "home"

    def run(*args: str):
        return runner.invoke(app, ["run", "--home", str(home), *args])

    empty = run("project", "list")
    assert empty.exit_code == 0 and "No projects in" in empty.output
    assert "does not exist yet" in empty.output and not home.exists()
    for project, kb in ((10, "legal"), (0, "legal"), (10, "hr")):
        assert run("--project", str(project), "kb", "new", "--kb", kb).exit_code == 0
    text = run("project", "list").output
    assert [line.split() for line in text.splitlines()[2:]] == [
        ["PROJECT", "KBS"], ["0", "1"], ["10", "2"]]
    listed = _json(run("--format", "json", "--project", "10", "project", "list"))
    assert listed == {"home": str(home), "home_exists": True,
                      "projects": [{"project": 0, "kbs": 1}, {"project": 10, "kbs": 2}]}


@pytest.mark.parametrize("value", ["-1", "1.5", "seven", ""])
def test_a_bad_project_is_a_usage_error(run, value):
    result = runner.invoke(app, ["run", f"--project={value}", "kb", "list"])
    assert result.exit_code == 2


def test_kb_set_description(run):
    run("kb", "new", "--kb", "courtskb")
    updated = _json(run("kb", "set", "--kb=courtskb", "--description=裁判例のナレッジベース"))
    assert updated == {"kb": "courtskb", "changed": ["description"], "title": "courtskb",
                       "description": "裁判例のナレッジベース", "hidden_attributes": [],
                       "notes": updated["notes"]}
    assert _json(run("kb", "status", "--kb", "courtskb"))["description"] == "裁判例のナレッジベース"
    text = run("kb", "set", "--kb", "courtskb", "--description", "裁判例のナレッジベース", fmt="text")
    assert text.exit_code == 0 and "nothing changed" in text.stdout
    too_long = run("kb", "set", "--kb", "courtskb", "--description", "判" * 301)
    assert too_long.exit_code == 1 and _json(too_long)["error"]["code"] == "invalid_request"
    assert run("kb", "set", "--kb", "courtskb").exit_code == 2


def test_kb_is_always_required(run):
    for args in (["kb", "status"], ["kb", "new"], ["source", "list"]):
        result = run(*args)
        assert result.exit_code == 2, args


def test_errors_are_json_on_stdout_with_exit_1(run):
    result = run("kb", "status", "--kb", "nope")
    assert result.exit_code == 1
    assert _json(result)["error"]["code"] == "not_found"


def test_text_errors_go_to_stderr(run):
    result = run("kb", "status", "--kb", "nope", fmt="text")
    assert result.exit_code == 1
    assert result.stdout == "" and "no kb 'nope'" in result.stderr


def test_destructive_commands_need_yes_without_a_terminal(run, tmp_path):
    run("kb", "new", "--kb", "legal")
    result = run("kb", "remove", "--kb", "legal", fmt="text")
    assert result.exit_code == 1 and "--yes" in result.stderr
    assert _json(run("kb", "list"))["kbs"]


def test_source_commands(run, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("x", encoding="utf-8")
    run("kb", "new", "--kb", "legal")
    added = run("source", "add", "--kb", "legal", "--source", "kitei", str(docs),
                "--include", "*.txt", "--exclude", "draft/")
    assert added.exit_code == 0, added.output
    source = _json(added)["source"]
    assert source["include"] == ["*.txt"] and source["exclude"] == ["draft/"]
    assert (source["dialect"], source["location"]) == ("local_folder",
                                                       {"path": str(docs.resolve())})
    ids = [s["id"] for s in _json(run("source", "list", "--kb", "legal"))["sources"]]
    assert ids == ["kitei"]
    report = run("source", "test", "--kb", "legal", "--source", "kitei")
    assert report.exit_code == 0 and _json(report)["files_matched"] == 1
    removed = run("source", "remove", "--kb", "legal", "--source", "kitei", "--yes")
    assert removed.exit_code == 0 and _json(removed)["root"] == str(docs.resolve())


def test_source_add_in_the_general_form(run, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    run("kb", "new", "--kb", "legal")
    added = run("source", "add", "--kb", "legal", "--source", "kitei",
                "--dialect", "local_folder", "--location", json.dumps({"path": str(docs)}))
    assert added.exit_code == 0, added.output
    assert _json(added)["source"]["location"] == {"path": str(docs.resolve())}
    text = run("source", "list", "--kb", "legal", fmt="text").stdout
    assert "DIALECT" in text and "LOCATION" in text and "local_folder" in text
    assert "RECURSIVE" not in text and "Always left out: " in text


@pytest.mark.parametrize(("arguments", "message"), [
    (["--dialect", "sharepoint", "--location", '{"site": "example.test"}'],
     "unknown dialect 'sharepoint'; available: local_folder"),
    (["--dialect", "local_folder", "--location", "/srv/docs"],
     "one JSON object with text values"),
    (["--dialect", "local_folder", "--location", "/srv/docs"], "local_folder takes path"),
    (["--dialect", "local_folder", "--location", '["/srv/docs"]'], "one JSON object"),
    (["--dialect", "local_folder", "--location", '{"path": 7}'], "text values"),
    (["--dialect", "local_folder", "--location", '{"folder": "/srv"}'],
     "no key 'folder': it takes path"),
    (["--dialect", "local_folder", "--location", '{"path": "/srv"}',
      "--credentials", '{"token": "${T}"}'], "no key 'token': it takes none"),
    (["--dialect", "local_folder"], "give a path, or a dialect with its location"),
    ([], "give a path, or a dialect with its location"),
    (["/srv/docs", "--location", '{"path": "/srv"}'], "not both"),
    (["/srv/docs", "--recursive", "false"], "No such option"),
])
def test_a_wrong_source_add_is_a_usage_error(run, arguments, message):
    run("kb", "new", "--kb", "legal")
    result = run("source", "add", "--kb", "legal", "--source", "x", *arguments)
    assert result.exit_code == 2, result.output
    assert message in " ".join(result.output.replace("│", " ").split())
    assert _json(run("source", "list", "--kb", "legal"))["sources"] == []


def test_source_set(run, tmp_path):
    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True)
    run("kb", "new", "--kb", "legal")
    run("source", "add", "--kb", "legal", "--source", "kitei", str(docs))
    changed = run("source", "set", "--kb", "legal", "--source", "kitei", "--exclude", "tmp*",
                  "--exclude", "drafts/", "--location", json.dumps({"path": str(docs / "sub")}))
    assert changed.exit_code == 0, changed.output
    result = _json(changed)
    assert result["changed"] == ["exclude", "location"]
    assert result["source"]["exclude"] == ["tmp*", "drafts/"]
    assert result["source"]["location"] == {"path": str((docs / "sub").resolve())}
    cleared = _json(run("source", "set", "--kb", "legal", "--source", "kitei", "--exclude="))
    assert cleared["source"]["exclude"] == [] and cleared["changed"] == ["exclude"]
    assert run("source", "set", "--kb", "legal", "--source", "kitei").exit_code == 2
    assert run("source", "set", "--kb", "legal", "--source", "kitei",
               "--recursive", "false").exit_code == 2
    assert run("source", "set", "--kb", "legal", "--source", "kitei",
               "--location", "not json").exit_code == 2
    refused = run("source", "set", "--kb", "legal", "--source", "kitei",
                  "--location", '{"uri": "file:///srv"}')
    assert refused.exit_code == 1 and _json(refused)["error"]["code"] == "invalid_request"
    bad = run("source", "set", "--kb", "legal", "--source", "kitei", "--include", "#x")
    assert bad.exit_code == 1 and "invalid pattern" in _json(bad)["error"]["message"]


def test_source_test_exit_code_reflects_an_unreadable_root(run, tmp_path):
    run("kb", "new", "--kb", "legal")
    run("source", "add", "--kb", "legal", "--source", "nas", str(tmp_path / "gone"),
        "--allow-missing=true")
    result = run("source", "test", "--kb", "legal", "--source", "nas")
    assert result.exit_code == 1 and _json(result)["ok"] is False


def test_text_output_is_readable(run, tmp_path):
    run("kb", "new", "--kb", "legal", "--title", "法務ナレッジベース")
    text = run("kb", "list", fmt="text").stdout
    assert "法務ナレッジベース" in text and "KB" in text
    status = run("kb", "status", "--kb", "legal", fmt="text").stdout
    assert "not built" in status and "warnings" in status


def test_kb_new_and_kb_set_take_the_endpoint_settings(run):
    invoke = run
    result = invoke("kb", "new", "--kb", "own", "--provider", "custom", "--model", "bge-m3",
                    "--base-url", "http://127.0.0.1:9000/v1", "--api-key-env", "MY_KEY",
                    "--dimensions", "1024", "--max-input-tokens", "8192")
    assert result.exit_code == 0, result.output
    result = invoke("kb", "set", "--kb", "own", "--provider", "openai",
                    "--model", "text-embedding-3-small", "--dimensions", "512")
    assert result.exit_code == 0, result.output
    assert _json(result)["changed"] == ["embedding"]
    result = invoke("kb", "set", "--kb", "own", "--api-key-env", "sk-not-a-name")
    assert result.exit_code == 2
    assert invoke("kb", "set", "--kb", "own").exit_code == 2


def test_the_embedding_dialect_option(run, tmp_path):
    own = ("--provider", "custom", "--model", "ruri-v3-310m@8k", "--dimensions", "768",
           "--max-input-tokens", "8192", "--embedding-dialect")
    result = run("kb", "new", "--kb", "own", *own, "openai_input_type")
    assert result.exit_code == 0, result.output
    status = _json(run("kb", "status", "--kb", "own"))
    assert status["embedding"]["vector_space"] == "ruri-v3-310m@8k|768|field:input_type"
    result = run("kb", "set", "--kb", "own", "--embedding-dialect", "openai_plain")
    assert result.exit_code == 0, result.output
    status = _json(run("kb", "status", "--kb", "own"))
    assert status["embedding"]["vector_space"] == "ruri-v3-310m@8k|768|none"
    # The prefix templates have no option, and a catalog provider has its own dialect.
    assert run("kb", "new", "--kb", "bad", *own, "openai_prefix").exit_code == 2
    result = run("kb", "new", "--kb", "bad", "--embedding-dialect", "openai_input_type")
    assert result.exit_code == 1 and "remove embedding.dialect" in result.output


def test_kb_set_title(run):
    run("kb", "new", "--kb", "legal")
    result = run("kb", "set", "--kb", "legal", "--title", "法務")
    assert result.exit_code == 0, result.output
    assert _json(result)["title"] == "法務" and _json(result)["changed"] == ["title"]
    assert run("kb", "set", "--kb", "legal", "--title", " ").exit_code == 1


def test_kb_new_and_kb_set_take_the_chunk_sizes(run):
    result = run("kb", "new", "--kb", "legal", "--chunk-target-tokens", "350",
                 "--chunk-max-tokens", "512")
    assert result.exit_code == 0, result.output
    result = run("kb", "set", "--kb", "legal", "--chunk-min-tokens", "100")
    assert result.exit_code == 0 and _json(result)["changed"] == ["chunk"]
    assert run("kb", "set", "--kb", "legal", "--chunk-min-tokens", "49").exit_code == 2
    assert run("kb", "set", "--kb", "legal", "--chunk-max-tokens", "8001").exit_code == 2
    refused = run("kb", "set", "--kb", "legal", "--chunk-min-tokens", "400")
    assert refused.exit_code == 1 and _json(refused)["error"]["code"] == "invalid_request"
