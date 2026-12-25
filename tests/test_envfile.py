from __future__ import annotations

import pytest
from typer.testing import CliRunner

from smartrag.interfaces.cli.envfile import EnvFileError, load_env_file, read_env_file
from smartrag.interfaces.cli.main import app

runner = CliRunner()


def _write(tmp_path, text):
    path = tmp_path / "test.env"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_format(tmp_path):
    path = _write(tmp_path, (
        "# a comment\n"
        "\n"
        "PLAIN=value\n"
        "SPACED =  two words   # a comment\n"
        "export EXPORTED=yes\n"
        'DOUBLE="keeps # and  spaces"  # a comment\n'
        "SINGLE='${NOT_EXPANDED}'\n"
        "EMPTY=\n"
        "ONLY_COMMENT= # nothing\n"
        "HASH=a#b\n"
        "URL=http://127.0.0.1:9000/v1\n"
        "EQUALS=a=b\n"
    ))
    assert read_env_file(path) == {
        "PLAIN": "value", "SPACED": "two words", "EXPORTED": "yes",
        "DOUBLE": "keeps # and  spaces", "SINGLE": "${NOT_EXPANDED}", "EMPTY": "",
        "ONLY_COMMENT": "", "HASH": "a#b", "URL": "http://127.0.0.1:9000/v1",
        "EQUALS": "a=b"}


@pytest.mark.parametrize(("text", "message"), [
    ("GOOD=1\nno equals sign\n", ":2: expected NAME=VALUE"),
    ("1BAD=x\n", ":1: expected NAME=VALUE"),
    ("BAD-NAME=x\n", ":1: expected NAME=VALUE"),
    ('OPEN="never closed\n', ":1: the closing quote is missing"),
    ('AFTER="quoted" trailing\n', ":1: only a comment may follow a quoted value"),
])
def test_a_bad_line_is_named_and_nothing_is_set(tmp_path, text, message):
    path = _write(tmp_path, text)
    environ: dict[str, str] = {}
    with pytest.raises(EnvFileError, match=message):
        load_env_file(path, environ)
    assert environ == {}


def test_a_missing_file(tmp_path):
    with pytest.raises(EnvFileError, match="no such file"):
        read_env_file(tmp_path / "none.env")


def test_the_environment_wins(tmp_path):
    path = _write(tmp_path, "A=file\nB=file\nC=file\n")
    environ = {"A": "shell", "B": ""}
    assert load_env_file(path, environ) == ["C"]
    assert environ == {"A": "shell", "B": "", "C": "file"}


@pytest.fixture
def clean(monkeypatch):
    for name in ("SMARTRAG_HOME", "GOTOAI_EMBED_API_KEY", "SMARTRAG_CONSOLE_TOKEN",
                 "SMARTRAG_CONSOLE", "SMARTRAG_CONSOLE_PORT", "SMARTRAG_PORT", "SMARTRAG_HOST"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_run_reads_the_file_before_anything_else(tmp_path, clean):
    home = tmp_path / "home"
    path = _write(tmp_path, f"SMARTRAG_HOME={home}\nGOTOAI_EMBED_API_KEY=k\n")
    result = runner.invoke(app, ["run", "--env", str(path), "kb", "new", "--kb", "legal"])
    assert result.exit_code == 0, result.output
    assert (home / "0" / "legal" / "config.yaml").is_file()
    status = runner.invoke(app, ["run", "--env", str(path), "--format", "json",
                                 "kb", "status", "--kb", "legal"])
    assert '"missing": []' in status.stdout


@pytest.mark.parametrize("command", [["run", "--env", "{}", "kb", "list"],
                                     ["serve", "--env", "{}"]])
def test_run_and_serve_refuse_a_bad_file(tmp_path, clean, command):
    path = _write(tmp_path, "not a variable\n")
    result = runner.invoke(app, [part.format(path) for part in command])
    assert result.exit_code == 2
    assert "expected NAME=VALUE" in " ".join(result.output.replace("│", " ").split())
    missing = runner.invoke(app, [part.format(tmp_path / "none.env") for part in command])
    assert missing.exit_code == 2
    assert "no such file" in " ".join(missing.output.replace("│", " ").split())


def test_serve_takes_its_settings_from_the_file(tmp_path, clean):
    path = _write(tmp_path, "SMARTRAG_CONSOLE_TOKEN=short\n")
    result = runner.invoke(app, ["serve", "--env", str(path)])
    assert result.exit_code == 2 and "at least 32 characters" in result.output


def test_mcp_starts_without_a_bad_file_and_reads_a_good_one(tmp_path, clean, monkeypatch):
    started = []
    monkeypatch.setattr("smartrag.interfaces.mcp.run_stdio",
                        lambda home, allow: started.append((home.root, allow)))
    bad = _write(tmp_path, "not a variable\n")
    result = runner.invoke(app, ["mcp", "--env", str(bad)])
    assert result.exit_code == 0 and len(started) == 1
    assert "expected NAME=VALUE" in result.output and "starting without it" in result.output
    good = tmp_path / "good.env"
    good.write_text(f"SMARTRAG_HOME={tmp_path / 'home'}\n", encoding="utf-8")
    result = runner.invoke(app, ["mcp", "--env", str(good)])
    assert result.exit_code == 0
    assert started[-1][0] == tmp_path / "home"


def test_mcp_serves_one_project(tmp_path, clean, monkeypatch):
    started = []
    monkeypatch.setattr("smartrag.interfaces.mcp.run_stdio",
                        lambda home, allow: started.append(home.project))
    assert runner.invoke(app, ["mcp", "--home", str(tmp_path)]).exit_code == 0
    assert runner.invoke(app, ["mcp", "--home", str(tmp_path), "--project", "7"]).exit_code == 0
    assert started == [0, 7]
    assert runner.invoke(app, ["mcp", "--project=-1"]).exit_code == 2
