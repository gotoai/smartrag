from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from http.cookiejar import CookieJar

import pytest
from typer.testing import CliRunner

from smartrag.api.context import ON_BEHALF_OF_HEADER
from smartrag.core.operations import Home
from smartrag.interfaces.cli.main import app

runner = CliRunner()


def test_query_and_ops_endpoints_need_no_key(client):
    for path in ["/v1/sources", "/v1/search?q=休暇", "/healthz", "/version", "/readyz"]:
        assert client.get(path).status_code == 200, path


def test_on_behalf_of_reaches_the_engine(client, engine):
    search = client.post("/v1/search", json={"query": "副業"},
                         headers={ON_BEHALF_OF_HEADER: "tanaka@example.jp"}).json()
    client.post("/v1/feedback", json={"query_id": search["query_id"], "signal": "click"},
                headers={ON_BEHALF_OF_HEADER: "tanaka@example.jp"})
    assert engine.feedback[-1][0].on_behalf_of == "tanaka@example.jp"


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "example.com", "::"])
def test_serve_refuses_a_non_loopback_host(host, monkeypatch):
    monkeypatch.delenv("SMARTRAG_HOST", raising=False)
    result = runner.invoke(app, ["serve", "--host", host])
    assert result.exit_code == 2
    assert "loopback" in result.output


def test_serve_refuses_a_non_loopback_host_from_the_environment(monkeypatch):
    monkeypatch.setenv("SMARTRAG_HOST", "0.0.0.0")
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 2


@pytest.fixture
def clean_env(monkeypatch):
    for name in ("SMARTRAG_HOST", "SMARTRAG_PORT", "SMARTRAG_CONSOLE", "SMARTRAG_CONSOLE_PORT",
                 "SMARTRAG_CONSOLE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_serve_without_the_console_has_nothing_to_serve(clean_env):
    result = runner.invoke(app, ["serve", "--console=false"])
    assert result.exit_code == 2
    assert "query plane is not available yet" in result.output


def test_serve_without_the_console_from_the_environment(clean_env):
    clean_env.setenv("SMARTRAG_CONSOLE", "false")
    assert runner.invoke(app, ["serve"]).exit_code == 2


def test_serve_refuses_one_port_for_both_servers(clean_env):
    result = runner.invoke(app, ["serve", "--port", "8700", "--console-port", "8700"])
    assert result.exit_code == 2
    assert "both 8700" in result.output


def test_serve_refuses_a_short_console_token(clean_env):
    clean_env.setenv("SMARTRAG_CONSOLE_TOKEN", "short")
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 2
    assert "at least 32 characters" in result.output
    assert "short" not in result.output.replace("SMARTRAG_CONSOLE_TOKEN", "")


def test_serve_refuses_a_bad_setting_from_the_environment(clean_env):
    clean_env.setenv("SMARTRAG_CONSOLE_PORT", "70000")
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 2
    assert "console_port" in result.output


def test_serve_fails_when_the_console_port_is_busy(clean_env, tmp_path):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        result = runner.invoke(app, ["serve", "--home", str(tmp_path),
                                     "--console-port", str(port)])
    assert result.exit_code == 1
    assert f"cannot listen on 127.0.0.1:{port}" in result.output


def _start(args, env, **popen):
    proc = subprocess.Popen(
        [sys.executable, "-c", "from smartrag.interfaces.cli.main import main; main()", "serve", *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, **popen)
    lines = []
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        line = proc.stderr.readline()
        lines.append(line)
        if line.startswith("Web console: "):
            return proc, line.split(" ", 2)[2].strip(), lines
    proc.kill()
    raise AssertionError("serve did not start: " + "".join(lines))


def _opener():
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))


@pytest.mark.skipif(sys.platform == "win32", reason="stops serve with SIGINT")
def test_serve_starts_the_console_and_stops_on_ctrl_c(tmp_path):
    home = Home(tmp_path / "home")
    home.new("legal")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SMARTRAG_")}
    proc, url, lines = _start(["--home", str(home.root), "--console-port", "0"], env)
    try:
        lines.append(proc.stderr.readline())
        assert "Query plane: not available yet" in lines[-1]
        base, _, query = url.partition("?")
        token = query.removeprefix("token=")
        assert len(token) >= 32
        page = _opener().open(url, timeout=10).read().decode()
        assert "<code>legal</code>" in page
        with pytest.raises(urllib.error.HTTPError) as unsigned:
            urllib.request.urlopen(base, timeout=10)
        assert unsigned.value.code == 401
    finally:
        proc.send_signal(signal.SIGINT)
        _out, err = proc.communicate(timeout=30)
    assert proc.returncode == 0
    log = "".join(lines) + err
    assert log.count(token) == 1
    assert '"GET /" 401' in log


@pytest.mark.skipif(sys.platform == "win32", reason="stops serve with SIGINT")
@pytest.mark.skipif(sys.platform == "win32", reason="stops serve with SIGINT")
@pytest.mark.parametrize("more", [[], ["--kb-pages-only=true"]])
def test_serve_limited_to_one_project(tmp_path, more):
    for project in (0, 7):
        Home(tmp_path, project).new("legal")
    token = "t" * 40
    env = {k: v for k, v in os.environ.items() if not k.startswith("SMARTRAG_")}
    env["SMARTRAG_CONSOLE_TOKEN"] = token
    proc, url, _lines = _start(
        ["--home", str(tmp_path), "--console-port", "0", "--project", "7", *more], env)
    try:
        opener = _opener()
        if more:
            assert "/projects/7/kbs/ID" in proc.stderr.readline()
            with pytest.raises(urllib.error.HTTPError) as above:
                opener.open(f"{url}?token={token}", timeout=10)
            assert above.value.code == 404
            page = opener.open(f"{url}projects/7/kbs/legal", timeout=10).read().decode()
        else:
            page = opener.open(f"{url}?token={token}", timeout=10).read().decode()
        assert "/projects/7/kbs/legal" in page and "/projects/0/" not in page
    finally:
        proc.send_signal(signal.SIGINT)
        proc.communicate(timeout=30)


@pytest.mark.parametrize("value", ["-1", "x", "1.5"])
def test_serve_refuses_a_bad_project(clean_env, value):
    assert runner.invoke(app, ["serve", f"--project={value}"]).exit_code == 2


def test_serve_with_a_token_from_the_environment_does_not_print_it(tmp_path):
    token = "e" * 40
    env = {k: v for k, v in os.environ.items() if not k.startswith("SMARTRAG_")}
    env["SMARTRAG_CONSOLE_TOKEN"] = token
    proc, url, lines = _start(["--home", str(tmp_path), "--console-port", "0"], env)
    try:
        assert "token" not in url
        page = _opener().open(f"{url}?token={token}", timeout=10).read().decode()
        assert "知識ベース一覧" in page
    finally:
        proc.send_signal(signal.SIGINT)
        _out, err = proc.communicate(timeout=30)
    assert proc.returncode == 0
    assert token not in "".join(lines) + err


@pytest.mark.parametrize("option", [["--exit-with-parent=true"], []], ids=["on", "off"])
def test_serve_stops_when_its_parent_goes(tmp_path, option):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SMARTRAG_")}
    proc, url, _lines = _start(["--home", str(tmp_path), "--console-port", "0", *option], env,
                               stdin=subprocess.PIPE)
    try:
        assert "知識ベース一覧" in _opener().open(url, timeout=10).read().decode()
        proc.stdin.close()
        if option:
            assert proc.wait(timeout=20) == 0
        else:
            with pytest.raises(subprocess.TimeoutExpired):
                proc.wait(timeout=2)
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()


@pytest.mark.parametrize("option", ["--auth=false", "--api-keys-file=keys.json", "--demo=true"])
def test_removed_options_are_refused(option):
    result = runner.invoke(app, ["serve", option])
    assert result.exit_code == 2
    assert "No such option" in result.output
