from __future__ import annotations

import pytest
from typer.testing import CliRunner

from smartrag.api.context import ON_BEHALF_OF_HEADER
from smartrag.cli.main import app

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


def test_serve_on_loopback_says_it_is_not_implemented(monkeypatch):
    monkeypatch.delenv("SMARTRAG_HOST", raising=False)
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 2
    assert "not implemented" in result.output


@pytest.mark.parametrize("option", ["--auth=false", "--api-keys-file=keys.json", "--demo=true"])
def test_removed_options_are_refused(option):
    result = runner.invoke(app, ["serve", option])
    assert result.exit_code == 2
    assert "No such option" in result.output
