"""MCP over streamable HTTP: token, user scope and the shared search contract."""

import json
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

from src.mcp.server import build_http_app, format_search_result

TOKEN = "t" * 32
HEADERS = {"Accept": "application/json, text/event-stream"}


def _rpc(method, params=None):
    return {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("HERMES_MCP_TOKEN", TOKEN)
    monkeypatch.setenv("HERMES_MCP_USER_ID", "7")
    monkeypatch.setenv("HERMES_MULTI_QUERY", "0")
    monkeypatch.setenv("GRADE_SCORE_THRESHOLD", "0")
    monkeypatch.setenv("HERMES_LLM_GRADER", "0")
    monkeypatch.setenv("HERMES_MAX_RETRIES", "0")


def _client():
    return TestClient(build_http_app(), base_url="http://127.0.0.1:8765")


@pytest.mark.parametrize("auth", [None, "Bearer wrong", TOKEN, "Bearer " + TOKEN + "x"])
def test_requests_without_the_token_get_401(env, auth):
    headers = dict(HEADERS, **({"Authorization": auth} if auth else {}))
    with _client() as client:
        reply = client.post("/mcp", json=_rpc("tools/list"), headers=headers)
    assert reply.status_code == 401


def test_http_lists_only_search_and_scopes_it_to_one_user(env):
    headers = dict(HEADERS, Authorization=f"Bearer {TOKEN}")
    hit = {"context": "Opened in 1990.", "reranker_score": 5.0, "score": 0.5,
           "parent_id": "p", "metadata": {"source": "a.pdf", "page_num": 3}}
    with patch("src.agents.research.hybrid_search", return_value=[hit]) as search:
        with _client() as client:
            listed = client.post("/mcp", json=_rpc("tools/list"), headers=headers)
            called = client.post(
                "/mcp", headers=headers,
                json=_rpc("tools/call", {"name": "hermes_search",
                                         "arguments": {"query": "when?", "user_id": "99"}}),
            )
    assert [t["name"] for t in listed.json()["result"]["tools"]] == ["hermes_search"]
    body = json.loads(called.json()["result"]["content"][0]["text"])
    assert body["status"] == "ok"
    assert body["results"][0]["location"] == "page 3"
    assert search.call_args.kwargs["user_id"] == "7"  # a caller cannot choose


@pytest.mark.parametrize("name, value", [
    ("HERMES_MCP_TOKEN", ""), ("HERMES_MCP_TOKEN", "short"), ("HERMES_MCP_USER_ID", ""),
])
def test_http_refuses_to_start_without_settings(env, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError):
        build_http_app()


def test_weak_evidence_returns_no_results():
    out = json.loads(format_search_result("refuse", [{"context": "x"}], 3))
    assert out == {"status": "insufficient_evidence", "results": []}


@pytest.mark.parametrize("limit", [1, 3, 5])
def test_output_stays_under_the_limit(limit):
    long = {"context": 'a "quoted"\nline ' * 400, "child_text": "line", "score": 1.0,
            "metadata": {"source": "s" * 500, "url": "https://x/" + "u" * 500}}
    out = format_search_result("answer", [long] * 5, limit)
    assert len(out) < 2000
    assert json.loads(out)["status"] == "ok"


def test_excerpt_keeps_the_matched_chunk():
    text = "x " * 900 + "THE ANSWER IS HERE" + " y" * 900
    ctx = {"context": text, "child_text": "THE ANSWER IS HERE", "score": 1.0,
           "metadata": {"source": "a"}}
    assert "THE ANSWER IS HERE" in format_search_result("answer", [ctx] * 3, 3)
