"""HE-6: MCP tool schemas and hermes_search wiring."""

import json
from unittest.mock import patch

from src.mcp.server import hermes_search, mcp


def test_mcp_lists_hermes_search():
    tools = getattr(mcp, "_tool_manager", None)
    assert tools is not None
    names = list(tools._tools.keys())
    assert "hermes_search" in names
    assert "hermes_research" in names


def test_hermes_search_schema_requires_query():
    tool = mcp._tool_manager._tools["hermes_search"]
    schema = tool.parameters
    assert "query" in schema.get("required", [])
    assert "query" in schema.get("properties", {})
    assert "limit" in schema.get("properties", {})
    assert "limit" not in schema.get("required", [])


def test_hermes_search_returns_json_with_mocked_retriever(monkeypatch):
    monkeypatch.setenv("HERMES_MULTI_QUERY", "0")
    fake = [
        {
            "context": "hello",
            "score": 1.0,
            "reranker_score": 6.0,
            "parent_id": "p1",
            "metadata": {"source": "a.pdf", "page_num": 2},
        }
    ]
    with patch("src.agents.research.hybrid_search", return_value=fake):
        out = json.loads(hermes_search("test query", limit=3))
    assert out == {
        "status": "ok",
        "results": [
            {"text": "hello", "source": "a.pdf", "location": "page 2", "score": 6.0}
        ],
    }
