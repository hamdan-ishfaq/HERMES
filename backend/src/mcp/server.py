"""
MCP server — checked document search for other programs.

Two transports:
    stdio (default)  for MCP Inspector and local clients
    streamable HTTP  for other services, e.g. NEXUS. Needs a bearer token and
                     a user id, and exposes only ``hermes_search``.

Run:
    uv run python -m src.mcp.server
    HERMES_MCP_TOKEN=... HERMES_MCP_USER_ID=1 uv run python -m src.mcp.server --http
"""

from __future__ import annotations

import contextlib
import hmac
import json
import os
import sys

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from src.agents.research import run_retrieval
from src.agents.state import ResearchState

MAX_CHARS = 1999  # NEXUS cuts tool answers at 2000 characters
MAX_LIMIT = 5
MIN_TOKEN_CHARS = 16

mcp = FastMCP("hermes")


def _mcp_user_id() -> str | None:
    """The one user whose documents MCP may read."""
    return os.getenv("HERMES_MCP_USER_ID", "").strip() or None


def _location(metadata: dict) -> str:
    if metadata.get("timestamp"):
        return f"at {metadata['timestamp']}"
    if metadata.get("page_num"):
        return f"page {metadata['page_num']}"
    return str(metadata.get("url") or "")[:200]


def _excerpt(ctx: dict, size: int) -> str:
    """The part of the passage around the chunk that matched the search."""
    text = ctx.get("context", "")
    if len(text) <= size:
        return text
    found = text.find(ctx.get("child_text") or "")
    start = 0
    if found > 0:
        start = max(0, found - max(0, size - len(ctx["child_text"])) // 2)
    start = min(start, len(text) - size)
    return text[start : start + size]


def format_search_result(verdict: str, contexts: list[dict], limit: int) -> str:
    """Build the shared search contract, always under ``MAX_CHARS``."""
    if verdict != "answer" or not contexts:
        return json.dumps({"status": "insufficient_evidence", "results": []})

    chosen = contexts[:limit]
    size = MAX_CHARS // len(chosen)
    while True:
        results = [
            {
                "text": _excerpt(c, size),
                "source": str(c["metadata"].get("source") or "unknown")[:120],
                "location": _location(c["metadata"]),
                "score": round(float(c.get("reranker_score", c.get("score", 0))), 3),
            }
            for c in chosen
        ]
        out = json.dumps({"status": "ok", "results": results}, ensure_ascii=False)
        if len(out) <= MAX_CHARS:
            return out
        if size > 100:
            size -= 50
        else:  # very long source names: drop the weakest result
            chosen = chosen[:-1]


def _search_state(query: str, user_id: str | None) -> ResearchState:
    return {
        "query": query,
        "rewritten_query": query,
        "search_query": "",
        "retries": 0,
        "verdict": "",
        "tool_trace": [],
        "retrieved_contexts": [],
        "user_id": user_id,
    }


@mcp.tool()
def hermes_search(query: str, limit: int = 3) -> str:
    """
    Search the user's documents and check that the passages are good enough.

    Returns JSON: {"status": "ok" | "insufficient_evidence",
    "results": [{"text", "source", "location", "score"}]}. With
    insufficient_evidence there are no results: do not answer from the documents.
    """
    limit = max(1, min(int(limit), MAX_LIMIT))
    if not query.strip():
        return format_search_result("refuse", [], limit)
    # Library prints must not reach stdout, which stdio uses for the protocol.
    with contextlib.redirect_stdout(sys.stderr):
        state = run_retrieval(_search_state(query[:1000], _mcp_user_id()))
    return format_search_result(state["verdict"], state["retrieved_contexts"], limit)


@mcp.tool()
def hermes_research(query: str) -> str:
    """
    Run the Hermes research pipeline for a query (local stdio tool only).

    Returns JSON with answer, citations, and tool_trace.
    """
    from src.agents.graph import run_research

    with contextlib.redirect_stdout(sys.stderr):
        state = run_research(
            query, session_id=None, messages=[], user_id=_mcp_user_id()
        )
    payload = {
        "answer": state.get("final_answer") or state.get("draft_answer") or "",
        "citations": state.get("citations") or [],
        "tool_trace": state.get("tool_trace") or [],
        "model_used": state.get("model_used", ""),
        "cache_hit": state.get("cache_hit", False),
    }
    return json.dumps(payload, default=str)


class BearerAuth:
    """Reject every HTTP request without ``Authorization: Bearer <token>``."""

    def __init__(self, app, token: str):
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        if scope["type"] != "http":
            return None
        given = dict(scope.get("headers") or []).get(b"authorization", b"")
        if not hmac.compare_digest(given, self.expected):
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"text/plain"),
                        (b"www-authenticate", b"Bearer"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": b"Unauthorized"})
            return None
        return await self.app(scope, receive, send)


def build_http_app():
    """Streamable HTTP app at ``/mcp``. Refuses to start without its settings."""
    token = os.getenv("HERMES_MCP_TOKEN", "")
    if len(token) < MIN_TOKEN_CHARS:
        raise RuntimeError(
            f"HERMES_MCP_TOKEN must be set, at least {MIN_TOKEN_CHARS} characters"
        )
    if _mcp_user_id() is None:
        raise RuntimeError(
            "HERMES_MCP_USER_ID must name the one user whose documents are searched"
        )

    # Host header check (DNS rebinding). Add names such as
    # "host.docker.internal:8765" when the client is in a container.
    hosts = ["127.0.0.1:*", "localhost:*"]
    hosts += [
        h.strip()
        for h in os.getenv("HERMES_MCP_ALLOWED_HOSTS", "").split(",")
        if h.strip()
    ]
    server = FastMCP(
        "hermes",
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True, allowed_hosts=hosts
        ),
    )
    server.tool()(hermes_search)
    return BearerAuth(server.streamable_http_app(), token)


def _warm_up() -> None:
    """Load the models before the first request: a cold search can outlast a client timeout."""
    try:
        with contextlib.redirect_stdout(sys.stderr):
            run_retrieval(_search_state("warm up", _mcp_user_id()))
    except Exception as e:
        print(f"[MCP] warm-up failed: {e}", file=sys.stderr)


def main() -> None:
    if "--http" not in sys.argv:
        mcp.run(transport="stdio")
        return

    import uvicorn

    app = build_http_app()
    _warm_up()
    uvicorn.run(
        app,
        host=os.getenv("HERMES_MCP_HOST", "127.0.0.1"),
        port=int(os.getenv("HERMES_MCP_PORT", "8765")),
    )


if __name__ == "__main__":
    main()
