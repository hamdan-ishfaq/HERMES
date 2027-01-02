"""
Unified retriever factory — single shared ``HermesRetriever`` per process.

What this file does:
    Lazily constructs one ``HermesRetriever`` instance and returns it to any
    caller that needs ingestion or query-time retrieval. Provides ``reset_retriever``
    for tests. The evaluation uses its own retriever and collection through
    ``use_retriever``.

Where it sits in the HERMES pipeline:
    Glue between agents, ingestion loaders, and evaluation. Every code path
  that touches Qdrant should use ``get_retriever()`` so they share the same
    in-memory parent store and cache configuration.

What calls this:
    - ``src/agents/cache_check.py``, ``research.py``, ``synthesis.py``
    - ``src/routers/ingest.py``
    - ``src/evaluation/ragas_eval.py``

What this calls:
    - ``src.rag.retriever.HermesRetriever`` — hybrid search implementation

Previously each module created its own singleton, so documents ingested via one
instance were invisible to the in-memory parent store of the instance used at
query time — parent-context expansion silently never fired in the running server.
"""

from contextlib import contextmanager
from contextvars import ContextVar

from src.rag.retriever import HermesRetriever, make_qdrant_client

# The evaluation works on this collection only, never on users' documents.
EVAL_COLLECTION = "hermes_eval"

_retriever: HermesRetriever | None = None
_client = None
_override: ContextVar[HermesRetriever | None] = ContextVar("hermes_retriever", default=None)


def _shared_client():
    """One Qdrant client per process (embedded Qdrant allows only one per path)."""
    global _client
    if _client is None:
        _client = make_qdrant_client()
    return _client


def get_retriever(use_cache: bool = True, use_reranker: bool = True) -> HermesRetriever:
    """
    Return the process-wide ``HermesRetriever``, creating it on first use.

    Inside ``use_retriever(...)`` the given retriever is returned instead.

    Returns:
        Shared ``HermesRetriever`` instance.
    """
    override = _override.get()
    if override is not None:
        return override
    global _retriever
    if _retriever is None:
        _retriever = HermesRetriever(
            use_cache=use_cache, use_reranker=use_reranker, client=_shared_client()
        )
    return _retriever


def make_eval_retriever() -> HermesRetriever:
    """A retriever on the evaluation collection, without the answer cache."""
    return HermesRetriever(
        use_cache=False, collection_name=EVAL_COLLECTION, client=_shared_client()
    )


@contextmanager
def use_retriever(retriever: HermesRetriever):
    """
    Make ``get_retriever()`` return ``retriever`` in this thread or task only.

    Requests being served at the same time keep the shared retriever.
    """
    token = _override.set(retriever)
    try:
        yield retriever
    finally:
        _override.reset(token)


def reset_retriever() -> None:
    """
    Drop the cached retriever instance.

    Next ``get_retriever()`` call builds a fresh object. Used by tests.
    """
    global _retriever, _client
    _retriever = None
    _client = None
