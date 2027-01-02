"""Keyword search is BM25 with IDF, and an older collection is not used silently."""

from contextlib import contextmanager
from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)

from src.rag.embeddings import sparse_embed
from src.rag.retriever import HermesRetriever

DOCS = [
    "The report report report is about the weather.",
    "A report on the harbour.",
    "Another report on the station.",
    "The yearly report on the school.",
    "Zeppelin.",
]


@contextmanager
def _qdrant(client):
    with (
        patch("src.rag.retriever.QdrantClient", return_value=client),
        patch("src.rag.retriever.vector_dimension", return_value=4),
        patch("src.rag.retriever.dense_embed", lambda ts: [[1.0, 0, 0, 0] for _ in ts]),
    ):
        yield HermesRetriever(use_cache=False, use_reranker=False)


def _old_collection(client):
    """A collection as earlier versions created it: no modifier."""
    client.create_collection(
        "hermes_docs",
        vectors_config={"dense": VectorParams(size=4, distance=Distance.COSINE)},
        sparse_vectors_config={"sparse": SparseVectorParams()},
    )
    client.upsert(
        "hermes_docs",
        points=[
            PointStruct(id=i, vector={"dense": [1.0, 0, 0, 0], "sparse": v}, payload={"text": t})
            for i, (t, v) in enumerate(zip(DOCS, sparse_embed(DOCS)))
        ],
    )


def _keyword_search(client, vector):
    hits = client.query_points("hermes_docs", query=vector, using="sparse", limit=5).points
    return [h.id for h in hits]


def test_new_collection_uses_idf():
    client = QdrantClient(":memory:")
    with _qdrant(client):
        params = client.get_collection("hermes_docs").config.params
    assert params.sparse_vectors["sparse"].modifier == Modifier.IDF


def test_query_terms_are_not_weighted_like_a_document():
    client = QdrantClient(":memory:")
    with _qdrant(client) as retriever, patch.object(
        client, "query_points", wraps=client.query_points
    ) as search:
        retriever.query("report report zeppelin")
    sparse = search.call_args.kwargs["prefetch"][1].query
    assert sparse.values == [1.0, 1.0]  # two distinct terms, weight 1 each


def test_old_collection_is_reported_not_used():
    client = QdrantClient(":memory:")
    _old_collection(client)
    with pytest.raises(RuntimeError, match="upgrade_sparse_index"):
        with _qdrant(client):
            pass


def test_upgrade_keeps_the_points_and_ranks_the_rare_word_first(tmp_path):
    from src.rag.embeddings import sparse_query_embed
    from src.rag.upgrade_sparse_index import upgrade

    client = QdrantClient(path=str(tmp_path))
    _old_collection(client)
    query = sparse_query_embed("report zeppelin")
    assert upgrade(client, "hermes_docs") == "IDF turned on"
    assert upgrade(client, "hermes_docs") == "already has IDF"
    assert upgrade(client, "hermes_eval") == "not there"
    client.close()

    client = QdrantClient(path=str(tmp_path))  # the setting is saved
    with _qdrant(client):
        assert client.count("hermes_docs").count == len(DOCS)
        assert _keyword_search(client, query)[0] == 4  # "Zeppelin."
    client.close()
