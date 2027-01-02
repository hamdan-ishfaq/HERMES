"""In-memory stand-ins so retriever and cache tests need no server."""

import fnmatch
import hashlib
from contextlib import contextmanager
from unittest.mock import patch

from qdrant_client import QdrantClient
from qdrant_client.models import SparseVector


class FakeRedis:
    """The few Redis commands HERMES uses."""

    def __init__(self):
        self.data: dict = {}

    def get(self, key):
        return self.data.get(key)

    def incr(self, key):
        self.data[key] = str(int(self.data.get(key, 0)) + 1)

    def delete(self, *keys):
        for key in keys:
            self.data.pop(key, None)

    def lpush(self, key, value):
        self.data.setdefault(key, []).insert(0, value)

    def ltrim(self, key, start, end):
        self.data[key] = self.data.get(key, [])[start : end + 1]

    def lrange(self, key, start, end):
        return list(self.data.get(key, []))

    def llen(self, key):
        return len(self.data.get(key, []))

    def expire(self, key, seconds):
        pass

    def scan_iter(self, match="*", count=None):
        return [k for k in list(self.data) if fnmatch.fnmatch(k, match)]


def _words(text: str, size: int) -> list[float]:
    """A repeatable bag-of-words vector: same words, same vector."""
    vector = [0.0] * size
    for word in text.lower().split():
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % size] += 1.0
    return vector


def _sparse(texts):
    return [SparseVector(indices=[1], values=[1.0]) for _ in texts]


@contextmanager
def offline_stack():
    """Real retriever and cache code on in-memory Qdrant and a fake Redis."""
    from src.rag.factory import reset_retriever

    client = QdrantClient(":memory:")
    redis = FakeRedis()
    with (
        patch("qdrant_client.QdrantClient", return_value=client),
        patch("src.rag.retriever.QdrantClient", return_value=client),
        patch("src.rag.retriever.vector_dimension", return_value=64),
        patch("src.rag.retriever.dense_embed", lambda ts: [_words(t, 64) for t in ts]),
        patch("src.rag.retriever.sparse_embed", _sparse),
        patch("src.rag.retriever.sparse_query_embed", lambda t: _sparse([t])[0]),
        patch("src.rag.cache._embed_single", lambda t: _words(t, 64)),
        patch("src.rag.reranker.rerank", lambda q, c, top_k: [{**x, "reranker_score": 5.0} for x in c[:top_k]]),
        patch("redis.from_url", return_value=redis),
    ):
        reset_retriever()
        try:
            yield client, redis
        finally:
            reset_retriever()
