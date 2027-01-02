"""
Redis semantic cache.

Instead of exact-match caching, we cache by semantic similarity.
If a new query is within 0.92 cosine similarity of a cached query,
return the cached answer — no embedding, no retrieval, no LLM call.

This is the difference between:
  "What is RAG?"          → cache miss, full pipeline
  "Can you explain RAG?"  → cache HIT (0.94 similarity), instant return
"""

import os
import json
import time
import httpx
from dotenv import load_dotenv

load_dotenv()

SIMILARITY_THRESHOLD = 0.95
CACHE_TTL = 60 * 60 * 24  # 24 hours in seconds
MAX_ENTRIES = 500  # per user and document version
EMBEDDING_MODEL = "nomic-embed-text"


def _embed_single(text: str) -> list[float]:
    """Embed a single text using Ollama."""
    base = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
    resp = httpx.post(
        f"{base}/api/embed",
        json={"model": EMBEDDING_MODEL, "input": text},
        timeout=float(os.getenv("OLLAMA_EMBED_TIMEOUT", "120")),
    )
    resp.raise_for_status()
    return resp.json()["embeddings"][0]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = sum(x ** 2 for x in a) ** 0.5
    mag_b = sum(x ** 2 for x in b) ** 0.5
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


class SemanticCache:
    def __init__(self):
        import redis
        self.redis = redis.from_url(
            os.getenv("REDIS_URL", "redis://localhost:6379"),
            decode_responses=True,
        )
        self.hits = 0
        self.misses = 0

    def _scope(self, user_id: str | None) -> str:
        # Per-user namespace so ACL cannot leak answers via shared semantic cache.
        return str(user_id) if user_id is not None else "public"

    def _version_key(self, user_id: str | None) -> str:
        return f"hermes:cache:version:{self._scope(user_id)}"

    def _index_key(self, user_id: str | None = None, version: str | None = None) -> str:
        if version is None:
            version = self.version(user_id)
        return f"hermes:cache:index:{self._scope(user_id)}:{version}"

    def version(self, user_id: str | None = None) -> str:
        """Changes every time this user's documents change."""
        return str(self.redis.get(self._version_key(user_id)) or 0)

    def clear(self, user_id: str | None = None) -> None:
        """Drop every cached answer of one user."""
        old_key = self._index_key(user_id)
        self.redis.incr(self._version_key(user_id))
        self.redis.delete(old_key)

    def get(self, query: str, user_id: str | None = None) -> dict | None:
        """
        Check if a semantically similar query is cached for this user scope.
        Returns cached result dict or None.
        """
        # Get all cached entries
        index = self.redis.lrange(self._index_key(user_id), 0, -1)
        if not index:
            self.misses += 1
            return None

        query_vec = _embed_single(query)

        best_similarity = 0.0
        best_entry = None

        for entry_json in index:
            try:
                entry = json.loads(entry_json)
                if entry.get("expires_at", 0) <= time.time():
                    continue
                similarity = _cosine_similarity(query_vec, entry["embedding"])
                
                # Instantly return near-perfect matches to prioritize newest entries
                if similarity >= 0.99:
                    self.hits += 1
                    print(f"Cache HIT (similarity: {similarity:.4f})")
                    return {**entry["result"], "cache_hit": True,
                            "similarity": round(similarity, 4)}

                if similarity > best_similarity:
                    best_similarity = similarity
                    best_entry = entry
            except Exception:
                continue

        if best_similarity >= SIMILARITY_THRESHOLD and best_entry:
            self.hits += 1
            print(f"Cache HIT (similarity: {best_similarity:.4f})")
            return {**best_entry["result"], "cache_hit": True,
                    "similarity": round(best_similarity, 4)}

        self.misses += 1
        return None

    def set(
        self,
        query: str,
        result: dict,
        user_id: str | None = None,
        version: str | None = None,
    ) -> None:
        """
        Cache a query result with its embedding under the user's scope.

        ``version`` is the value of :meth:`version` from before the documents
        were searched. If they changed while the answer was being written, the
        entry lands under the old version and is never read.
        """
        embedding = _embed_single(query)
        entry = {
            "query": query,
            "embedding": embedding,
            "result": result,
            "user_id": user_id,
            # Per entry: the list's own expiry is renewed by every write.
            "expires_at": time.time() + CACHE_TTL,
        }
        # Store in list — simple approach, works for portfolio scale
        key = self._index_key(user_id, version)
        self.redis.lpush(key, json.dumps(entry))
        self.redis.ltrim(key, 0, MAX_ENTRIES - 1)
        self.redis.expire(key, CACHE_TTL)

    def stats(self, user_id: str | None = None) -> dict:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total > 0 else 0.0,
            "cached_entries": self.redis.llen(self._index_key(user_id)),
        }


if __name__ == "__main__":
    cache = SemanticCache()

    # Clear any existing test entries
    cache.clear()

    print("=== Semantic Cache Test ===\n")

    # First query — cache miss
    result1 = cache.get("What is retrieval augmented generation?")
    print(f"Query 1 result: {result1}")  # None

    # Cache a result
    cache.set("What is retrieval augmented generation?", {
        "answer": "RAG combines retrieval with LLM generation.",
        "citations": ["doc1 p.1"]
    })
    print("Cached query 1\n")

    # Exact match — should hit
    result2 = cache.get("What is retrieval augmented generation?")
    print(f"Exact match hit: {result2 is not None}")

    # Paraphrased — should hit (high similarity)
    result3 = cache.get("Can you explain RAG to me?")
    print(f"Paraphrase hit: {result3 is not None}")

    # Unrelated — should miss
    result4 = cache.get("What is the capital of France?")
    print(f"Unrelated miss: {result4 is None}")

    print(f"\nStats: {cache.stats()}")
